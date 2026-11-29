"""Phase 3 hardening tests: Domains F/G/K/N/P/Q/S, null_models, UI Plotly graphs, Section 6 evidence pack, and IATI filter params."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from fin_investigator.analytics.audit_trail import detect_audit_trail_anomalies
from fin_investigator.analytics.benford import analyze_ledger_forensics
from fin_investigator.analytics.doc_forensics import detect_doc_forensics
from fin_investigator.analytics.ngo_grants import detect_ngo_grant_anomalies
from fin_investigator.analytics.null_models import degree_preserving_rewire_betweenness
from fin_investigator.analytics.procurement_ap import (
    detect_ap_anomalies,
    detect_procurement_bid_rigging,
    detect_procurement_risks,
)
from fin_investigator.analytics.sanctions_media import (
    phonetic_key,
    screen_adverse_media,
    screen_entities_against_watchlist,
    transliterate_nfkd,
)
from fin_investigator.connectors.osint_live import fetch_iati_activities
from fin_investigator.models.schemas import (
    Entity,
    EntityType,
    ExpenseClaim,
    LedgerEntry,
    MoneyRecord,
    MoneyStatus,
    ProcurementTender,
    Relationship,
    RelationshipType,
    TradeDocument,
)
from fin_investigator.reporting.evidence_pack import export_evidence_pack
from fin_investigator.store.db import ForensicStore
from fin_investigator.synthetic.generator import populate_synthetic_investigation
from fin_investigator.ui.app import (
    build_cobidding_network_graph,
    build_crypto_utxo_graph,
    build_ownership_intermediary_graph,
    build_tax_carousel_graph,
)


def test_domain_f_ledger_period_end_preparer_and_rare_pair() -> None:
    rows = []
    # 12 baseline normal entries by 4 peer preparers (PREP_A..D) on account 5010 with CP_MAIN
    for i in range(12):
        prep = f"PREP_{chr(65 + (i % 4))}"
        rows.append(
            {
                "entry_id": f"LE_BASE_{i}",
                "entity_id": "ORG_1",
                "account_code": "5010",
                "counterparty_id": "CP_MAIN",
                "amount_usd": 1234.56 + i * 17.25,
                "posting_date": f"2026-01-{10 + (i % 10):02d}",
                "preparer_id": prep,
                "approver_id": "APPR_1",
                "invoice_number": None,
                "approval_limit_usd": 10000.0,
                "source_id": "manual",
            }
        )

    # 5 period-end + round + weekend entries by outlier preparer PREP_OUTLIER
    outlier_dates = ["2026-01-31", "2026-02-28", "2026-03-31", "2026-03-29", "2026-03-30"]
    for i, dt in enumerate(outlier_dates):
        rows.append(
            {
                "entry_id": f"LE_OUT_{i}",
                "entity_id": "ORG_1",
                "account_code": "5010",
                "counterparty_id": "CP_MAIN" if i < 4 else "CP_RARE_ONE",
                "amount_usd": 50000.0 if i < 4 else 25000.0,
                "posting_date": dt,
                "preparer_id": "PREP_OUTLIER",
                "approver_id": "APPR_1" if i < 4 else "PREP_OUTLIER",
                "invoice_number": None,
                "approval_limit_usd": 10000.0,
                "source_id": "manual",
            }
        )

    df = pd.DataFrame(rows)
    alerts, summary = analyze_ledger_forensics(df)
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_LEDGER_PERIOD_END" in hyps
    assert "H_LEDGER_PREPARER_OUTLIER" in hyps
    assert "H_LEDGER_RARE_PAIR" in hyps
    assert "H_LEDGER_ROUND_NUMBERS" in hyps
    assert "H_SOD_SELF_APPROVAL" in hyps
    assert summary["period_end_pct"] > 0
    assert summary["rare_account_counterparty_count"] >= 1
    assert len(summary["unusual_preparers"]) >= 1


def test_domain_g_ap_vendor_overlap_and_invoice_gaps() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="BUYER", name="Civic Buyer", entity_type=EntityType.ORGANIZATION),
            Entity(
                entity_id="V1",
                name="Alpha Supply Co",
                entity_type=EntityType.ORGANIZATION,
                bank_account="SHARED_BANK_999",
                address="100 Main St",
            ),
            Entity(
                entity_id="V2",
                name="Beta Supply Co",
                entity_type=EntityType.ORGANIZATION,
                bank_account="SHARED_BANK_999",
                address="200 Oak Ave",
            ),
        ]
    )
    store.add_ledger_entries(
        [
            LedgerEntry(
                entry_id="L1",
                entity_id="BUYER",
                account_code="5000",
                counterparty_id="V1",
                amount_usd=2100.0,
                posting_date=date(2026, 2, 1),
                preparer_id="P1",
                approver_id="A1",
                invoice_number="INV-1001",
            ),
            LedgerEntry(
                entry_id="L2",
                entity_id="BUYER",
                account_code="5000",
                counterparty_id="V1",
                amount_usd=2200.0,
                posting_date=date(2026, 2, 5),
                preparer_id="P1",
                approver_id="A1",
                invoice_number="INV-1005",
            ),
        ]
    )
    alerts, findings_df = detect_ap_anomalies(
        store.get_df("entities"),
        store.get_df("ledger_entries"),
    )
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_AP_VENDOR_OVERLAP" in hyps
    assert "H_AP_INVOICE_GAP" in hyps
    assert not findings_df.empty
    store.close()


def test_domain_k_procurement_bid_rigging_and_metrics() -> None:
    store = ForensicStore(":memory:")
    bidders = ["B_1", "B_2", "B_3"]
    store.add_entities(
        [Entity(entity_id="BUY_1", name="Public Works", entity_type=EntityType.GOVERNMENT)]
        + [Entity(entity_id=b, name=f"Contractor {b}", entity_type=EntityType.ORGANIZATION) for b in bidders]
    )
    tenders = [
        # Tightly clustered bids + co-bidding + win rotation across 4 tenders
        ProcurementTender(
            tender_id=f"T_{i}",
            buyer_entity_id="BUY_1",
            winner_entity_id=bidders[i % 2],
            sector="roads",
            procedure_type="open",
            num_bidders=4,
            advertisement_days=14,
            initial_value_usd=100_000.0,
            final_value_usd=100_000.0,
            award_date=date(2026, 1, 10) + timedelta(days=i * 10),
            bidder_prices_usd=[100_000.0, 100_500.0, 101_000.0, 101_200.0] if i == 0 else [100_000.0, 130_000.0, 135_000.0],
            bidder_entity_ids=bidders,
        )
        for i in range(4)
    ]
    store.add_procurement_tenders(tenders)
    entities_df = store.get_df("entities")
    tenders_df = store.get_df("procurement_tenders")

    _, risk_df = detect_procurement_risks(entities_df, tenders_df)
    assert {"bid_cv", "bid_rel_dist", "bid_kurtosis", "bid_spread_pct"}.issubset(risk_df.columns)
    assert risk_df["bid_cv"].notna().all()

    alerts, rig_df = detect_procurement_bid_rigging(entities_df, tenders_df)
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_PROCUREMENT_BID_SCREEN" in hyps
    assert "H_PROCUREMENT_WIN_ROTATION" in hyps
    assert "H_PROCUREMENT_COBIDDING" in hyps
    assert not rig_df.empty
    store.close()


def test_domain_n_transliteration_phonetic_and_adverse_media() -> None:
    assert transliterate_nfkd("Müller Straße Ægir") == "Muller Strasse AEgir"
    assert phonetic_key("Jon Smyth") == phonetic_key("John Smith")

    entities_df = pd.DataFrame(
        [
            {"entity_id": "E1", "name": "Müller Holdings Ltd"},
            {"entity_id": "E2", "name": "Jon Smyth"},
        ]
    )
    watchlist_df = pd.DataFrame(
        [
            {"name": "Muller Holdings Limited", "list_name": "EU-Sanctions", "reason": "Asset freeze"},
            {"name": "John Smith", "list_name": "PEP-List", "reason": "PEP match"},
        ]
    )
    w_alerts, w_matches = screen_entities_against_watchlist(entities_df, watchlist_df)
    assert len(w_matches) == 2
    assert all(a.hypothesis_id == "H_SANCTIONS_PEP_MATCH" for a in w_alerts)

    media_df = pd.DataFrame(
        [
            {
                "source": "Investigative Daily",
                "title": "Probe into Muller Holdings Ltd",
                "passage": "Regulators opened a bribery and shell company investigation into Muller Holdings Ltd.",
            }
        ]
    )
    m_alerts, m_df = screen_adverse_media(entities_df, media_df)
    assert len(m_alerts) == 1
    assert m_alerts[0].hypothesis_id == "H_ADVERSE_MEDIA"
    assert "bribery" in m_df.iloc[0]["matched_keywords"]


def test_domain_p_doc_forensics() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="BUY", name="Buyer Inc", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="SUP1", name="Supplier 1", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="SUP2", name="Supplier 2", entity_type=EntityType.ORGANIZATION),
        ]
    )
    store.add_trade_documents(
        [
            TradeDocument(
                doc_id="D1",
                order_id="ORD_1",
                doc_type="po",
                buyer_entity_id="BUY",
                supplier_entity_id="SUP1",
                commodity_code="8471",
                description="Servers",
                quantity=10,
                unit_price_usd=1000.0,
                total_value_usd=10000.0,
                doc_date=date(2026, 2, 10),
                pdf_metadata_hash="deadbeef12345678",
            ),
            TradeDocument(
                doc_id="D2",
                order_id="ORD_1",
                doc_type="invoice",
                buyer_entity_id="BUY",
                supplier_entity_id="SUP1",
                commodity_code="8471",
                description="Servers",
                quantity=10,
                unit_price_usd=1000.0,
                total_value_usd=15000.0,  # arithmetic mismatch
                doc_date=date(2026, 2, 1),  # earlier than PO
                pdf_metadata_hash="deadbeef12345678",
            ),
            TradeDocument(
                doc_id="D3",
                order_id="ORD_2",
                doc_type="invoice",
                buyer_entity_id="BUY",
                supplier_entity_id="SUP2",
                commodity_code="8471",
                description="Servers",
                quantity=5,
                unit_price_usd=1000.0,
                total_value_usd=5000.0,
                doc_date=date(2026, 2, 12),
                pdf_metadata_hash="deadbeef12345678",  # reused across orders & suppliers
            ),
        ]
    )
    trade_df = store.get_df("trade_documents")
    trade_df["invoice_number"] = ["", "INV-DUP-1", "INV-DUP-1"]
    alerts, findings_df = detect_doc_forensics(store.get_df("entities"), trade_df)
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_DOC_PDF_HASH_REUSE" in hyps
    assert "H_DOC_DUPLICATE_INVOICE" in hyps
    assert "H_DOC_DATE_ORDER" in hyps
    assert "H_DOC_ARITHMETIC_MISMATCH" in hyps
    assert not findings_df.empty
    store.close()


def test_domain_q_ngo_grant_anomalies() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="DONOR", name="Global Aid Fund", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="NGO_A", name="Relief Org A", entity_type=EntityType.NGO),
            Entity(entity_id="NGO_B", name="Relief Org B", entity_type=EntityType.NGO),
            Entity(entity_id="NGO_C", name="Relief Org C", entity_type=EntityType.NGO),
        ]
    )
    store.add_relationships(
        [
            Relationship(
                rel_id="R1",
                source_entity_id="DONOR",
                target_entity_id="NGO_A",
                rel_type=RelationshipType.DIRECTORSHIP,
            )
        ]
    )
    store.add_money_records(
        [
            # Grant chain with high lag & under-spend
            MoneyRecord(
                record_id="M1",
                flow_group_id="NGO_GRANT_1",
                source_entity_id="DONOR",
                target_entity_id="NGO_A",
                amount=100_000.0,
                amount_usd=100_000.0,
                event_date=date(2025, 1, 1),
                status=MoneyStatus.COMMITTED,
                purpose="grant commitment",
            ),
            MoneyRecord(
                record_id="M2",
                flow_group_id="NGO_GRANT_1",
                source_entity_id="DONOR",
                target_entity_id="NGO_A",
                amount=100_000.0,
                amount_usd=100_000.0,
                event_date=date(2025, 1, 5),
                status=MoneyStatus.PAID,
                purpose="grant disbursement",
            ),
            MoneyRecord(
                record_id="M3",
                flow_group_id="NGO_GRANT_1",
                source_entity_id="NGO_A",
                target_entity_id="NGO_B",
                amount=20_000.0,
                amount_usd=20_000.0,
                event_date=date(2025, 9, 15),
                status=MoneyStatus.DELIVERED_VERIFIED,
                purpose="program expenditure",
            ),
            # Circular NGO funding NGO_A -> NGO_B -> NGO_A + overhead outlier
            MoneyRecord(
                record_id="M4",
                flow_group_id="NGO_CYC",
                source_entity_id="NGO_A",
                target_entity_id="NGO_B",
                amount=80_000.0,
                amount_usd=80_000.0,
                event_date=date(2025, 2, 1),
                status=MoneyStatus.PAID,
                purpose="admin overhead management_fee",
            ),
            MoneyRecord(
                record_id="M5",
                flow_group_id="NGO_CYC",
                source_entity_id="NGO_B",
                target_entity_id="NGO_A",
                amount=75_000.0,
                amount_usd=75_000.0,
                event_date=date(2025, 2, 5),
                status=MoneyStatus.PAID,
                purpose="program subgrant",
            ),
            MoneyRecord(
                record_id="M6",
                flow_group_id="NGO_PEER",
                source_entity_id="NGO_C",
                target_entity_id="NGO_B",
                amount=50_000.0,
                amount_usd=50_000.0,
                event_date=date(2025, 2, 10),
                status=MoneyStatus.PAID,
                purpose="program delivery",
            ),
        ]
    )
    alerts, df = detect_ngo_grant_anomalies(
        store.get_df("entities"),
        store.get_df("money_records"),
        store.get_df("relationships"),
    )
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_NGO_CIRCULAR_FUNDING" in hyps
    assert "H_NGO_OVERHEAD_OUTLIER" in hyps
    assert "H_NGO_TRACEABILITY" in hyps
    assert not df.empty
    store.close()


def test_domain_s_audit_trail_sod_and_timeline_anomalies() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="ORG_1", name="Org One", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="EMP_1", name="Employee One", entity_type=EntityType.EMPLOYEE),
        ]
    )
    store.add_ledger_entries(
        [
            LedgerEntry(
                entry_id="LE_3WAY",
                entity_id="ORG_1",
                account_code="5000",
                counterparty_id="EMP_1",
                amount_usd=5000.0,
                posting_date=date(2026, 3, 1),
                preparer_id="EMP_1",
                approver_id="EMP_1",
            )
        ]
    )
    store.add_expense_claims(
        [
            ExpenseClaim(
                claim_id="EXP_1",
                employee_entity_id="EMP_1",
                employer_entity_id="ORG_1",
                category="travel",
                amount_usd=1800.0,
                claim_date=date(2026, 3, 2),
                approver_id="EMP_1",
            )
        ]
    )
    base_ts = datetime(2026, 3, 3, 2, 10, 0, tzinfo=timezone.utc)
    audit_rows = [
        {"audit_id": "A0", "actor": "alice", "action": "export_report", "target": "pack", "details_json": "{}", "created_at": "2026-03-03T12:00:00+00:00"},
        {"audit_id": "A1", "actor": "alice", "action": "override_alert", "target": "al1", "details_json": "{}", "created_at": base_ts.isoformat()},
        {"audit_id": "A2", "actor": "alice", "action": "delete_row", "target": "r2", "details_json": "{}", "created_at": (base_ts + timedelta(seconds=15)).isoformat()},
        {"audit_id": "A3", "actor": "alice", "action": "export_csv", "target": "r3", "details_json": "{}", "created_at": (base_ts + timedelta(seconds=30)).isoformat()},
        {"audit_id": "A4", "actor": "alice", "action": "update_case", "target": "r4", "details_json": "{}", "created_at": (base_ts + timedelta(seconds=45)).isoformat()},
        {"audit_id": "A5", "actor": "alice", "action": "approve_claim", "target": "r5", "details_json": "{}", "created_at": (base_ts + timedelta(seconds=60)).isoformat()},
    ]
    alerts, df = detect_audit_trail_anomalies(
        store.get_df("entities"),
        store.get_df("ledger_entries"),
        store.get_df("expense_claims"),
        pd.DataFrame(audit_rows),
    )
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_SOD_3WAY_VIOLATION" in hyps
    assert "H_SOD_EXPENSE_SELF_APPROVAL" in hyps
    assert "H_AUDIT_LOG_ANOMALY" in hyps
    assert not df.empty
    store.close()


def test_null_models_catches_networkx_algorithm_error() -> None:
    g = nx.path_graph(5)
    obs = nx.betweenness_centrality(g, normalized=True)
    with patch("fin_investigator.analytics.null_models.nx.double_edge_swap", side_effect=nx.NetworkXAlgorithmError("swap limit")):
        res = degree_preserving_rewire_betweenness(g, obs, [str(n) for n in g.nodes()], iterations=5, seed=7)
    assert len(res) == 5
    assert all(r.iterations == 5 for r in res.values())


def test_ui_plotly_graph_builders_and_evidence_pack_section_6(tmp_path: Path) -> None:
    # 1. Empty DataFrames
    for fig in [
        build_crypto_utxo_graph(pd.DataFrame()),
        build_tax_carousel_graph(pd.DataFrame()),
        build_ownership_intermediary_graph(pd.DataFrame(), pd.DataFrame()),
        build_cobidding_network_graph(pd.DataFrame()),
    ]:
        assert isinstance(fig, go.Figure)

    # 2. Populated DataFrames from synthetic generator
    store = ForensicStore(tmp_path / "viz_smoke.duckdb")
    populate_synthetic_investigation(store, seed=42)
    entities_df = store.get_df("entities")
    rels_df = store.get_df("relationships")
    money_df = store.get_df("money_records")
    crypto_df = store.get_df("crypto_transactions")
    tax_df = store.get_df("tax_invoices")
    tenders_df = store.get_df("procurement_tenders")

    for fig in [
        build_crypto_utxo_graph(crypto_df),
        build_tax_carousel_graph(tax_df, entities_df),
        build_ownership_intermediary_graph(entities_df, rels_df, money_df),
        build_cobidding_network_graph(tenders_df, entities_df),
    ]:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    # 3. Evidence pack Section 6 topology tables & sha256 sidecar
    out_dir = tmp_path / "reports"
    outputs = export_evidence_pack(store, out_dir=out_dir)
    md_text = Path(outputs["markdown"]).read_text(encoding="utf-8")
    html_text = Path(outputs["html"]).read_text(encoding="utf-8")
    sha_text = Path(outputs["sha256_file"]).read_text(encoding="utf-8")

    assert "## 6. Sub-Graph Topology & Edge-List Summaries" in md_text
    assert "Sub-Graph Topology" in html_text
    assert "evidence_pack.md" in sha_text
    assert "evidence_pack.html" in sha_text
    store.close()


def test_fetch_iati_activities_non_api_key_filter_params(monkeypatch) -> None:
    monkeypatch.delenv("IATI_API_KEY", raising=False)
    calls: list[tuple[str, dict]] = []

    def fake_request_json(method, url, params=None, headers=None, json_body=None, timeout=20):
        calls.append((url, dict(params or {})))
        # First call for "Red Cross" with title returns empty, second with description returns 1 activity
        if params and "title" in params and params["title"] == "Red Cross":
            return {"iati-activities": []}, url, "h1"
        return {
            "iati-activities": [
                {
                    "iati-activity": {
                        "iati-identifier": "XI-IATI-TEST-1",
                        "title": {"narrative": [{"text": "Red Cross Relief"}]},
                        "reporting-org": {"narrative": [{"text": "Red Cross"}]},
                        "transaction": [
                            {
                                "transaction-type": {"code": "3"},
                                "transaction-date": {"iso-date": "2026-01-15"},
                                "value": {"text": "15000", "currency": "USD"},
                                "provider-org": {"narrative": [{"text": "Donor Agency"}]},
                                "receiver-org": {"narrative": [{"text": "Red Cross"}]},
                            }
                        ],
                    }
                }
            ]
        }, url, "h2"

    with patch("fin_investigator.connectors.osint_live._request_json", side_effect=fake_request_json):
        res_text = fetch_iati_activities("Red Cross", limit=5)
        assert len(res_text["money_records"]) == 1
        assert calls[0][1] == {"title": "Red Cross", "limit": 5}
        assert calls[1][1] == {"description": "Red Cross", "limit": 5}
        assert all("q" not in p for _, p in calls)

        calls.clear()
        fetch_iati_activities("XI-IATI-TEST-1", limit=5)
        assert calls[0][1] == {"iati-identifier": "XI-IATI-TEST-1", "limit": 5}
        assert "q" not in calls[0][1]
