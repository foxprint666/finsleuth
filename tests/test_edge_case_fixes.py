"""Unit tests for Phase 2 edge-case fixes: USAspending split queries, ER corporate suffixes,
Domain S system-actor exclusion, and persisted Domain N media_mentions/watchlist_hits screening.
"""

from __future__ import annotations

from datetime import datetime, timezone
import pandas as pd
import pytest

from fin_investigator.analytics.audit_trail import detect_audit_trail_anomalies
from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.connectors import osint_live
from fin_investigator.models.schemas import (
    Entity,
    EntityType,
    MediaMention,
    MoneyRecord,
    ProcurementTender,
    WatchlistHit,
)
from fin_investigator.resolution.entity_resolver import resolve_entities
from fin_investigator.store.db import ForensicStore


def test_usaspending_split_contract_and_grant_queries_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fetch_usaspending_awards splits A-D and 02-05 queries and deduplicates by Award ID."""
    captured_code_groups: list[list[str]] = []

    def fake_request_json(method: str, url: str, *, json_body=None, params=None, headers=None, timeout=20):
        assert method == "POST"
        codes = json_body["filters"]["award_type_codes"]
        captured_code_groups.append(list(codes))
        if codes == ["A", "B", "C", "D"]:
            results = [
                {
                    "Award ID": "AWD-CONTRACT-1",
                    "Recipient Name": "ACME FEDERAL LLC",
                    "Start Date": "2024-01-15",
                    "Award Amount": 250000.0,
                    "Awarding Agency": "Department of Defense",
                    "Award Type": "B",
                    "Description": "IT systems support",
                },
                {
                    "Award ID": "AWD-SHARED-99",
                    "Recipient Name": "ACME FEDERAL LLC",
                    "Start Date": "2024-02-01",
                    "Award Amount": 100000.0,
                    "Awarding Agency": "USAID",
                    "Award Type": "C",
                    "Description": "Shared award entry",
                },
            ]
        else:
            results = [
                {
                    "Award ID": "AWD-GRANT-1",
                    "Recipient Name": "ACME FEDERAL LLC",
                    "Start Date": "2024-03-10",
                    "Award Amount": 500000.0,
                    "Awarding Agency": "USAID",
                    "Award Type": "04",
                    "Description": "Development grant",
                },
                {
                    "Award ID": "AWD-SHARED-99",
                    "Recipient Name": "ACME FEDERAL LLC",
                    "Start Date": "2024-02-01",
                    "Award Amount": 100000.0,
                    "Awarding Agency": "USAID",
                    "Award Type": "04",
                    "Description": "Shared award entry duplicate",
                },
            ]
        return {"results": results}, url, 200

    monkeypatch.setattr(osint_live, "_request_json", fake_request_json)

    res = osint_live.fetch_usaspending_awards("Acme Federal", limit=10)
    assert captured_code_groups == [["A", "B", "C", "D"], ["02", "03", "04", "05"]]

    tenders = res["tenders"]
    money_records = res["money_records"]
    assert len(tenders) == 3
    assert len(money_records) == 3
    assert all(isinstance(t, ProcurementTender) for t in tenders)
    assert all(isinstance(m, MoneyRecord) for m in money_records)
    assert {t.tender_id for t in tenders} == {"AWD-CONTRACT-1", "AWD-GRANT-1", "AWD-SHARED-99"}


def test_er_leidos_holdings_and_leidos_inc_resolve_without_address_false_positives() -> None:
    """Leidos Holdings, Inc. <-> LEIDOS, INC. should resolve while shared-address unrelated firms do not."""
    store = ForensicStore(":memory:")
    entities = [
        Entity(
            entity_id="LEIDOS_GLEIF",
            name="Leidos Holdings, Inc.",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US",
            address="1750 Presidents St, Reston, VA",
        ),
        Entity(
            entity_id="LEIDOS_USA",
            name="LEIDOS, INC.",
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US",
            address="11955 Freedom Dr, Reston, VA",
        ),
        Entity(
            entity_id="UNREL_1",
            name="Alpha Marine Services LLC",
            entity_type=EntityType.ORGANIZATION,
            address="1209 Orange St, Wilmington, DE",
        ),
        Entity(
            entity_id="UNREL_2",
            name="Beta Cloud Ventures Inc.",
            entity_type=EntityType.ORGANIZATION,
            address="1209 Orange St, Wilmington, DE",
        ),
        Entity(
            entity_id="UNREL_3",
            name="Gamma Logistics Holdings Corp.",
            entity_type=EntityType.ORGANIZATION,
            address="1209 Orange St, Wilmington, DE",
        ),
    ]
    store.add_entities(entities)
    edges = resolve_entities(store.get_df("entities"))
    store.close()

    pairs = [{e.entity_id_a, e.entity_id_b} for e in edges]
    assert {"LEIDOS_GLEIF", "LEIDOS_USA"} in pairs
    assert len(edges) == 1


def test_domain_s_excludes_system_actors_but_flags_human_actor() -> None:
    """System actors (osint_connector, system, cli, ingest) must be excluded from Domain S bursts."""
    rows = []
    # Off-hours (02:00 UTC) rapid sensitive actions for each system actor
    for actor in ("osint_connector", "system", "cli", "ingest"):
        for idx in range(6):
            rows.append(
                {
                    "log_id": f"{actor}_{idx}",
                    "actor": actor,
                    "action": "export_data",
                    "created_at": f"2026-01-10T02:00:0{idx}+00:00",
                }
            )
    # Human actor performing the same off-hours rapid sensitive burst
    for idx in range(6):
        rows.append(
            {
                "log_id": f"alice_{idx}",
                "actor": "alice",
                "action": "export_data",
                "created_at": f"2026-01-10T02:05:0{idx}+00:00",
            }
        )

    audit_df = pd.DataFrame(rows)
    empty = pd.DataFrame()
    alerts, findings = detect_audit_trail_anomalies(empty, empty, empty, audit_df)

    assert not findings.empty
    flagged_actors = set(findings["actor_or_entity"].astype(str))
    assert flagged_actors == {"alice"}
    assert len(alerts) == 2
    assert all("alice" in a.title for a in alerts)


def test_run_full_analysis_screens_persisted_media_mentions_and_watchlist_hits() -> None:
    """run_full_analysis should automatically load media_mentions and watchlist_hits when None is passed."""
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(
                entity_id="ENT_WAGNER",
                name="Wagner Group",
                entity_type=EntityType.ORGANIZATION,
                jurisdiction="RU",
            )
        ]
    )
    now = datetime.now(timezone.utc)
    store.add_media_mentions(
        [
            MediaMention(
                mention_id="mm_test001",
                query="Wagner Group",
                title="Wagner Group faces new sanctions and fraud indictment",
                url="https://example.org/wagner-sanctions",
                domain="example.org",
                content="Wagner Group was named in a major sanctions and money laundering indictment.",
                source_id="OSINT_GDELT_test",
                recorded_at=now,
            )
        ]
    )
    store.add_watchlist_hits(
        [
            WatchlistHit(
                hit_id="wh_test001",
                entity_id="ENT_WAGNER",
                query_name="Wagner Group",
                matched_id="NK-WAGNER-1",
                matched_name="Wagner Group",
                schema_type="Organization",
                score=0.96,
                is_match=True,
                datasets=["us_ofac_sdn"],
                topics=["sanction"],
                source_id="OSINT_OPENSANCTIONS_test",
                recorded_at=now,
            )
        ]
    )

    out = run_full_analysis(store, rewiring_iterations=10, permutations=20)
    store.close()

    n_alerts = [a for a in out["alerts"] if a.pattern_code == "N"]
    assert len(n_alerts) >= 2
    assert not out["sanctions_media_findings"].empty


def test_ngo_traceability_skips_usaspending_but_flags_iati() -> None:
    """Standalone OSINT_USASPEND_* commitments without sub-awards must not trigger H_NGO_TRACEABILITY, while IATI does."""
    from datetime import date
    from fin_investigator.analytics.ngo_grants import detect_ngo_grant_anomalies
    from fin_investigator.models.schemas import MoneyRecord, MoneyStatus

    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="GOV_US", name="USAID", entity_type=EntityType.GOVERNMENT),
            Entity(entity_id="ORG_CHEM", name="Chemonics International", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="NGO_IATI", name="Aid Partner NGO", entity_type=EntityType.NGO),
        ]
    )
    store.add_money_records(
        [
            MoneyRecord(
                record_id="USA_MR_1",
                flow_group_id="USA_AWARD_001",
                source_entity_id="GOV_US",
                target_entity_id="ORG_CHEM",
                status=MoneyStatus.COMMITTED,
                amount=5_000_000.0,
                amount_usd=5_000_000.0,
                event_date=date(2026, 1, 10),
                source_id="OSINT_USASPEND_17be4b42",
            ),
            MoneyRecord(
                record_id="IATI_MR_1",
                flow_group_id="IATI_GRANT_001",
                source_entity_id="GOV_US",
                target_entity_id="NGO_IATI",
                status=MoneyStatus.COMMITTED,
                amount=250_000.0,
                amount_usd=250_000.0,
                event_date=date(2026, 1, 15),
                source_id="OSINT_IATI_17be4b42",
            ),
        ]
    )
    alerts, findings = detect_ngo_grant_anomalies(store.get_df("entities"), store.get_df("money_records"))
    store.close()

    trace_alerts = [a for a in alerts if a.hypothesis_id == "H_NGO_TRACEABILITY"]
    assert len(trace_alerts) == 1
    assert "IATI_GRANT_001" in trace_alerts[0].title
    assert "USA_AWARD_001" not in trace_alerts[0].title
    assert list(findings["flow_group_id"]) == ["IATI_GRANT_001"]


def test_opensanctions_crypto_wallet_extraction_and_auto_trace(monkeypatch) -> None:
    """OpenSanctions hits with crypto addresses should materialize CRYPTO_WALLET entities and auto-trace BTC."""
    from fin_investigator.connectors import osint_live

    def fake_public_search(name: str, timeout: int = 15, fetch_details: int = 3):
        return (
            [
                {
                    "id": "NK-LAZARUS-1",
                    "caption": "Lazarus Group",
                    "schema": "Organization",
                    "score": 0.9,
                    "match": True,
                    "datasets": ["us_ofac_sdn"],
                    "topics": ["sanction"],
                    "crypto_addresses": [("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", "BTC")],
                }
            ],
            "https://www.opensanctions.org/search/?q=Lazarus+Group",
        )

    traced_calls = []

    def fake_crypto_trace(addr: str, chain: str = "BTC", limit: int = 25, btc_usd_rate: float = 65000.0, timeout: int = 15):
        traced_calls.append(addr)
        return {
            "source_doc": osint_live.SourceDocument(
                source_id="OSINT_CRYPTO_TEST",
                title=f"Trace {addr}",
                source_type="osint_crypto",
                sha256="a" * 64,
            ),
            "entities": [],
            "relationships": [],
            "crypto_transactions": [],
            "raw_count": 1,
        }

    monkeypatch.setattr(osint_live, "_opensanctions_public_search", fake_public_search)
    monkeypatch.setattr(osint_live, "fetch_blockstream_or_crypto_address", fake_crypto_trace)
    monkeypatch.delenv("OPENSANCTIONS_API_KEY", raising=False)
    monkeypatch.delenv("YENTE_URL", raising=False)

    # Force fallback path by mocking _request_json to raise 401
    import requests

    def fake_req(*args, **kwargs):
        resp = requests.Response()
        resp.status_code = 401
        raise requests.HTTPError("401 Unauthorized", response=resp)

    monkeypatch.setattr(osint_live, "_request_json", fake_req)

    store = ForensicStore(":memory:")
    summary = osint_live.run_osint_enrichment(
        store, "Lazarus Group", sources=["opensanctions"], auto_trace_crypto=True
    )
    ents = store.get_df("entities")
    rels = store.get_df("relationships")
    store.close()

    assert ("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", "BTC") in summary["discovered_crypto_addresses"]
    assert traced_calls == ["1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"]
    assert "crypto_wallet" in set(ents["entity_type"].astype(str))
    assert not rels.empty


