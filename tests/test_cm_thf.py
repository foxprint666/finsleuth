"""Tests for Cross-Modal Temporal Hypergraph Forensics (CM-THF v1)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from fin_investigator.analytics.cross_modal_contradiction import (
    detect_cross_modal_contradictions,
)
from fin_investigator.analytics.hawkes_excitation import detect_hawkes_excitation
from fin_investigator.analytics.hypergraph import detect_temporal_hypergraph
from fin_investigator.analytics.shapley import compute_entity_shapley_attribution
from fin_investigator.connectors import (
    diff_filing_footnotes,
    extract_document_genes,
    fetch_crtsh_certificates,
    fetch_market_series,
)


def test_hypergraph_motifs_and_null_pvalues() -> None:
    """All 4 hypergraph motifs are constructed with calibrated permutation null p-values."""
    entities_df = pd.DataFrame(
        [
            {
                "entity_id": "E1",
                "name": "Shell Alpha",
                "jurisdiction": "VG",
                "address": "Suite 100 Offshore Plaza",
                "phone": "+1-555-0100",
                "bank_account": "IBAN-SHARED-001",
                "incorporation_date": "2024-03-01",
                "source_id": "reg1",
            },
            {
                "entity_id": "E2",
                "name": "Shell Beta",
                "jurisdiction": "VG",
                "address": "Suite 100 Offshore Plaza",
                "phone": "+1-555-0100",
                "bank_account": "IBAN-SHARED-001",
                "incorporation_date": "2024-03-04",
                "source_id": "reg1",
            },
            {
                "entity_id": "E3",
                "name": "Shell Gamma",
                "jurisdiction": "VG",
                "address": "Suite 100 Offshore Plaza",
                "phone": "+1-555-0100",
                "bank_account": "IBAN-SHARED-001",
                "incorporation_date": "2024-03-07",
                "source_id": "reg1",
            },
            {
                "entity_id": "E4",
                "name": "Control Corp",
                "jurisdiction": "US",
                "address": "999 Main St",
                "phone": "+1-555-9999",
                "bank_account": "IBAN-UNIQ-999",
                "incorporation_date": "2015-06-15",
                "source_id": "reg2",
            },
        ]
    )
    relationships_df = pd.DataFrame(
        [{"source_entity_id": "E1", "target_entity_id": "E2", "rel_type": "owns"}]
    )
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": "c_ssl_1",
                "entity_id": "E1",
                "modality": "SSL_INFRA",
                "claim_metric": "cert_issuer_template",
                "claim_value": 3.0,
                "period_start": "2024-03-05",
                "period_end": "2024-06-05",
                "text_excerpt": "issuer=Let's Encrypt R3 | template=nginx-shared-01",
                "source_doc_id": "crt1",
            },
            {
                "claim_id": "c_ssl_2",
                "entity_id": "E2",
                "modality": "SSL_INFRA",
                "claim_metric": "cert_issuer_template",
                "claim_value": 3.0,
                "period_start": "2024-03-05",
                "period_end": "2024-06-05",
                "text_excerpt": "issuer=Let's Encrypt R3 | template=nginx-shared-01",
                "source_doc_id": "crt1",
            },
            {
                "claim_id": "c_ssl_3",
                "entity_id": "E3",
                "modality": "SSL_INFRA",
                "claim_metric": "cert_issuer_template",
                "claim_value": 3.0,
                "period_start": "2024-03-05",
                "period_end": "2024-06-05",
                "text_excerpt": "issuer=Let's Encrypt R3 | template=nginx-shared-01",
                "source_doc_id": "crt1",
            },
            {
                "claim_id": "c_doc_1",
                "entity_id": "E1",
                "modality": "DOC_METADATA",
                "claim_metric": "doc_author_id",
                "claim_value": 1.0,
                "period_start": "2024-03-10",
                "period_end": "2024-03-10",
                "text_excerpt": "author=j.doe_template_author",
                "source_doc_id": "doc1",
            },
            {
                "claim_id": "c_doc_2",
                "entity_id": "E2",
                "modality": "DOC_METADATA",
                "claim_metric": "doc_author_id",
                "claim_value": 1.0,
                "period_start": "2024-03-10",
                "period_end": "2024-03-10",
                "text_excerpt": "author=j.doe_template_author",
                "source_doc_id": "doc2",
            },
            {
                "claim_id": "c_doc_3",
                "entity_id": "E3",
                "modality": "DOC_METADATA",
                "claim_metric": "doc_author_id",
                "claim_value": 1.0,
                "period_start": "2024-03-10",
                "period_end": "2024-03-10",
                "text_excerpt": "author=j.doe_template_author",
                "source_doc_id": "doc3",
            },
        ]
    )

    alerts, hyperedges, findings_df = detect_temporal_hypergraph(
        entities_df=entities_df,
        relationships_df=relationships_df,
        claims_df=claims_df,
        permutations=50,
        seed=42,
    )

    motifs = {he.motif_type for he in hyperedges}
    assert {
        "SHARED_SSL_TEMPLATE",
        "CO_AUTHORED_DOC",
        "SYNC_INCORPORATION_BURST",
        "SHARED_AGENT_CLUSTER",
    }.issubset(motifs)

    for he in hyperedges:
        assert he.order_k == len(he.member_entity_ids)
        assert he.order_k >= 2
        assert 0.0 < he.null_p_value <= 1.0

    assert len(alerts) >= 4
    assert all(a.pattern_code == "T_HYPER" for a in alerts)
    assert all(a.null_model is not None for a in alerts)
    assert not findings_df.empty
    assert {"motif_type", "bipartite_centrality", "null_p_value"}.issubset(findings_df.columns)


def test_cross_modal_contradictions() -> None:
    """Detect REVENUE_SHIPPING_DIVERGENCE, CAPACITY_WORKFORCE_MISMATCH, and FOOTNOTE_RATIO_JUMP."""
    entities_df = pd.DataFrame(
        [
            {"entity_id": "E_REV", "name": "RevCo Ltd", "employee_count": 120, "source_id": "s1"},
            {"entity_id": "E_CAP", "name": "ShellTender LLC", "employee_count": 1, "source_id": "s2"},
            {"entity_id": "E_FN", "name": "Footnote Corp", "employee_count": 85, "source_id": "s3"},
        ]
    )
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": "c_rev_growth",
                "entity_id": "E_REV",
                "modality": "FILING_CLAIM",
                "claim_metric": "revenue_growth_pct",
                "claim_value": 0.85,
                "text_excerpt": "Reported 85% YoY revenue expansion",
                "source_doc_id": "10k_rev",
            },
            {
                "claim_id": "c_ship_proxy",
                "entity_id": "E_REV",
                "modality": "SHIPPING_PROXY",
                "claim_metric": "container_volume_growth",
                "claim_value": -0.25,
                "text_excerpt": "Port manifests declined 25%",
                "source_doc_id": "bol_rev",
            },
            {
                "claim_id": "c_wf_proxy",
                "entity_id": "E_CAP",
                "modality": "WORKFORCE_PROXY",
                "claim_metric": "employee_count",
                "claim_value": 1.0,
                "text_excerpt": "LinkedIn/registry headcount = 1",
                "source_doc_id": "wf_cap",
            },
            {
                "claim_id": "c_fn_policy",
                "entity_id": "E_FN",
                "modality": "FILING_CLAIM",
                "claim_metric": "footnote_policy_shift",
                "claim_value": 1.0,
                "text_excerpt": "Changed revenue recognition accounting policy under ASC 606",
                "source_doc_id": "10k_fn",
            },
        ]
    )
    tenders_df = pd.DataFrame(
        [
            {
                "tender_id": "T_1",
                "winner_entity_id": "E_CAP",
                "final_value_usd": 5_000_000.0,
                "source_id": "proc_1",
            }
        ]
    )
    fs_df = pd.DataFrame(
        [
            {
                "statement_id": "FS_2023",
                "entity_id": "E_FN",
                "fiscal_year": 2023,
                "sales": 1_000_000.0,
                "receivables": 120_000.0,
                "cogs": 600_000.0,
                "sga": 150_000.0,
                "net_income": 100_000.0,
            },
            {
                "statement_id": "FS_2024",
                "entity_id": "E_FN",
                "fiscal_year": 2024,
                "sales": 1_000_000.0,
                "receivables": 580_000.0,
                "cogs": 600_000.0,
                "sga": 150_000.0,
                "net_income": 100_000.0,
            },
        ]
    )

    alerts, findings, contra_df = detect_cross_modal_contradictions(
        entities_df=entities_df,
        claims_df=claims_df,
        tenders_df=tenders_df,
        fs_df=fs_df,
    )

    found_types = {f.contradiction_type for f in findings}
    assert found_types == {
        "REVENUE_SHIPPING_DIVERGENCE",
        "CAPACITY_WORKFORCE_MISMATCH",
        "FOOTNOTE_RATIO_JUMP",
    }
    for f in findings:
        assert 0.0 <= f.divergence_score <= 1.0
        assert 0.0 < f.p_value <= 1.0

    assert len(alerts) == 3
    assert all(a.pattern_code == "T_CONTRA" for a in alerts)
    assert len(contra_df) == 3


def test_hawkes_excitation_media_to_market() -> None:
    """Detect directional Media -> Market Hawkes excitation over circular-shift null."""
    entities_df = pd.DataFrame([{"entity_id": "E_MKT", "name": "Apex Bio"}])

    base_ts = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    # 10 irregular media mentions, each followed 1h later by a strong market volume/price spike
    media_hours = [5, 22, 58, 91, 134, 179, 215, 268, 312, 377]
    media_rows = []
    market_rows = []
    spike_hours = {h + 1 for h in media_hours}
    for i, mh in enumerate(media_hours):
        m_ts = base_ts + timedelta(hours=mh)
        media_rows.append(
            {
                "mention_id": f"mm_{i}",
                "query": "Apex Bio",
                "title": f"Apex Bio breakthrough rumor #{i}",
                "content": "Apex Bio catalyst",
                "seendate": m_ts.isoformat(),
            }
        )

    total_hours = 420
    for h in range(total_hours):
        ts = base_ts + timedelta(hours=h)
        is_spike = h in spike_hours
        market_rows.append(
            {
                "series_id": f"ms_{h}",
                "entity_id": "E_MKT",
                "ticker_or_symbol": "APXB",
                "timestamp": ts.isoformat(),
                "price": 25.0 if is_spike else 10.0,
                "volume": 500_000.0 if is_spike else 1_000.0,
            }
        )

    alerts, hawkes_df = detect_hawkes_excitation(
        entities_df=entities_df,
        media_df=pd.DataFrame(media_rows),
        market_df=pd.DataFrame(market_rows),
        permutations=40,
        seed=42,
    )

    assert not hawkes_df.empty
    row = hawkes_df.iloc[0]
    assert row["entity_id"] == "E_MKT"
    assert row["alpha_media_to_market"] >= 0.15
    assert row["p_value"] <= 0.10
    assert len(alerts) == 1
    assert alerts[0].pattern_code == "T_HAWKES"
    assert alerts[0].null_model is not None


def test_shapley_exact_and_monte_carlo() -> None:
    """Exact (k <= 8) and Monte-Carlo (k > 8) Shapley attributions sum cleanly to total_score - baseline."""
    alerts_df = pd.DataFrame(
        [
            {
                "alert_id": "a_base",
                "pattern_code": "A",
                "entity_ids": '["E_SHAP"]',
                "score": 0.25,
            },
            {
                "alert_id": "a_hyper",
                "pattern_code": "T_HYPER",
                "entity_ids": '["E_SHAP"]',
                "score": 0.75,
            },
            {
                "alert_id": "a_contra",
                "pattern_code": "T_CONTRA",
                "entity_ids": '["E_SHAP"]',
                "score": 0.80,
            },
        ]
    )

    # Exact: k = 3 (2 hyperedges + 1 contradiction)
    he_exact = pd.DataFrame(
        [
            {
                "hyperedge_id": "he_1",
                "motif_type": "SHARED_SSL_TEMPLATE",
                "member_entity_ids_json": '["E_SHAP", "E_OTHER"]',
                "shared_attribute_key": "ssl_1",
                "order_k": 2,
                "null_p_value": 0.01,
            },
            {
                "hyperedge_id": "he_2",
                "motif_type": "CO_AUTHORED_DOC",
                "member_entity_ids_json": '["E_SHAP", "E_OTHER"]',
                "shared_attribute_key": "doc_1",
                "order_k": 2,
                "null_p_value": 0.02,
            },
        ]
    )
    contra_exact = pd.DataFrame(
        [
            {
                "finding_id": "cf_1",
                "entity_id": "E_SHAP",
                "contradiction_type": "REVENUE_SHIPPING_DIVERGENCE",
                "divergence_score": 0.82,
            }
        ]
    )

    df_exact = compute_entity_shapley_attribution(
        entity_id="E_SHAP",
        hyperedges_df=he_exact,
        contradictions_df=contra_exact,
        alerts_df=alerts_df,
    )
    assert len(df_exact) == 3
    assert set(df_exact["method"]) == {"exact"}
    delta_exact = float(df_exact["total_score"].iloc[0] - df_exact["baseline"].iloc[0])
    assert float(df_exact["shapley_value"].sum()) == pytest.approx(delta_exact, abs=1e-6)
    assert float(df_exact["share_pct"].sum()) == pytest.approx(100.0, abs=1e-4)

    # Monte-Carlo: k = 10 (7 hyperedges + 3 contradictions)
    he_mc = pd.DataFrame(
        [
            {
                "hyperedge_id": f"he_mc_{i}",
                "motif_type": "SHARED_AGENT_CLUSTER",
                "member_entity_ids_json": '["E_SHAP", "E_OTHER"]',
                "shared_attribute_key": f"agent_{i}",
                "order_k": 2,
                "null_p_value": 0.03,
            }
            for i in range(7)
        ]
    )
    contra_mc = pd.DataFrame(
        [
            {
                "finding_id": f"cf_mc_{j}",
                "entity_id": "E_SHAP",
                "contradiction_type": "CAPACITY_WORKFORCE_MISMATCH",
                "divergence_score": 0.65,
            }
            for j in range(3)
        ]
    )

    df_mc = compute_entity_shapley_attribution(
        entity_id="E_SHAP",
        hyperedges_df=he_mc,
        contradictions_df=contra_mc,
        alerts_df=alerts_df,
        mc_samples=150,
        seed=42,
    )
    assert len(df_mc) == 10
    assert set(df_mc["method"]) == {"monte_carlo"}
    delta_mc = float(df_mc["total_score"].iloc[0] - df_mc["baseline"].iloc[0])
    assert float(df_mc["shapley_value"].sum()) == pytest.approx(delta_mc, abs=1e-6)
    assert float(df_mc["share_pct"].sum()) == pytest.approx(100.0, abs=1e-4)


def test_gene_extractor_footnotes_and_metadata() -> None:
    """diff_filing_footnotes and extract_document_genes emit expected CrossModalClaims."""
    prev_text = (
        "We recognize revenue upon physical delivery of goods to the customer. "
        "Standard trade payables are settled within 30 days."
    )
    curr_text = (
        "We changed our revenue recognition accounting policy under ASC 606 to recognize revenue upon billing. "
        "During the year, a related party affiliate received an unsecured advance. "
        "Standard trade payables are settled within 30 days."
    )

    fn_claims = diff_filing_footnotes(
        curr_text=curr_text,
        prev_text=prev_text,
        entity_id="E_GENE",
        period_start=date(2024, 1, 1),
        period_end=date(2024, 12, 31),
        source_doc_id="10k_2024",
    )
    metrics = {c.claim_metric for c in fn_claims}
    assert "footnote_policy_shift" in metrics
    assert "footnote_related_party_change" in metrics
    assert "footnote_diff_ratio" in metrics
    assert all(c.modality == "FILING_CLAIM" for c in fn_claims)

    docs = [
        {
            "entity_id": "E_A",
            "source_doc_id": "doc_a",
            "author": "Alex Template",
            "creator_software": "ReportGen v2.1",
            "creation_date": "2024-05-01T10:15:00Z",
            "text": "The company operates logistics services across regional hubs with disciplined cost controls.",
        },
        {
            "entity_id": "E_B",
            "source_doc_id": "doc_b",
            "author": "Alex Template",
            "creator_software": "ReportGen v2.1",
            "creation_date": "2024-05-01T10:45:00Z",
            "text": "The company provides regional warehousing and freight forwarding with strict inventory oversight.",
        },
    ]
    doc_claims = extract_document_genes(docs)
    doc_metrics = {c.claim_metric for c in doc_claims}
    assert {
        "doc_author_id",
        "doc_creator_software",
        "doc_creation_timestamp",
        "doc_stylometric_fingerprint",
        "shared_doc_template_flag",
    }.issubset(doc_metrics)
    assert all(c.modality == "DOC_METADATA" for c in doc_claims)


def test_crtsh_and_market_series_mocked_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_crtsh_certificates and fetch_market_series parse mocked HTTP responses cleanly."""

    def fake_request_json(method: str, url: str, **kwargs: object) -> tuple[object, str, str]:
        if "crt.sh" in url:
            payload = [
                {
                    "issuer_name": "C=US, O=Let's Encrypt, CN=R3",
                    "common_name": "shell-alpha.example",
                    "name_value": "shell-alpha.example\nshell-beta.example",
                    "not_before": "2024-04-01T00:00:00",
                    "not_after": "2024-07-01T00:00:00",
                }
            ]
            return payload, "https://crt.sh/?q=shell-alpha.example&output=json", "sha_crtsh_mock"
        if "finance.yahoo.com" in url:
            payload = {
                "chart": {
                    "result": [
                        {
                            "timestamp": [1711929600, 1712016000],
                            "indicators": {
                                "quote": [
                                    {
                                        "close": [101.5, 108.2],
                                        "volume": [12000, 95000],
                                    }
                                ]
                            },
                        }
                    ]
                }
            }
            return payload, url, "sha_yf_mock"
        if "coingecko.com" in url:
            payload = {
                "prices": [[1711929600000, 65000.0], [1712016000000, 67250.0]],
                "total_volumes": [[1711929600000, 1500000.0], [1712016000000, 3200000.0]],
            }
            return payload, url, "sha_cg_mock"
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("fin_investigator.connectors.osint_live._request_json", fake_request_json)

    crt_res = fetch_crtsh_certificates("shell-alpha.example")
    assert crt_res["raw_count"] == 1
    assert set(crt_res["san_domains"]) == {"shell-alpha.example", "shell-beta.example"}
    assert len(crt_res["entities"]) == 2
    assert len(crt_res["cross_modal_claims"]) == 2
    assert all(c.modality == "SSL_INFRA" for c in crt_res["cross_modal_claims"])

    eq_res = fetch_market_series("AAPL", entity_id="E_AAPL", days=7)
    assert eq_res["provider"] == "yahoo_finance"
    assert eq_res["raw_count"] == 2
    assert len(eq_res["market_series"]) == 2
    assert eq_res["market_series"][0].entity_id == "E_AAPL"

    cg_res = fetch_market_series("BTC", entity_id="E_BTC", days=7)
    assert cg_res["provider"] == "coingecko"
    assert cg_res["raw_count"] == 2
    assert cg_res["market_series"][1].price == 67250.0


def test_crtsh_filters_corp_suffixes_and_yahoo_uses_1h(monkeypatch) -> None:
    """Ensure SAN parser rejects corporate suffixes like 'inc.' and Yahoo defaults to 1h bars."""
    from fin_investigator.connectors.osint_live import _clean_san_domain

    assert _clean_san_domain("www.supermicro.com") == "www.supermicro.com"
    assert _clean_san_domain("inc.") is None
    assert _clean_san_domain("Super Micro Computer, Inc.") is None
    assert _clean_san_domain("acme.ltd.") is None

    seen_intervals = []

    def fake_req(method, url, params=None, **kwargs):
        if "finance.yahoo.com" in url:
            seen_intervals.append((params or {}).get("interval"))
            return (
                {
                    "chart": {
                        "result": [
                            {
                                "timestamp": [1711929600],
                                "indicators": {"quote": [{"close": [100.0], "volume": [5000.0]}]},
                            }
                        ]
                    }
                },
                url,
                "sha_yf",
            )
        return [], url, "sha_empty"

    monkeypatch.setattr("fin_investigator.connectors.osint_live._request_json", fake_req)
    res = fetch_market_series("SMCI", days=14)
    assert res["provider"] == "yahoo_finance"
    assert seen_intervals == ["1h"]

