"""Regression and integration tests for the P0-P2 patch sprint and adaptive case-profile router."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from fin_investigator.analytics.procurement_ap import detect_procurement_bid_rigging
from fin_investigator.connectors.case_router import CaseProfileConfig, resolve_case_profile
from fin_investigator.connectors.osint_live import (
    _canonicalize_crypto_address,
    _detect_opensanctions_schema,
    _extract_iati_text,
    _has_query_token_overlap,
    _opensanctions_public_search,
    _to_usd,
    fetch_blockstream_or_crypto_address,
    fetch_opensanctions_match,
)
from fin_investigator.models.schemas import (
    CryptoTransaction,
    Entity,
    EntityType,
    EvidenceTier,
    ProcurementTender,
    ReviewStatus,
)
from fin_investigator.reporting.evidence_pack import export_evidence_pack
from fin_investigator.resolution.entity_resolver import resolve_entities
from fin_investigator.store.db import ForensicStore


def test_resolve_case_profile_all_profiles() -> None:
    btc_cfg = resolve_case_profile("bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh")
    assert isinstance(btc_cfg, CaseProfileConfig)
    assert btc_cfg.profile == "crypto"
    assert btc_cfg.auto_trace_crypto is True
    assert btc_cfg.sources[0] == "crypto"

    garantex_cfg = resolve_case_profile("Garantex")
    assert garantex_cfg.profile == "crypto"
    assert garantex_cfg.auto_trace_crypto is True
    assert "opensanctions" in garantex_cfg.sources

    aid_cfg = resolve_case_profile("Oxfam humanitarian relief")
    assert aid_cfg.profile == "aid"
    assert aid_cfg.auto_trace_crypto is False
    assert "iati" in aid_cfg.sources

    wfp_cfg = resolve_case_profile("World Food Programme")
    assert wfp_cfg.profile == "aid"
    assert "iati" in wfp_cfg.sources

    india_cfg = resolve_case_profile("Acme Trading Pvt Ltd Mumbai")
    assert india_cfg.profile == "india"
    assert india_cfg.gdelt_timespan == "5y"
    assert "gleif" in india_cfg.sources

    acct_cfg = resolve_case_profile("Wirecard accounting restatement")
    assert acct_cfg.profile == "accounting"
    assert acct_cfg.gdelt_timespan == "5y"
    assert "sec" in acct_cfg.sources

    corp_cfg = resolve_case_profile("Acme Global Holdings")
    assert corp_cfg.profile == "corporate"
    assert corp_cfg.auto_trace_crypto is False
    assert "gleif" in corp_cfg.sources

    override_cfg = resolve_case_profile("Garantex", sources_override=["opensanctions"])
    assert override_cfg.sources == ["opensanctions"]


def test_opensanctions_html_unescape_press_release_filter_person_and_overlap() -> None:
    assert _has_query_token_overlap("Viktor Bout", "Viktor Anatolyevich Bout") is True
    assert _has_query_token_overlap("Garantex", "Unrelated Maritime Shipping LLC") is False

    assert _detect_opensanctions_schema('<div data-schema="Person">Person</div>') == "Person"
    assert _detect_opensanctions_schema('<div data-schema="Organization">Organization</div>') == "Organization"
    assert _detect_opensanctions_schema("<html><body>Unknown</body></html>") == "LegalEntity"

    search_html = """
    <html><body>
      <a href="/entities/ofac-pr-99999/">Treasury Designates Sanctions Evasion Network</a>
      <a href="/entities/ofac-ea-88888/">Settlement Agreement with Bank</a>
      <a href="/entities/NK-12345/">Viktor &amp; Bout</a>
      <a href="/entities/Q999/">Completely Unrelated Entity</a>
    </body></html>
    """
    detail_person_html = '<html data-schema="Person"><body><span>Person</span></body></html>'
    detail_org_html = '<html data-schema="Organization"><body><span>Organization</span></body></html>'

    def fake_get(url: str, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.url = url
        resp.raise_for_status = MagicMock()
        if "/search/" in url:
            resp.text = search_html
        elif "/entities/NK-12345/" in url:
            resp.text = detail_person_html
        else:
            resp.text = detail_org_html
        return resp

    with patch("fin_investigator.connectors.osint_live.requests.get", side_effect=fake_get):
        results, _ = _opensanctions_public_search("Viktor Bout", fetch_details=3)

    ids = [r["id"] for r in results]
    assert "ofac-pr-99999" not in ids
    assert "ofac-ea-88888" not in ids
    assert "NK-12345" in ids

    viktor = next(r for r in results if r["id"] == "NK-12345")
    assert viktor["caption"] == "Viktor & Bout"
    assert viktor["schema"] == "Person"
    assert viktor["match"] is True

    unrelated = next(r for r in results if r["id"] == "Q999")
    assert unrelated["match"] is False

    # Also verify fetch_opensanctions_match unescapes & enforces Person typing and token overlap
    yente_payload = {
        "responses": {
            "q1": {
                "results": [
                    {
                        "id": "NK-12345",
                        "caption": "Viktor &amp; Bout",
                        "schema": "Person",
                        "score": 0.78,
                        "match": True,
                        "datasets": ["us_ofac_sdn"],
                        "topics": ["sanction"],
                    },
                    {
                        "id": "Q999",
                        "caption": "Completely Unrelated",
                        "schema": "Organization",
                        "score": 0.72,
                        "match": True,
                        "datasets": ["us_ofac_sdn"],
                        "topics": ["sanction"],
                    },
                ]
            }
        }
    }
    with patch(
        "fin_investigator.connectors.osint_live._request_json",
        return_value=(yente_payload, "https://api.opensanctions.org/match/default", "a" * 64),
    ):
        os_res = fetch_opensanctions_match("Viktor Bout")

    hits_by_id = {h.matched_id: h for h in os_res["watchlist_hits"]}
    assert hits_by_id["NK-12345"].matched_name == "Viktor & Bout"
    assert hits_by_id["NK-12345"].is_match is True
    assert hits_by_id["Q999"].is_match is False

    ent = next(e for e in os_res["entities"] if e.entity_id == "OS_NK-12345")
    assert ent.entity_type == EntityType.PERSON
    assert ent.name == "Viktor & Bout"


def test_crypto_canonicalization_and_mocked_eth_blockscout_trace() -> None:
    # Valid Base58Check BTC preserves case
    btc_legacy = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
    assert _canonicalize_crypto_address(btc_legacy) == (btc_legacy, "BTC", f"BTC_{btc_legacy}")

    # Lowercased invalid Base58 duplicate is rejected
    assert _canonicalize_crypto_address(btc_legacy.lower()) is None

    # Bech32 BTC is lowercased
    bech = "BC1QXY2KGDYGJRSQTZQ2N0YRF2493P83KKFJHX0WLH"
    assert _canonicalize_crypto_address(bech) == (bech.lower(), "BTC", f"BTC_{bech.lower()}")

    # ETH address is lowercased with ETH_ prefix
    eth_mixed = "0xAbCdEf1234567890AbCdEf1234567890AbCdEf12"
    assert _canonicalize_crypto_address(eth_mixed) == (
        eth_mixed.lower(),
        "ETH",
        f"ETH_{eth_mixed.lower()}",
    )

    # Mocked ETH Blockscout trace
    counterparty = "0x9999999999999999999999999999999999999999"
    blockscout_resp = {
        "items": [
            {
                "hash": "0xdeadbeef12345678",
                "timestamp": "2025-02-01T12:00:00Z",
                "from": {"hash": eth_mixed},
                "to": {"hash": counterparty},
                "value": str(2 * 10**18),
                "fee": {"value": str(10**16)},
            }
        ]
    }
    with patch(
        "fin_investigator.connectors.osint_live._request_json",
        return_value=(blockscout_resp, "https://eth.blockscout.com/api/v2/addresses/x/transactions", "b" * 64),
    ):
        res = fetch_blockstream_or_crypto_address(eth_mixed, chain="ETH", eth_usd_rate=3000.0)

    ent_ids = {e.entity_id for e in res["entities"]}
    assert f"ETH_{eth_mixed.lower()}" in ent_ids
    assert f"ETH_{counterparty}" in ent_ids
    assert len(res["crypto_transactions"]) == 1
    assert res["crypto_transactions"][0].chain == "ETH"
    assert res["crypto_transactions"][0].total_value_usd == 6000.0
    assert len(res["relationships"]) == 1


def test_iati_extract_text_and_to_usd() -> None:
    assert _extract_iati_text("Simple Title") == "Simple Title"
    assert _extract_iati_text({"narrative": "Nested Narrative"}) == "Nested Narrative"
    assert (
        _extract_iati_text(
            [
                {"xml:lang": "fr", "text": "Aide Humanitaire"},
                {"xml:lang": "en", "text": "Humanitarian Aid"},
            ]
        )
        == "Humanitarian Aid"
    )
    assert _extract_iati_text([{"text": "Fallback Text"}]) == "Fallback Text"
    assert _extract_iati_text(None, default="N/A") == "N/A"

    assert _to_usd(100.0, "USD") == 100.0
    assert _to_usd(100.0, "EUR") > 100.0
    assert _to_usd(100.0, "GBP") > 100.0
    assert _to_usd(8350.0, "INR") < 200.0


def test_indian_suffixes_and_split_award_clustering() -> None:
    store = ForensicStore(":memory:")
    e1 = Entity(
        entity_id="IND_1",
        name="Apex Infra Pvt Ltd",
        entity_type=EntityType.ORGANIZATION,
        jurisdiction="IN",
    )
    e2 = Entity(
        entity_id="IND_2",
        name="Apex Infra Private Limited",
        entity_type=EntityType.ORGANIZATION,
        jurisdiction="IN",
    )
    buyer = Entity(
        entity_id="BUYER_1",
        name="Municipal Works Dept",
        entity_type=EntityType.ORGANIZATION,
    )
    store.add_entities([e1, e2, buyer])

    edges = resolve_entities(store.get_df("entities"))
    assert len(edges) == 1
    assert {edges[0].entity_id_a, edges[0].entity_id_b} == {"IND_1", "IND_2"}
    assert edges[0].review_status == ReviewStatus.APPROVED

    tenders = [
        ProcurementTender(
            tender_id=f"T_SPLIT_{i}",
            buyer_entity_id="BUYER_1",
            winner_entity_id="IND_1",
            sector="Infrastructure",
            procedure_type="open",
            num_bidders=2,
            advertisement_days=21,
            initial_value_usd=49000.0,
            final_value_usd=49000.0,
            award_date=date(2025, 1, 10 + i),
        )
        for i in range(5)
    ]
    store.add_procurement_tenders(tenders)

    alerts, findings_df = detect_procurement_bid_rigging(
        store.get_df("entities"),
        store.get_df("procurement_tenders"),
    )
    hyp_ids = [a.hypothesis_id for a in alerts]
    assert "H_PROCUREMENT_SPLIT_AWARD" in hyp_ids
    assert "split_award_clustering" in set(findings_df["type"])
    store.close()


def test_evidence_pack_section_1_excludes_normal_crypto_tags(tmp_path: Path) -> None:
    store = ForensicStore(":memory:")
    store.add_crypto_transactions(
        [
            CryptoTransaction(
                tx_hash="0xnormal1",
                chain="ETH",
                block_timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
                input_addresses=["0x1111"],
                output_addresses=["0x2222"],
                output_amounts_usd=[100.0],
                total_value_usd=100.0,
                fee_usd=1.0,
                tx_tag="normal",
            ),
            CryptoTransaction(
                tx_hash="0xnormal2",
                chain="ETH",
                block_timestamp=datetime(2025, 1, 2, tzinfo=timezone.utc),
                input_addresses=["0x1111"],
                output_addresses=["0x3333"],
                output_amounts_usd=[200.0],
                total_value_usd=200.0,
                fee_usd=1.0,
                tx_tag="",
            ),
            CryptoTransaction(
                tx_hash="0xmixer1",
                chain="ETH",
                block_timestamp=datetime(2025, 1, 3, tzinfo=timezone.utc),
                input_addresses=["0x1111"],
                output_addresses=["0x4444"],
                output_amounts_usd=[500.0],
                total_value_usd=500.0,
                fee_usd=2.0,
                tx_tag="mixer_tornado",
            ),
        ]
    )

    outputs = export_evidence_pack(store, out_dir=tmp_path / "pack")
    md_text = Path(outputs["markdown"]).read_text(encoding="utf-8")
    assert "Crypto transactions: 3" in md_text
    assert "Tagged/Mixer TXs: 1" in md_text
    store.close()
