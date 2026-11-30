"""Tests for universal schema-mapper ingestion, FtM .ijson, Beneish M-Score, and watchlist screening."""

import json
from pathlib import Path

import pandas as pd

from fin_investigator.analytics.financial_statements import (
    compute_altman_z_score,
    compute_beneish_m_score,
    evaluate_statement_alert,
)
from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.analytics.sanctions_media import screen_entities_against_watchlist
from fin_investigator.connectors.universal_ingest import ingest_ftm_ijson, ingest_mapped_dataframe
from fin_investigator.models.schemas import Entity, EntityType
from fin_investigator.store.db import ForensicStore


def test_universal_mapped_csv_ingestion(tmp_path: Path) -> None:
    store = ForensicStore(tmp_path / "univ.duckdb")
    df = pd.DataFrame(
        [
            {"payer": "Alpha Foundation", "payee": "Beta Shell LLC", "usd": "$125,000", "tx_date": "2026-03-01", "stage": "paid"},
            {"payer": "Beta Shell LLC", "payee": "Gamma Media", "usd": "$120,000", "tx_date": "2026-03-04", "stage": "paid"},
        ]
    )
    counts = ingest_mapped_dataframe(
        store,
        df,
        target_kind="transactions",
        col_map={"source": "payer", "target": "payee", "amount": "usd", "date": "tx_date", "status": "stage"},
        source_title="Custom Bank Export",
    )
    assert counts["entities"] == 3
    assert counts["money_records"] == 2

    res = run_full_analysis(store, rewiring_iterations=10, permutations=20)
    assert "alerts" in res
    store.close()


def test_ftm_ijson_ingestion(tmp_path: Path) -> None:
    ftm_file = tmp_path / "sample.ijson"
    lines = [
        json.dumps({"id": "p1", "schema": "Person", "properties": {"name": ["Jane Doe"], "country": ["gb"]}}),
        json.dumps({"id": "c1", "schema": "Company", "properties": {"name": ["Offshore Co"], "jurisdiction": ["vg"]}}),
        json.dumps({"id": "own1", "schema": "Ownership", "properties": {"owner": ["p1"], "asset": ["c1"], "percentage": ["75"]}}),
    ]
    ftm_file.write_text("\n".join(lines), encoding="utf-8")

    store = ForensicStore(":memory:")
    counts = ingest_ftm_ijson(store, ftm_file)
    assert counts["entities"] == 2
    assert counts["relationships"] == 1
    store.close()


def test_beneish_and_altman_and_watchlist() -> None:
    curr = {
        "receivables": 400_000, "sales": 1_000_000, "cogs": 600_000,
        "current_assets": 600_000, "ppe": 400_000, "total_assets": 1_500_000,
        "depreciation": 50_000, "sga": 200_000, "total_debt": 600_000,
        "net_income": 250_000, "cfo": 20_000,
    }
    prev = {
        "receivables": 150_000, "sales": 800_000, "cogs": 480_000,
        "current_assets": 500_000, "ppe": 400_000, "total_assets": 1_200_000,
        "depreciation": 50_000, "sga": 160_000, "total_debt": 400_000,
        "net_income": 100_000, "cfo": 110_000,
    }
    b = compute_beneish_m_score(curr, prev)
    assert b["flag_manipulation"] is True
    alert = evaluate_statement_alert("E1", "Test Corp", b)
    assert alert is not None and alert.pattern_code == "I"

    z = compute_altman_z_score({"working_capital": 100_000, "retained_earnings": 200_000, "ebit": 150_000, "market_cap": 800_000, "sales": 1_000_000, "total_assets": 1_500_000, "total_liabilities": 600_000})
    assert "z_score" in z

    store = ForensicStore(":memory:")
    store.add_entities([Entity(entity_id="E_W1", name="Apex Holdings Ltd", entity_type=EntityType.ORGANIZATION)])
    w_df = pd.DataFrame([{"name": "Apex Holdings Limited", "list_name": "OFAC-Test", "reason": "Sanction"}])
    w_alerts, w_matches = screen_entities_against_watchlist(store.get_df("entities"), w_df)
    assert len(w_matches) == 1
    assert w_alerts[0].pattern_code == "N"
    store.close()


def test_universal_ingest_new_domains(tmp_path: Path) -> None:
    store = ForensicStore(tmp_path / "univ_domains.duckdb")

    # 1. Payroll
    payroll_df = pd.DataFrame(
        [
            {
                "employee": "Alice Smith",
                "employer": "Acme Corp",
                "role": "analyst",
                "department": "Finance",
                "pay_period": "2026-01",
                "pay_date": "2026-01-31",
                "gross_pay": "5200",
                "bank_account": "ACCT-1001",
                "hr_status": "active",
                "leave_days": 2,
                "attendance_days": 20,
            }
        ]
    )
    c_pay = ingest_mapped_dataframe(
        store,
        payroll_df,
        target_kind="payroll",
        col_map={
            "employee": "employee",
            "employer": "employer",
            "role": "role",
            "department": "department",
            "pay_period": "pay_period",
            "pay_date": "pay_date",
            "gross_pay": "gross_pay",
            "bank_account": "bank_account",
            "hr_status": "hr_status",
            "leave_days": "leave_days",
            "attendance_days": "attendance_days",
        },
        source_title="Payroll Jan 2026",
    )
    assert c_pay["payroll_records"] == 1
    assert c_pay["entities"] == 2

    # 2. Expenses
    exp_df = pd.DataFrame(
        [
            {
                "employee": "Alice Smith",
                "employer": "Acme Corp",
                "category": "per_diem",
                "amount": "450.00",
                "claim_date": "2026-02-05",
                "merchant": "Hotel Alpha",
                "receipt_phash": "phash_1234",
                "approver": "Bob Manager",
            }
        ]
    )
    c_exp = ingest_mapped_dataframe(
        store,
        exp_df,
        target_kind="expenses",
        col_map={
            "employee": "employee",
            "employer": "employer",
            "category": "category",
            "amount": "amount",
            "claim_date": "claim_date",
            "merchant": "merchant",
            "receipt_phash": "receipt_phash",
            "approver": "approver",
        },
        source_title="Expenses Feb 2026",
    )
    assert c_exp["expense_claims"] == 1

    # 3. Tax invoices
    tax_df = pd.DataFrame(
        [
            {
                "seller": "Shell Trader A",
                "buyer": "Buffer Trader B",
                "net_amount": "100000",
                "invoice_date": "2026-02-10",
                "commodity_code": "8517",
                "supplier_reported_tax": "0",
                "buyer_claimed_tax": "20000",
                "is_cross_border": "true",
            }
        ]
    )
    c_tax = ingest_mapped_dataframe(
        store,
        tax_df,
        target_kind="tax_invoices",
        col_map={
            "seller": "seller",
            "buyer": "buyer",
            "net_amount": "net_amount",
            "invoice_date": "invoice_date",
            "commodity_code": "commodity_code",
            "supplier_reported_tax": "supplier_reported_tax",
            "buyer_claimed_tax": "buyer_claimed_tax",
            "is_cross_border": "is_cross_border",
        },
        source_title="VAT Ledger",
    )
    assert c_tax["tax_invoices"] == 1
    assert c_tax["relationships"] == 1

    # 4. Crypto
    crypto_df = pd.DataFrame(
        [
            {
                "tx_hash": "0xabc123",
                "chain": "BTC",
                "block_timestamp": "2026-02-15T12:00:00Z",
                "input_addresses": "bc1q_in_1,bc1q_in_2",
                "output_addresses": "bc1q_out_1,bc1q_out_2",
                "total_value_usd": "50000",
                "fee_usd": "12.50",
                "tx_tag": "peel",
            }
        ]
    )
    c_cry = ingest_mapped_dataframe(
        store,
        crypto_df,
        target_kind="crypto",
        col_map={
            "tx_hash": "tx_hash",
            "chain": "chain",
            "block_timestamp": "block_timestamp",
            "input_addresses": "input_addresses",
            "output_addresses": "output_addresses",
            "total_value_usd": "total_value_usd",
            "fee_usd": "fee_usd",
            "tx_tag": "tx_tag",
        },
        source_title="Crypto Trace CSV",
    )
    assert c_cry["crypto_transactions"] == 1
    assert c_cry["relationships"] == 2

    # Chain of custody recorded for all 4 imports
    src_df = store.get_df("source_documents")
    assert len(src_df) == 4
    assert all(len(str(h)) == 64 for h in src_df["sha256"])
    store.close()


def test_osint_live_iati_crypto_and_sec_xbrl_mocked(monkeypatch, tmp_path: Path) -> None:
    import requests
    from fin_investigator.connectors import osint_live
    from fin_investigator.models.schemas import MoneyStatus

    # Mock IATI (codeforiati nested + Solr flattened)
    iati_payload = {
        "iati-activities": [
            {
                "iati-activity": {
                    "iati-identifier": "XI-IATI-TEST-001",
                    "reporting-org": {"narrative": "Global Aid Donor"},
                    "title": {"narrative": "Emergency Relief"},
                    "default-currency": "USD",
                    "transaction": [
                        {
                            "transaction-type": {"code": "2"},
                            "value": {"text": "500000", "currency": "USD"},
                            "transaction-date": {"iso-date": "2026-01-10"},
                            "provider-org": {"narrative": "Global Aid Donor"},
                            "receiver-org": {"narrative": "Local Relief NGO"},
                        },
                        {
                            "transaction-type": {"code": "3"},
                            "value": {"text": "300000", "currency": "USD"},
                            "transaction-date": {"iso-date": "2026-01-20"},
                            "provider-org": {"narrative": "Global Aid Donor"},
                            "receiver-org": {"narrative": "Local Relief NGO"},
                        },
                        {
                            "transaction-type": {"code": "4"},
                            "value": {"text": "150000", "currency": "USD"},
                            "transaction-date": {"iso-date": "2026-02-01"},
                            "provider-org": {"narrative": "Local Relief NGO"},
                            "receiver-org": {"narrative": "Ministry of Health"},
                        },
                    ],
                }
            }
        ]
    }

    # Mock Blockstream (fail first URL to exercise mempool.space fallback)
    btc_addr = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
    btc_payload = [
        {
            "txid": "txid_0001",
            "status": {"block_time": 1770000000},
            "fee": 5000,
            "vin": [{"prevout": {"scriptpubkey_address": btc_addr}}],
            "vout": [
                {"scriptpubkey_address": "1PeelTarget111111111111111111111", "value": 90000000},
                {"scriptpubkey_address": "1ChangeAddr222222222222222222222", "value": 10000000},
            ],
        }
    ]

    # Mock SEC EDGAR tickers + multi-year XBRL companyfacts
    sec_tickers = {"0": {"cik_str": 320193, "ticker": "ACME", "title": "ACME TEST CORP"}}
    sec_facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fy": 2023, "end": "2023-12-31", "val": 800000},
                            {"form": "10-K", "fy": 2024, "end": "2024-12-31", "val": 1000000},
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fy": 2023, "end": "2023-12-31", "val": 1200000},
                            {"form": "10-K", "fy": 2024, "end": "2024-12-31", "val": 1500000},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fy": 2023, "end": "2023-12-31", "val": 100000},
                            {"form": "10-K", "fy": 2024, "end": "2024-12-31", "val": 250000},
                        ]
                    }
                },
            }
        }
    }

    def fake_request_json(method: str, url: str, **kwargs):
        if "iati" in url:
            return iati_payload, url, "a" * 64
        if "blockstream.info" in url:
            raise requests.RequestException("simulated timeout")
        if "mempool.space" in url:
            return btc_payload, url, "b" * 64
        if "company_tickers.json" in url:
            return sec_tickers, url, "c" * 64
        if "companyfacts/CIK" in url:
            return sec_facts, url, "d" * 64
        if "submissions/CIK" in url:
            return {"filings": {"recent": {}}}, url, "e" * 64
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(osint_live, "_request_json", fake_request_json)

    iati_res = osint_live.fetch_iati_activities("Emergency Relief")
    assert iati_res["raw_count"] == 1
    statuses = [m.status for m in iati_res["money_records"]]
    assert statuses == [MoneyStatus.COMMITTED, MoneyStatus.PAID, MoneyStatus.DELIVERED_VERIFIED]

    crypto_res = osint_live.fetch_blockstream_or_crypto_address(btc_addr)
    assert crypto_res["raw_count"] == 1
    assert crypto_res["crypto_transactions"][0].tx_tag == "peel"
    assert len(crypto_res["relationships"]) == 2

    sec_res = osint_live.fetch_sec_edgar_company("ACME")
    assert sec_res["raw_count"] == 1
    assert len(sec_res["financial_statements"]) == 2
    assert [fs.fiscal_year for fs in sec_res["financial_statements"]] == [2023, 2024]

    store = ForensicStore(tmp_path / "osint_persist.duckdb")
    summary = osint_live.run_osint_enrichment(store, "ACME", sources=["sec", "iati"])
    assert summary["financial_statements"] == 2
    assert summary["sources"]["iati"] == 1
    assert len(store.get_df("financial_statements")) == 2
    assert len(store.get_df("money_records")) == 3

    summary_crypto = osint_live.run_osint_enrichment(store, btc_addr, sources=["crypto"])
    assert summary_crypto["sources"]["crypto"] == 1
    assert len(store.get_df("crypto_transactions")) == 1
    store.close()
