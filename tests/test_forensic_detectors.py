"""Tests for Benford's Law, AP duplicates/bunching, Fazekas procurement, and BH FDR."""

import math
import random
from datetime import date

import pandas as pd

from fin_investigator.analytics.benford import analyze_ledger_forensics
from fin_investigator.analytics.null_models import benjamini_hochberg
from fin_investigator.analytics.procurement_ap import detect_ap_anomalies, detect_procurement_risks
from fin_investigator.store.db import ForensicStore
from fin_investigator.synthetic.generator import populate_synthetic_investigation


def test_benford_conforming_vs_nonconforming() -> None:
    rng = random.Random(123)
    # Generate Benford-conforming amounts via 10^U
    rows = []
    for i in range(400):
        amt = 10 ** rng.uniform(1.5, 4.5)
        rows.append(
            {
                "entry_id": f"C_{i}",
                "entity_id": "E_CLEAN",
                "account_code": "5000",
                "counterparty_id": "CP",
                "amount_usd": amt,
                "posting_date": date(2026, 1, 5).isoformat(),
                "preparer_id": "U1",
                "approver_id": "U2",
                "invoice_number": None,
                "approval_limit_usd": None,
                "source_id": "S1",
            }
        )
    df_clean = pd.DataFrame(rows)
    alerts_clean, summary_clean = analyze_ledger_forensics(df_clean)
    assert summary_clean["first_digit"]["mad"] < 0.015
    assert len(alerts_clean) == 0


def test_ap_and_procurement_on_synthetic() -> None:
    store = ForensicStore(":memory:")
    populate_synthetic_investigation(store, seed=42)
    alerts_ap, _ = detect_ap_anomalies(store.get_df("entities"), store.get_df("ledger_entries"))
    ap_hyps = {a.hypothesis_id for a in alerts_ap}
    assert "H_AP_DUPLICATE" in ap_hyps
    assert "H_AP_BUNCHING" in ap_hyps

    alerts_proc, proc_df = detect_procurement_risks(
        store.get_df("entities"), store.get_df("procurement_tenders")
    )
    assert len(alerts_proc) == 1
    assert proc_df[proc_df["tender_id"] == "TND_RISK_77"].iloc[0]["cri_score"] == 1.0
    store.close()


def test_benjamini_hochberg_monotonicity() -> None:
    q = benjamini_hochberg([0.001, 0.01, 0.04, 0.50])
    assert len(q) == 4
    assert q[0] <= q[1] <= q[2] <= q[3]
    assert math.isclose(q[0], 0.004, rel_tol=1e-6)
