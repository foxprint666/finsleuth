"""Domain F & S: Benford's Law (1st, 2nd, 1st-2-digit with Nigrini MAD) and ledger tests."""

from __future__ import annotations

import calendar
import math
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from fin_investigator.config import BENFORD_MAD_BANDS
from fin_investigator.models.schemas import Alert, EvidenceTier


def _mad_band(test_kind: str, mad: float) -> str:
    for threshold, label in BENFORD_MAD_BANDS[test_kind]:
        if mad <= threshold:
            return label
    return "Nonconformity"


def _extract_digits(amounts: pd.Series) -> tuple[list[int], list[int], list[int]]:
    first_d, second_d, first_two = [], [], []
    for val in amounts:
        v = abs(float(val))
        if v < 10.0:
            continue
        s = f"{v:.6f}".replace(".", "").lstrip("0")
        if len(s) >= 2:
            d1 = int(s[0])
            d2 = int(s[1])
            d12 = int(s[:2])
            if 1 <= d1 <= 9:
                first_d.append(d1)
            if 0 <= d2 <= 9:
                second_d.append(d2)
            if 10 <= d12 <= 99:
                first_two.append(d12)
    return first_d, second_d, first_two


def _run_benford_test(
    observed_digits: list[int],
    domain: list[int],
    expected_probs: dict[int, float],
    test_kind: str,
) -> dict:
    n = len(observed_digits)
    if n < 30:
        return {"test_kind": test_kind, "n": n, "mad": 0.0, "p_value": 1.0, "conformity": "Insufficient sample (<30)"}

    counts = pd.Series(observed_digits).value_counts().to_dict()
    obs_freq = np.array([counts.get(d, 0) / n for d in domain], dtype=float)
    exp_freq = np.array([expected_probs[d] for d in domain], dtype=float)
    exp_freq = exp_freq / exp_freq.sum()

    mad = float(np.mean(np.abs(obs_freq - exp_freq)))
    obs_counts = np.array([counts.get(d, 0) for d in domain], dtype=float)
    exp_counts = exp_freq * n
    _, p_val = chisquare(obs_counts, f_exp=exp_counts)

    return {
        "test_kind": test_kind,
        "n": n,
        "mad": round(mad, 6),
        "p_value": round(float(p_val), 6),
        "conformity": _mad_band(test_kind, mad),
        "digits": domain,
        "observed_freq": obs_freq.tolist(),
        "expected_freq": exp_freq.tolist(),
    }


def analyze_ledger_forensics(
    ledger_df: pd.DataFrame,
) -> tuple[list[Alert], dict]:
    """Run Benford 1st/2nd/1st-2-digit tests, round-number, weekend, and SoD checks."""
    if ledger_df.empty:
        return [], {}

    d1, d2, d12 = _extract_digits(ledger_df["amount_usd"])

    exp1 = {d: math.log10(1 + 1 / d) for d in range(1, 10)}
    exp2 = {d: sum(math.log10(1 + 1 / (10 * k + d)) for k in range(1, 10)) for d in range(0, 10)}
    exp12 = {d: math.log10(1 + 1 / d) for d in range(10, 100)}

    res1 = _run_benford_test(d1, list(range(1, 10)), exp1, "first_digit")
    res2 = _run_benford_test(d2, list(range(0, 10)), exp2, "second_digit")
    res12 = _run_benford_test(d12, list(range(10, 100)), exp12, "first_two_digits")

    alerts: list[Alert] = []
    min_samples = {"first_digit": 30, "second_digit": 100, "first_two_digits": 500}
    for res in (res1, res2, res12):
        if (
            res["n"] >= min_samples[res["test_kind"]]
            and res["p_value"] < 0.05
            and res["conformity"] in ("Nonconformity", "Marginally acceptable conformity")
        ):
            alerts.append(
                Alert(
                    pattern_code="F",
                    hypothesis_id=f"H_BENFORD_{res['test_kind'].upper()}",
                    title=f"Benford {res['test_kind']} {res['conformity']} (MAD={res['mad']:.4f})",
                    summary=(
                        f"Tested {res['n']} ledger entries: MAD={res['mad']:.5f} "
                        f"({res['conformity']}), chi-square p={res['p_value']:.4f}."
                    ),
                    entity_ids=sorted(ledger_df["entity_id"].astype(str).unique().tolist())[:5],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=0.82 if res["conformity"] == "Nonconformity" else 0.62,
                    p_value=res["p_value"],
                    legal_relevance="ISA 240 / ACFE journal-entry anomaly indicator.",
                    caveats=["Fixed-fee contracts or regulated pricing can naturally violate Benford's Law."],
                )
            )

    # Round-number, weekend, period-end clustering, preparer outliers, rare pairs & SoD
    amounts = ledger_df["amount_usd"].astype(float)
    n_entries = len(ledger_df)
    is_round = (amounts >= 1000) & (amounts % 1000 == 0)
    round_count = int(is_round.sum())
    round_pct = round_count / n_entries

    parsed_dates = [date.fromisoformat(str(dt_str)[:10]) for dt_str in ledger_df["posting_date"]]
    is_weekend = np.array([dt.weekday() >= 5 for dt in parsed_dates], dtype=bool)
    weekend_count = int(is_weekend.sum())
    weekend_pct = weekend_count / n_entries

    is_month_end = np.array(
        [dt.day >= calendar.monthrange(dt.year, dt.month)[1] - 2 for dt in parsed_dates],
        dtype=bool,
    )
    is_quarter_end = np.array(
        [
            dt.month in (3, 6, 9, 12) and dt.day >= calendar.monthrange(dt.year, dt.month)[1] - 2
            for dt in parsed_dates
        ],
        dtype=bool,
    )
    month_end_count = int(is_month_end.sum())
    quarter_end_count = int(is_quarter_end.sum())
    month_end_pct = month_end_count / n_entries
    quarter_end_pct = quarter_end_count / n_entries

    if n_entries >= 10 and round_count >= 3 and round_pct >= 0.15:
        alerts.append(
            Alert(
                pattern_code="F",
                hypothesis_id="H_LEDGER_ROUND_NUMBERS",
                title=f"Excessive round-number postings ({round_pct * 100:.1f}%)",
                summary=(
                    f"{round_count} of {n_entries} ledger entries ({round_pct * 100:.1f}%) are exact "
                    f"multiples of $1,000."
                ),
                entity_ids=sorted(ledger_df.loc[is_round, "entity_id"].astype(str).unique().tolist())[:5],
                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                score=min(0.90, round(0.55 + round_pct, 4)),
                p_value=0.02,
                legal_relevance="ISA 240 manual/estimated journal-entry indicator.",
                caveats=["Fixed-retainer or milestone contracts can legitimately use round amounts."],
            )
        )

    if n_entries >= 10 and weekend_count >= 3 and weekend_pct >= 0.10:
        alerts.append(
            Alert(
                pattern_code="F",
                hypothesis_id="H_LEDGER_WEEKEND",
                title=f"Elevated weekend postings ({weekend_pct * 100:.1f}%)",
                summary=(
                    f"{weekend_count} of {n_entries} ledger entries ({weekend_pct * 100:.1f}%) were "
                    f"posted on Saturday or Sunday."
                ),
                entity_ids=sorted(ledger_df.loc[is_weekend, "entity_id"].astype(str).unique().tolist())[:5],
                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                score=min(0.90, round(0.55 + weekend_pct, 4)),
                p_value=0.02,
                legal_relevance="Off-hours / unsupervised posting control indicator.",
                caveats=["Automated batch jobs or cross-timezone subsidiaries may post on weekends."],
            )
        )

    if n_entries >= 10 and ((month_end_count >= 3 and month_end_pct >= 0.25) or (quarter_end_count >= 3 and quarter_end_pct >= 0.15)):
        alerts.append(
            Alert(
                pattern_code="F",
                hypothesis_id="H_LEDGER_PERIOD_END",
                title=f"Period-end posting cluster ({month_end_pct * 100:.1f}% month-end)",
                summary=(
                    f"{month_end_count} entries ({month_end_pct * 100:.1f}%) fall in the last 3 days of a month "
                    f"({quarter_end_count} at quarter-end, {quarter_end_pct * 100:.1f}%)."
                ),
                entity_ids=sorted(ledger_df.loc[is_month_end, "entity_id"].astype(str).unique().tolist())[:5],
                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                score=min(0.92, round(0.55 + month_end_pct * 0.6, 4)),
                p_value=0.015,
                legal_relevance="ISA 240 period-end earnings/expense manipulation indicator.",
                caveats=["Legitimate month-end accruals and closing entries cluster near period ends."],
            )
        )

    # Unusual-preparer profile outliers
    work_df = ledger_df.copy()
    work_df["_is_round"] = is_round
    work_df["_is_weekend"] = is_weekend
    work_df["_is_month_end"] = is_month_end
    unusual_preparers: list[dict] = []
    if n_entries >= 10 and work_df["preparer_id"].nunique() >= 2:
        prep_stats = (
            work_df.groupby("preparer_id", dropna=True)
            .agg(
                entry_count=("entry_id", "count"),
                mean_amount=("amount_usd", "mean"),
                round_rate=("_is_round", "mean"),
                weekend_rate=("_is_weekend", "mean"),
                period_end_rate=("_is_month_end", "mean"),
            )
            .reset_index()
        )
        mean_amt_all = float(prep_stats["mean_amount"].mean())
        std_amt_all = float(prep_stats["mean_amount"].std(ddof=0))
        for _, prow in prep_stats.iterrows():
            reasons = []
            if len(prep_stats) >= 3 and std_amt_all > 0:
                z_amt = (float(prow["mean_amount"]) - mean_amt_all) / std_amt_all
                if z_amt >= 1.8:
                    reasons.append(f"mean_amount_z={z_amt:.2f}")
            if int(prow["entry_count"]) >= 3 and float(prow["round_rate"]) >= 0.40 and round_pct < 0.25:
                reasons.append(f"round_rate={float(prow['round_rate']) * 100:.0f}%")
            if int(prow["entry_count"]) >= 3 and float(prow["weekend_rate"]) >= 0.30 and weekend_pct < 0.20:
                reasons.append(f"weekend_rate={float(prow['weekend_rate']) * 100:.0f}%")
            if reasons:
                unusual_preparers.append(
                    {
                        "preparer_id": str(prow["preparer_id"]),
                        "entry_count": int(prow["entry_count"]),
                        "mean_amount": round(float(prow["mean_amount"]), 2),
                        "reasons": ", ".join(reasons),
                    }
                )
        if unusual_preparers:
            prep_desc = "; ".join(f"{p['preparer_id']} ({p['reasons']})" for p in unusual_preparers[:5])
            alerts.append(
                Alert(
                    pattern_code="F",
                    hypothesis_id="H_LEDGER_PREPARER_OUTLIER",
                    title=f"Unusual preparer profile ({len(unusual_preparers)} outlier(s))",
                    summary=f"Preparer activity deviates from peer baseline: {prep_desc}.",
                    entity_ids=sorted(
                        work_df[work_df["preparer_id"].isin([p["preparer_id"] for p in unusual_preparers])][
                            "entity_id"
                        ]
                        .astype(str)
                        .unique()
                        .tolist()
                    )[:5],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=0.74,
                    p_value=0.03,
                    legal_relevance="Behavioral anomaly in journal-entry preparation (Domain F).",
                    caveats=["Specialized roles (e.g. treasury or close managers) may have distinct profiles."],
                )
            )

    # Rare (account_code, counterparty_id) pairs
    cp_df = work_df[work_df["counterparty_id"].notna() & (work_df["counterparty_id"].astype(str) != "")]
    rare_pairs: list[dict] = []
    if len(cp_df) >= 8:
        acct_counts = cp_df["account_code"].value_counts().to_dict()
        pair_counts = cp_df.groupby(["account_code", "counterparty_id"]).size().to_dict()
        med_amt = float(cp_df["amount_usd"].median())
        for (acct, cp), cnt in pair_counts.items():
            acct_total = acct_counts.get(acct, 0)
            if cnt == 1 and acct_total >= 5:
                sub = cp_df[(cp_df["account_code"] == acct) & (cp_df["counterparty_id"] == cp)]
                max_amt = float(sub["amount_usd"].max())
                if max_amt >= max(med_amt, 5000.0):
                    rare_pairs.append(
                        {
                            "account_code": str(acct),
                            "counterparty_id": str(cp),
                            "amount_usd": round(max_amt, 2),
                            "entity_id": str(sub.iloc[0]["entity_id"]),
                        }
                    )
        if rare_pairs:
            sample = "; ".join(
                f"({r['account_code']}, {r['counterparty_id']}) ${r['amount_usd']:,.0f}" for r in rare_pairs[:4]
            )
            alerts.append(
                Alert(
                    pattern_code="F",
                    hypothesis_id="H_LEDGER_RARE_PAIR",
                    title=f"Rare (account, counterparty) postings ({len(rare_pairs)} pair(s))",
                    summary=f"One-off high-value account/counterparty combinations: {sample}.",
                    entity_ids=sorted({r["entity_id"] for r in rare_pairs} | {r["counterparty_id"] for r in rare_pairs})[:6],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=0.70,
                    p_value=0.035,
                    legal_relevance="Unusual account-coding / misclassified vendor payment indicator.",
                    caveats=["One-time capital purchases or new vendor onboarding can produce rare pairs."],
                )
            )

    sod_violations = ledger_df[
        ledger_df["approver_id"].notna()
        & (ledger_df["preparer_id"].astype(str) == ledger_df["approver_id"].astype(str))
    ]
    if not sod_violations.empty:
        alerts.append(
            Alert(
                pattern_code="S",
                hypothesis_id="H_SOD_SELF_APPROVAL",
                title=f"Segregation-of-duties override: {len(sod_violations)} self-approved entries",
                summary=(
                    f"{len(sod_violations)} ledger entries have identical preparer_id and approver_id."
                ),
                entity_ids=sorted(sod_violations["entity_id"].astype(str).unique().tolist()),
                evidence_tier=EvidenceTier.DOCUMENTED,
                score=0.90,
                p_value=0.005,
                legal_relevance="Internal control override (Domain S).",
                caveats=["Verify whether emergency delegation was authorized."],
            )
        )

    summary = {
        "first_digit": res1,
        "second_digit": res2,
        "first_two_digits": res12,
        "round_number_pct": round(round_pct * 100, 2),
        "weekend_posting_pct": round(weekend_pct * 100, 2),
        "period_end_pct": round(month_end_pct * 100, 2),
        "quarter_end_pct": round(quarter_end_pct * 100, 2),
        "unusual_preparers": unusual_preparers,
        "rare_account_counterparty_count": len(rare_pairs),
        "sod_violation_count": int(len(sod_violations)),
    }
    return alerts, summary
