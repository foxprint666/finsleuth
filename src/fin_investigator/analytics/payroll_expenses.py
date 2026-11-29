"""Domain H: Payroll-to-HR reconciliation and expense/per-diem anomaly detectors."""

from __future__ import annotations

import math

import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup


def _collect_sources(df: pd.DataFrame) -> list[str]:
    if df.empty or "source_id" not in df.columns:
        return []
    return sorted({str(s) for s in df["source_id"].dropna().tolist() if str(s).strip()})


def _normal_two_sided_p(z: float) -> float:
    return max(0.0001, min(1.0, math.erfc(abs(z) / math.sqrt(2.0))))


def detect_payroll_and_expense_anomalies(
    entities_df: pd.DataFrame,
    payroll_df: pd.DataFrame,
    expenses_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect ghost employees, shared payroll accounts, attendance anomalies, per-diem outliers, and duplicate receipts."""
    if payroll_df.empty and expenses_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    if not payroll_df.empty:
        # 1. Ghost employees (hr_status != "active")
        pr = payroll_df.copy()
        pr["hr_status_norm"] = pr["hr_status"].fillna("").astype(str).str.strip().str.lower()
        ghost_df = pr[pr["hr_status_norm"] != "active"]
        for emp_id, grp in ghost_df.groupby("employee_entity_id"):
            emp_id_s = str(emp_id)
            emp_name = entity_lookup.get(emp_id_s, {}).get("name", emp_id_s)
            total_pay = float(grp["gross_pay_usd"].sum())
            statuses = sorted(grp["hr_status_norm"].unique().tolist())
            findings.append(
                {
                    "domain": "H",
                    "finding_type": "ghost_employee_status",
                    "entity_id": emp_id_s,
                    "entity_name": emp_name,
                    "detail": f"hr_status={statuses}, {len(grp)} pay record(s), total=${total_pay:,.2f}",
                    "score": 0.90,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="H",
                    hypothesis_id="H_PAYROLL_GHOST",
                    title=f"Ghost employee payroll indicator (non-active HR status): {emp_name}",
                    summary=(
                        f"{emp_name} ({emp_id_s}) received ${total_pay:,.2f} across {len(grp)} "
                        f"pay period(s) with HR status {statuses}."
                    ),
                    entity_ids=[emp_id_s],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=_collect_sources(grp),
                    score=0.90,
                    p_value=0.005,
                    legal_relevance="Potential ghost-employee payroll disbursement after termination or without HR onboarding.",
                    caveats=["Verify severance, garden-leave, or delayed HR-system offboarding lag."],
                )
            )

        # 2. Shared bank_account across distinct employees
        acct_df = pr[pr["bank_account"].notna() & (pr["bank_account"].astype(str).str.strip() != "")]
        for acct, grp in acct_df.groupby("bank_account"):
            emps = sorted(grp["employee_entity_id"].astype(str).unique().tolist())
            if len(emps) >= 2:
                total_pay = float(grp["gross_pay_usd"].sum())
                names = [entity_lookup.get(e, {}).get("name", e) for e in emps]
                findings.append(
                    {
                        "domain": "H",
                        "finding_type": "shared_payroll_bank_account",
                        "entity_id": emps[0],
                        "entity_name": ", ".join(names),
                        "detail": f"Account {acct} shared by {len(emps)} employees (${total_pay:,.2f})",
                        "score": 0.88,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="H",
                        hypothesis_id="H_PAYROLL_SHARED_BANK",
                        title=f"Shared payroll bank account across {len(emps)} employees",
                        summary=(
                            f"Bank account {acct} received ${total_pay:,.2f} across distinct "
                            f"employee IDs: {', '.join(names)}."
                        ),
                        entity_ids=emps,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        source_ids=_collect_sources(grp),
                        score=0.88,
                        p_value=0.005,
                        legal_relevance="Strong indicator of fictitious/ghost employees funneled to one beneficiary account.",
                        caveats=["Confirm whether joint household accounts or authorized payroll garnishments apply."],
                    )
                )

        # 3. Zero-leave / zero-attendance anomalies
        for emp_id, grp in pr.groupby("employee_entity_id"):
            emp_id_s = str(emp_id)
            emp_name = entity_lookup.get(emp_id_s, {}).get("name", emp_id_s)
            zero_att_paid = grp[(grp["attendance_days"] <= 0) & (grp["gross_pay_usd"] > 0)]
            total_leave = int(grp["leave_days_taken"].fillna(0).sum())
            if not zero_att_paid.empty:
                amt = float(zero_att_paid["gross_pay_usd"].sum())
                findings.append(
                    {
                        "domain": "H",
                        "finding_type": "zero_attendance_paid",
                        "entity_id": emp_id_s,
                        "entity_name": emp_name,
                        "detail": f"{len(zero_att_paid)} period(s) with 0 attendance days, paid ${amt:,.2f}",
                        "score": 0.82,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="H",
                        hypothesis_id="H_PAYROLL_ATTENDANCE",
                        title=f"Paid with zero attendance: {emp_name}",
                        summary=f"{emp_name} recorded 0 attendance days in {len(zero_att_paid)} period(s) while paid ${amt:,.2f}.",
                        entity_ids=[emp_id_s],
                        evidence_tier=EvidenceTier.CORROBORATED,
                        source_ids=_collect_sources(zero_att_paid),
                        score=0.82,
                        p_value=0.01,
                        legal_relevance="No-show / ghost-employee indicator in time-and-attendance reconciliation.",
                        caveats=["Check approved remote work, paid sabbatical, or missing badge-swipe logs."],
                    )
                )
            elif len(grp) >= 3 and total_leave == 0:
                findings.append(
                    {
                        "domain": "H",
                        "finding_type": "zero_leave_multi_period",
                        "entity_id": emp_id_s,
                        "entity_name": emp_name,
                        "detail": f"0 leave days across {len(grp)} consecutive pay periods",
                        "score": 0.65,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="H",
                        hypothesis_id="H_PAYROLL_ATTENDANCE",
                        title=f"Zero-leave anomaly across {len(grp)} periods: {emp_name}",
                        summary=f"{emp_name} took 0 leave days across {len(grp)} pay periods.",
                        entity_ids=[emp_id_s],
                        evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                        source_ids=_collect_sources(grp),
                        score=0.65,
                        p_value=0.03,
                        legal_relevance="Sustained zero-leave pattern is a classic indicator of ghost payroll or unmonitored override.",
                        caveats=["Short-tenured staff or unrecorded PTO may explain zero leave balances."],
                    )
                )

    if not expenses_df.empty:
        ex = expenses_df.copy()
        # Map employee role from payroll_df if available
        role_map: dict[str, str] = {}
        if not payroll_df.empty:
            for emp_id, grp in payroll_df.groupby("employee_entity_id"):
                roles = grp["role"].dropna().astype(str).tolist()
                if roles:
                    role_map[str(emp_id)] = roles[0]
        ex["role"] = ex["employee_entity_id"].astype(str).map(lambda x: role_map.get(x, "unknown"))

        # 4. Role peer-group per-diem / expense outliers (z-score & IQR)
        for (role, cat), grp in ex.groupby(["role", "category"]):
            peer_grp = grp if len(grp) >= 3 else ex[ex["category"] == cat]
            if len(peer_grp) < 3:
                continue
            vals = peer_grp["amount_usd"].astype(float)
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1))
            q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
            iqr = q3 - q1
            for _, row in grp.iterrows():
                amt = float(row["amount_usd"])
                z = (amt - mean_v) / std_v if std_v > 0 else 0.0
                iqr_out = iqr > 0 and amt > q3 + 2.0 * iqr
                if z >= 2.0 or iqr_out:
                    emp_id_s = str(row["employee_entity_id"])
                    emp_name = entity_lookup.get(emp_id_s, {}).get("name", emp_id_s)
                    p_val = _normal_two_sided_p(max(z, 2.0))
                    score = min(1.0, round(0.65 + 0.08 * max(0.0, z - 2.0), 4))
                    findings.append(
                        {
                            "domain": "H",
                            "finding_type": "role_expense_outlier",
                            "entity_id": emp_id_s,
                            "entity_name": emp_name,
                            "detail": (
                                f"Claim {row['claim_id']} ({cat}, role={role}): ${amt:,.2f} "
                                f"vs peer mean ${mean_v:,.2f} (z={z:.2f})"
                            ),
                            "score": score,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="H",
                            hypothesis_id="H_EXPENSE_OUTLIER",
                            title=f"Role peer-group expense outlier ({cat}): {emp_name}",
                            summary=(
                                f"Claim {row['claim_id']} for ${amt:,.2f} exceeds {role}/{cat} "
                                f"peer mean ${mean_v:,.2f} (z={z:.2f}, std=${std_v:,.2f})."
                            ),
                            entity_ids=[emp_id_s],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            source_ids=[str(row["source_id"])] if pd.notna(row.get("source_id")) else [],
                            score=score,
                            p_value=round(p_val, 6),
                            legal_relevance="Potential inflated per-diem, fictitious travel, or unauthorized executive expense.",
                            caveats=["Verify international travel differentials, emergency trips, or group bookings."],
                        )
                    )

        # 5. Duplicate receipt_phash claims
        phash_df = ex[ex["receipt_phash"].notna() & (ex["receipt_phash"].astype(str).str.strip() != "")]
        for phash, grp in phash_df.groupby("receipt_phash"):
            if len(grp) >= 2:
                emps = sorted(grp["employee_entity_id"].astype(str).unique().tolist())
                claim_ids = sorted(grp["claim_id"].astype(str).tolist())
                total_amt = float(grp["amount_usd"].sum())
                names = [entity_lookup.get(e, {}).get("name", e) for e in emps]
                findings.append(
                    {
                        "domain": "H",
                        "finding_type": "duplicate_receipt_phash",
                        "entity_id": emps[0],
                        "entity_name": ", ".join(names),
                        "detail": f"Receipt pHash {phash} reused in claims {claim_ids} (${total_amt:,.2f})",
                        "score": 0.91,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="H",
                        hypothesis_id="H_EXPENSE_DUP_RECEIPT",
                        title=f"Duplicate receipt pHash across {len(grp)} expense claims",
                        summary=(
                            f"Perceptual hash {phash} appears in {len(grp)} claims ({', '.join(claim_ids)}) "
                            f"totaling ${total_amt:,.2f} by {', '.join(names)}."
                        ),
                        entity_ids=emps,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        source_ids=_collect_sources(grp),
                        score=0.91,
                        p_value=0.002,
                        legal_relevance="Double-claiming or fabricated/reused receipt submission.",
                        caveats=["Confirm whether itemized split receipts for shared travel were uploaded twice."],
                    )
                )

    return alerts, pd.DataFrame(findings)
