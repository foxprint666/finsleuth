"""Domains L & M: Related-party HR-to-vendor overlap and shell company screening."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe

SHARED_FIELDS = ("bank_account", "phone", "address", "email")


def _norm(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip().lower()
    return "" if s in ("", "nan", "none") else s


def detect_related_party_and_shell_entities(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    money_df: pd.DataFrame,
    tenders_df: pd.DataFrame,
    payroll_df: pd.DataFrame | None = None,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect HR/employee-to-vendor identifier overlaps (Domain L) and shell entity indicators (Domain M)."""
    if entities_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # ── Domain L: Employee/Person to Vendor/Org shared identifiers ──────
    emp_ids: set[str] = set()
    vendor_ids: set[str] = set()
    emp_bank_accounts: dict[str, set[str]] = defaultdict(set)
    emp_earliest_date: dict[str, object] = {}

    for eid, info in entity_lookup.items():
        etype = str(info.get("entity_type", "")).lower()
        if etype in {"employee", "person"}:
            emp_ids.add(eid)
            vf = parse_date_safe(info.get("valid_from"))
            if vf:
                emp_earliest_date[eid] = vf
        elif etype in {"organization", "ngo"}:
            vendor_ids.add(eid)

    if payroll_df is not None and not payroll_df.empty:
        for _, pr in payroll_df.iterrows():
            eid = str(pr["employee_entity_id"])
            emp_ids.add(eid)
            ba = _norm(pr.get("bank_account"))
            if ba:
                emp_bank_accounts[eid].add(ba)
            pd_dt = parse_date_safe(pr.get("pay_date"))
            if pd_dt and (eid not in emp_earliest_date or pd_dt < emp_earliest_date[eid]):
                emp_earliest_date[eid] = pd_dt

    # Earliest contract/award date per vendor
    vendor_award_date: dict[str, object] = {}
    if not tenders_df.empty:
        for _, t in tenders_df.iterrows():
            wid = str(t["winner_entity_id"])
            dt = parse_date_safe(t.get("award_date"))
            if dt and (wid not in vendor_award_date or dt < vendor_award_date[wid]):
                vendor_award_date[wid] = dt
    if not relationships_df.empty:
        for _, r in relationships_df.iterrows():
            if str(r.get("rel_type", "")).lower() in {"contract", "subcontract"}:
                vid = str(r["target_entity_id"])
                dt = parse_date_safe(r.get("event_date"))
                if dt and (vid not in vendor_award_date or dt < vendor_award_date[vid]):
                    vendor_award_date[vid] = dt

    for eid in sorted(emp_ids):
        e_info = entity_lookup.get(eid, {})
        e_name = e_info.get("name", eid)
        for vid in sorted(vendor_ids):
            v_info = entity_lookup.get(vid, {})
            v_name = v_info.get("name", vid)
            matched: list[str] = []
            for fld in SHARED_FIELDS:
                ev = _norm(e_info.get(fld))
                vv = _norm(v_info.get(fld))
                if fld == "bank_account" and vv and vv in emp_bank_accounts.get(eid, set()):
                    matched.append(f"bank_account={vv}")
                elif ev and vv and ev == vv:
                    matched.append(f"{fld}={ev}")
            if not matched:
                continue

            e_dt = emp_earliest_date.get(eid)
            v_dt = vendor_award_date.get(vid)
            pre_award = bool(e_dt and v_dt and e_dt <= v_dt)
            tier = (
                EvidenceTier.DOCUMENTED
                if any(m.startswith("bank_account=") for m in matched) or len(matched) >= 2
                else EvidenceTier.CORROBORATED
            )
            score = min(1.0, round(0.72 + 0.08 * len(matched) + (0.08 if pre_award else 0.0), 4))
            findings.append(
                {
                    "domain": "L",
                    "finding_type": "related_party_hr_vendor_overlap",
                    "entity_id": vid,
                    "entity_name": f"{e_name} <-> {v_name}",
                    "detail": f"Shared {matched}; pre_award={pre_award}",
                    "score": score,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="L",
                    hypothesis_id="H_RELATED_PARTY",
                    title=f"Related-party employee-to-vendor overlap: {e_name} / {v_name}",
                    summary=(
                        f"Employee/person {e_name} shares {', '.join(matched)} with vendor {v_name}"
                        + (f" prior to award ({e_dt} <= {v_dt})." if pre_award else ".")
                    ),
                    entity_ids=[eid, vid],
                    evidence_tier=tier,
                    score=score,
                    p_value=0.005,
                    legal_relevance="Undisclosed conflict of interest / employee-owned vendor self-dealing.",
                    caveats=["Shared corporate headquarters addresses or co-working suites can cause false positives."],
                )
            )

    # ── Domain M: Shell Entity Screening ─────────────────────────────────
    inflow_by_entity: dict[str, float] = defaultdict(float)
    if not money_df.empty:
        paid_df = (
            money_df[money_df["status"].isin(["paid", "received", "delivered_verified"])]
            if "status" in money_df.columns
            else money_df
        )
        for _, m in paid_df.iterrows():
            inflow_by_entity[str(m["target_entity_id"])] += float(m["amount_usd"])

    # Nominee director concentration: person controlling >= 3 organizations
    director_targets: dict[str, set[str]] = defaultdict(set)
    org_directors: dict[str, set[str]] = defaultdict(set)
    if not relationships_df.empty:
        for _, r in relationships_df.iterrows():
            if str(r.get("rel_type", "")).lower() in {"directorship", "ownership"}:
                u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
                director_targets[u].add(v)
                org_directors[v].add(u)

    nominee_directors = {d for d, tgts in director_targets.items() if len(tgts) >= 3}

    for vid in sorted(vendor_ids):
        info = entity_lookup[vid]
        if bool(info.get("expected_intermediary", False)):
            continue
        v_name = info.get("name", vid)
        is_dormant = bool(info.get("is_dormant", False))
        emp_cnt = info.get("employee_count")
        emp_cnt_val = None if emp_cnt is None or (isinstance(emp_cnt, float) and pd.isna(emp_cnt)) else int(emp_cnt)
        inflow = inflow_by_entity.get(vid, 0.0)
        nom_dirs = sorted(org_directors.get(vid, set()) & nominee_directors)

        indicators: list[str] = []
        if is_dormant and inflow > 0:
            indicators.append(f"dormant_with_inflow(${inflow:,.2f})")
        if emp_cnt_val is not None and emp_cnt_val <= 1 and inflow >= 100_000:
            indicators.append(f"low_headcount({emp_cnt_val})_high_inflow(${inflow:,.2f})")
        if nom_dirs:
            indicators.append(f"nominee_director({','.join(nom_dirs)})")

        # Require at least dormant+inflow, low_headcount+high_inflow, or nominee+dormant/low_headcount
        if (
            (is_dormant and inflow > 0)
            or (emp_cnt_val is not None and emp_cnt_val <= 1 and inflow >= 100_000)
            or (nom_dirs and (is_dormant or (emp_cnt_val is not None and emp_cnt_val <= 1)))
        ):
            score = min(1.0, round(0.65 + 0.12 * len(indicators), 4))
            tier = EvidenceTier.CORROBORATED if len(indicators) >= 2 else EvidenceTier.CIRCUMSTANTIAL
            findings.append(
                {
                    "domain": "M",
                    "finding_type": "shell_entity_indicator",
                    "entity_id": vid,
                    "entity_name": v_name,
                    "detail": "; ".join(indicators),
                    "score": score,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="M",
                    hypothesis_id="H_SHELL_ENTITY",
                    title=f"Shell company indicator: {v_name}",
                    summary=f"{v_name} ({vid}) triggered shell indicators: {', '.join(indicators)}.",
                    entity_ids=[vid] + nom_dirs,
                    evidence_tier=tier,
                    source_ids=[str(info["source_id"])] if info.get("source_id") else [],
                    score=score,
                    p_value=0.01,
                    legal_relevance="Potential shell / pass-through vehicle lacking operational substance.",
                    caveats=["Holding companies or SPVs can legitimately have zero employees and nominee officers."],
                )
            )

    return alerts, pd.DataFrame(findings)
