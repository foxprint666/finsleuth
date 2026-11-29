"""Domain S: 3-way Segregation of Duties (SoD) across ledger & expenses, plus audit_log timeline anomalies."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup

_SENSITIVE_ACTIONS = {"export", "delete", "clear", "override", "update", "review", "reject", "approve"}
_SYSTEM_ACTORS = {"system", "osint_connector", "cli", "ingest"}


def _parse_ts(val) -> datetime | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except ValueError:
        return None


def detect_audit_trail_anomalies(
    entities_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    expenses_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect 3-way SoD violations (ledger + expense claims) and audit_log timeline anomalies."""
    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # 1. Ledger 3-way SoD: creator (preparer_id), approver (approver_id), payee (counterparty_id)
    if not ledger_df.empty:
        prep = ledger_df["preparer_id"].fillna("").astype(str)
        appr = ledger_df["approver_id"].fillna("").astype(str)
        cp = ledger_df["counterparty_id"].fillna("").astype(str)

        self_app = ledger_df[(appr != "") & (prep == appr)]
        for _, row in self_app.iterrows():
            findings.append(
                {
                    "domain": "S",
                    "check_type": "ledger_sod_self_approval",
                    "actor_or_entity": str(row["preparer_id"]),
                    "target_id": str(row["entry_id"]),
                    "detail": f"preparer_id == approver_id ({row['preparer_id']}) for ${float(row['amount_usd']):,.2f}",
                }
            )

        three_way = ledger_df[(cp != "") & ((prep == cp) | (appr == cp))]
        if not three_way.empty:
            for _, row in three_way.iterrows():
                findings.append(
                    {
                        "domain": "S",
                        "check_type": "ledger_3way_sod_payee",
                        "actor_or_entity": str(row["counterparty_id"]),
                        "target_id": str(row["entry_id"]),
                        "detail": (
                            f"Payee {row['counterparty_id']} matches preparer ({row['preparer_id']}) "
                            f"or approver ({row['approver_id']})"
                        ),
                    }
                )
            alerts.append(
                Alert(
                    pattern_code="S",
                    hypothesis_id="H_SOD_3WAY_VIOLATION",
                    title=f"3-way SoD payee overlap ({len(three_way)} ledger entry/entries)",
                    summary=(
                        f"{len(three_way)} ledger entries have counterparty_id matching preparer_id or approver_id."
                    ),
                    entity_ids=sorted(
                        set(three_way["entity_id"].astype(str)) | set(three_way["counterparty_id"].astype(str))
                    ),
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    score=0.92,
                    p_value=0.005,
                    legal_relevance="3-way Segregation of Duties failure (creator/approver/payee overlap).",
                    caveats=["Verify whether intercompany settlement accounts intentionally share service IDs."],
                )
            )

    # 2. Expense claims self-approval: employee_entity_id == approver_id
    if not expenses_df.empty and "approver_id" in expenses_df.columns:
        exp_self = expenses_df[
            expenses_df["approver_id"].notna()
            & (expenses_df["employee_entity_id"].astype(str) == expenses_df["approver_id"].astype(str))
        ]
        if not exp_self.empty:
            for _, row in exp_self.iterrows():
                emp_id = str(row["employee_entity_id"])
                emp_name = entity_lookup.get(emp_id, {}).get("name", emp_id)
                findings.append(
                    {
                        "domain": "S",
                        "check_type": "expense_sod_self_approval",
                        "actor_or_entity": emp_name,
                        "target_id": str(row["claim_id"]),
                        "detail": f"employee_entity_id == approver_id ({emp_id}) for ${float(row['amount_usd']):,.2f}",
                    }
                )
            alerts.append(
                Alert(
                    pattern_code="S",
                    hypothesis_id="H_SOD_EXPENSE_SELF_APPROVAL",
                    title=f"Expense self-approval override ({len(exp_self)} claim(s))",
                    summary=(
                        f"{len(exp_self)} expense claim(s) have employee_entity_id == approver_id "
                        f"(total ${float(exp_self['amount_usd'].sum()):,.2f})."
                    ),
                    entity_ids=sorted(exp_self["employee_entity_id"].astype(str).unique().tolist()),
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    score=0.91,
                    p_value=0.005,
                    legal_relevance="Expense reimbursement SoD control bypass (Domain S).",
                    caveats=["Executive auto-approval policies below de minimis thresholds may apply."],
                )
            )

    # 3. audit_log access-log timeline anomaly checks
    if not audit_df.empty and "created_at" in audit_df.columns:
        work = audit_df.copy()
        work["_ts"] = work["created_at"].apply(_parse_ts)
        work = work[work["_ts"].notna()].copy()

        if not work.empty:
            # 3a. Non-monotonic / backdated timestamps in insertion order
            ts_list = work["_ts"].tolist()
            backdated_count = 0
            for prev_ts, curr_ts in zip(ts_list, ts_list[1:]):
                if curr_ts < prev_ts - timedelta(minutes=5):
                    backdated_count += 1
            if backdated_count > 0:
                findings.append(
                    {
                        "domain": "S",
                        "check_type": "audit_log_backdated_timestamp",
                        "actor_or_entity": "audit_log",
                        "target_id": f"{backdated_count}_events",
                        "detail": f"{backdated_count} audit_log event(s) have timestamps >5m earlier than preceding event",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="S",
                        hypothesis_id="H_AUDIT_LOG_ANOMALY",
                        title=f"Audit-log timestamp regression ({backdated_count} event(s))",
                        summary=f"Detected {backdated_count} out-of-order / potentially backdated audit_log entries.",
                        entity_ids=[],
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        score=0.85,
                        p_value=0.015,
                        legal_relevance="Audit trail tampering / backdating indicator (Domain S).",
                        caveats=["Distributed clock skew across ingestion workers can cause minor out-of-order writes."],
                    )
                )

            # 3b. Off-hours / weekend bursts and rapid sensitive-action bursts per actor
            for actor, grp in work.groupby("actor"):
                if str(actor).strip().lower() in _SYSTEM_ACTORS:
                    continue
                grp_sorted = grp.sort_values("_ts")
                off_hours = grp_sorted[
                    grp_sorted["_ts"].apply(lambda t: t.hour < 6 or t.hour >= 22 or t.weekday() >= 5)
                ]
                if len(off_hours) >= 3:
                    findings.append(
                        {
                            "domain": "S",
                            "check_type": "audit_log_off_hours_burst",
                            "actor_or_entity": str(actor),
                            "target_id": f"{len(off_hours)}_events",
                            "detail": f"Actor {actor} logged {len(off_hours)} off-hours/weekend events",
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="S",
                            hypothesis_id="H_AUDIT_LOG_ANOMALY",
                            title=f"Off-hours audit-log burst by {actor} ({len(off_hours)} events)",
                            summary=f"Actor '{actor}' performed {len(off_hours)} actions outside business hours or on weekends.",
                            entity_ids=[str(actor)] if str(actor) in entity_lookup else [],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            score=0.76,
                            p_value=0.025,
                            legal_relevance="Unauthorized off-hours access / data exfiltration indicator (Domain S).",
                            caveats=["Global teams or scheduled maintenance windows can generate off-hours logs."],
                        )
                    )

                sens = grp_sorted[
                    grp_sorted["action"].astype(str).str.lower().apply(
                        lambda a: any(k in a for k in _SENSITIVE_ACTIONS)
                    )
                ]
                if len(sens) >= 5:
                    sens_ts = sens["_ts"].tolist()
                    max_in_5m = 1
                    for i, t0 in enumerate(sens_ts):
                        cnt = sum(1 for t1 in sens_ts[i:] if (t1 - t0) <= timedelta(minutes=5))
                        max_in_5m = max(max_in_5m, cnt)
                    if max_in_5m >= 5:
                        findings.append(
                            {
                                "domain": "S",
                                "check_type": "audit_log_rapid_burst",
                                "actor_or_entity": str(actor),
                                "target_id": f"{max_in_5m}_in_5m",
                                "detail": f"Actor {actor} executed {max_in_5m} sensitive actions within 5 minutes",
                            }
                        )
                        alerts.append(
                            Alert(
                                pattern_code="S",
                                hypothesis_id="H_AUDIT_LOG_ANOMALY",
                                title=f"Rapid sensitive-action burst by {actor} ({max_in_5m} in 5m)",
                                summary=f"Actor '{actor}' executed {max_in_5m} sensitive actions within a 5-minute window.",
                                entity_ids=[str(actor)] if str(actor) in entity_lookup else [],
                                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                                score=0.80,
                                p_value=0.02,
                                legal_relevance="Automated scraping / bulk override / log-flooding indicator (Domain S).",
                                caveats=["Batch administrative reviews can produce rapid consecutive audit events."],
                            )
                        )

    return alerts, pd.DataFrame(findings)
