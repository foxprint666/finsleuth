"""Domain Q: NGO / IATI grant traceability, grant-to-spend lag, overhead ratios, circular funding, and A+B+C chain score."""

from __future__ import annotations

from datetime import date

import networkx as nx
import numpy as np
import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup

_COMMITMENT_STATUSES = {"committed", "pledged", "budgeted", "contracted_ceiling"}
_DISBURSEMENT_STATUSES = {"paid", "received"}
_EXPENDITURE_STATUSES = {"delivered_verified"}
_ADMIN_TERMS = ("admin", "overhead", "indirect", "management_fee")
_SPEND_TERMS = ("expenditure", "program", "delivery", "spend", "grant_spend")


def _parse_date(val) -> date | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def detect_ngo_grant_anomalies(
    entities_df: pd.DataFrame,
    money_df: pd.DataFrame,
    rels_df: pd.DataFrame | None = None,
) -> tuple[list[Alert], pd.DataFrame]:
    """Run Domain Q NGO/IATI grant traceability, lag, overhead, circularity, and A+B+C chain scoring."""
    if money_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # Identify NGO entities & common-control pairs (B)
    ngo_ids = set()
    if not entities_df.empty:
        ngo_ids = set(
            entities_df[entities_df["entity_type"].astype(str) == "ngo"]["entity_id"].astype(str).tolist()
        )

    controlled_entities: set[str] = set()
    if rels_df is not None and not rels_df.empty:
        ctrl_rels = rels_df[rels_df["rel_type"].astype(str).isin(["ownership", "directorship"])]
        for _, r in ctrl_rels.iterrows():
            controlled_entities.add(str(r["target_entity_id"]))

    # 1. Circular funding cycle detection in money_records (paid/received)
    paid_df = money_df[money_df["status"].astype(str).isin(_DISBURSEMENT_STATUSES)].copy()
    g_flow = nx.DiGraph()
    for _, row in paid_df.iterrows():
        src = str(row["source_entity_id"])
        tgt = str(row["target_entity_id"])
        amt = float(row["amount_usd"])
        if g_flow.has_edge(src, tgt):
            g_flow[src][tgt]["amount"] += amt
        else:
            g_flow.add_edge(src, tgt, amount=amt, flow_group_id=str(row.get("flow_group_id") or ""))

    cycle_entities: set[str] = set()
    seen_cycles: set[tuple[str, ...]] = set()
    for cyc in nx.simple_cycles(g_flow):
        if not (2 <= len(cyc) <= 6):
            continue
        # Normalize cycle rotation to avoid duplicates
        min_idx = cyc.index(min(cyc))
        norm_cyc = tuple(cyc[min_idx:] + cyc[:min_idx])
        if norm_cyc in seen_cycles:
            continue
        seen_cycles.add(norm_cyc)
        # Focus on cycles involving an NGO or grant flow_group_id
        involves_ngo = bool(set(cyc) & ngo_ids)
        edge_fgs = [
            g_flow[u][v].get("flow_group_id", "")
            for u, v in zip(cyc, cyc[1:] + [cyc[0]])
        ]
        involves_grant = any("NGO" in fg.upper() or "GRANT" in fg.upper() or "IATI" in fg.upper() for fg in edge_fgs)
        if not (involves_ngo or involves_grant):
            continue

        cycle_entities.update(cyc)
        cyc_names = [entity_lookup.get(e, {}).get("name", e) for e in cyc]
        total_cyc = sum(g_flow[u][v]["amount"] for u, v in zip(cyc, cyc[1:] + [cyc[0]]))
        findings.append(
            {
                "flow_group_id": ", ".join(sorted({fg for fg in edge_fgs if fg})) or "CYCLE",
                "entity": " -> ".join(cyc_names + [cyc_names[0]]),
                "committed_usd": 0.0,
                "disbursed_usd": round(total_cyc, 2),
                "expenditure_usd": 0.0,
                "lag_days": None,
                "overhead_ratio": None,
                "chain_abc_score": 0.88,
                "issue": "circular_ngo_funding_cycle",
            }
        )
        alerts.append(
            Alert(
                pattern_code="Q",
                hypothesis_id="H_NGO_CIRCULAR_FUNDING",
                title=f"Circular NGO/grant funding cycle ({len(cyc)} entities)",
                summary=(
                    f"Grant/transfer cycle detected: {' -> '.join(cyc_names + [cyc_names[0]])} "
                    f"(aggregate flow ${total_cyc:,.2f})."
                ),
                entity_ids=list(norm_cyc),
                evidence_tier=EvidenceTier.DOCUMENTED,
                score=0.88,
                p_value=0.01,
                legal_relevance="Circular grant round-tripping / diversion indicator (Domain Q).",
                caveats=["Sub-grant refunds or treasury pooling can create apparent return edges."],
            )
        )

    # 2. NGO overhead/admin ratio vs peers
    ngo_overhead_rows: list[dict] = []
    if ngo_ids:
        for ngo_id in sorted(ngo_ids):
            out_df = money_df[
                (money_df["source_entity_id"].astype(str) == ngo_id)
                & (money_df["status"].astype(str).isin(_DISBURSEMENT_STATUSES | _EXPENDITURE_STATUSES))
            ]
            if out_df.empty:
                continue
            total_out = float(out_df["amount_usd"].sum())
            if total_out <= 0:
                continue
            purposes = out_df["purpose"].fillna("").astype(str).str.lower()
            is_admin = purposes.apply(lambda p: any(t in p for t in _ADMIN_TERMS))
            admin_amt = float(out_df.loc[is_admin, "amount_usd"].sum())
            ratio = admin_amt / total_out
            ngo_overhead_rows.append(
                {
                    "ngo_id": ngo_id,
                    "ngo_name": entity_lookup.get(ngo_id, {}).get("name", ngo_id),
                    "admin_usd": admin_amt,
                    "total_out_usd": total_out,
                    "overhead_ratio": ratio,
                }
            )
        if ngo_overhead_rows:
            ratios = [r["overhead_ratio"] for r in ngo_overhead_rows]
            peer_median = float(np.median(ratios)) if len(ratios) >= 2 else 0.15
            for r in ngo_overhead_rows:
                if r["overhead_ratio"] > 0.30 and (len(ratios) == 1 or r["overhead_ratio"] > peer_median * 1.5):
                    findings.append(
                        {
                            "flow_group_id": "OVERHEAD",
                            "entity": r["ngo_name"],
                            "committed_usd": 0.0,
                            "disbursed_usd": round(r["total_out_usd"], 2),
                            "expenditure_usd": round(r["total_out_usd"] - r["admin_usd"], 2),
                            "lag_days": None,
                            "overhead_ratio": round(r["overhead_ratio"], 3),
                            "chain_abc_score": round(min(0.95, 0.55 + r["overhead_ratio"]), 3),
                            "issue": f"excessive_overhead_ratio({r['overhead_ratio'] * 100:.1f}%_vs_peer_{peer_median * 100:.1f}%)",
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="Q",
                            hypothesis_id="H_NGO_OVERHEAD_OUTLIER",
                            title=f"Excessive NGO overhead ratio ({r['overhead_ratio'] * 100:.1f}%): {r['ngo_name']}",
                            summary=(
                                f"{r['ngo_name']} spent ${r['admin_usd']:,.2f} of ${r['total_out_usd']:,.2f} "
                                f"({r['overhead_ratio'] * 100:.1f}%) on admin/overhead vs peer median "
                                f"{peer_median * 100:.1f}%."
                            ),
                            entity_ids=[r["ngo_id"]],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            score=min(0.90, round(0.55 + r["overhead_ratio"] * 0.7, 4)),
                            p_value=0.025,
                            legal_relevance="IATI / charity-watchdog administrative diversion indicator (Domain Q).",
                            caveats=["Startup or capacity-building grants may carry higher initial overhead."],
                        )
                    )

    # 3. IATI commitment -> disbursement -> expenditure traceability, lag, & combined A+B+C score
    fg_df = money_df[money_df["flow_group_id"].notna() & (money_df["flow_group_id"].astype(str).str.strip() != "")]
    for fg_id, grp in fg_df.groupby("flow_group_id"):
        statuses = grp["status"].astype(str).str.lower()
        purposes = grp["purpose"].fillna("").astype(str).str.lower()

        is_commit = statuses.isin(_COMMITMENT_STATUSES)
        is_exp = statuses.isin(_EXPENDITURE_STATUSES) | purposes.apply(lambda p: any(t in p for t in _SPEND_TERMS))
        is_disb = statuses.isin(_DISBURSEMENT_STATUSES) & ~is_exp

        commit_amt = float(grp.loc[is_commit, "amount_usd"].sum())
        disb_amt = float(grp.loc[is_disb, "amount_usd"].sum())
        exp_amt = float(grp.loc[is_exp, "amount_usd"].sum())

        # Skip top-level USAspending obligation rows that lack sub-award disbursement/expenditure feeds
        src_ids = grp["source_id"].fillna("").astype(str)
        is_usaspend_only = (len(src_ids) > 0) and src_ids.str.startswith("OSINT_USASPEND_").all()
        if is_usaspend_only and disb_amt == 0 and exp_amt == 0:
            continue

        # Only run grant traceability on flows that have a commitment or expenditure stage or NGO participant
        participants = set(grp["source_entity_id"].astype(str)) | set(grp["target_entity_id"].astype(str))
        if commit_amt == 0 and exp_amt == 0 and not (participants & ngo_ids):
            continue

        commit_dates = [d for d in (_parse_date(v) for v in grp.loc[is_commit, "event_date"]) if d is not None]
        disb_dates = [d for d in (_parse_date(v) for v in grp.loc[is_disb, "event_date"]) if d is not None]
        exp_dates = [d for d in (_parse_date(v) for v in grp.loc[is_exp, "event_date"]) if d is not None]

        anchor_dates = commit_dates or disb_dates
        lag_days: int | None = None
        if anchor_dates and exp_dates:
            lag_days = (min(exp_dates) - min(anchor_dates)).days

        issues: list[str] = []
        a_score = 0.0  # Traceability / pass-through gap
        b_score = 0.0  # Control / circularity
        c_score = 0.0  # Stage divergence / lag

        if commit_amt > 0 and disb_amt == 0 and exp_amt == 0:
            issues.append("unspent_commitment(0_disbursed)")
            a_score = 0.75
        if disb_amt > 0 and exp_amt == 0 and commit_amt > 0:
            issues.append("disbursed_without_verified_expenditure")
            a_score = max(a_score, 0.70)
        if commit_amt > 0 and disb_amt > commit_amt * 1.10:
            issues.append(f"over_disbursement({disb_amt / commit_amt:.2f}x_of_commitment)")
            c_score = max(c_score, 0.80)
        if lag_days is not None and lag_days > 180:
            issues.append(f"excessive_grant_to_spend_lag({lag_days}d)")
            c_score = max(c_score, min(0.90, 0.55 + lag_days / 600.0))
        elif lag_days is not None and lag_days < 0:
            issues.append(f"expenditure_before_commitment({lag_days}d)")
            c_score = max(c_score, 0.80)

        if participants & cycle_entities:
            b_score = max(b_score, 0.85)
        if participants & controlled_entities:
            b_score = max(b_score, 0.60)

        chain_abc = round(min(1.0, 0.40 * a_score + 0.30 * b_score + 0.30 * c_score), 3)
        if issues:
            p_names = [entity_lookup.get(e, {}).get("name", e) for e in sorted(participants)[:3]]
            findings.append(
                {
                    "flow_group_id": str(fg_id),
                    "entity": ", ".join(p_names),
                    "committed_usd": round(commit_amt, 2),
                    "disbursed_usd": round(disb_amt, 2),
                    "expenditure_usd": round(exp_amt, 2),
                    "lag_days": lag_days,
                    "overhead_ratio": None,
                    "chain_abc_score": chain_abc,
                    "issue": "; ".join(issues),
                }
            )
            alerts.append(
                Alert(
                    pattern_code="Q",
                    hypothesis_id="H_NGO_TRACEABILITY",
                    title=f"NGO grant traceability/lag anomaly: {fg_id}",
                    summary=(
                        f"Flow {fg_id} ({', '.join(p_names)}): committed=${commit_amt:,.0f}, "
                        f"disbursed=${disb_amt:,.0f}, expenditure=${exp_amt:,.0f}, "
                        f"lag={lag_days if lag_days is not None else 'N/A'}d, A+B+C={chain_abc:.2f} "
                        f"[{', '.join(issues)}]."
                    ),
                    entity_ids=sorted(participants),
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                    score=max(0.65, round(max(a_score, c_score, chain_abc), 4)),
                    p_value=0.02,
                    legal_relevance="IATI grant commitment-to-expenditure traceability & lag indicator (Domain Q).",
                    caveats=["Multi-year grants or delayed IATI reporting can cause apparent unspent balances."],
                )
            )

    return alerts, pd.DataFrame(findings)
