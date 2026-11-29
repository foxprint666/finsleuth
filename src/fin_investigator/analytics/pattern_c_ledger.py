"""Pattern C: Stage-aware money ledger and interval bound reconciliation."""

from __future__ import annotations

import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup

STAGE_ORDER = [
    "pledged",
    "budgeted",
    "contracted_ceiling",
    "committed",
    "invoiced",
    "paid",
    "received",
    "delivered_verified",
]


def analyze_stage_aware_ledger(
    entities_df: pd.DataFrame,
    money_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Compute stage funnels and min/max interval bounds without summing across statuses."""
    if money_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    df = money_df.copy()
    df["cluster_key"] = df.apply(
        lambda r: str(r["flow_group_id"])
        if pd.notna(r.get("flow_group_id")) and str(r.get("flow_group_id")).strip()
        else f"{r['source_entity_id']}->{r['target_entity_id']}:{r.get('purpose') or 'general'}",
        axis=1,
    )

    # Deduplicate records linked via overlaps_with
    alerts: list[Alert] = []
    funnel_rows: list[dict] = []

    for cluster_key, grp in df.groupby("cluster_key"):
        # Exclude child records that explicitly declare overlaps_with another record in same group
        non_overlapping = grp[grp["overlaps_with"].isna() | (grp["overlaps_with"] == "")]
        if non_overlapping.empty:
            non_overlapping = grp

        stage_totals: dict[str, float] = {}
        for st in STAGE_ORDER:
            sub = non_overlapping[non_overlapping["status"] == st]
            stage_totals[st] = float(sub["amount_usd"].sum()) if not sub.empty else 0.0

        naive_total = float(grp["amount_usd"].sum())

        # Lower bound: paid/received/delivered records backed by >=2 distinct sources (or delivered_verified)
        paid_sub = non_overlapping[non_overlapping["status"].isin(["paid", "received"])]
        distinct_paid_sources = paid_sub["source_id"].nunique() if not paid_sub.empty else 0
        lower_bound = (
            stage_totals["delivered_verified"]
            if stage_totals["delivered_verified"] > 0
            else (stage_totals["paid"] if distinct_paid_sources >= 2 else 0.0)
        )

        # Upper bound: max of actual paid/received/invoiced (respecting ceiling if ceiling > 0)
        actual_candidates = [
            stage_totals["paid"],
            stage_totals["received"],
            stage_totals["invoiced"],
            stage_totals["committed"],
        ]
        upper_bound = max(actual_candidates)
        if upper_bound == 0.0:
            upper_bound = max(stage_totals["contracted_ceiling"], stage_totals["pledged"])

        overstatement_ratio = (naive_total / upper_bound) if upper_bound > 0 else 1.0
        paid_amt = stage_totals["paid"]
        delivered_amt = stage_totals["delivered_verified"]
        ceiling_amt = stage_totals["contracted_ceiling"]

        src_id = str(grp.iloc[0]["source_entity_id"])
        dst_id = str(grp.iloc[0]["target_entity_id"])
        src_name = entity_lookup.get(src_id, {}).get("name", src_id)
        dst_name = entity_lookup.get(dst_id, {}).get("name", dst_id)

        funnel_rows.append(
            {
                "flow_group": cluster_key,
                "source_name": src_name,
                "target_name": dst_name,
                "pledged_usd": round(stage_totals["pledged"], 2),
                "contracted_ceiling_usd": round(ceiling_amt, 2),
                "committed_usd": round(stage_totals["committed"], 2),
                "invoiced_usd": round(stage_totals["invoiced"], 2),
                "paid_usd": round(paid_amt, 2),
                "delivered_verified_usd": round(delivered_amt, 2),
                "lower_bound_usd": round(lower_bound, 2),
                "upper_bound_usd": round(upper_bound, 2),
                "naive_sum_usd": round(naive_total, 2),
                "overstatement_ratio": round(overstatement_ratio, 2),
            }
        )

        # Flag 1: Stage-summation overstatement
        if overstatement_ratio >= 1.8 and naive_total > 10_000:
            alerts.append(
                Alert(
                    pattern_code="C",
                    hypothesis_id="H_PATTERN_C_OVERSTATE",
                    title=f"Stage-summation overstatement risk ({overstatement_ratio:.1f}x): {cluster_key}",
                    summary=(
                        f"Naive sum across statuses is ${naive_total:,.2f}, whereas plausible "
                        f"expenditure interval is [${lower_bound:,.2f}, ${upper_bound:,.2f}]."
                    ),
                    entity_ids=[src_id, dst_id],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                    score=min(1.0, 0.4 + 0.15 * overstatement_ratio),
                    p_value=0.02,
                    legal_relevance="Prevents double-counting pledges, ceilings, and payments as separate cash movements.",
                    caveats=["Multi-year ceilings and tranches may legitimately exceed single-period disbursements."],
                )
            )

        # Flag 2: Paid exceeds contracted ceiling OR large paid-vs-delivered gap
        if ceiling_amt > 0 and paid_amt > ceiling_amt * 1.05:
            alerts.append(
                Alert(
                    pattern_code="C",
                    hypothesis_id="H_PATTERN_C_CEILING",
                    title=f"Payments exceed contracted ceiling: {src_name} -> {dst_name}",
                    summary=(
                        f"Paid ${paid_amt:,.2f} exceeds contracted ceiling ${ceiling_amt:,.2f} "
                        f"for flow {cluster_key}."
                    ),
                    entity_ids=[src_id, dst_id],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                    score=0.85,
                    p_value=0.01,
                    legal_relevance="Potential unauthorized expenditure or contract modification gap.",
                    caveats=["Check for unrecorded contract amendments or FX rate differences."],
                )
            )
        elif paid_amt > 50_000 and delivered_amt == 0 and "delivered_verified" in df["status"].values:
            alerts.append(
                Alert(
                    pattern_code="C",
                    hypothesis_id="H_PATTERN_C_DELIVERY_GAP",
                    title=f"Unverified delivery for paid flow: {src_name} -> {dst_name}",
                    summary=(
                        f"Paid ${paid_amt:,.2f} has $0.00 in verified delivery records "
                        f"for flow {cluster_key}."
                    ),
                    entity_ids=[src_id, dst_id],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                    score=0.72,
                    p_value=0.04,
                    legal_relevance="Financial-to-physical reconciliation gap; verify goods/services receipt.",
                    caveats=["Delivery records may reside in an uningested logistics system."],
                )
            )

    funnel_df = pd.DataFrame(funnel_rows)
    return alerts, funnel_df
