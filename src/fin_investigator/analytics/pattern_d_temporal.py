"""Pattern D: Temporal coordination & delta-windowed motif detection with circular-shift null."""

from __future__ import annotations

from datetime import date

import pandas as pd

from fin_investigator.analytics.null_models import circular_time_shift_null
from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe


def detect_temporal_coordination(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    money_df: pd.DataFrame,
    window_days: int = 15,
    permutations: int = 200,
    seed: int = 42,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect repeated anchor->award/payment temporal motifs on linked entities vs circular-shift null."""
    if relationships_df.empty and money_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)

    # Collect anchor events: (src, dst, date, id)
    anchors: list[tuple[str, str, date, str]] = []
    # Collect follow-up events: (src, dst, date, id)
    follows: list[tuple[str, str, date, str]] = []

    if not relationships_df.empty:
        for _, r in relationships_df.iterrows():
            dt = parse_date_safe(r.get("knowable_date") or r.get("event_date"))
            if dt is None:
                continue
            rt = str(r["rel_type"])
            s_id, t_id = str(r["source_entity_id"]), str(r["target_entity_id"])
            if rt in ("donation", "policy_event"):
                anchors.append((s_id, t_id, dt, str(r["rel_id"])))
            elif rt in ("contract", "payment"):
                follows.append((s_id, t_id, dt, str(r["rel_id"])))

    if not money_df.empty:
        for _, m in money_df.iterrows():
            dt = parse_date_safe(m.get("knowable_date") or m.get("event_date"))
            if dt is None:
                continue
            if str(m["status"]) in ("committed", "paid"):
                follows.append(
                    (str(m["source_entity_id"]), str(m["target_entity_id"]), dt, str(m["record_id"]))
                )

    if not anchors or not follows:
        return [], pd.DataFrame()

    all_dates = [d for _, _, d, _ in anchors] + [d for _, _, d, _ in follows]
    min_date = min(all_dates)
    max_date = max(all_dates)
    span_days = max(1, (max_date - min_date).days + 1)

    # Match linked motifs: anchor target == follow source, or anchor source == follow target
    motif_matches: list[dict] = []
    linked_anchor_days: list[int] = []
    linked_follow_days: list[int] = []
    involved_entities: set[str] = set()

    for a_src, a_dst, a_dt, a_id in anchors:
        for f_src, f_dst, f_dt, f_id in follows:
            if not (a_dst == f_src or a_src == f_dst or a_src == f_src):
                continue
            linked_anchor_days.append((a_dt - min_date).days)
            linked_follow_days.append((f_dt - min_date).days)
            delta = (f_dt - a_dt).days
            if 0 <= delta <= window_days:
                involved_entities.update([a_src, a_dst, f_src, f_dst])
                motif_matches.append(
                    {
                        "anchor_entity": entity_lookup.get(a_src, {}).get("name", a_src),
                        "bridge_entity": entity_lookup.get(a_dst, {}).get("name", a_dst),
                        "follow_entity": entity_lookup.get(f_dst, {}).get("name", f_dst),
                        "anchor_date": a_dt.isoformat(),
                        "follow_date": f_dt.isoformat(),
                        "delta_days": delta,
                        "anchor_id": a_id,
                        "follow_id": f_id,
                    }
                )

    observed_count = float(len(motif_matches))
    # Deduplicated day lists for circular-shift null on the linked streams
    a_days_unique = [(d - min_date).days for _, _, d, _ in anchors]
    f_days_unique = [
        (d - min_date).days
        for f_src, f_dst, d, _ in follows
        if any(a_dst == f_src or a_src == f_dst or a_src == f_src for a_src, a_dst, _, _ in anchors)
    ]

    null_run = circular_time_shift_null(
        observed_count=observed_count,
        anchor_days=a_days_unique,
        follow_days=f_days_unique,
        span_days=span_days,
        window_days=window_days,
        iterations=permutations,
        seed=seed,
    )

    alerts: list[Alert] = []
    if observed_count >= 3 and null_run.p_value <= 0.10:
        alerts.append(
            Alert(
                pattern_code="D",
                hypothesis_id="H_PATTERN_D_TEMPORAL",
                title=f"Temporal clustering of linked anchor and award/payment events ({int(observed_count)} motifs)",
                summary=(
                    f"Observed {int(observed_count)} linked anchor->follow-up motifs within {window_days} days "
                    f"vs circular-shift null mean={null_run.null_mean:.2f} (p={null_run.p_value:.4f}, "
                    f"pct={null_run.percentile:.1f}%)."
                ),
                entity_ids=sorted(involved_entities)[:10],
                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                score=min(1.0, round(1.0 - null_run.p_value, 4)),
                p_value=null_run.p_value,
                null_model=null_run,
                legal_relevance="Temporal coordination indicator; assess against reporting lags and peer baselines.",
                caveats=[
                    "Temporal correlation does not establish causation or quid pro quo.",
                    "Seasonal budget cycles can induce shared timing across unrelated streams.",
                ],
            )
        )

    return alerts, pd.DataFrame(motif_matches)
