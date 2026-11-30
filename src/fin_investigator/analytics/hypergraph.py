"""CM-THF: Temporal hypergraph motif detection with bipartite centrality and permutation null."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from uuid import uuid4

import networkx as nx
import numpy as np
import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier, Hyperedge, NullModelRun
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("", "nan", "none", "null") else s


def _build_claim_hyperedges(
    claims_df: pd.DataFrame,
    modality: str,
    motif_type: str,
) -> list[tuple[Hyperedge, list[str], int, int]]:
    """Group CrossModalClaim rows by shared attribute key for a given modality.

    Returns list of (Hyperedge, source_doc_ids, n_observations, n_distinct_keys).
    """
    if claims_df.empty or "modality" not in claims_df.columns:
        return []

    sub = claims_df[claims_df["modality"].astype(str) == modality]
    if sub.empty:
        return []

    groups: dict[str, set[str]] = defaultdict(set)
    group_sources: dict[str, set[str]] = defaultdict(set)
    group_dates: dict[str, list[date]] = defaultdict(list)

    for _, row in sub.iterrows():
        eid = _clean_str(row.get("entity_id"))
        if not eid:
            continue
        excerpt = _clean_str(row.get("text_excerpt"))
        metric = _clean_str(row.get("claim_metric"))
        cval = row.get("claim_value")
        if excerpt:
            key = excerpt
        elif cval is not None and not (isinstance(cval, float) and pd.isna(cval)):
            key = f"{metric}={cval}" if metric else str(cval)
        else:
            continue

        groups[key].add(eid)
        src = _clean_str(row.get("source_doc_id")) or "manual"
        group_sources[key].add(src)
        for col in ("period_start", "period_end"):
            dt = parse_date_safe(row.get(col))
            if dt is not None:
                group_dates[key].append(dt)

    n_obs = len(sub)
    n_keys = len(groups)
    results: list[tuple[Hyperedge, list[str], int, int]] = []
    for key, eids in sorted(groups.items()):
        if len(eids) < 2:
            continue
        dates = group_dates.get(key, [])
        w_start = min(dates) if dates else None
        w_end = max(dates) if dates else None
        srcs = sorted(group_sources[key])
        he = Hyperedge(
            hyperedge_id=f"he_{uuid4().hex[:12]}",
            motif_type=motif_type,
            member_entity_ids=sorted(eids),
            shared_attribute_key=key,
            window_start=w_start,
            window_end=w_end,
            order_k=len(eids),
            null_p_value=1.0,
            source_doc_id=srcs[0] if srcs else "manual",
        )
        results.append((he, srcs, n_obs, n_keys))
    return results


def _build_sync_incorporation_hyperedges(
    entities_df: pd.DataFrame,
    window_days: int = 14,
) -> tuple[list[tuple[Hyperedge, list[str], int, int]], int]:
    """Detect entities incorporated within a 14-day window sharing jurisdiction or address."""
    if entities_df.empty or "incorporation_date" not in entities_df.columns:
        return [], 1

    records: list[tuple[str, date, str, str, str]] = []
    for _, row in entities_df.iterrows():
        eid = _clean_str(row.get("entity_id"))
        dt = parse_date_safe(row.get("incorporation_date"))
        if not eid or dt is None:
            continue
        jur = _clean_str(row.get("jurisdiction"))
        addr = _clean_str(row.get("address"))
        src = _clean_str(row.get("source_id")) or "manual"
        records.append((eid, dt, jur, addr, src))

    if len(records) < 2:
        return [], 1

    all_dates = [r[1] for r in records]
    span_days = max(1, (max(all_dates) - min(all_dates)).days + 1)

    buckets: dict[str, list[tuple[str, date, str]]] = defaultdict(list)
    for eid, dt, jur, addr, src in records:
        if jur:
            buckets[f"jurisdiction:{jur}"].append((eid, dt, src))
        if addr:
            buckets[f"address:{addr}"].append((eid, dt, src))

    results: list[tuple[Hyperedge, list[str], int, int]] = []
    seen_entity_sets: set[tuple[str, ...]] = set()

    for attr_key, items in sorted(buckets.items()):
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: (x[1], x[0]))
        i = 0
        while i < len(items_sorted):
            start_dt = items_sorted[i][1]
            j = i
            while j + 1 < len(items_sorted) and (items_sorted[j + 1][1] - start_dt).days <= window_days:
                j += 1
            cluster = items_sorted[i : j + 1]
            unique_eids = tuple(sorted({c[0] for c in cluster}))
            if len(unique_eids) >= 2 and unique_eids not in seen_entity_sets:
                seen_entity_sets.add(unique_eids)
                srcs = sorted({c[2] for c in cluster})
                he = Hyperedge(
                    hyperedge_id=f"he_{uuid4().hex[:12]}",
                    motif_type="SYNC_INCORPORATION_BURST",
                    member_entity_ids=list(unique_eids),
                    shared_attribute_key=attr_key,
                    window_start=cluster[0][1],
                    window_end=cluster[-1][1],
                    order_k=len(unique_eids),
                    null_p_value=1.0,
                    source_doc_id=srcs[0] if srcs else "manual",
                )
                results.append((he, srcs, len(items_sorted), len(buckets)))
                i = j + 1
            else:
                i += 1

    return results, span_days


def _build_shared_agent_hyperedges(
    entities_df: pd.DataFrame,
) -> list[tuple[Hyperedge, list[str], int, int]]:
    """Detect entities sharing non-empty address, phone, or bank_account."""
    if entities_df.empty:
        return []

    results: list[tuple[Hyperedge, list[str], int, int]] = []
    for col in ("address", "phone", "bank_account"):
        if col not in entities_df.columns:
            continue
        groups: dict[str, set[str]] = defaultdict(set)
        group_sources: dict[str, set[str]] = defaultdict(set)
        n_obs = 0
        for _, row in entities_df.iterrows():
            eid = _clean_str(row.get("entity_id"))
            val = _clean_str(row.get(col))
            if not eid or not val:
                continue
            n_obs += 1
            groups[val].add(eid)
            src = _clean_str(row.get("source_id")) or "manual"
            group_sources[val].add(src)

        n_keys = len(groups)
        for val, eids in sorted(groups.items()):
            if len(eids) < 2:
                continue
            srcs = sorted(group_sources[val])
            he = Hyperedge(
                hyperedge_id=f"he_{uuid4().hex[:12]}",
                motif_type="SHARED_AGENT_CLUSTER",
                member_entity_ids=sorted(eids),
                shared_attribute_key=f"{col}:{val}",
                window_start=None,
                window_end=None,
                order_k=len(eids),
                null_p_value=1.0,
                source_doc_id=srcs[0] if srcs else "manual",
            )
            results.append((he, srcs, n_obs, n_keys))

    return results


def _permutation_null_for_hyperedge(
    he: Hyperedge,
    n_pool: int,
    n_obs: int,
    n_keys: int,
    span_days: int,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Run configuration-model / permutation null for a hyperedge.

    Returns (p_value, null_mean, null_std).
    """
    if permutations <= 0:
        return 1.0, float(he.order_k), 0.0

    null_max_k = np.zeros(permutations, dtype=float)
    if he.motif_type == "SYNC_INCORPORATION_BURST":
        m = max(he.order_k, n_obs)
        effective_span = max(span_days, 30)
        for idx in range(permutations):
            days = np.sort(rng.integers(0, effective_span, size=m))
            # Two-pointer 14-day window max count
            left = 0
            best = 1
            for right in range(m):
                while days[right] - days[left] > 14:
                    left += 1
                best = max(best, right - left + 1)
            null_max_k[idx] = float(best)
    else:
        m = max(he.order_k, n_obs)
        # Ensure bucket count reflects realistic attribute diversity across entity pool
        buckets = max(n_keys, n_pool, 4)
        for idx in range(permutations):
            assignments = rng.integers(0, buckets, size=m)
            _, counts = np.unique(assignments, return_counts=True)
            null_max_k[idx] = float(counts.max()) if len(counts) > 0 else 1.0

    p_val = float((1.0 + np.sum(null_max_k >= he.order_k)) / (1.0 + permutations))
    return round(p_val, 6), round(float(np.mean(null_max_k)), 4), round(float(np.std(null_max_k)), 4)


def detect_temporal_hypergraph(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    claims_df: pd.DataFrame,
    trade_df: pd.DataFrame | None = None,
    permutations: int = 100,
    seed: int = 42,
) -> tuple[list[Alert], list[Hyperedge], pd.DataFrame]:
    """Detect higher-order temporal/attribute hyperedges and test against permutation null."""
    entity_lookup = build_entity_lookup(entities_df)

    raw_hyperedges: list[tuple[Hyperedge, list[str], int, int]] = []
    raw_hyperedges.extend(_build_claim_hyperedges(claims_df, "SSL_INFRA", "SHARED_SSL_TEMPLATE"))
    raw_hyperedges.extend(_build_claim_hyperedges(claims_df, "DOC_METADATA", "CO_AUTHORED_DOC"))
    sync_edges, span_days = _build_sync_incorporation_hyperedges(entities_df, window_days=14)
    raw_hyperedges.extend(sync_edges)
    raw_hyperedges.extend(_build_shared_agent_hyperedges(entities_df))

    if not raw_hyperedges:
        return [], [], pd.DataFrame()

    # Build bipartite incidence graph: ("E", entity_id) <-> ("H", hyperedge_id)
    bipartite = nx.Graph()
    for he, _, _, _ in raw_hyperedges:
        h_node = ("H", he.hyperedge_id)
        bipartite.add_node(h_node, bipartite=1)
        for eid in he.member_entity_ids:
            e_node = ("E", eid)
            bipartite.add_node(e_node, bipartite=0)
            bipartite.add_edge(e_node, h_node)

    # Optionally include relationship/trade context nodes for entity pool size
    pool_entities: set[str] = set(entity_lookup.keys())
    if not relationships_df.empty:
        for col in ("source_entity_id", "target_entity_id"):
            if col in relationships_df.columns:
                pool_entities.update(
                    _clean_str(v) for v in relationships_df[col].tolist() if _clean_str(v)
                )
    if trade_df is not None and not trade_df.empty:
        for col in ("buyer_entity_id", "supplier_entity_id"):
            if col in trade_df.columns:
                pool_entities.update(
                    _clean_str(v) for v in trade_df[col].tolist() if _clean_str(v)
                )
    n_pool = max(len(pool_entities), 10)

    deg_centrality = nx.degree_centrality(bipartite) if bipartite.number_of_nodes() > 1 else {}
    bet_centrality = (
        nx.betweenness_centrality(bipartite, normalized=True)
        if bipartite.number_of_nodes() >= 3
        else deg_centrality
    )

    rng = np.random.default_rng(seed)
    hyperedges: list[Hyperedge] = []
    alerts: list[Alert] = []
    finding_rows: list[dict] = []

    for he, srcs, n_obs, n_keys in raw_hyperedges:
        p_val, null_mean, null_std = _permutation_null_for_hyperedge(
            he=he,
            n_pool=n_pool,
            n_obs=n_obs,
            n_keys=n_keys,
            span_days=span_days,
            permutations=permutations,
            rng=rng,
        )
        he.null_p_value = p_val
        hyperedges.append(he)

        member_deg = [deg_centrality.get(("E", eid), 0.0) for eid in he.member_entity_ids]
        member_bet = [bet_centrality.get(("E", eid), 0.0) for eid in he.member_entity_ids]
        h_deg = deg_centrality.get(("H", he.hyperedge_id), 0.0)
        bipartite_centrality = round(
            float(np.mean(member_deg) + 0.5 * np.mean(member_bet) + 0.5 * h_deg), 6
        )

        is_significant = p_val <= 0.10 or he.order_k >= 3
        member_names = [
            entity_lookup.get(eid, {}).get("name", eid) for eid in he.member_entity_ids
        ]

        finding_rows.append(
            {
                "hyperedge_id": he.hyperedge_id,
                "motif_type": he.motif_type,
                "shared_attribute_key": he.shared_attribute_key,
                "order_k": he.order_k,
                "member_entity_ids": ",".join(he.member_entity_ids),
                "member_names": ", ".join(member_names),
                "bipartite_centrality": bipartite_centrality,
                "null_p_value": p_val,
                "window_start": he.window_start.isoformat() if he.window_start else None,
                "window_end": he.window_end.isoformat() if he.window_end else None,
                "significant": is_significant,
            }
        )

        if is_significant:
            tier = (
                EvidenceTier.CIRCUMSTANTIAL
                if he.motif_type in ("SHARED_AGENT_CLUSTER", "SYNC_INCORPORATION_BURST")
                else EvidenceTier.SIMILARITY
            )
            score = min(1.0, round(0.40 + 0.12 * he.order_k + 0.25 * (1.0 - p_val), 4))
            null_run = NullModelRun(
                null_model_type="bipartite_configuration_permutation",
                iterations=permutations,
                seed=seed,
                observed_statistic=float(he.order_k),
                null_mean=null_mean,
                null_std=null_std,
                percentile=round((1.0 - p_val) * 100.0, 2),
                p_value=p_val,
                details={
                    "motif_type": he.motif_type,
                    "bipartite_centrality": bipartite_centrality,
                    "n_pool": n_pool,
                },
            )
            alerts.append(
                Alert(
                    pattern_code="T_HYPER",
                    hypothesis_id="H_CMTHF_HYPERGRAPH",
                    title=f"Hypergraph motif {he.motif_type} (order k={he.order_k})",
                    summary=(
                        f"{he.order_k} entities ({', '.join(member_names[:5])}"
                        f"{'...' if len(member_names) > 5 else ''}) share '{he.shared_attribute_key}' "
                        f"(bipartite_centrality={bipartite_centrality:.4f}, null_p={p_val:.4f})."
                    ),
                    entity_ids=he.member_entity_ids,
                    evidence_tier=tier,
                    source_ids=srcs or [he.source_doc_id],
                    score=score,
                    p_value=p_val,
                    null_model=null_run,
                    legal_relevance="Coordinated shell/infrastructure cluster indicator (CM-THF hypergraph).",
                    caveats=[
                        "Shared registered agents, templates, or incorporation windows can occur in legitimate corporate groups."
                    ],
                )
            )

    return alerts, hyperedges, pd.DataFrame(finding_rows)
