"""Pattern A: Intermediary effect detector with rewiring null model and counterfactual test."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from fin_investigator.analytics.null_models import degree_preserving_rewire_betweenness
from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup


def detect_intermediaries(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    money_df: pd.DataFrame,
    rewiring_iterations: int = 80,
    seed: int = 42,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect structural and financial intermediaries against a degree-preserving null."""
    if entities_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    g_dir = nx.DiGraph()
    g_undir = nx.Graph()
    g_fin = nx.Graph()
    g_con = nx.Graph()
    g_cnt = nx.Graph()

    for eid, info in entity_lookup.items():
        g_dir.add_node(eid, **info)
        g_undir.add_node(eid, **info)
        g_fin.add_node(eid)
        g_con.add_node(eid)
        g_cnt.add_node(eid)

    edge_sources: dict[str, set[str]] = {eid: set() for eid in entity_lookup}
    edge_ids_by_node: dict[str, list[str]] = {eid: [] for eid in entity_lookup}

    if not relationships_df.empty:
        for _, r in relationships_df.iterrows():
            u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
            if u == v:
                continue
            rt = str(r["rel_type"]).lower()
            g_dir.add_edge(u, v, rel_type=r["rel_type"], source_id=r["source_id"])
            g_undir.add_edge(u, v)
            if rt == "payment":
                g_fin.add_edge(u, v)
            elif rt in {"contract", "subcontract", "ownership", "directorship", "client_agency"}:
                g_con.add_edge(u, v)
            elif rt in {"publishing", "delivery", "shipment"}:
                g_cnt.add_edge(u, v)
            for node in (u, v):
                edge_sources.setdefault(node, set()).add(str(r["source_id"]))
                edge_ids_by_node.setdefault(node, []).append(str(r["rel_id"]))

    inflow: dict[str, float] = {eid: 0.0 for eid in entity_lookup}
    outflow: dict[str, float] = {eid: 0.0 for eid in entity_lookup}
    if not money_df.empty:
        paid_df = money_df[money_df["status"].isin(["paid", "received", "delivered_verified"])]
        for _, m in paid_df.iterrows():
            u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
            amt = float(m["amount_usd"])
            if u != v:
                g_dir.add_edge(u, v, rel_type="money", source_id=m["source_id"])
                g_undir.add_edge(u, v)
                g_fin.add_edge(u, v)
                outflow[u] = outflow.get(u, 0.0) + amt
                inflow[v] = inflow.get(v, 0.0) + amt
                for node in (u, v):
                    edge_sources.setdefault(node, set()).add(str(m["source_id"]))

    if g_undir.number_of_edges() == 0:
        return [], pd.DataFrame()

    bc_undir = nx.betweenness_centrality(g_undir, normalized=True)
    bc_dir = nx.betweenness_centrality(g_dir, normalized=True)
    bc_financial = (
        nx.betweenness_centrality(g_fin, normalized=True)
        if g_fin.number_of_edges() > 0
        else {}
    )
    bc_contractual = (
        nx.betweenness_centrality(g_con, normalized=True)
        if g_con.number_of_edges() > 0
        else {}
    )
    bc_content = (
        nx.betweenness_centrality(g_cnt, normalized=True)
        if g_cnt.number_of_edges() > 0
        else {}
    )
    constraint = nx.constraint(g_undir)
    base_components = nx.number_connected_components(g_undir)

    # Candidate nodes: degree >= 3 and not whitelisted expected_intermediary
    candidates = [
        n
        for n in g_undir.nodes()
        if g_undir.degree(n) >= 3
        and not bool(entity_lookup.get(n, {}).get("expected_intermediary", False))
    ]

    null_runs = degree_preserving_rewire_betweenness(
        g_undir,
        bc_undir,
        candidates,
        iterations=rewiring_iterations,
        seed=seed,
    )

    rows = []
    alerts: list[Alert] = []
    for n in g_undir.nodes():
        deg = g_undir.degree(n)
        inf = inflow.get(n, 0.0)
        outf = outflow.get(n, 0.0)
        pass_through = (min(inf, outf) / max(inf, outf)) if max(inf, outf) > 0 else 0.0
        distinct_sources = len(edge_sources.get(n, set()))

        g_minus = g_undir.copy()
        g_minus.remove_node(n)
        comp_delta = nx.number_connected_components(g_minus) - base_components

        c_val = constraint.get(n, 1.0)
        if pd.isna(c_val):
            c_val = 1.0

        null_run = null_runs.get(n)
        rows.append(
            {
                "entity_id": n,
                "name": entity_lookup.get(n, {}).get("name", n),
                "expected_intermediary": bool(
                    entity_lookup.get(n, {}).get("expected_intermediary", False)
                ),
                "degree": deg,
                "betweenness_undir": round(bc_undir.get(n, 0.0), 4),
                "betweenness_dir": round(bc_dir.get(n, 0.0), 4),
                "bc_financial": round(bc_financial.get(n, 0.0), 4),
                "bc_contractual": round(bc_contractual.get(n, 0.0), 4),
                "bc_content": round(bc_content.get(n, 0.0), 4),
                "burt_constraint": round(float(c_val), 4),
                "inflow_usd": round(inf, 2),
                "outflow_usd": round(outf, 2),
                "pass_through_ratio": round(pass_through, 4),
                "distinct_sources": distinct_sources,
                "component_split_delta": comp_delta,
                "null_percentile": null_run.percentile if null_run else None,
                "p_value": null_run.p_value if null_run else None,
            }
        )

        # Flag if bridges components OR high pass-through with multi-source backing & low constraint
        is_bridge = comp_delta >= 1 and bc_undir.get(n, 0.0) > 0.05
        is_passthrough_hub = pass_through >= 0.65 and inf > 0 and distinct_sources >= 2
        if n in candidates and (is_bridge or is_passthrough_hub):
            tier = (
                EvidenceTier.CORROBORATED
                if distinct_sources >= 2
                else EvidenceTier.CIRCUMSTANTIAL
            )
            score = min(
                1.0,
                round(
                    0.4 * min(1.0, bc_undir.get(n, 0.0) * 3.0)
                    + 0.35 * pass_through
                    + 0.25 * min(1.0, comp_delta / 2.0),
                    4,
                ),
            )
            alerts.append(
                Alert(
                    pattern_code="A",
                    hypothesis_id="H_PATTERN_A",
                    title=f"Intermediary hub indicator: {entity_lookup.get(n, {}).get('name', n)}",
                    summary=(
                        f"Degree={deg}, betweenness={bc_undir.get(n, 0.0):.3f} "
                        f"(rewiring null pct={null_run.percentile if null_run else 'n/a'}%), "
                        f"pass-through={pass_through:.2f}, removing node splits graph by +{comp_delta} component(s), "
                        f"backed by {distinct_sources} distinct source(s)."
                    ),
                    entity_ids=[n],
                    evidence_tier=tier,
                    source_ids=sorted(edge_sources.get(n, set())),
                    score=score,
                    p_value=null_run.p_value if null_run else None,
                    null_model=null_run,
                    counterfactual_edges=edge_ids_by_node.get(n, [])[:10],
                    legal_relevance="Potential layering or undisclosed intermediary; assess against service deliverables.",
                    caveats=[
                        "Centrality alone does not establish improper intent.",
                        "Compare against filing-detail asymmetry across contractors.",
                    ],
                )
            )

    metrics_df = pd.DataFrame(rows).sort_values("betweenness_undir", ascending=False)
    return alerts, metrics_df
