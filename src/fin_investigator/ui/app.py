"""Universal Financial OSINT & Forensic Investigation Workbench (Streamlit)."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import argparse
import json
import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fin_investigator.analytics.benford import analyze_ledger_forensics
from fin_investigator.analytics.financial_statements import compute_altman_z_score, compute_beneish_m_score
from fin_investigator.analytics.pattern_a_intermediary import detect_intermediaries
from fin_investigator.analytics.pattern_c_ledger import analyze_stage_aware_ledger
from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.analytics.procurement_ap import detect_procurement_risks
from fin_investigator.analytics.sanctions_media import screen_entities_against_watchlist
from fin_investigator.analytics.shapley import compute_entity_shapley_attribution
from fin_investigator.config import DEFAULT_DB_PATH
from fin_investigator.connectors.osint_live import fetch_opensanctions_match, run_osint_enrichment
from fin_investigator.connectors.universal_ingest import ingest_ftm_ijson, ingest_mapped_dataframe
from fin_investigator.models.schemas import ReviewStatus
from fin_investigator.reporting.evidence_pack import export_evidence_pack
from fin_investigator.store.db import ForensicStore
from fin_investigator.synthetic.generator import populate_synthetic_investigation
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe

st.set_page_config(page_title="FinInvestigator — Universal Financial OSINT", layout="wide")


def _parse_db_arg() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args, _ = parser.parse_known_args()
    return Path(args.db)


def _render_network_figure(entities_df: pd.DataFrame, rels_df: pd.DataFrame, focus_id: str | None = None) -> go.Figure:
    g = nx.DiGraph()
    name_map = {}
    type_map = {}
    for _, e in entities_df.iterrows():
        eid = str(e["entity_id"])
        name_map[eid] = str(e["name"])
        type_map[eid] = str(e["entity_type"])
        g.add_node(eid)

    for _, r in rels_df.iterrows():
        u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
        if u in g and v in g:
            g.add_edge(u, v, rel_type=str(r["rel_type"]))

    if focus_id and focus_id in g:
        nbrs = set(nx.ego_graph(g.to_undirected(), focus_id, radius=2).nodes())
        g = g.subgraph(nbrs).copy()

    if g.number_of_nodes() == 0:
        return go.Figure()

    pos = nx.spring_layout(g, seed=42, k=0.7)
    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, line=dict(width=1.2, color="#94a3b8"), hoverinfo="none", mode="lines"
    )

    node_x, node_y, node_text, colors = [], [], [], []
    for n in g.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{name_map.get(n, n)} ({type_map.get(n, '')}) | deg={g.degree(n)}")
        colors.append("#dc2626" if n == focus_id else "#2563eb")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[name_map.get(n, n)[:20] for n in g.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=14, color=colors, line=dict(width=1.5, color="#ffffff")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=460,
    )
    return fig


def _parse_json_list(val: object) -> list:
    if isinstance(val, list):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _safe_get_df(store: ForensicStore, table_name: str) -> pd.DataFrame:
    try:
        return store.get_df(table_name)
    except Exception:
        return pd.DataFrame()


def _empty_graph_figure(message: str, height: int = 420) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=13, color="#64748b"),
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=height,
    )
    return fig


def _render_directed_graph(
    g: nx.DiGraph,
    node_meta: dict[str, dict],
    edge_meta: list[dict],
    title: str,
    height: int = 480,
    directed_arrows: bool = True,
) -> go.Figure:
    """Render a directed NetworkX graph as an interactive Plotly figure with grouped traces and edge tooltips."""
    if g.number_of_nodes() == 0:
        return _empty_graph_figure(f"{title}: no nodes to display.", height=height)

    pos = nx.spring_layout(g, seed=42, k=0.85 if g.number_of_nodes() > 6 else 1.2)
    traces: list[go.Scatter] = []

    # Group edges by category for clean legend & color-coding
    edges_by_cat: dict[str, list[dict]] = defaultdict(list)
    for em in edge_meta:
        if em["u"] in pos and em["v"] in pos:
            edges_by_cat[em.get("category", "Edge")].append(em)

    annotations: list[dict] = []
    add_arrows = directed_arrows and len(edge_meta) <= 120

    for cat, items in edges_by_cat.items():
        ex, ey = [], []
        mx, my, mhover = [], [], []
        color = items[0].get("color", "#94a3b8")
        width = items[0].get("width", 1.5)
        dash = items[0].get("dash", "solid")
        for em in items:
            x0, y0 = pos[em["u"]]
            x1, y1 = pos[em["v"]]
            ex.extend([x0, x1, None])
            ey.extend([y0, y1, None])
            mx.append((x0 + x1) / 2.0)
            my.append((y0 + y1) / 2.0)
            mhover.append(em.get("hover", f"{em['u']} -> {em['v']}"))
            if add_arrows and em["u"] != em["v"]:
                annotations.append(
                    dict(
                        x=x1,
                        y=y1,
                        ax=x0,
                        ay=y0,
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1.0,
                        arrowwidth=max(1.0, width * 0.8),
                        arrowcolor=color,
                        opacity=0.65,
                    )
                )
        traces.append(
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                name=cat,
                line=dict(width=width, color=color, dash=dash),
                hoverinfo="none",
            )
        )
        traces.append(
            go.Scatter(
                x=mx,
                y=my,
                mode="markers",
                name=f"{cat} (details)",
                showlegend=False,
                marker=dict(size=8, color=color, opacity=0.0),
                hovertext=mhover,
                hoverinfo="text",
            )
        )

    # Group nodes by category
    nodes_by_cat: dict[str, list[str]] = defaultdict(list)
    for n in g.nodes():
        cat = node_meta.get(n, {}).get("category", "Node")
        nodes_by_cat[cat].append(n)

    for cat, nlist in nodes_by_cat.items():
        nx_vals, ny_vals, labels, hovers, sizes, colors, symbols = [], [], [], [], [], [], []
        for n in nlist:
            meta = node_meta.get(n, {})
            x, y = pos[n]
            nx_vals.append(x)
            ny_vals.append(y)
            labels.append(str(meta.get("label", n))[:22])
            hovers.append(str(meta.get("hover", n)))
            sizes.append(meta.get("size", 15))
            colors.append(meta.get("color", "#2563eb"))
            symbols.append(meta.get("symbol", "circle"))
        traces.append(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers+text",
                name=cat,
                text=labels,
                textposition="top center",
                textfont=dict(size=10),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=colors,
                    symbol=symbols,
                    line=dict(width=1.5, color="#ffffff"),
                ),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        annotations=annotations,
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=height,
    )
    return fig


def build_crypto_utxo_graph(crypto_df: pd.DataFrame) -> go.Figure:
    """Build an interactive Plotly UTXO directed sub-graph for Domain O (peel-chains, mixers, taint %)."""
    if crypto_df.empty:
        return _empty_graph_figure("No crypto transactions loaded for UTXO graph.")

    mixer_tags = {"mixer", "tumbler", "coinjoin", "bridge"}
    df_sorted = crypto_df.copy()
    if "block_timestamp" in df_sorted.columns:
        df_sorted = df_sorted.sort_values("block_timestamp")

    g = nx.DiGraph()
    addr_taint: dict[str, float] = defaultdict(float)
    addr_volume: dict[str, float] = defaultdict(float)
    node_meta: dict[str, dict] = {}
    edge_meta: list[dict] = []

    for _, row in df_sorted.iterrows():
        tx_hash = str(row.get("tx_hash") or "tx")
        tx_node = f"tx:{tx_hash}"
        chain = str(row.get("chain") or "BTC")
        total_val = float(row.get("total_value_usd") or 0.0)
        tag = str(row.get("tx_tag") or "").strip().lower()
        inputs = [str(a) for a in _parse_json_list(row.get("input_addresses_json"))]
        outputs = [str(a) for a in _parse_json_list(row.get("output_addresses_json"))]
        out_amts = [float(x) for x in _parse_json_list(row.get("output_amounts_json"))]

        is_mixer = tag in mixer_tags
        is_peel = tag == "peel"
        if not is_peel and len(outputs) == 2 and len(out_amts) == 2 and total_val > 0:
            hi, lo = max(out_amts), min(out_amts)
            if lo / total_val <= 0.25 and hi / total_val >= 0.70:
                is_peel = True

        in_taint = max((addr_taint[a] for a in inputs), default=0.0)
        tx_taint = 1.0 if (is_mixer or is_peel) else in_taint

        g.add_node(tx_node)
        if is_mixer:
            cat, col, sym = f"Mixer/Tagged TX ({tag})", "#dc2626", "diamond"
        elif is_peel:
            cat, col, sym = "Peel-Chain TX", "#ea580c", "diamond"
        else:
            cat, col, sym = "Standard TX", "#0284c7", "square"

        node_meta[tx_node] = {
            "category": cat,
            "label": f"{tx_hash[:8]}..",
            "color": col,
            "symbol": sym,
            "size": 16 if (is_mixer or is_peel) else 13,
            "hover": (
                f"TX: {tx_hash}<br>Chain: {chain} | Tag: {tag or 'none'}"
                f"<br>Total Value: ${total_val:,.2f}<br>Taint: {tx_taint * 100:.1f}%"
            ),
        }

        in_share_val = total_val / max(1, len(inputs))
        for addr in inputs:
            g.add_node(addr)
            addr_volume[addr] += in_share_val
            g.add_edge(addr, tx_node)
            edge_taint = max(addr_taint[addr], tx_taint if is_mixer else addr_taint[addr])
            edge_meta.append(
                {
                    "u": addr,
                    "v": tx_node,
                    "category": "Mixer Flow" if is_mixer else ("Peel / High-Taint Flow" if edge_taint >= 0.25 else "Standard UTXO Flow"),
                    "color": "#dc2626" if is_mixer else ("#ea580c" if edge_taint >= 0.25 else "#94a3b8"),
                    "width": 2.2 if (is_mixer or edge_taint >= 0.25) else 1.3,
                    "hover": f"{addr[:14]}.. -> {tx_hash[:10]}..<br>Est. Input: ${in_share_val:,.2f} | Taint: {edge_taint * 100:.1f}%",
                }
            )

        out_sum = sum(out_amts) if out_amts and sum(out_amts) > 0 else total_val
        for idx, addr in enumerate(outputs):
            amt = out_amts[idx] if idx < len(out_amts) else (total_val / max(1, len(outputs)))
            share = (amt / out_sum) if out_sum > 0 else (1.0 / max(1, len(outputs)))
            prop_taint = tx_taint if (is_mixer or is_peel) else (tx_taint * share)
            addr_taint[addr] = min(1.0, max(addr_taint[addr], prop_taint))
            addr_volume[addr] += amt
            g.add_node(addr)
            g.add_edge(tx_node, addr)
            is_peel_edge = is_peel or prop_taint >= 0.25
            edge_meta.append(
                {
                    "u": tx_node,
                    "v": addr,
                    "category": "Mixer Flow" if is_mixer else ("Peel / High-Taint Flow" if is_peel_edge else "Standard UTXO Flow"),
                    "color": "#dc2626" if is_mixer else ("#ea580c" if is_peel_edge else "#94a3b8"),
                    "width": 2.2 if (is_mixer or is_peel_edge) else 1.3,
                    "hover": f"{tx_hash[:10]}.. -> {addr[:14]}..<br>Value: ${amt:,.2f} ({share * 100:.1f}%) | Taint: {prop_taint * 100:.1f}%",
                }
            )

    for n in g.nodes():
        if n in node_meta:
            continue
        taint_val = addr_taint.get(n, 0.0)
        vol = addr_volume.get(n, 0.0)
        is_high = taint_val >= 0.25
        node_meta[n] = {
            "category": "Tainted Address (>=25%)" if is_high else "Wallet Address",
            "label": f"{n[:10]}..",
            "color": "#f59e0b" if is_high else "#2563eb",
            "symbol": "circle",
            "size": 15 if is_high else 12,
            "hover": f"Address: {n}<br>Observed Volume: ${vol:,.2f}<br>Taint: {taint_val * 100:.1f}%",
        }

    return _render_directed_graph(
        g,
        node_meta,
        edge_meta,
        title="Crypto UTXO Flow, Peel-Chain & Taint Sub-Graph (Domain O)",
    )


def build_tax_carousel_graph(
    tax_df: pd.DataFrame,
    entities_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build an interactive Plotly directed sub-graph for Domain R (VAT/GST carousel loops & tax mismatches)."""
    if tax_df.empty:
        return _empty_graph_figure("No tax invoices loaded for carousel graph.")

    entity_lookup = build_entity_lookup(entities_df) if entities_df is not None and not entities_df.empty else {}
    g = nx.DiGraph()

    for _, row in tax_df.iterrows():
        u = str(row["seller_entity_id"])
        v = str(row["buyer_entity_id"])
        net_amt = float(row.get("net_amount_usd") or 0.0)
        sup_tax = float(row.get("supplier_reported_tax_usd") or 0.0)
        buy_tax = float(row.get("buyer_claimed_tax_usd") or 0.0)
        cross = bool(row.get("is_cross_border", False))
        tol = max(1.0, 0.01 * max(abs(sup_tax), abs(buy_tax)))
        is_mismatch = abs(sup_tax - buy_tax) > tol

        g.add_node(u)
        g.add_node(v)
        if g.has_edge(u, v):
            g[u][v]["net_amount_usd"] += net_amt
            g[u][v]["sup_tax"] += sup_tax
            g[u][v]["buy_tax"] += buy_tax
            g[u][v]["count"] += 1
            g[u][v]["mismatch"] = g[u][v]["mismatch"] or is_mismatch
            g[u][v]["cross_border"] = g[u][v]["cross_border"] or cross
        else:
            g.add_edge(
                u,
                v,
                net_amount_usd=net_amt,
                sup_tax=sup_tax,
                buy_tax=buy_tax,
                count=1,
                mismatch=is_mismatch,
                cross_border=cross,
            )

    cycle_nodes: set[str] = set()
    cycle_edges: set[tuple[str, str]] = set()
    for cyc in nx.simple_cycles(g):
        if 2 <= len(cyc) <= 6:
            cycle_nodes.update(cyc)
            for i in range(len(cyc)):
                cycle_edges.add((cyc[i], cyc[(i + 1) % len(cyc)]))

    missing_traders: set[str] = {
        u for u, _, data in g.edges(data=True) if data.get("mismatch") and data.get("sup_tax", 0.0) < data.get("buy_tax", 0.0)
    }

    node_meta: dict[str, dict] = {}
    for n in g.nodes():
        name = entity_lookup.get(n, {}).get("name", n)
        if n in missing_traders:
            cat, col, sz = "Missing-Trader / Tax-Mismatch Seller", "#dc2626", 18
        elif n in cycle_nodes:
            cat, col, sz = "Carousel Loop Entity", "#ea580c", 16
        else:
            cat, col, sz = "Tax Invoice Entity", "#2563eb", 13
        node_meta[n] = {
            "category": cat,
            "label": name,
            "color": col,
            "symbol": "circle",
            "size": sz,
            "hover": (
                f"{name} ({n})<br>Role: {cat}"
                f"<br>In-Degree: {g.in_degree(n)} | Out-Degree: {g.out_degree(n)}"
            ),
        }

    edge_meta: list[dict] = []
    for u, v, data in g.edges(data=True):
        s_name = entity_lookup.get(u, {}).get("name", u)
        b_name = entity_lookup.get(v, {}).get("name", v)
        in_cyc = (u, v) in cycle_edges
        is_mm = bool(data.get("mismatch"))
        diff = data["buy_tax"] - data["sup_tax"]
        if is_mm:
            cat, col, width, dash = "Tax Mismatch Edge", "#dc2626", 2.5, "solid"
        elif in_cyc:
            cat, col, width, dash = "Carousel Cycle Edge", "#ea580c", 2.2, "solid"
        else:
            cat, col, width, dash = "Standard Invoice Edge", "#94a3b8", 1.3, "dot"
        edge_meta.append(
            {
                "u": u,
                "v": v,
                "category": cat,
                "color": col,
                "width": width,
                "dash": dash,
                "hover": (
                    f"{s_name} -> {b_name}<br>Invoices: {data['count']} | Net: ${data['net_amount_usd']:,.2f}"
                    f"<br>Supplier Tax: ${data['sup_tax']:,.2f} vs Buyer Claimed: ${data['buy_tax']:,.2f} (Diff: ${diff:,.2f})"
                    f"<br>Cross-Border: {data['cross_border']} | Carousel Loop: {in_cyc}"
                ),
            }
        )

    return _render_directed_graph(
        g,
        node_meta,
        edge_meta,
        title="VAT / Tax Carousel Loops & Missing-Trader Mismatches (Domain R)",
    )


def build_ownership_intermediary_graph(
    entities_df: pd.DataFrame,
    rels_df: pd.DataFrame,
    money_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build an interactive Plotly sub-graph for Pattern A / Domains L-M (intermediary hubs & shell/ownership trees)."""
    if entities_df.empty:
        return _empty_graph_figure("No entities loaded for ownership/intermediary graph.")

    entity_lookup = build_entity_lookup(entities_df)
    g = nx.DiGraph()
    for eid in entity_lookup:
        g.add_node(eid)

    edge_meta: list[dict] = []
    if not rels_df.empty:
        for _, r in rels_df.iterrows():
            u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
            if u not in g or v not in g or u == v:
                continue
            rt = str(r.get("rel_type") or "relationship")
            rt_l = rt.lower()
            pct = r.get("ownership_pct")
            amt = r.get("amount_usd")
            g.add_edge(u, v)
            if rt_l in {"ownership", "directorship", "control"}:
                cat, col, dash = "Ownership / Control", "#7c3aed", "solid"
            elif rt_l == "payment":
                cat, col, dash = "Financial / Money Flow", "#059669", "solid"
            else:
                cat, col, dash = "Contract / Commercial", "#64748b", "dash"
            u_name = entity_lookup.get(u, {}).get("name", u)
            v_name = entity_lookup.get(v, {}).get("name", v)
            pct_str = f" | Ownership: {float(pct):.1f}%" if pd.notna(pct) else ""
            amt_str = f" | Amount: ${float(amt):,.2f}" if pd.notna(amt) else ""
            edge_meta.append(
                {
                    "u": u,
                    "v": v,
                    "category": cat,
                    "color": col,
                    "width": 1.8,
                    "dash": dash,
                    "hover": f"{u_name} -> {v_name}<br>Type: {rt}{pct_str}{amt_str}",
                }
            )

    if money_df is not None and not money_df.empty:
        paid_df = money_df[money_df["status"].isin(["paid", "received", "delivered_verified"])] if "status" in money_df.columns else money_df
        if not paid_df.empty:
            agg_m = paid_df.groupby(["source_entity_id", "target_entity_id"], as_index=False)["amount_usd"].sum()
            for _, m in agg_m.iterrows():
                u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
                if u in g and v in g and u != v:
                    g.add_edge(u, v)
                    u_name = entity_lookup.get(u, {}).get("name", u)
                    v_name = entity_lookup.get(v, {}).get("name", v)
                    edge_meta.append(
                        {
                            "u": u,
                            "v": v,
                            "category": "Financial / Money Flow",
                            "color": "#059669",
                            "width": 1.6,
                            "dash": "solid",
                            "hover": f"{u_name} -> {v_name}<br>Money Flow: ${float(m['amount_usd']):,.2f}",
                        }
                    )

    if g.number_of_edges() == 0:
        return _empty_graph_figure("No ownership, control, or money edges to visualize.")

    # Focus on connected nodes so isolated nodes don't clutter the tree
    active_nodes = [n for n in g.nodes() if g.degree(n) > 0]
    g_sub = g.subgraph(active_nodes).copy()
    bc = nx.betweenness_centrality(g_sub.to_undirected(), normalized=True)

    shared_entities: set[str] = set()
    for attr in ("bank_account", "phone", "email", "address"):
        if attr in entities_df.columns:
            valid = entities_df[entities_df[attr].notna() & (entities_df[attr].astype(str).str.strip() != "")]
            for _, grp in valid.groupby(attr):
                if len(grp) > 1:
                    shared_entities.update(grp["entity_id"].astype(str).tolist())

    node_meta: dict[str, dict] = {}
    for n in g_sub.nodes():
        info = entity_lookup.get(n, {})
        name = str(info.get("name", n))
        is_dormant = bool(info.get("is_dormant", False))
        emp_cnt = info.get("employee_count")
        low_emp = emp_cnt is not None and pd.notna(emp_cnt) and float(emp_cnt) <= 1
        exp_interm = bool(info.get("expected_intermediary", False))
        cent = bc.get(n, 0.0)

        if is_dormant or low_emp:
            cat, col, sym, sz = "Shell Candidate (Dormant / <=1 Emp)", "#9333ea", "triangle-up", 17
        elif g_sub.degree(n) >= 3 and cent > 0.05 and not exp_interm:
            cat, col, sym, sz = "Intermediary Hub", "#dc2626", "diamond", 18
        elif n in shared_entities:
            cat, col, sym, sz = "Shared-Attribute Related Party", "#d97706", "circle", 16
        elif exp_interm:
            cat, col, sym, sz = "Expected Intermediary", "#0d9488", "square", 14
        else:
            cat, col, sym, sz = "Entity", "#2563eb", "circle", 13

        node_meta[n] = {
            "category": cat,
            "label": name,
            "color": col,
            "symbol": sym,
            "size": sz,
            "hover": (
                f"{name} ({n})<br>Type: {info.get('entity_type', 'n/a')} | Juris: {info.get('jurisdiction', 'n/a')}"
                f"<br>Dormant: {is_dormant} | Employees: {emp_cnt if pd.notna(emp_cnt) else 'n/a'}"
                f"<br>Betweenness: {cent:.3f} | Degree: {g_sub.degree(n)}"
            ),
        }

    return _render_directed_graph(
        g_sub,
        node_meta,
        edge_meta,
        title="Multi-Layer Intermediary Hubs & Shell Ownership Tree (Pattern A / Domains L-M)",
    )


def build_cobidding_network_graph(
    tenders_df: pd.DataFrame,
    entities_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build an interactive Plotly co-bidding network graph for Domain K."""
    if tenders_df.empty or "bidder_entity_ids_json" not in tenders_df.columns:
        return _empty_graph_figure("No co-bidding tender data available.")

    entity_lookup = build_entity_lookup(entities_df) if entities_df is not None and not entities_df.empty else {}
    pair_counts: Counter[tuple[str, str]] = Counter()
    win_counts: Counter[str] = Counter()
    bid_counts: Counter[str] = Counter()

    for _, row in tenders_df.iterrows():
        bidders = sorted({str(b) for b in _parse_json_list(row.get("bidder_entity_ids_json")) if str(b).strip()})
        winner = str(row.get("winner_entity_id") or "")
        if winner:
            win_counts[winner] += 1
        for b in bidders:
            bid_counts[b] += 1
        for u, v in combinations(bidders, 2):
            pair_counts[(u, v)] += 1

    if not pair_counts:
        return _empty_graph_figure("No multi-bidder co-bidding pairs found in tenders.")

    g = nx.DiGraph()
    edge_meta: list[dict] = []
    for (u, v), cnt in pair_counts.items():
        g.add_node(u)
        g.add_node(v)
        g.add_edge(u, v)
        u_name = entity_lookup.get(u, {}).get("name", u)
        v_name = entity_lookup.get(v, {}).get("name", v)
        is_repeated = cnt >= 2
        edge_meta.append(
            {
                "u": u,
                "v": v,
                "category": "Repeated Co-Bidding (>=2)" if is_repeated else "Single Co-Bid",
                "color": "#dc2626" if is_repeated else "#94a3b8",
                "width": 2.4 if is_repeated else 1.2,
                "hover": f"{u_name} <-> {v_name}<br>Shared Tenders: {cnt}",
            }
        )

    node_meta: dict[str, dict] = {}
    for n in g.nodes():
        name = entity_lookup.get(n, {}).get("name", n)
        wins = win_counts.get(n, 0)
        bids = bid_counts.get(n, 0)
        is_freq_winner = wins >= 2
        node_meta[n] = {
            "category": "Frequent Winner (>=2 wins)" if is_freq_winner else "Co-Bidder",
            "label": name,
            "color": "#ea580c" if is_freq_winner else "#2563eb",
            "symbol": "circle",
            "size": 16 if is_freq_winner else 13,
            "hover": f"{name} ({n})<br>Bids: {bids} | Wins: {wins}",
        }

    return _render_directed_graph(
        g,
        node_meta,
        edge_meta,
        title="Co-Bidding Network Clustering (Domain K)",
        height=420,
        directed_arrows=False,
    )


def _filter_alerts(alerts_df: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    if alerts_df.empty or "pattern_code" not in alerts_df.columns:
        return pd.DataFrame()
    return alerts_df[alerts_df["pattern_code"].isin(codes)]


def _render_domain_alerts(alerts_df: pd.DataFrame, codes: list[str], label: str) -> None:
    sub = _filter_alerts(alerts_df, codes)
    if sub.empty:
        st.caption(f"No {label} alerts detected yet.")
        return
    st.write(f"**{label} Alerts ({len(sub)}):**")
    cols = [c for c in ["pattern_code", "title", "score", "evidence_tier", "fdr_adjusted_p", "review_status"] if c in sub.columns]
    st.dataframe(sub[cols], use_container_width=True)


def _render_payroll_expenses_panel(store: ForensicStore, alerts_df: pd.DataFrame) -> None:
    payroll_df = store.get_df("payroll_records")
    expenses_df = store.get_df("expense_claims")
    if payroll_df.empty and expenses_df.empty:
        st.info("No payroll records or expense claims loaded yet. Import via CSV in Tab 1 or load the Red-Team Benchmark.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Payroll Records", len(payroll_df))
        non_active = int((payroll_df["hr_status"].astype(str).str.lower() != "active").sum()) if not payroll_df.empty and "hr_status" in payroll_df.columns else 0
        m2.metric("Non-Active HR Status", non_active)
        m3.metric("Expense Claims", len(expenses_df))
        dup_phash = int(expenses_df["receipt_phash"].dropna().duplicated().sum()) if not expenses_df.empty and "receipt_phash" in expenses_df.columns else 0
        m4.metric("Duplicate Receipt pHashes", dup_phash)

        if not payroll_df.empty:
            st.subheader("Payroll Records")
            st.dataframe(payroll_df, use_container_width=True)
        if not expenses_df.empty:
            st.subheader("Expense Claims")
            st.dataframe(expenses_df, use_container_width=True)
    _render_domain_alerts(alerts_df, ["H"], "Domain H (Payroll & Expenses)")


def _render_aml_crypto_panel(store: ForensicStore, money_df: pd.DataFrame, alerts_df: pd.DataFrame) -> None:
    crypto_df = store.get_df("crypto_transactions")
    if money_df.empty and crypto_df.empty:
        st.info("No money records or crypto transactions loaded yet.")
    else:
        st.subheader("AML Structuring & Pass-Through Screening (Domain J)")
        if not money_df.empty and "amount_usd" in money_df.columns:
            structuring = money_df[(money_df["amount_usd"] >= 8000.0) & (money_df["amount_usd"] < 10000.0)]
            c1, c2 = st.columns(2)
            c1.metric("Total Money Records", len(money_df))
            c2.metric("Structuring-Band TXs ($8k-$10k)", len(structuring))
            if not structuring.empty:
                st.dataframe(structuring, use_container_width=True)
        else:
            st.caption("No money records available for AML screening.")

        st.subheader("Crypto Transactions, Clustering & Mixer Screening (Domain O)")
        if crypto_df.empty:
            st.caption("No crypto transactions loaded. Use OSINT Crypto Address Trace or CSV Importer in Tab 1.")
        else:
            tagged = int(crypto_df["tx_tag"].fillna("").astype(str).str.strip().ne("").sum()) if "tx_tag" in crypto_df.columns else 0
            c1, c2, c3 = st.columns(3)
            c1.metric("Crypto Transactions", len(crypto_df))
            c2.metric("Total Value (USD)", f"${crypto_df['total_value_usd'].fillna(0).sum():,.2f}" if "total_value_usd" in crypto_df.columns else "$0.00")
            c3.metric("Tagged / Mixer / Peel TXs", tagged)
            st.plotly_chart(build_crypto_utxo_graph(crypto_df), use_container_width=True)
            st.dataframe(crypto_df, use_container_width=True)
    _render_domain_alerts(alerts_df, ["J", "O"], "Domains J & O (AML & Crypto)")


def _render_related_party_shell_panel(
    entities_df: pd.DataFrame,
    rels_df: pd.DataFrame,
    money_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    if entities_df.empty:
        st.info("No entities loaded yet.")
    else:
        st.subheader("Ownership & Intermediary Network (Pattern A / Domains L-M)")
        st.plotly_chart(
            build_ownership_intermediary_graph(entities_df, rels_df, money_df),
            use_container_width=True,
        )

        st.subheader("Shell Company Indicators (Domain M)")
        dormant_mask = entities_df["is_dormant"].fillna(False).astype(bool) if "is_dormant" in entities_df.columns else pd.Series(False, index=entities_df.index)
        low_emp_mask = entities_df["employee_count"].fillna(999).astype(float) <= 1 if "employee_count" in entities_df.columns else pd.Series(False, index=entities_df.index)
        shell_candidates = entities_df[dormant_mask | low_emp_mask]
        if shell_candidates.empty:
            st.caption("No dormant or <=1 employee shell candidates found.")
        else:
            st.dataframe(shell_candidates, use_container_width=True)

        st.subheader("Shared Attribute Overlaps — Bank / Phone / Email / Address (Domain L)")
        overlap_rows = []
        for attr in ("bank_account", "phone", "email", "address"):
            if attr not in entities_df.columns:
                continue
            valid = entities_df[entities_df[attr].notna() & (entities_df[attr].astype(str).str.strip() != "")]
            for val, grp in valid.groupby(attr):
                if len(grp) > 1:
                    overlap_rows.append(
                        {
                            "attribute": attr,
                            "shared_value": str(val),
                            "entity_count": len(grp),
                            "entities": ", ".join(grp["name"].astype(str).tolist()),
                        }
                    )
        if overlap_rows:
            st.dataframe(pd.DataFrame(overlap_rows), use_container_width=True)
        else:
            st.caption("No shared bank/phone/email/address overlaps across entities.")
    _render_domain_alerts(alerts_df, ["A", "L", "M"], "Pattern A & Domains L-M (Intermediaries, Related-Party & Shell)")


def _render_tax_carousel_panel(store: ForensicStore, entities_df: pd.DataFrame, alerts_df: pd.DataFrame) -> None:
    tax_df = _safe_get_df(store, "tax_invoices")
    if tax_df.empty:
        st.info("No tax invoices loaded yet. Import via CSV in Tab 1 or load the Red-Team Benchmark.")
    else:
        mismatch_mask = (
            tax_df["supplier_reported_tax_usd"].fillna(0) - tax_df["buyer_claimed_tax_usd"].fillna(0)
        ).abs() > 1.0
        mismatches = tax_df[mismatch_mask]
        c1, c2, c3 = st.columns(3)
        c1.metric("Tax Invoices", len(tax_df))
        c2.metric("Total Net USD", f"${tax_df['net_amount_usd'].fillna(0).sum():,.2f}")
        c3.metric("Tax Mismatches (> $1)", len(mismatches))
        st.plotly_chart(build_tax_carousel_graph(tax_df, entities_df), use_container_width=True)
        if not mismatches.empty:
            st.subheader("Supplier vs. Buyer Tax Mismatches")
            st.dataframe(mismatches, use_container_width=True)
        st.subheader("All Tax Invoices")
        st.dataframe(tax_df, use_container_width=True)
    _render_domain_alerts(alerts_df, ["R"], "Domain R (VAT / Tax Carousel)")


def _render_financial_statements_panel(store: ForensicStore, entities_df: pd.DataFrame, alerts_df: pd.DataFrame) -> None:
    fin_df = store.get_df("financial_statements")
    if fin_df.empty:
        st.info("No persisted financial statements yet. Run SEC EDGAR OSINT or load the Red-Team Benchmark.")
    else:
        st.subheader("Persisted Financial Statements & Automated Beneish M-Score / Altman Z-Score (Domain I)")
        name_map = dict(zip(entities_df["entity_id"], entities_df["name"])) if not entities_df.empty else {}
        scored_rows = []
        for eid, grp in fin_df.groupby("entity_id"):
            grp_sorted = grp.sort_values("fiscal_year")
            if len(grp_sorted) >= 2:
                prev = grp_sorted.iloc[-2].to_dict()
                curr = grp_sorted.iloc[-1].to_dict()
                m_res = compute_beneish_m_score(curr, prev)
                z_res = compute_altman_z_score(curr)
                scored_rows.append(
                    {
                        "entity_id": eid,
                        "entity_name": name_map.get(eid, eid),
                        "prior_year": int(prev["fiscal_year"]),
                        "curr_year": int(curr["fiscal_year"]),
                        "beneish_m_score": m_res["m_score"],
                        "manipulation_flag": m_res["flag_manipulation"],
                        "altman_z_score": z_res["z_score"],
                        "altman_zone": z_res["zone"],
                    }
                )
        if scored_rows:
            st.dataframe(pd.DataFrame(scored_rows), use_container_width=True)
        with st.expander("Raw Persisted Financial Statements"):
            st.dataframe(fin_df, use_container_width=True)
    _render_domain_alerts(alerts_df, ["I"], "Domain I (Financial Statements)")


def _render_procurement_cobidding_panel(
    tenders_df: pd.DataFrame,
    entities_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    """Render Domain K co-bidding network and bidder price dispersion screens."""
    st.subheader("Co-Bidding & Bidder Price Screens (Domain K)")
    if tenders_df.empty:
        st.info("No procurement tenders loaded yet.")
        _render_domain_alerts(alerts_df, ["K"], "Domain K (Procurement & Co-Bidding)")
        return

    entity_lookup = build_entity_lookup(entities_df) if not entities_df.empty else {}
    screen_rows = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    for _, row in tenders_df.iterrows():
        prices = [float(p) for p in _parse_json_list(row.get("bidder_prices_json")) if p is not None]
        bidders = sorted({str(b) for b in _parse_json_list(row.get("bidder_entity_ids_json")) if str(b).strip()})
        for u, v in combinations(bidders, 2):
            pair_counts[(u, v)] += 1
        mean_p = (sum(prices) / len(prices)) if prices else 0.0
        std_p = (sum((x - mean_p) ** 2 for x in prices) / len(prices)) ** 0.5 if len(prices) > 1 else 0.0
        cv = (std_p / mean_p) if mean_p > 0 else 0.0
        spread_pct = ((max(prices) - min(prices)) / min(prices) * 100.0) if len(prices) >= 2 and min(prices) > 0 else 0.0
        winner_id = str(row.get("winner_entity_id") or "")
        screen_rows.append(
            {
                "tender_id": row.get("tender_id"),
                "sector": row.get("sector"),
                "winner": entity_lookup.get(winner_id, {}).get("name", winner_id),
                "num_bidders": int(row.get("num_bidders") or len(bidders)),
                "price_count": len(prices),
                "bid_cv": round(cv, 4),
                "bid_spread_pct": round(spread_pct, 2),
                "final_value_usd": float(row.get("final_value_usd") or 0.0),
            }
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Procurement Tenders", len(tenders_df))
    c2.metric("Unique Co-Bidding Pairs", len(pair_counts))
    c3.metric("Repeated Pairs (>=2 tenders)", sum(1 for c in pair_counts.values() if c >= 2))

    if screen_rows:
        st.dataframe(pd.DataFrame(screen_rows), use_container_width=True)

    if pair_counts:
        pair_rows = [
            {
                "bidder_a": entity_lookup.get(u, {}).get("name", u),
                "bidder_b": entity_lookup.get(v, {}).get("name", v),
                "shared_tenders": cnt,
            }
            for (u, v), cnt in pair_counts.most_common(25)
        ]
        st.write("**Top Co-Bidding Pairs:**")
        st.dataframe(pd.DataFrame(pair_rows), use_container_width=True)
        st.plotly_chart(build_cobidding_network_graph(tenders_df, entities_df), use_container_width=True)
    else:
        st.caption("No multi-bidder co-bidding entity lists recorded yet.")

    _render_domain_alerts(alerts_df, ["K"], "Domain K (Procurement & Co-Bidding)")


def _render_ngo_grants_panel(
    store: ForensicStore,
    entities_df: pd.DataFrame,
    money_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    """Render Domain Q NGO grant-to-spend lag & circular funding analysis."""
    if money_df.empty:
        st.info("No money records loaded yet for NGO grant-to-spend lag or circular funding analysis.")
        _render_domain_alerts(alerts_df, ["Q"], "Domain Q (NGO Grants & Funding Chains)")
        return

    entity_lookup = build_entity_lookup(entities_df) if not entities_df.empty else {}
    ngo_ids = set()
    if not entities_df.empty and "entity_type" in entities_df.columns:
        ngo_ids = set(
            entities_df[entities_df["entity_type"].astype(str).str.lower().isin(["ngo", "nonprofit", "charity", "foundation"])][
                "entity_id"
            ].astype(str)
        )

    flow_rows = []
    if "flow_group_id" in money_df.columns:
        grouped = money_df[money_df["flow_group_id"].notna() & (money_df["flow_group_id"].astype(str).str.strip() != "")]
        for fg_id, grp in grouped.groupby("flow_group_id"):
            statuses = grp["status"].astype(str).str.lower()
            committed = float(grp.loc[statuses == "committed", "amount_usd"].sum())
            disbursed = float(grp.loc[statuses.isin(["disbursed", "paid", "received"]), "amount_usd"].sum())
            expended = float(grp.loc[statuses.isin(["expended", "delivered_verified"]), "amount_usd"].sum())
            dates_c = [parse_date_safe(d) for d in grp.loc[statuses.isin(["committed", "disbursed", "paid"]), "event_date"]]
            dates_e = [parse_date_safe(d) for d in grp.loc[statuses.isin(["expended", "delivered_verified"]), "event_date"]]
            dates_c = [d for d in dates_c if d is not None]
            dates_e = [d for d in dates_e if d is not None]
            lag_days = (max(dates_e) - min(dates_c)).days if (dates_c and dates_e) else None
            flow_rows.append(
                {
                    "flow_group_id": str(fg_id),
                    "records": len(grp),
                    "committed_usd": round(committed, 2),
                    "disbursed_usd": round(disbursed, 2),
                    "expended_usd": round(expended, 2),
                    "grant_to_spend_lag_days": lag_days,
                }
            )

    g = nx.DiGraph()
    for _, m in money_df.iterrows():
        u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
        if u != v:
            g.add_edge(u, v, amount_usd=float(m.get("amount_usd") or 0.0))

    cycle_rows = []
    seen: set[tuple[str, ...]] = set()
    for cyc in nx.simple_cycles(g):
        if 2 <= len(cyc) <= 6:
            min_i = min(range(len(cyc)), key=lambda i: cyc[i])
            canon = tuple(cyc[min_i:] + cyc[:min_i])
            if canon in seen:
                continue
            seen.add(canon)
            names = [entity_lookup.get(n, {}).get("name", n) for n in canon]
            cycle_rows.append(
                {
                    "cycle_length": len(canon),
                    "entities": " -> ".join(names) + f" -> {names[0]}",
                    "involves_ngo": any(n in ngo_ids for n in canon),
                }
            )
            if len(seen) >= 20:
                break

    c1, c2, c3 = st.columns(3)
    c1.metric("NGO / Nonprofit Entities", len(ngo_ids))
    c2.metric("Tracked Grant Flow Groups", len(flow_rows))
    c3.metric("Circular Funding Loops", len(cycle_rows))

    st.subheader("Grant-to-Spend Traceability & Lag (Domain Q)")
    if flow_rows:
        st.dataframe(pd.DataFrame(flow_rows), use_container_width=True)
    else:
        st.caption("No `flow_group_id` grant chains present in `money_records`.")

    st.subheader("Circular Funding Cycles")
    if cycle_rows:
        st.dataframe(pd.DataFrame(cycle_rows), use_container_width=True)
    else:
        st.caption("No circular funding cycles detected in `money_records`.")

    _render_domain_alerts(alerts_df, ["Q"], "Domain Q (NGO Grants & Funding Chains)")


def _render_document_forensics_panel(
    store: ForensicStore,
    entities_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    """Render Domain P / Pattern E trade document forensics tables."""
    docs_df = _safe_get_df(store, "trade_documents")
    if docs_df.empty:
        st.info("No trade documents loaded yet.")
        _render_domain_alerts(alerts_df, ["E", "P"], "Domains E & P (Trade & Document Forensics)")
        return

    reused_hashes = pd.DataFrame()
    if "pdf_metadata_hash" in docs_df.columns:
        valid_h = docs_df[docs_df["pdf_metadata_hash"].notna() & (docs_df["pdf_metadata_hash"].astype(str).str.strip() != "")]
        if not valid_h.empty:
            grp_h = valid_h.groupby("pdf_metadata_hash").agg(
                doc_count=("doc_id", "count"),
                distinct_orders=("order_id", "nunique"),
                distinct_suppliers=("supplier_entity_id", "nunique"),
            ).reset_index()
            reused_hashes = grp_h[grp_h["doc_count"] > 1]

    arith_mismatches = pd.DataFrame()
    if {"quantity", "unit_price_usd", "total_value_usd"}.issubset(docs_df.columns):
        calc = docs_df["quantity"].fillna(0).astype(float) * docs_df["unit_price_usd"].fillna(0).astype(float)
        diff = (calc - docs_df["total_value_usd"].fillna(0).astype(float)).abs()
        arith_mismatches = docs_df[diff > 1.0].copy()
        if not arith_mismatches.empty:
            arith_mismatches["expected_total_usd"] = calc[diff > 1.0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Trade Documents", len(docs_df))
    c2.metric("Reused PDF Metadata Hashes", len(reused_hashes))
    c3.metric("Quantity*Price Mismatches", len(arith_mismatches))

    if not reused_hashes.empty:
        st.subheader("Reused PDF Metadata Hashes (Domain P)")
        st.dataframe(reused_hashes, use_container_width=True)
    if not arith_mismatches.empty:
        st.subheader("Line-Item Arithmetic Mismatches")
        st.dataframe(arith_mismatches, use_container_width=True)

    st.subheader("All Trade Documents")
    st.dataframe(docs_df, use_container_width=True)
    _render_domain_alerts(alerts_df, ["E", "P"], "Domains E & P (Trade & Document Forensics)")


def _render_sod_audit_panel(
    store: ForensicStore,
    ledger_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    """Render Domain S 3-way Segregation of Duties (SoD) & audit trail tables."""
    expenses_df = _safe_get_df(store, "expense_claims")
    audit_df = _safe_get_df(store, "audit_log")

    if ledger_df.empty and expenses_df.empty and audit_df.empty:
        st.info("No ledger entries, expense claims, or audit trail events loaded yet.")
        _render_domain_alerts(alerts_df, ["S"], "Domain S (3-Way SoD & Audit Trail)")
        return

    ledger_sod = pd.DataFrame()
    limit_breaches = pd.DataFrame()
    if not ledger_df.empty:
        if {"preparer_id", "approver_id"}.issubset(ledger_df.columns):
            prep = ledger_df["preparer_id"].fillna("").astype(str).str.strip()
            appr = ledger_df["approver_id"].fillna("").astype(str).str.strip()
            ledger_sod = ledger_df[(prep != "") & (prep == appr)]
        if {"amount_usd", "approval_limit_usd"}.issubset(ledger_df.columns):
            lim = ledger_df["approval_limit_usd"]
            limit_breaches = ledger_df[lim.notna() & (ledger_df["amount_usd"].fillna(0).astype(float) > lim.astype(float))]

    exp_sod = pd.DataFrame()
    if not expenses_df.empty and {"employee_entity_id", "approver_id"}.issubset(expenses_df.columns):
        emp = expenses_df["employee_entity_id"].fillna("").astype(str).str.strip()
        appr = expenses_df["approver_id"].fillna("").astype(str).str.strip()
        exp_sod = expenses_df[(emp != "") & (emp == appr)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ledger SoD Conflicts", len(ledger_sod))
    c2.metric("Approval Limit Breaches", len(limit_breaches))
    c3.metric("Expense Self-Approvals", len(exp_sod))
    c4.metric("Audit Log Events", len(audit_df))

    if not ledger_sod.empty:
        st.subheader("Ledger 3-Way SoD Conflicts (Preparer == Approver)")
        st.dataframe(ledger_sod, use_container_width=True)
    if not limit_breaches.empty:
        st.subheader("Ledger Approval-Limit Breaches")
        st.dataframe(limit_breaches, use_container_width=True)
    if not exp_sod.empty:
        st.subheader("Expense Claim Self-Approvals (Employee == Approver)")
        st.dataframe(exp_sod, use_container_width=True)
    if not audit_df.empty:
        st.subheader("Audit Trail Activity Log")
        st.dataframe(audit_df.tail(100), use_container_width=True)
    else:
        st.caption("No audit log events recorded yet.")

    _render_domain_alerts(alerts_df, ["S"], "Domain S (3-Way SoD & Audit Trail)")


def _render_cmthf_panel(store: ForensicStore, entities_df: pd.DataFrame, alerts_df: pd.DataFrame) -> None:
    """Render CM-THF Forensics: Bipartite Hypergraph, Contradictions, Hawkes Timeline, and Shapley Attribution."""
    hyperedges_df = store.get_df("hyperedges")
    claims_df = store.get_df("cross_modal_claims")
    contras_df = store.get_df("contradiction_findings")
    market_df = store.get_df("market_series")
    media_df = store.get_df("media_mentions")

    entity_lookup = build_entity_lookup(entities_df) if not entities_df.empty else {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hyperedges", len(hyperedges_df))
    c2.metric("Cross-Modal Claims", len(claims_df))
    c3.metric("Contradiction Findings", len(contras_df))
    c4.metric("Market Series Points", len(market_df))

    # 1. Interactive Plotly Bipartite Hypergraph
    st.subheader("1. Bipartite Hypergraph (Entities ↔ Hyperedge Motifs)")
    if hyperedges_df.empty:
        st.info("No higher-order hyperedges recorded yet. Run analysis or generate demo data.")
    else:
        default_motifs = [
            "SHARED_SSL_TEMPLATE",
            "CO_AUTHORED_DOC",
            "SYNC_INCORPORATION_BURST",
            "SHARED_AGENT_CLUSTER",
        ]
        present_motifs = sorted(set(hyperedges_df["motif_type"].dropna().astype(str)) | set(default_motifs))
        motif_filter = st.multiselect(
            "Filter Hyperedge Motifs",
            present_motifs,
            default=sorted(set(hyperedges_df["motif_type"].dropna().astype(str))),
            key="cmthf_motif_filter",
        )
        filtered_he = (
            hyperedges_df[hyperedges_df["motif_type"].astype(str).isin(motif_filter)]
            if motif_filter
            else hyperedges_df
        )

        bg = nx.Graph()
        motif_colors = {
            "SHARED_SSL_TEMPLATE": "#dc2626",
            "CO_AUTHORED_DOC": "#d97706",
            "SYNC_INCORPORATION_BURST": "#7c3aed",
            "SHARED_AGENT_CLUSTER": "#059669",
        }
        he_meta: dict[str, dict] = {}
        for _, row in filtered_he.iterrows():
            hid = str(row.get("hyperedge_id") or "")
            motif = str(row.get("motif_type") or "HYPEREDGE")
            attr_key = str(row.get("shared_attribute_key") or "")
            p_val = float(row.get("null_p_value") if pd.notna(row.get("null_p_value")) else 1.0)
            try:
                members = json.loads(str(row.get("member_entity_ids_json") or "[]"))
            except Exception:
                members = []
            if not isinstance(members, list) or not members:
                continue
            he_node = f"HE::{hid}"
            bg.add_node(he_node, bipartite=1)
            he_meta[he_node] = {
                "label": f"{motif}\n({attr_key[:18]})",
                "hover": f"Hyperedge {hid}<br>Motif: {motif}<br>Key: {attr_key}<br>Order k={len(members)}<br>p={p_val:.4f}",
                "color": motif_colors.get(motif, "#ea580c"),
            }
            for m in members:
                eid = str(m)
                bg.add_node(eid, bipartite=0)
                bg.add_edge(eid, he_node)

        if bg.number_of_nodes() > 0:
            pos = nx.spring_layout(bg, seed=42, k=0.8)
            edge_x, edge_y = [], []
            for u, v in bg.edges():
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            edge_trace = go.Scatter(
                x=edge_x, y=edge_y, mode="lines", line=dict(width=1.2, color="#94a3b8"), hoverinfo="none"
            )
            ent_nodes = [n for n in bg.nodes() if not str(n).startswith("HE::")]
            he_nodes = [n for n in bg.nodes() if str(n).startswith("HE::")]

            ent_trace = go.Scatter(
                x=[pos[n][0] for n in ent_nodes],
                y=[pos[n][1] for n in ent_nodes],
                mode="markers+text",
                name="Entities",
                text=[str(entity_lookup.get(n, {}).get("name", n))[:18] for n in ent_nodes],
                textposition="top center",
                hovertext=[f"{entity_lookup.get(n, {}).get('name', n)} ({n}) | deg={bg.degree(n)}" for n in ent_nodes],
                hoverinfo="text",
                marker=dict(size=14, color="#2563eb", symbol="circle"),
            )
            he_trace = go.Scatter(
                x=[pos[n][0] for n in he_nodes],
                y=[pos[n][1] for n in he_nodes],
                mode="markers+text",
                name="Hyperedge Motifs",
                text=[he_meta[n]["label"] for n in he_nodes],
                textposition="bottom center",
                hovertext=[he_meta[n]["hover"] for n in he_nodes],
                hoverinfo="text",
                marker=dict(
                    size=18,
                    color=[he_meta[n]["color"] for n in he_nodes],
                    symbol="diamond",
                ),
            )
            fig_hg = go.Figure(data=[edge_trace, ent_trace, he_trace])
            fig_hg.update_layout(
                height=440,
                showlegend=True,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            )
            st.plotly_chart(fig_hg, use_container_width=True)
        else:
            st.info("No bipartite hypergraph edges match the selected motif filter.")

    # 2. Side-by-Side Contradiction Cards
    st.subheader("2. Side-by-Side Cross-Modal Contradiction Cards")
    if contras_df.empty:
        st.info("No cross-modal contradiction findings recorded yet.")
    else:
        claim_map: dict[str, dict] = {}
        if not claims_df.empty:
            for _, crow in claims_df.iterrows():
                claim_map[str(crow["claim_id"])] = crow.to_dict()

        for _, row in contras_df.head(20).iterrows():
            eid = str(row.get("entity_id") or "")
            ename = str(entity_lookup.get(eid, {}).get("name", eid))
            ctype = str(row.get("contradiction_type") or "CONTRADICTION")
            div_score = float(row.get("divergence_score") or 0.0)
            p_val = float(row.get("p_value") if pd.notna(row.get("p_value")) else 1.0)
            expl = str(row.get("explanation") or "")
            ca = claim_map.get(str(row.get("claim_a_id") or ""), {})
            cb = claim_map.get(str(row.get("claim_b_id") or ""), {})

            with st.container(border=True):
                st.markdown(
                    f"**{ename}** — `{ctype}` | **Divergence:** `{div_score:.3f}` | **p-value:** `{p_val:.4f}`"
                )
                col_a, col_b = st.columns(2)
                with col_a:
                    st.caption(f"Claim A ({ca.get('modality', 'modality A')})")
                    st.write(f"**Metric:** `{ca.get('claim_metric', '-')}` | **Value:** `{ca.get('claim_value', '-')}`")
                    if ca.get("text_excerpt"):
                        st.write(str(ca["text_excerpt"]))
                with col_b:
                    st.caption(f"Claim B ({cb.get('modality', 'modality B')})")
                    st.write(f"**Metric:** `{cb.get('claim_metric', '-')}` | **Value:** `{cb.get('claim_value', '-')}`")
                    if cb.get("text_excerpt"):
                        st.write(str(cb["text_excerpt"]))
                if expl:
                    st.info(expl)

    # 3. Hawkes Excitation Timeline (media_mentions vs market_series)
    st.subheader("3. Hawkes Excitation Timeline (Media Mentions vs. Market Volume/Price)")
    if market_df.empty and media_df.empty:
        st.info("No market_series or media_mentions records loaded yet.")
    else:
        fig_hk = go.Figure()
        if not market_df.empty:
            mdf = market_df.copy()
            mdf["ts"] = pd.to_datetime(mdf["timestamp"], errors="coerce", utc=True)
            mdf = mdf.dropna(subset=["ts"]).sort_values("ts")
            if not mdf.empty:
                fig_hk.add_trace(
                    go.Bar(
                        x=mdf["ts"],
                        y=mdf["volume"].fillna(0).astype(float),
                        name="Market Volume",
                        marker_color="rgba(37, 99, 235, 0.45)",
                    )
                )
                fig_hk.add_trace(
                    go.Scatter(
                        x=mdf["ts"],
                        y=mdf["price"].fillna(0).astype(float),
                        name="Market Price",
                        mode="lines+markers",
                        yaxis="y2",
                        line=dict(color="#059669", width=2),
                    )
                )
        if not media_df.empty:
            med = media_df.copy()
            ts_col = "seendate" if "seendate" in med.columns and med["seendate"].notna().any() else "recorded_at"
            med["ts"] = pd.to_datetime(med[ts_col], errors="coerce", utc=True)
            med = med.dropna(subset=["ts"]).sort_values("ts")
            if not med.empty:
                y_max = float(market_df["volume"].fillna(0).max()) if not market_df.empty else 1.0
                y_marker = max(1.0, y_max * 0.9)
                fig_hk.add_trace(
                    go.Scatter(
                        x=med["ts"],
                        y=[y_marker] * len(med),
                        mode="markers",
                        name="Media Mention Events",
                        marker=dict(color="#dc2626", size=9, symbol="triangle-down"),
                        text=med.get("title", pd.Series([""] * len(med))).astype(str),
                        hoverinfo="x+text",
                    )
                )
        fig_hk.update_layout(
            height=380,
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Volume / Event Marker",
            yaxis2=dict(title="Price", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hk, use_container_width=True)

    # 4. Shapley Attribution Waterfall / Bar Chart per Selected Entity
    st.subheader("4. Shapley Risk Score Attribution per Entity")
    cand_ids: set[str] = set()
    if not hyperedges_df.empty:
        for val in hyperedges_df["member_entity_ids_json"]:
            try:
                cand_ids.update(str(x) for x in json.loads(str(val or "[]")))
            except Exception:
                pass
    if not contras_df.empty:
        cand_ids.update(str(x) for x in contras_df["entity_id"].dropna())

    if not cand_ids:
        st.info("No entities with hyperedge motifs or cross-modal contradictions available for Shapley attribution.")
    else:
        sorted_cands = sorted(cand_ids, key=lambda eid: str(entity_lookup.get(eid, {}).get("name", eid)))
        sel_eid = st.selectbox(
            "Select Entity for Shapley Attribution",
            sorted_cands,
            format_func=lambda eid: f"{entity_lookup.get(eid, {}).get('name', eid)} ({eid})",
            key="cmthf_shapley_entity",
        )
        sdf = compute_entity_shapley_attribution(
            entity_id=sel_eid,
            hyperedges_df=hyperedges_df,
            contradictions_df=contras_df,
            alerts_df=alerts_df,
        )
        if sdf.empty:
            st.info("No Shapley factors found for the selected entity.")
        else:
            baseline = float(sdf["baseline"].iloc[0])
            total_score = float(sdf["total_score"].iloc[0])
            method = str(sdf["method"].iloc[0])
            m1, m2, m3 = st.columns(3)
            m1.metric("Baseline Risk", f"{baseline:.3f}")
            m2.metric("Total Risk Score", f"{total_score:.3f}")
            m3.metric("Attribution Method", method)

            wf_x = ["Baseline"] + sdf["label"].tolist() + ["Total Risk"]
            wf_y = [baseline] + sdf["shapley_value"].tolist() + [total_score]
            wf_measure = ["absolute"] + ["relative"] * len(sdf) + ["total"]

            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=wf_measure,
                    x=wf_x,
                    y=wf_y,
                    text=[f"{v:+.3f}" if m == "relative" else f"{v:.3f}" for v, m in zip(wf_y, wf_measure)],
                    textposition="outside",
                    increasing={"marker": {"color": "#dc2626"}},
                    totals={"marker": {"color": "#1e293b"}},
                )
            )
            fig_wf.update_layout(height=380, yaxis_title="Risk Score Contribution", showlegend=False)
            st.plotly_chart(fig_wf, use_container_width=True)
            st.dataframe(sdf, use_container_width=True)

    _render_domain_alerts(alerts_df, ["T_HYPER", "T_CONTRA", "T_HAWKES"], "CM-THF Cross-Modal & Hypergraph Indicators")


def main() -> None:
    default_db = _parse_db_arg()
    cases_dir = Path("cases")
    cases_dir.mkdir(exist_ok=True)

    with st.sidebar:
        st.header("Case Workspace")
        case_name = st.text_input("Active Case Name", value="default_case")
        active_db = default_db if case_name == "default_case" else cases_dir / f"{case_name}.duckdb"
        st.caption(f"Store: `{active_db}`")

        store = ForensicStore(active_db)

        if st.button("Run Full Forensic Analysis", type="primary", use_container_width=True):
            run_full_analysis(store)
            st.success("Analysis complete (BH FDR applied).")
            st.rerun()

        if st.button("Export Hashed Evidence Pack", use_container_width=True):
            paths = export_evidence_pack(store, out_dir="reports")
            st.success(f"Exported to `{paths['markdown']}`")

        if st.button("Clear Active Case", use_container_width=True):
            store.clear_all()
            st.warning("Case cleared.")
            st.rerun()

        with st.expander("Self-Test Benchmark (Optional)"):
            st.caption("Load synthetic red-team typologies to verify detector calibration.")
            if st.button("Load Red-Team Benchmark", use_container_width=True):
                populate_synthetic_investigation(store)
                run_full_analysis(store)
                st.rerun()

    st.title("FinInvestigator — Universal Financial OSINT & Forensics")
    st.caption(
        "Hypothesis-testing investigation workspace. All outputs are statistical or documentary "
        "indicators paired with null models and evidence tiers—never legal verdicts."
    )

    entities_df = store.get_df("entities")
    rels_df = store.get_df("relationships")
    money_df = store.get_df("money_records")
    alerts_df = store.get_df("alerts")
    same_as_df = store.get_df("same_as_edges")
    ledger_df = store.get_df("ledger_entries")
    tenders_df = store.get_df("procurement_tenders")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Entities", len(entities_df))
    c2.metric("Relationships", len(rels_df))
    c3.metric("Money Records", len(money_df))
    c4.metric("Ledger Entries", len(ledger_df))
    c5.metric("FDR Alerts", len(alerts_df))

    tabs = st.tabs(
        [
            "1. Intake & Live OSINT",
            "2. Alerts & Triage",
            "3. Entity Dossier & Network",
            "4. Money Ledger & Statements",
            "5. ER Queue & Chain of Custody",
        ]
    )

    # TAB 1: UNIVERSAL INTAKE & LIVE OSINT
    with tabs[0]:
        col_osint, col_upload = st.columns(2)

        with col_osint:
            st.subheader("Live Public OSINT Acquisition")
            st.write("Query open public registers for any company, NGO, or contractor:")
            target_q = st.text_input("Target Entity / Organization / Crypto Address", placeholder="e.g. Palantir, Lockheed Martin, Red Cross, or BTC address")
            selected_profile = st.selectbox(
                "Case Profile",
                ["auto", "crypto", "accounting", "aid", "india", "corporate"],
                index=0,
                help="Tailor OSINT connectors, lookback windows, and thresholds to the investigation type.",
            )
            selected_srcs = st.multiselect(
                "OSINT Connectors",
                ["gleif", "usaspending", "sec", "gdelt", "iati", "crypto", "crtsh", "market"],
                default=["gleif", "usaspending", "sec", "gdelt"],
                format_func=lambda x: {
                    "gleif": "GLEIF LEI & Parent Tree",
                    "usaspending": "USASpending.gov Contracts & Grants",
                    "sec": "SEC EDGAR & XBRL Facts",
                    "gdelt": "GDELT Adverse Media",
                    "iati": "IATI Development Aid & Grants",
                    "crypto": "Crypto Address / UTXO Trace (Blockstream)",
                    "crtsh": "crt.sh Certificate Transparency (SSL)",
                    "market": "Market Price & Volume Series",
                }[x],
            )
            if st.button("Acquire OSINT & Run Detectors", disabled=not target_q.strip()):
                with st.spinner(f"Querying {selected_srcs or selected_profile} for '{target_q}'..."):
                    osint_res = run_osint_enrichment(
                        store,
                        target_q.strip(),
                        sources=selected_srcs or None,
                        profile=selected_profile,
                    )
                    run_full_analysis(store)
                st.session_state["last_osint"] = osint_res
                resolved_profile = osint_res.get("profile") or osint_res.get("resolved_profile")
                profile_msg = f" (Profile: {resolved_profile})" if resolved_profile else ""
                st.success(f"Acquired records{profile_msg}: {osint_res['sources']}")
                if osint_res["errors"]:
                    st.warning(f"Warnings: {osint_res['errors']}")
                st.rerun()

            if "last_osint" in st.session_state:
                lo = st.session_state["last_osint"]
                if lo.get("xbrl_facts"):
                    st.write("**SEC EDGAR Latest XBRL Facts:**")
                    st.dataframe(pd.DataFrame(lo["xbrl_facts"]), use_container_width=True)
                if lo.get("media_articles"):
                    st.write("**GDELT Recent Media Mentions:**")
                    art_df = pd.DataFrame(lo["media_articles"])
                    cols_show = [c for c in ["seendate", "title", "domain", "url"] if c in art_df.columns]
                    st.dataframe(art_df[cols_show].head(8), use_container_width=True)

            with st.expander("OpenSanctions / Yente Live Screening"):
                yente_url = st.text_input("Yente / OpenSanctions Endpoint", value="https://api.opensanctions.org/match/default")
                yente_key = st.text_input("API Key (optional for self-hosted Yente)", type="password")
                screen_name = st.text_input("Name to Screen", value=target_q)
                if st.button("Screen Name") and screen_name.strip():
                    try:
                        res_os = fetch_opensanctions_match(screen_name.strip(), yente_url=yente_url, api_key=yente_key or None)
                        st.json(res_os["matches"][:5])
                    except Exception as exc:
                        st.error(f"Screening error: {exc}")

        with col_upload:
            st.subheader("Universal File & FollowTheMoney (.ijson) Ingest")
            uploaded = st.file_uploader("Upload ANY CSV or FollowTheMoney .ijson", type=["csv", "ijson", "jsonl"])
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                if uploaded.name.endswith((".ijson", ".jsonl")):
                    if st.button("Ingest FollowTheMoney Stream"):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".ijson") as tf:
                            tf.write(raw_bytes)
                            tmp_path = tf.name
                        counts = ingest_ftm_ijson(store, tmp_path)
                        run_full_analysis(store)
                        st.success(f"Ingested FtM stream: {counts}")
                        st.rerun()
                else:
                    df_up = pd.read_csv(uploaded)
                    st.write(f"Preview ({len(df_up)} rows, {len(df_up.columns)} columns):")
                    st.dataframe(df_up.head(5), use_container_width=True)
                    cols = list(df_up.columns)
                    kind = st.selectbox(
                        "Map Dataset As",
                        ["transactions", "ownership", "ledger", "watchlist", "payroll", "expenses", "tax_invoices", "crypto"],
                    )

                    if kind == "transactions":
                        c_src = st.selectbox("Source / Payer Column", cols)
                        c_dst = st.selectbox("Target / Payee Column", cols, index=min(1, len(cols) - 1))
                        c_amt = st.selectbox("Amount Column", cols, index=min(2, len(cols) - 1))
                        c_dt = st.selectbox("Date Column (optional)", ["<none>"] + cols)
                        c_st = st.selectbox("Status Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Transactions & Analyze"):
                            cmap = {"source": c_src, "target": c_dst, "amount": c_amt}
                            if c_dt != "<none>":
                                cmap["date"] = c_dt
                            if c_st != "<none>":
                                cmap["status"] = c_st
                            counts = ingest_mapped_dataframe(store, df_up, "transactions", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "ownership":
                        c_own = st.selectbox("Owner / Director Column", cols)
                        c_tgt = st.selectbox("Target Entity Column", cols, index=min(1, len(cols) - 1))
                        c_pct = st.selectbox("Ownership % Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Ownership & Analyze"):
                            cmap = {"owner": c_own, "target": c_tgt}
                            if c_pct != "<none>":
                                cmap["ownership_pct"] = c_pct
                            counts = ingest_mapped_dataframe(store, df_up, "ownership", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "ledger":
                        c_ent = st.selectbox("Entity Column", cols)
                        c_amt = st.selectbox("Amount Column", cols, index=min(1, len(cols) - 1))
                        c_dt = st.selectbox("Posting Date Column (optional)", ["<none>"] + cols)
                        c_inv = st.selectbox("Invoice Number Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Ledger & Analyze"):
                            cmap = {"entity": c_ent, "amount": c_amt}
                            if c_dt != "<none>":
                                cmap["date"] = c_dt
                            if c_inv != "<none>":
                                cmap["invoice_number"] = c_inv
                            counts = ingest_mapped_dataframe(store, df_up, "ledger", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "watchlist":
                        c_name = st.selectbox("Watchlist Name Column", cols)
                        if st.button("Screen Active Entities Against Watchlist"):
                            w_df = pd.DataFrame({"name": df_up[c_name], "list_name": uploaded.name})
                            w_alerts, w_matches = screen_entities_against_watchlist(entities_df, w_df)
                            st.write(f"Found {len(w_matches)} watchlist matches:")
                            st.dataframe(w_matches, use_container_width=True)
                    elif kind == "payroll":
                        c_emp = st.selectbox("Employee ID / Name Column", cols)
                        c_er = st.selectbox("Employer Entity Column", cols, index=min(1, len(cols) - 1))
                        c_pay = st.selectbox("Gross Pay USD Column", cols, index=min(2, len(cols) - 1))
                        c_role = st.selectbox("Role Column (optional)", ["<none>"] + cols)
                        c_dept = st.selectbox("Department Column (optional)", ["<none>"] + cols)
                        c_bank = st.selectbox("Bank Account Column (optional)", ["<none>"] + cols)
                        c_hr = st.selectbox("HR Status Column (optional)", ["<none>"] + cols)
                        c_pdt = st.selectbox("Pay Date Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Payroll & Analyze"):
                            cmap = {"employee": c_emp, "employer": c_er, "gross_pay": c_pay}
                            for key, val in [("role", c_role), ("department", c_dept), ("bank_account", c_bank), ("hr_status", c_hr), ("pay_date", c_pdt)]:
                                if val != "<none>":
                                    cmap[key] = val
                            counts = ingest_mapped_dataframe(store, df_up, "payroll", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "expenses":
                        c_emp = st.selectbox("Employee ID / Name Column", cols)
                        c_er = st.selectbox("Employer Entity Column", cols, index=min(1, len(cols) - 1))
                        c_amt = st.selectbox("Amount USD Column", cols, index=min(2, len(cols) - 1))
                        c_cat = st.selectbox("Category Column (optional)", ["<none>"] + cols)
                        c_cdt = st.selectbox("Claim Date Column (optional)", ["<none>"] + cols)
                        c_merch = st.selectbox("Merchant Column (optional)", ["<none>"] + cols)
                        c_phash = st.selectbox("Receipt pHash Column (optional)", ["<none>"] + cols)
                        c_app = st.selectbox("Approver ID Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Expenses & Analyze"):
                            cmap = {"employee": c_emp, "employer": c_er, "amount": c_amt}
                            for key, val in [("category", c_cat), ("claim_date", c_cdt), ("merchant", c_merch), ("receipt_phash", c_phash), ("approver", c_app)]:
                                if val != "<none>":
                                    cmap[key] = val
                            counts = ingest_mapped_dataframe(store, df_up, "expenses", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "tax_invoices":
                        c_sel = st.selectbox("Seller Entity Column", cols)
                        c_buy = st.selectbox("Buyer Entity Column", cols, index=min(1, len(cols) - 1))
                        c_net = st.selectbox("Net Amount USD Column", cols, index=min(2, len(cols) - 1))
                        c_idt = st.selectbox("Invoice Date Column (optional)", ["<none>"] + cols)
                        c_comm = st.selectbox("Commodity Code Column (optional)", ["<none>"] + cols)
                        c_stax = st.selectbox("Supplier Reported Tax Column (optional)", ["<none>"] + cols)
                        c_btax = st.selectbox("Buyer Claimed Tax Column (optional)", ["<none>"] + cols)
                        c_xb = st.selectbox("Cross-Border Flag Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Tax Invoices & Analyze"):
                            cmap = {"seller": c_sel, "buyer": c_buy, "net_amount": c_net}
                            for key, val in [
                                ("invoice_date", c_idt),
                                ("commodity_code", c_comm),
                                ("supplier_reported_tax", c_stax),
                                ("buyer_claimed_tax", c_btax),
                                ("is_cross_border", c_xb),
                            ]:
                                if val != "<none>":
                                    cmap[key] = val
                            counts = ingest_mapped_dataframe(store, df_up, "tax_invoices", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()
                    elif kind == "crypto":
                        c_in = st.selectbox("Input Addresses Column", cols)
                        c_out = st.selectbox("Output Addresses Column", cols, index=min(1, len(cols) - 1))
                        c_val = st.selectbox("Total Value USD Column", cols, index=min(2, len(cols) - 1))
                        c_tx = st.selectbox("Transaction Hash Column (optional)", ["<none>"] + cols)
                        c_chn = st.selectbox("Chain Column (optional)", ["<none>"] + cols)
                        c_ts = st.selectbox("Block Timestamp Column (optional)", ["<none>"] + cols)
                        c_tag = st.selectbox("TX Tag Column (optional)", ["<none>"] + cols)
                        if st.button("Ingest Crypto Transactions & Analyze"):
                            cmap = {"input_addresses": c_in, "output_addresses": c_out, "total_value_usd": c_val}
                            for key, val in [("tx_hash", c_tx), ("chain", c_chn), ("block_timestamp", c_ts), ("tx_tag", c_tag)]:
                                if val != "<none>":
                                    cmap[key] = val
                            counts = ingest_mapped_dataframe(store, df_up, "crypto", cmap, uploaded.name, raw_bytes)
                            run_full_analysis(store)
                            st.success(f"Ingested: {counts}")
                            st.rerun()

    # TAB 2: ALERTS & TRIAGE
    with tabs[1]:
        if alerts_df.empty:
            st.info("No alerts yet. Acquire OSINT data or upload a dataset in Tab 1.")
        else:
            patterns = sorted(alerts_df["pattern_code"].unique().tolist())
            selected_patterns = st.multiselect("Filter by Pattern", patterns, default=patterns)
            filtered = alerts_df[alerts_df["pattern_code"].isin(selected_patterns)]
            for _, row in filtered.iterrows():
                q_val = row["fdr_adjusted_p"]
                q_str = f"{q_val:.4f}" if pd.notna(q_val) else "n/a"
                with st.expander(
                    f"[Pattern {row['pattern_code']}] {row['title']} "
                    f"(Score: {row['score']:.2f} | Tier: {row['evidence_tier']} | FDR q={q_str} | {row['review_status']})"
                ):
                    st.write(row["summary"])
                    if row["legal_relevance"]:
                        st.caption(f"**Legal/Control Relevance:** {row['legal_relevance']}")
                    caveats = json.loads(row["caveats"] or "[]")
                    if caveats:
                        st.caption(f"**Caveats:** {' '.join(caveats)}")
                    b1, b2, _ = st.columns([1, 1, 6])
                    if b1.button("Approve", key=f"app_{row['alert_id']}"):
                        store.update_alert_status(row["alert_id"], ReviewStatus.APPROVED)
                        st.rerun()
                    if b2.button("Reject", key=f"rej_{row['alert_id']}"):
                        store.update_alert_status(row["alert_id"], ReviewStatus.REJECTED)
                        st.rerun()

    # TAB 3: ENTITY DOSSIER & NETWORK
    with tabs[2]:
        if entities_df.empty:
            st.info("No entities in workspace yet.")
        else:
            ent_options = {"<All Entities>": None}
            for _, er in entities_df.iterrows():
                ent_options[f"{er['name']} ({er['entity_id']})"] = str(er["entity_id"])
            choice = st.selectbox("Focus Entity Dossier", list(ent_options.keys()))
            focus_id = ent_options[choice]

            st.plotly_chart(_render_network_figure(entities_df, rels_df, focus_id=focus_id), use_container_width=True)

            if focus_id:
                e_row = entities_df[entities_df["entity_id"] == focus_id].iloc[0].to_dict()
                st.subheader(f"Dossier: {e_row['name']}")
                st.json({k: v for k, v in e_row.items() if v is not None and str(v) != "nan"})

            _, metrics_a = detect_intermediaries(entities_df, rels_df, money_df, rewiring_iterations=30)
            if not metrics_a.empty:
                st.subheader("Intermediary Centrality & Pass-Through Metrics (Pattern A)")
                st.dataframe(metrics_a, use_container_width=True)

    # TAB 4: MONEY LEDGER & FORENSIC LAB
    with tabs[3]:
        lab_tabs = st.tabs(
            [
                "Ledger, Benford & Procurement",
                "Payroll & Expenses (H)",
                "AML & Crypto (J/O)",
                "Related-Party & Shells (L/M)",
                "VAT / Tax Carousel (R)",
                "Financial Statements & M-Score (I)",
                "NGO Grants & Funding (Q)",
                "Document Forensics (E/P)",
                "3-Way SoD & Audit Trail (S)",
                "CM-THF Forensics",
            ]
        )

        with lab_tabs[0]:
            _, funnel_df = analyze_stage_aware_ledger(entities_df, money_df)
            if not funnel_df.empty:
                st.subheader("Stage-Aware Money Ledger (Pattern C — Never Sums Across Statuses)")
                st.dataframe(funnel_df, use_container_width=True)
            else:
                st.info("No money ledger records loaded yet.")

            if not ledger_df.empty:
                _, benford_res = analyze_ledger_forensics(ledger_df)
                d1 = benford_res.get("first_digit", {})
                if "digits" in d1:
                    st.subheader(f"Benford First-Digit Test — {d1['conformity']} (MAD={d1['mad']:.4f})")
                    fig_b = go.Figure(
                        data=[
                            go.Bar(name="Observed", x=d1["digits"], y=d1["observed_freq"]),
                            go.Scatter(name="Benford Expected", x=d1["digits"], y=d1["expected_freq"], mode="lines+markers"),
                        ]
                    )
                    fig_b.update_layout(height=320)
                    st.plotly_chart(fig_b, use_container_width=True)

            if not tenders_df.empty:
                _, proc_df = detect_procurement_risks(entities_df, tenders_df)
                st.subheader("Procurement Corruption Risk Indicators (Fazekas CRI)")
                st.dataframe(proc_df, use_container_width=True)
            _render_procurement_cobidding_panel(tenders_df, entities_df, alerts_df)

        with lab_tabs[1]:
            _render_payroll_expenses_panel(store, alerts_df)

        with lab_tabs[2]:
            _render_aml_crypto_panel(store, money_df, alerts_df)

        with lab_tabs[3]:
            _render_related_party_shell_panel(entities_df, rels_df, money_df, alerts_df)

        with lab_tabs[4]:
            _render_tax_carousel_panel(store, entities_df, alerts_df)

        with lab_tabs[5]:
            _render_financial_statements_panel(store, entities_df, alerts_df)

            with st.expander("Manual Beneish M-Score & Altman Z-Score Calculator (Domain I)"):
                col_c, col_p = st.columns(2)
                with col_c:
                    sales_c = st.number_input("Current Sales", value=1_200_000.0)
                    rec_c = st.number_input("Current Receivables", value=320_000.0)
                    cogs_c = st.number_input("Current COGS", value=700_000.0)
                    ni_c = st.number_input("Current Net Income", value=180_000.0)
                    cfo_c = st.number_input("Current Operating Cash Flow", value=40_000.0)
                    ta_c = st.number_input("Current Total Assets", value=2_000_000.0)
                with col_p:
                    sales_p = st.number_input("Prior Sales", value=950_000.0)
                    rec_p = st.number_input("Prior Receivables", value=180_000.0)
                    cogs_p = st.number_input("Prior COGS", value=550_000.0)
                    ta_p = st.number_input("Prior Total Assets", value=1_700_000.0)
                if st.button("Compute Beneish M-Score"):
                    curr_d = {
                        "receivables": rec_c, "sales": sales_c, "cogs": cogs_c,
                        "current_assets": ta_c * 0.4, "ppe": ta_c * 0.4, "total_assets": ta_c,
                        "depreciation": ta_c * 0.05, "sga": sales_c * 0.15, "total_debt": ta_c * 0.3,
                        "net_income": ni_c, "cfo": cfo_c,
                    }
                    prev_d = {
                        "receivables": rec_p, "sales": sales_p, "cogs": cogs_p,
                        "current_assets": ta_p * 0.4, "ppe": ta_p * 0.4, "total_assets": ta_p,
                        "depreciation": ta_p * 0.05, "sga": sales_p * 0.15, "total_debt": ta_p * 0.3,
                        "net_income": ni_c * 0.8, "cfo": ni_c * 0.8,
                    }
                    m_res = compute_beneish_m_score(curr_d, prev_d)
                    st.write(m_res)

        with lab_tabs[6]:
            _render_ngo_grants_panel(store, entities_df, money_df, alerts_df)

        with lab_tabs[7]:
            _render_document_forensics_panel(store, entities_df, alerts_df)

        with lab_tabs[8]:
            _render_sod_audit_panel(store, ledger_df, alerts_df)

        with lab_tabs[9]:
            _render_cmthf_panel(store, entities_df, alerts_df)

    # TAB 5: ER QUEUE & CHAIN OF CUSTODY
    with tabs[4]:
        st.subheader("Entity Resolution Review Queue (`same_as` edges)")
        if same_as_df.empty:
            st.info("No entity-resolution candidate pairs.")
        else:
            for _, row in same_as_df.iterrows():
                col1, col2, col3 = st.columns([5, 1, 1])
                col1.write(
                    f"`{row['entity_id_a']}` <-> `{row['entity_id_b']}` | "
                    f"Score: **{row['match_score']:.2f}** | `{row['review_status']}` | {row['match_reasons']}"
                )
                if col2.button("Merge", key=f"m_{row['edge_id']}"):
                    store.update_same_as_status(row["edge_id"], ReviewStatus.APPROVED)
                    st.rerun()
                if col3.button("Reject", key=f"r_{row['edge_id']}"):
                    store.update_same_as_status(row["edge_id"], ReviewStatus.REJECTED)
                    st.rerun()

        st.subheader("Source Document Registry (SHA-256)")
        st.dataframe(store.get_df("source_documents"), use_container_width=True)

        st.subheader("Append-Only Audit Log")
        st.dataframe(store.get_df("audit_log").tail(50), use_container_width=True)

    store.close()


if __name__ == "__main__":
    main()
