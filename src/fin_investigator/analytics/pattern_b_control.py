"""Pattern B: Common control, bitemporal UBO traversal, and circular ownership detector."""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import networkx as nx
import pandas as pd

from fin_investigator.config import DEFAULT_UBO_THRESHOLD
from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe


def _is_active_on(valid_from: date | None, valid_to: date | None, on_date: date | None) -> bool:
    if on_date is None:
        return True
    if valid_from and on_date < valid_from:
        return False
    if valid_to and on_date > valid_to:
        return False
    return True


def detect_common_control(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    money_df: pd.DataFrame,
    ubo_threshold: float = DEFAULT_UBO_THRESHOLD,
    nominee_min_appointments: int = 4,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect shared beneficial owners/directors, circular ownership, and bitemporal overlap."""
    if entities_df.empty or relationships_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    ctrl_rels = relationships_df[
        relationships_df["rel_type"].isin(["ownership", "directorship"])
    ].copy()
    if ctrl_rels.empty:
        return [], pd.DataFrame()

    g_own = nx.DiGraph()
    for _, r in ctrl_rels.iterrows():
        u = str(r["source_entity_id"])
        v = str(r["target_entity_id"])
        pct = float(r["ownership_pct"]) / 100.0 if pd.notna(r["ownership_pct"]) else None
        if pct is None and r["rel_type"] == "ownership":
            pct = 1.0
        g_own.add_edge(
            u,
            v,
            rel_id=str(r["rel_id"]),
            rel_type=str(r["rel_type"]),
            pct=pct,
            valid_from=parse_date_safe(r.get("valid_from")),
            valid_to=parse_date_safe(r.get("valid_to")),
            source_id=str(r["source_id"]),
            evidence_tier=str(r["evidence_tier"]),
        )

    alerts: list[Alert] = []

    # 1. Circular ownership detection
    for cycle in nx.simple_cycles(g_own):
        if len(cycle) >= 2:
            names = [entity_lookup.get(n, {}).get("name", n) for n in cycle]
            edge_ids = [
                g_own[cycle[i]][cycle[(i + 1) % len(cycle)]]["rel_id"] for i in range(len(cycle))
            ]
            alerts.append(
                Alert(
                    pattern_code="B",
                    hypothesis_id="H_PATTERN_B_CYCLE",
                    title=f"Circular ownership structure ({len(cycle)} entities)",
                    summary=f"Cycle detected: {' -> '.join(names)} -> {names[0]}.",
                    entity_ids=cycle,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    score=0.90,
                    p_value=0.005,
                    counterfactual_edges=edge_ids,
                    legal_relevance="Circular ownership obscures beneficial ownership (BODS/FATF indicator).",
                    caveats=["Verify whether cross-shareholdings are lawful treasury/group holdings."],
                )
            )

    # 2. Nominee director indicator
    dir_counts: dict[str, list[str]] = defaultdict(list)
    for u, v, data in g_own.edges(data=True):
        if data["rel_type"] == "directorship":
            dir_counts[u].append(v)

    for person_id, targets in dir_counts.items():
        if len(targets) >= nominee_min_appointments:
            pname = entity_lookup.get(person_id, {}).get("name", person_id)
            alerts.append(
                Alert(
                    pattern_code="B",
                    hypothesis_id="H_PATTERN_B_NOMINEE",
                    title=f"High-appointment director (nominee indicator): {pname}",
                    summary=f"{pname} holds {len(targets)} concurrent directorships in the graph.",
                    entity_ids=[person_id] + targets,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    score=min(1.0, 0.5 + 0.08 * len(targets)),
                    p_value=0.02,
                    legal_relevance="Nominee director indicator; assess actual operational control.",
                    caveats=["Corporate secretarial officers may legitimately sit on multiple boards."],
                )
            )

    # 3. UBO traversal & common control at transaction time
    # Map target_entity -> list of (controller_id, effective_pct, route_type, edge_ids, valid_from, valid_to)
    controllers_of: dict[str, list[dict]] = defaultdict(list)
    all_nodes = list(g_own.nodes())
    for src in all_nodes:
        if g_own.in_degree(src) > 0 and entity_lookup.get(src, {}).get("entity_type") != "person":
            # Only root controllers or persons
            continue
        for dst in all_nodes:
            if src == dst:
                continue
            for path in nx.all_simple_paths(g_own, src, dst, cutoff=5):
                eff_pct = 1.0
                has_own = False
                has_dir = False
                eids = []
                vf_list = []
                vt_list = []
                for idx in range(len(path) - 1):
                    ed = g_own[path[idx]][path[idx + 1]]
                    eids.append(ed["rel_id"])
                    if ed["valid_from"]:
                        vf_list.append(ed["valid_from"])
                    if ed["valid_to"]:
                        vt_list.append(ed["valid_to"])
                    if ed["rel_type"] == "ownership" and ed["pct"] is not None:
                        eff_pct *= ed["pct"]
                        has_own = True
                    else:
                        has_dir = True
                if (has_own and eff_pct >= ubo_threshold) or has_dir:
                    controllers_of[dst].append(
                        {
                            "controller_id": src,
                            "effective_pct": round(eff_pct * 100.0, 2) if has_own else None,
                            "route": "ownership" if not has_dir else "control_or_directorship",
                            "edge_ids": eids,
                            "valid_from": max(vf_list) if vf_list else None,
                            "valid_to": min(vt_list) if vt_list else None,
                        }
                    )

    # Group by controller to find common-control pairs that also transact with each other
    by_controller: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    ubo_rows = []
    for target, ctrls in controllers_of.items():
        for c in ctrls:
            by_controller[c["controller_id"]].append((target, c))
            ubo_rows.append(
                {
                    "controller_id": c["controller_id"],
                    "controller_name": entity_lookup.get(c["controller_id"], {}).get(
                        "name", c["controller_id"]
                    ),
                    "target_entity_id": target,
                    "target_name": entity_lookup.get(target, {}).get("name", target),
                    "effective_pct": c["effective_pct"],
                    "route": c["route"],
                    "valid_from": str(c["valid_from"]) if c["valid_from"] else None,
                    "valid_to": str(c["valid_to"]) if c["valid_to"] else None,
                }
            )

    # Check if two commonly controlled entities have money flows between them during overlap
    tx_pairs: list[tuple[str, str, date | None, float]] = []
    if not money_df.empty:
        for _, m in money_df.iterrows():
            tx_pairs.append(
                (
                    str(m["source_entity_id"]),
                    str(m["target_entity_id"]),
                    parse_date_safe(m.get("event_date")),
                    float(m["amount_usd"]),
                )
            )

    seen_pairs: set[tuple[str, str, str]] = set()
    for ctrl_id, controlled_list in by_controller.items():
        controlled_ids = {t for t, _ in controlled_list}
        if len(controlled_ids) < 2:
            continue
        for src, dst, tx_date, amt in tx_pairs:
            if src in controlled_ids and dst in controlled_ids and src != dst:
                # Bitemporal check
                c_src = next(c for t, c in controlled_list if t == src)
                c_dst = next(c for t, c in controlled_list if t == dst)
                if _is_active_on(c_src["valid_from"], c_src["valid_to"], tx_date) and _is_active_on(
                    c_dst["valid_from"], c_dst["valid_to"], tx_date
                ):
                    key = (ctrl_id, min(src, dst), max(src, dst))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    ctrl_name = entity_lookup.get(ctrl_id, {}).get("name", ctrl_id)
                    s_name = entity_lookup.get(src, {}).get("name", src)
                    d_name = entity_lookup.get(dst, {}).get("name", dst)
                    alerts.append(
                        Alert(
                            pattern_code="B",
                            hypothesis_id="H_PATTERN_B_COMMON_CTRL",
                            title=f"Bitemporal common control across transacting entities: {ctrl_name}",
                            summary=(
                                f"{ctrl_name} held control/ownership over both {s_name} and {d_name} "
                                f"at transaction date {tx_date} (amount=${amt:,.2f})."
                            ),
                            entity_ids=[ctrl_id, src, dst],
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            score=0.88,
                            p_value=0.01,
                            counterfactual_edges=c_src["edge_ids"] + c_dst["edge_ids"],
                            legal_relevance="Related-party transaction / undisclosed conflict of interest.",
                            caveats=["Inter-company transfers may be legitimate group treasury operations if disclosed."],
                        )
                    )

    ubo_df = pd.DataFrame(ubo_rows)
    return alerts, ubo_df
