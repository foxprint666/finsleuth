"""Domains J & O: AML money-flow typologies and cryptocurrency UTXO/taint analytics."""

from __future__ import annotations

import json
from collections import defaultdict

import networkx as nx
import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe

MIXER_TAGS = {"mixer", "tumbler", "coinjoin", "bridge"}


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


def _canonical_cycle(cycle: list[str]) -> tuple[str, ...]:
    if not cycle:
        return ()
    min_idx = min(range(len(cycle)), key=lambda i: cycle[i])
    return tuple(cycle[min_idx:] + cycle[:min_idx])


def detect_aml_and_crypto_anomalies(
    entities_df: pd.DataFrame,
    money_df: pd.DataFrame,
    crypto_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect AML structuring, rapid pass-through, fan hubs, round-tripping, taint, and crypto clusters/peel/mixers."""
    if money_df.empty and crypto_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # ── Domain J: AML Typologies on money_records ────────────────────────
    if not money_df.empty:
        if "status" in money_df.columns:
            paid_df = money_df[money_df["status"].isin(["paid", "received", "delivered_verified"])].copy()
        else:
            paid_df = money_df.copy()

        if not paid_df.empty:
            paid_df["parsed_date"] = paid_df["event_date"].apply(parse_date_safe)
            seed_tainted: set[str] = set()

            # 1. Structuring / Smurfing just below $10,000 ($8,000 <= amt < $10,000)
            smurf_df = paid_df[(paid_df["amount_usd"] >= 8_000.0) & (paid_df["amount_usd"] < 10_000.0)]
            for (src, dst), grp in smurf_df.groupby(["source_entity_id", "target_entity_id"]):
                if len(grp) >= 3:
                    src_s, dst_s = str(src), str(dst)
                    src_name = entity_lookup.get(src_s, {}).get("name", src_s)
                    dst_name = entity_lookup.get(dst_s, {}).get("name", dst_s)
                    tot = float(grp["amount_usd"].sum())
                    seed_tainted.add(src_s)
                    findings.append(
                        {
                            "domain": "J",
                            "finding_type": "aml_structuring",
                            "entity_id": src_s,
                            "entity_name": f"{src_name} -> {dst_name}",
                            "detail": f"{len(grp)} transfers in [$8k, $10k) totaling ${tot:,.2f}",
                            "score": 0.87,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="J",
                            hypothesis_id="H_AML_STRUCTURING",
                            title=f"Structuring / smurfing below $10k CTR threshold: {src_name}",
                            summary=(
                                f"{len(grp)} payments between $8,000 and $9,999.99 from {src_name} to {dst_name} "
                                f"totaling ${tot:,.2f}."
                            ),
                            entity_ids=[src_s, dst_s],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            source_ids=sorted(grp["source_id"].dropna().astype(str).unique().tolist()),
                            score=0.87,
                            p_value=0.008,
                            legal_relevance="Potential BSA/AML structuring to evade $10,000 currency/wire reporting thresholds.",
                            caveats=["Verify whether installment contracts or standard unit pricing explain repeated amounts."],
                        )
                    )

            # Build directed graph for velocity, fan-in/out, cycles, and taint
            g = nx.DiGraph()
            in_txs: dict[str, list[tuple]] = defaultdict(list)
            out_txs: dict[str, list[tuple]] = defaultdict(list)
            out_totals: dict[str, float] = defaultdict(float)

            for _, m in paid_df.iterrows():
                u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
                amt = float(m["amount_usd"])
                dt = m["parsed_date"]
                src_id = str(m.get("source_id", "manual"))
                if u != v:
                    if g.has_edge(u, v):
                        g[u][v]["weight"] += amt
                    else:
                        g.add_edge(u, v, weight=amt)
                in_txs[v].append((dt, amt, u, src_id))
                out_txs[u].append((dt, amt, v, src_id))
                out_totals[u] += amt

            # 2. Rapid pass-through velocity
            for node in g.nodes():
                if bool(entity_lookup.get(node, {}).get("expected_intermediary", False)):
                    continue
                ins = [x for x in in_txs.get(node, []) if x[0] is not None]
                outs = [x for x in out_txs.get(node, []) if x[0] is not None]
                if not ins or not outs:
                    continue
                in_sum = sum(x[1] for x in ins)
                out_sum = sum(x[1] for x in outs)
                ratio = min(in_sum, out_sum) / max(in_sum, out_sum) if max(in_sum, out_sum) > 0 else 0.0
                if ratio < 0.75:
                    continue
                # Nearest forward outflow delta in days
                min_deltas = []
                for dt_in, _, _, _ in ins:
                    fwd = [(dt_out - dt_in).days for dt_out, _, _, _ in outs if 0 <= (dt_out - dt_in).days <= 3]
                    if fwd:
                        min_deltas.append(min(fwd))
                if min_deltas:
                    avg_lag = sum(min_deltas) / len(min_deltas)
                    name = entity_lookup.get(node, {}).get("name", node)
                    findings.append(
                        {
                            "domain": "J",
                            "finding_type": "rapid_passthrough_velocity",
                            "entity_id": node,
                            "entity_name": name,
                            "detail": f"Pass-through ratio={ratio:.2f}, avg transit lag={avg_lag:.1f}d",
                            "score": 0.80,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="J",
                            hypothesis_id="H_AML_VELOCITY",
                            title=f"Rapid pass-through velocity ({avg_lag:.1f}d transit): {name}",
                            summary=(
                                f"{name} received ${in_sum:,.2f} and disbursed ${out_sum:,.2f} "
                                f"(pass-through={ratio:.2f}) within <=3 days."
                            ),
                            entity_ids=[node],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            source_ids=sorted({x[3] for x in ins + outs}),
                            score=0.80,
                            p_value=0.02,
                            legal_relevance="Rapid layering / pass-through account behavior without commercial retention.",
                            caveats=["Clearinghouses, escrow agents, or payroll processors can exhibit fast transit."],
                        )
                    )

            # 3. Fan-in / Fan-out hubs
            for node in g.nodes():
                if bool(entity_lookup.get(node, {}).get("expected_intermediary", False)):
                    continue
                indeg, outdeg = g.in_degree(node), g.out_degree(node)
                is_fan_in = indeg >= 4 and outdeg >= 1
                is_fan_out = outdeg >= 4 and indeg >= 1
                if is_fan_in or is_fan_out:
                    name = entity_lookup.get(node, {}).get("name", node)
                    kind = "fan_in_collector" if indeg >= outdeg else "fan_out_distributor"
                    findings.append(
                        {
                            "domain": "J",
                            "finding_type": kind,
                            "entity_id": node,
                            "entity_name": name,
                            "detail": f"in_degree={indeg}, out_degree={outdeg}",
                            "score": 0.74,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="J",
                            hypothesis_id="H_AML_FAN_HUB",
                            title=f"AML {kind.replace('_', ' ')} hub: {name}",
                            summary=f"{name} exhibits {kind} topology (in_degree={indeg}, out_degree={outdeg}).",
                            entity_ids=[node],
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            score=0.74,
                            p_value=0.025,
                            legal_relevance="Concentration/dispersion hub typical of mule networks or layering.",
                            caveats=["Legitimate marketplaces or regional distributors also form star topologies."],
                        )
                    )

            # 4. Directed cycles / round-tripping
            seen_cycles: set[tuple[str, ...]] = set()
            for cyc in nx.simple_cycles(g):
                if 2 <= len(cyc) <= 6:
                    canon = _canonical_cycle(cyc)
                    if canon in seen_cycles:
                        continue
                    seen_cycles.add(canon)
                    seed_tainted.update(canon)
                    names = [entity_lookup.get(n, {}).get("name", n) for n in canon]
                    findings.append(
                        {
                            "domain": "J",
                            "finding_type": "aml_round_trip_cycle",
                            "entity_id": canon[0],
                            "entity_name": " -> ".join(names),
                            "detail": f"Directed money cycle of length {len(canon)}",
                            "score": 0.92,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="J",
                            hypothesis_id="H_AML_ROUND_TRIP",
                            title=f"Round-trip money cycle ({len(canon)} entities)",
                            summary=f"Circular funds flow detected: {' -> '.join(names)} -> {names[0]}.",
                            entity_ids=list(canon),
                            evidence_tier=EvidenceTier.CORROBORATED,
                            score=0.92,
                            p_value=0.005,
                            legal_relevance="Round-tripping / wash-transaction indicator for layering or artificial revenue.",
                            caveats=["Confirm whether mutual trade credits or unrelated return refunds occurred."],
                        )
                    )
                    if len(seen_cycles) >= 10:
                        break

            # 5. Poison & Haircut taint propagation
            if seed_tainted:
                poison: dict[str, float] = {n: (1.0 if n in seed_tainted else 0.0) for n in g.nodes()}
                haircut: dict[str, float] = {n: (1.0 if n in seed_tainted else 0.0) for n in g.nodes()}
                sorted_tx = paid_df.sort_values("event_date")
                for _, m in sorted_tx.iterrows():
                    u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
                    amt = float(m["amount_usd"])
                    if u == v or out_totals.get(u, 0.0) <= 0:
                        continue
                    if poison.get(u, 0.0) > 0:
                        poison[v] = 1.0
                    share = min(1.0, amt / out_totals[u])
                    prop = haircut.get(u, 0.0) * share
                    if prop > 0:
                        haircut[v] = min(1.0, max(haircut.get(v, 0.0), prop))

                tainted_downstream = [
                    n for n, h in haircut.items() if n not in seed_tainted and h >= 0.25
                ]
                if tainted_downstream:
                    names = [entity_lookup.get(n, {}).get("name", n) for n in tainted_downstream]
                    findings.append(
                        {
                            "domain": "J",
                            "finding_type": "taint_propagation",
                            "entity_id": tainted_downstream[0],
                            "entity_name": ", ".join(names),
                            "detail": f"{len(tainted_downstream)} downstream entities with haircut taint >= 0.25",
                            "score": 0.76,
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="J",
                            hypothesis_id="H_AML_TAINT",
                            title=f"AML taint propagation to {len(tainted_downstream)} downstream entities",
                            summary=(
                                f"Poison/haircut taint from flagged AML sources reached: "
                                + ", ".join(f"{entity_lookup.get(n, {}).get('name', n)} ({haircut[n]:.2f})" for n in tainted_downstream[:5])
                            ),
                            entity_ids=tainted_downstream,
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            score=0.76,
                            p_value=0.03,
                            legal_relevance="Downstream proceeds-of-crime tracing under poison and haircut accounting models.",
                            caveats=["Commingled operating accounts require forensic tracing of lowest intermediate balance."],
                        )
                    )

    # ── Domain O: Cryptocurrency UTXO & Mixer Analytics ──────────────────
    if not crypto_df.empty:
        # 1. Common-input-ownership clustering via Union-Find
        parent: dict[str, str] = {}

        def _find(x: str) -> str:
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        def _union(a: str, b: str) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        tx_records = []
        for _, row in crypto_df.iterrows():
            inputs = [str(a) for a in _parse_json_list(row.get("input_addresses_json"))]
            outputs = [str(a) for a in _parse_json_list(row.get("output_addresses_json"))]
            out_amts = [float(x) for x in _parse_json_list(row.get("output_amounts_json"))]
            tx_records.append((row, inputs, outputs, out_amts))
            for addr in inputs:
                parent.setdefault(addr, addr)
            for i in range(1, len(inputs)):
                _union(inputs[0], inputs[i])

        clusters: dict[str, set[str]] = defaultdict(set)
        for addr in parent:
            clusters[_find(addr)].add(addr)
        multi_clusters = [sorted(c) for c in clusters.values() if len(c) >= 3]
        for idx, cl in enumerate(multi_clusters):
            findings.append(
                {
                    "domain": "O",
                    "finding_type": "common_input_cluster",
                    "entity_id": cl[0],
                    "entity_name": f"WalletCluster-{idx+1} ({len(cl)} addrs)",
                    "detail": f"Addresses co-spent as inputs: {', '.join(cl[:5])}",
                    "score": 0.78,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="O",
                    hypothesis_id="H_CRYPTO_CLUSTER",
                    title=f"Common-input-ownership wallet cluster ({len(cl)} addresses)",
                    summary=f"Multi-input UTXO co-spending links {len(cl)} addresses: {', '.join(cl[:5])}.",
                    entity_ids=cl[:10],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    source_ids=sorted(crypto_df["source_id"].dropna().astype(str).unique().tolist()),
                    score=0.78,
                    p_value=0.02,
                    legal_relevance="Common-input-ownership heuristic links distinct pseudonymous addresses to one controller.",
                    caveats=["CoinJoin or PayJoin transactions violate the common-input-ownership assumption."],
                )
            )

        # 2. Peel-chain detection (explicit tx_tag == 'peel' OR structural 1-in 2-out sequential chain)
        peel_rows = []
        output_to_tx: dict[str, list[str]] = defaultdict(list)
        for row, inputs, outputs, out_amts in tx_records:
            tag = str(row.get("tx_tag") or "").strip().lower()
            is_peel_shape = False
            if len(outputs) == 2 and len(out_amts) == 2 and float(row["total_value_usd"]) > 0:
                hi, lo = max(out_amts), min(out_amts)
                if lo / float(row["total_value_usd"]) <= 0.25 and hi / float(row["total_value_usd"]) >= 0.70:
                    is_peel_shape = True
            if tag == "peel" or is_peel_shape:
                peel_rows.append(row)
            for o in outputs:
                output_to_tx[o].append(str(row["tx_hash"]))

        if len(peel_rows) >= 2:
            peel_hashes = [str(r["tx_hash"]) for r in peel_rows]
            peel_val = sum(float(r["total_value_usd"]) for r in peel_rows)
            findings.append(
                {
                    "domain": "O",
                    "finding_type": "crypto_peel_chain",
                    "entity_id": peel_hashes[0],
                    "entity_name": f"PeelChain ({len(peel_rows)} hops)",
                    "detail": f"Hops={peel_hashes[:5]}, cumulative volume=${peel_val:,.2f}",
                    "score": 0.86,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="O",
                    hypothesis_id="H_CRYPTO_PEEL_CHAIN",
                    title=f"Crypto peel-chain layering ({len(peel_rows)} hops)",
                    summary=f"Detected {len(peel_rows)} peel-chain transactions totaling ${peel_val:,.2f}.",
                    entity_ids=peel_hashes[:10],
                    evidence_tier=EvidenceTier.CORROBORATED,
                    source_ids=sorted({str(r["source_id"]) for r in peel_rows if pd.notna(r.get("source_id"))}),
                    score=0.86,
                    p_value=0.01,
                    legal_relevance="Sequential small-output peeling indicates automated laundering/cash-out.",
                    caveats=["Exchange hot-wallet batching can occasionally resemble peel-chain change outputs."],
                )
            )

        # 3. Mixer / Bridge indicators
        for row, inputs, outputs, _ in tx_records:
            tag = str(row.get("tx_tag") or "").strip().lower()
            if tag in MIXER_TAGS:
                txh = str(row["tx_hash"])
                val = float(row["total_value_usd"])
                findings.append(
                    {
                        "domain": "O",
                        "finding_type": f"crypto_{tag}",
                        "entity_id": txh,
                        "entity_name": f"{tag.upper()} tx {txh[:12]}",
                        "detail": f"Chain={row['chain']}, value=${val:,.2f}, inputs={len(inputs)}, outputs={len(outputs)}",
                        "score": 0.90,
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="O",
                        hypothesis_id="H_CRYPTO_MIXER",
                        title=f"High-risk crypto {tag} interaction: {txh[:14]}...",
                        summary=f"Transaction {txh} on {row['chain']} tagged '{tag}' for ${val:,.2f}.",
                        entity_ids=[txh] + inputs[:3] + outputs[:3],
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        source_ids=[str(row["source_id"])] if pd.notna(row.get("source_id")) else [],
                        score=0.90,
                        p_value=0.005,
                        legal_relevance="Obfuscation via mixer/bridge breaks deterministic UTXO tracing.",
                        caveats=["Privacy-preserving protocols may be used for non-illicit personal security."],
                    )
                )

    return alerts, pd.DataFrame(findings)
