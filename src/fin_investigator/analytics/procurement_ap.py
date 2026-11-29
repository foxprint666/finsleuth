"""Domains G & K: Accounts payable duplicate/bunching/gap/vendor-overlap tests and Fazekas/bid-rigging procurement indicators."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.stats import kurtosis

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup


def _parse_list_field(row: pd.Series, primary: str, json_col: str) -> list:
    """Extract a list from either a native list column or a JSON-encoded string column."""
    raw = row.get(primary)
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        raw = row.get(json_col)
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, np.ndarray)):
        return list(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            return list(parsed) if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def detect_ap_anomalies(
    entities_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect fuzzy duplicate invoices and threshold-avoidance bunching."""
    if ledger_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # 1. Fuzzy duplicate invoice matching (same counterparty, near-identical amount, similar invoice)
    inv_rows = ledger_df[ledger_df["invoice_number"].notna()].to_dict(orient="records")
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(inv_rows)):
        a = inv_rows[i]
        for j in range(i + 1, len(inv_rows)):
            b = inv_rows[j]
            if a.get("counterparty_id") != b.get("counterparty_id"):
                continue
            amt_a, amt_b = float(a["amount_usd"]), float(b["amount_usd"])
            if max(amt_a, amt_b) <= 0 or abs(amt_a - amt_b) / max(amt_a, amt_b) > 0.01:
                continue
            sim = fuzz.ratio(str(a["invoice_number"]), str(b["invoice_number"]))
            if sim >= 85:
                key = (min(str(a["entry_id"]), str(b["entry_id"])), max(str(a["entry_id"]), str(b["entry_id"])))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                cp_id = str(a.get("counterparty_id") or a["entity_id"])
                cp_name = entity_lookup.get(cp_id, {}).get("name", cp_id)
                findings.append(
                    {
                        "type": "fuzzy_duplicate_invoice",
                        "counterparty": cp_name,
                        "detail": f"{a['invoice_number']} vs {b['invoice_number']} (${amt_a:,.2f})",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="G",
                        hypothesis_id="H_AP_DUPLICATE",
                        title=f"Potential duplicate invoice ({sim}% match): {cp_name}",
                        summary=(
                            f"Invoices {a['invoice_number']} and {b['invoice_number']} for "
                            f"${amt_a:,.2f} on {a['posting_date']} and {b['posting_date']}."
                        ),
                        entity_ids=[str(a["entity_id"]), cp_id],
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        score=0.86,
                        p_value=0.01,
                        legal_relevance="Duplicate payment / invoice fraud indicator.",
                        caveats=["Verify credit notes or recurring fixed-retainer billing."],
                    )
                )

    # 2. Threshold-avoidance bunching just below approval_limit_usd (90% - 99.9%)
    lim_df = ledger_df[ledger_df["approval_limit_usd"].notna() & (ledger_df["approval_limit_usd"] > 0)].copy()
    if len(lim_df) >= 10:
        lim_df["ratio_to_limit"] = lim_df["amount_usd"] / lim_df["approval_limit_usd"]
        near_limit = lim_df[(lim_df["ratio_to_limit"] >= 0.90) & (lim_df["ratio_to_limit"] < 1.0)]
        just_above = lim_df[(lim_df["ratio_to_limit"] >= 1.0) & (lim_df["ratio_to_limit"] <= 1.10)]
        if len(near_limit) >= 3 and len(near_limit) >= max(2, len(just_above) * 2):
            findings.append(
                {
                    "type": "threshold_bunching",
                    "counterparty": "Multiple",
                    "detail": f"{len(near_limit)} entries in [90%, 100%) of approval limit vs {len(just_above)} in [100%, 110%]",
                }
            )
            alerts.append(
                Alert(
                    pattern_code="G",
                    hypothesis_id="H_AP_BUNCHING",
                    title=f"Approval-threshold bunching ({len(near_limit)} entries just below limit)",
                    summary=(
                        f"{len(near_limit)} payments fall in 90%-99.9% of approval limit vs "
                        f"{len(just_above)} in 100%-110%."
                    ),
                    entity_ids=sorted(near_limit["entity_id"].astype(str).unique().tolist()),
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=0.78,
                    p_value=0.02,
                    legal_relevance="Split-payment / approval-limit avoidance indicator.",
                    caveats=["Budget caps or standard package pricing can also cluster below limits."],
                )
            )

    # 3. Vendor-master overlap tests (organizations sharing bank_account, address, phone, or email)
    if not entities_df.empty:
        org_mask = ~entities_df["entity_type"].astype(str).isin(["person", "employee"])
        vendors_df = entities_df[org_mask].copy()
        for attr in ("bank_account", "address", "phone", "email"):
            if attr not in vendors_df.columns:
                continue
            groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for _, vrow in vendors_df.iterrows():
                val = vrow.get(attr)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                norm_val = str(val).strip().lower()
                if not norm_val or norm_val in ("none", "nan", "n/a"):
                    continue
                groups[norm_val].append((str(vrow["entity_id"]), str(vrow["name"])))
            for norm_val, members in groups.items():
                if len(members) < 2:
                    continue
                eids = [m[0] for m in members]
                names = [m[1] for m in members]
                findings.append(
                    {
                        "type": "vendor_master_overlap",
                        "counterparty": ", ".join(names),
                        "detail": f"Shared {attr}: {norm_val}",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="G",
                        hypothesis_id="H_AP_VENDOR_OVERLAP",
                        title=f"Vendor-master shared {attr}: {', '.join(names[:3])}",
                        summary=(
                            f"{len(members)} vendor entities share {attr}='{norm_val}': "
                            f"{', '.join(names)}."
                        ),
                        entity_ids=eids,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        score=0.88 if attr == "bank_account" else 0.76,
                        p_value=0.01 if attr == "bank_account" else 0.025,
                        legal_relevance="Shell-vendor / split-bidding / related-vendor AP indicator.",
                        caveats=["Parent/subsidiary entities or registered-agent offices may share addresses."],
                    )
                )

    # 4. Invoice-number sequence gap detection per (entity_id, counterparty_id)
    inv_seq_df = ledger_df[ledger_df["invoice_number"].notna()].copy()
    if not inv_seq_df.empty:
        seq_pattern = re.compile(r"^(.*?)(\d+)$")
        for (ent_id, cp_id), grp in inv_seq_df.groupby(["entity_id", "counterparty_id"], dropna=False):
            prefix_nums: dict[str, list[int]] = defaultdict(list)
            for inv in grp["invoice_number"].astype(str):
                m = seq_pattern.match(inv.strip())
                if m:
                    prefix_nums[m.group(1)].append(int(m.group(2)))
            for prefix, nums in prefix_nums.items():
                uniq = sorted(set(nums))
                if len(uniq) < 2:
                    continue
                missing_ranges: list[str] = []
                missing_count = 0
                for a_num, b_num in zip(uniq, uniq[1:]):
                    if b_num - a_num > 1:
                        gap = b_num - a_num - 1
                        missing_count += gap
                        if a_num + 1 == b_num - 1:
                            missing_ranges.append(f"{a_num + 1}")
                        else:
                            missing_ranges.append(f"{a_num + 1}..{b_num - 1}")
                if missing_count > 0:
                    cp_str = str(cp_id) if pd.notna(cp_id) else str(ent_id)
                    cp_name = entity_lookup.get(cp_str, {}).get("name", cp_str)
                    findings.append(
                        {
                            "type": "invoice_sequence_gap",
                            "counterparty": cp_name,
                            "detail": (
                                f"Prefix '{prefix}': {missing_count} missing sequence(s) "
                                f"({', '.join(missing_ranges[:5])})"
                            ),
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="G",
                            hypothesis_id="H_AP_INVOICE_GAP",
                            title=f"Invoice sequence gap ({missing_count} missing): {cp_name}",
                            summary=(
                                f"For ({ent_id}, {cp_name}) prefix '{prefix}', observed {len(uniq)} invoices "
                                f"from {uniq[0]} to {uniq[-1]} with gaps: {', '.join(missing_ranges[:5])}."
                            ),
                            entity_ids=[str(ent_id)] + ([cp_str] if pd.notna(cp_id) else []),
                            evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                            score=min(0.85, round(0.60 + 0.04 * missing_count, 4)),
                            p_value=0.02,
                            legal_relevance="Sequential invoice numbering gap (unrecorded/phantom/split billing indicator).",
                            caveats=["Vendors serving multiple clients often have non-contiguous invoice sequences per buyer."],
                        )
                    )

    return alerts, pd.DataFrame(findings)


def detect_procurement_risks(
    entities_df: pd.DataFrame,
    tenders_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Compute Fazekas-style procurement corruption risk indicators (CRI) and bid-screen metrics."""
    if tenders_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    rows = []
    alerts: list[Alert] = []

    for _, t in tenders_df.iterrows():
        single_bid = 1 if int(t["num_bidders"]) == 1 else 0
        non_open = 1 if str(t["procedure_type"]).lower() != "open" else 0
        short_ad = 1 if int(t["advertisement_days"]) < 7 else 0
        init_v = float(t["initial_value_usd"])
        final_v = float(t["final_value_usd"])
        overrun = 1 if (init_v > 0 and final_v / init_v > 1.25) else 0

        cri = (single_bid + non_open + short_ad + overrun) / 4.0
        buyer_id = str(t["buyer_entity_id"])
        winner_id = str(t["winner_entity_id"])
        b_name = entity_lookup.get(buyer_id, {}).get("name", buyer_id)
        w_name = entity_lookup.get(winner_id, {}).get("name", winner_id)

        raw_prices = _parse_list_field(t, "bidder_prices_usd", "bidder_prices_json")
        prices = sorted(float(p) for p in raw_prices if float(p) > 0)
        bid_cv = None
        bid_rel_dist = None
        bid_kurt = None
        bid_spread_pct = None
        if len(prices) >= 3:
            arr = np.array(prices, dtype=float)
            mean_p = float(np.mean(arr))
            std_p = float(np.std(arr, ddof=1))
            bid_cv = round(std_p / mean_p, 4) if mean_p > 0 else 0.0
            bid_rel_dist = round((prices[1] - prices[0]) / std_p, 4) if std_p > 0 else 0.0
            bid_spread_pct = round(((prices[-1] - prices[0]) / prices[0]) * 100.0, 2) if prices[0] > 0 else 0.0
            bid_kurt = round(float(kurtosis(arr, fisher=True)), 4) if len(prices) >= 4 else 0.0

        rows.append(
            {
                "tender_id": t["tender_id"],
                "buyer": b_name,
                "winner": w_name,
                "sector": t["sector"],
                "procedure_type": t["procedure_type"],
                "num_bidders": int(t["num_bidders"]),
                "advertisement_days": int(t["advertisement_days"]),
                "initial_value_usd": init_v,
                "final_value_usd": final_v,
                "cri_score": round(cri, 2),
                "bid_cv": bid_cv,
                "bid_rel_dist": bid_rel_dist,
                "bid_kurtosis": bid_kurt,
                "bid_spread_pct": bid_spread_pct,
            }
        )

        if cri >= 0.75:
            flags = []
            if single_bid:
                flags.append("single_bidder")
            if non_open:
                flags.append(f"non_open({t['procedure_type']})")
            if short_ad:
                flags.append(f"short_ad({t['advertisement_days']}d)")
            if overrun:
                flags.append(f"cost_overrun({final_v / init_v:.2f}x)")

            alerts.append(
                Alert(
                    pattern_code="K",
                    hypothesis_id="H_PROCUREMENT_CRI",
                    title=f"High Procurement Risk (CRI={cri:.2f}): {t['tender_id']}",
                    summary=f"{b_name} -> {w_name} (${final_v:,.2f}): {', '.join(flags)}.",
                    entity_ids=[buyer_id, winner_id],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=[str(t["source_id"])],
                    score=cri,
                    p_value=0.02,
                    legal_relevance="Fazekas-style procurement corruption risk indicator.",
                    caveats=["Emergency procurement or specialized sole-source markets can legitimately trigger CRI flags."],
                )
            )

    return alerts, pd.DataFrame(rows)


def detect_procurement_bid_rigging(
    entities_df: pd.DataFrame,
    tenders_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Domain K: Bidder-price screens, win-rotation per (buyer, sector), and co-bidding network clusters."""
    if tenders_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []
    cobid_edges: dict[tuple[str, str], int] = defaultdict(int)
    bidder_tenders: dict[str, set[str]] = defaultdict(set)

    for _, t in tenders_df.iterrows():
        buyer_id = str(t["buyer_entity_id"])
        winner_id = str(t["winner_entity_id"])
        b_name = entity_lookup.get(buyer_id, {}).get("name", buyer_id)
        w_name = entity_lookup.get(winner_id, {}).get("name", winner_id)

        raw_prices = _parse_list_field(t, "bidder_prices_usd", "bidder_prices_json")
        prices = sorted(float(p) for p in raw_prices if float(p) > 0)
        if len(prices) >= 3:
            arr = np.array(prices, dtype=float)
            mean_p = float(np.mean(arr))
            std_p = float(np.std(arr, ddof=1))
            bid_cv = round(std_p / mean_p, 4) if mean_p > 0 else 0.0
            bid_rel_dist = round((prices[1] - prices[0]) / std_p, 4) if std_p > 0 else 0.0
            bid_spread_pct = round(((prices[-1] - prices[0]) / prices[0]) * 100.0, 2) if prices[0] > 0 else 0.0
            bid_kurt = round(float(kurtosis(arr, fisher=True)), 4) if len(prices) >= 4 else 0.0
            gap_ratio = (prices[1] - prices[0]) / prices[0] if prices[0] > 0 else 0.0
            if bid_cv < 0.025 or gap_ratio > 0.15:
                reason = (
                    f"tight_clustering(CV={bid_cv:.4f})"
                    if bid_cv < 0.025
                    else f"isolated_low_bid(gap={gap_ratio * 100:.1f}%, rel_dist={bid_rel_dist:.2f})"
                )
                findings.append(
                    {
                        "type": "bidder_price_screen",
                        "tender_id": str(t["tender_id"]),
                        "detail": f"{reason}; spread={bid_spread_pct:.1f}%, kurtosis={bid_kurt:.2f}",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="K",
                        hypothesis_id="H_PROCUREMENT_BID_SCREEN",
                        title=f"Suspicious bidder-price pattern: {t['tender_id']}",
                        summary=(
                            f"{b_name} -> {w_name}: {reason}; spread={bid_spread_pct:.1f}%, "
                            f"kurtosis={bid_kurt:.2f} across {len(prices)} bids."
                        ),
                        entity_ids=[buyer_id, winner_id],
                        evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                        source_ids=[str(t["source_id"])],
                        score=0.80,
                        p_value=0.02,
                        legal_relevance="OECD / World Bank bid-rigging price screen (cover bidding / price fixing).",
                        caveats=["Standardized commodity pricing can naturally yield low bid CV."],
                    )
                )

        bidder_ids = [str(bid) for bid in _parse_list_field(t, "bidder_entity_ids", "bidder_entity_ids_json") if bid]
        uniq_bidders = sorted(set(bidder_ids))
        for bid in uniq_bidders:
            bidder_tenders[bid].add(str(t["tender_id"]))
        for u, v in combinations(uniq_bidders, 2):
            cobid_edges[(u, v)] += 1

    for (buyer_id, sector), grp in tenders_df.groupby(["buyer_entity_id", "sector"]):
        if len(grp) < 4:
            continue
        grp_sorted = grp.sort_values("award_date")
        winners = grp_sorted["winner_entity_id"].astype(str).tolist()
        uniq_winners = set(winners)
        if len(uniq_winners) < 2:
            continue
        transitions = sum(1 for a, b in zip(winners, winners[1:]) if a != b)
        trans_rate = transitions / (len(winners) - 1)
        win_counts = pd.Series(winners).value_counts()
        balanced = int(win_counts.max() - win_counts.min()) <= 1
        if trans_rate >= 0.85 and balanced:
            b_name = entity_lookup.get(str(buyer_id), {}).get("name", str(buyer_id))
            w_names = [entity_lookup.get(w, {}).get("name", w) for w in sorted(uniq_winners)]
            findings.append(
                {
                    "type": "win_rotation",
                    "tender_id": f"{buyer_id}:{sector}",
                    "detail": f"{len(winners)} tenders rotated among {', '.join(w_names)} ({trans_rate * 100:.0f}%)",
                }
            )
            alerts.append(
                Alert(
                    pattern_code="K",
                    hypothesis_id="H_PROCUREMENT_WIN_ROTATION",
                    title=f"Bid-rotation pattern in {sector}: {b_name}",
                    summary=(
                        f"Across {len(winners)} {sector} tenders, {len(uniq_winners)} winners ({', '.join(w_names)}) "
                        f"rotated with {trans_rate * 100:.0f}% alternation and balanced win counts."
                    ),
                    entity_ids=[str(buyer_id)] + sorted(uniq_winners),
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    score=0.78,
                    p_value=0.025,
                    legal_relevance="Cartel bid-rotation indicator (OECD Guidelines for Fighting Bid Rigging).",
                    caveats=["Small specialized supplier pools can naturally alternate awards."],
                )
            )

    for (buyer_id, winner_id), grp in tenders_df.groupby(["buyer_entity_id", "winner_entity_id"], dropna=True):
        b_str = str(buyer_id).strip()
        w_str = str(winner_id).strip()
        if not b_str or not w_str or len(grp) < 5:
            continue
        b_name = entity_lookup.get(b_str, {}).get("name", b_str)
        w_name = entity_lookup.get(w_str, {}).get("name", w_str)
        total_val = float(grp["final_value_usd"].fillna(0).sum()) if "final_value_usd" in grp.columns else 0.0
        tender_ids = [str(tid) for tid in grp["tender_id"].tolist()]
        findings.append(
            {
                "type": "split_award_clustering",
                "tender_id": ",".join(tender_ids[:5]),
                "detail": f"{b_name} -> {w_name}: {len(grp)} separate awards totaling ${total_val:,.2f}",
            }
        )
        alerts.append(
            Alert(
                pattern_code="K",
                hypothesis_id="H_PROCUREMENT_SPLIT_AWARD",
                title=f"Repeated buyer-winner award clustering ({len(grp)} awards): {b_name} -> {w_name}",
                summary=(
                    f"{b_name} awarded {len(grp)} separate contracts/grants to {w_name} "
                    f"totaling ${total_val:,.2f} (potential contract splitting or concentration)."
                ),
                entity_ids=[b_str, w_str],
                evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                score=min(0.92, round(0.72 + 0.03 * (len(grp) - 5), 4)),
                p_value=0.015,
                legal_relevance="Contract/grant splitting or single-vendor concentration indicator (Domain K).",
                caveats=["Multi-year framework call-offs or sole-source maintenance renewals can produce repeated awards."],
            )
        )

    if cobid_edges:
        g_cobid = nx.Graph()
        for (u, v), cnt in cobid_edges.items():
            union_cnt = len(bidder_tenders[u] | bidder_tenders[v])
            jacc = cnt / union_cnt if union_cnt > 0 else 0.0
            if cnt >= 3 and jacc >= 0.70:
                g_cobid.add_edge(u, v, weight=cnt, jaccard=jacc)
        for comp in nx.connected_components(g_cobid):
            if len(comp) < 2:
                continue
            members = sorted(comp)
            m_names = [entity_lookup.get(m, {}).get("name", m) for m in members]
            max_cnt = max(g_cobid[u][v]["weight"] for u, v in g_cobid.subgraph(members).edges())
            findings.append(
                {
                    "type": "cobidding_cluster",
                    "tender_id": ",".join(members[:3]),
                    "detail": f"{len(members)} bidders co-bid up to {max_cnt} times",
                }
            )
            alerts.append(
                Alert(
                    pattern_code="K",
                    hypothesis_id="H_PROCUREMENT_COBIDDING",
                    title=f"Co-bidding cartel cluster ({len(members)} bidders)",
                    summary=(
                        f"Bidders {', '.join(m_names)} co-bid together in up to {max_cnt} tenders "
                        f"with >=70% Jaccard overlap."
                    ),
                    entity_ids=members,
                    evidence_tier=EvidenceTier.CORROBORATED,
                    score=0.82,
                    p_value=0.015,
                    legal_relevance="Co-bidding / complementary-bidding network indicator (Domain K).",
                    caveats=["Regional framework agreements can lead the same qualified vendors to bid together."],
                )
            )

    return alerts, pd.DataFrame(findings)
