"""Domain R: VAT/GST carousel fraud, missing-trader, and tax-mismatch detectors."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup, parse_date_safe


def _canonical_cycle(cycle: list[str]) -> tuple[str, ...]:
    if not cycle:
        return ()
    min_idx = min(range(len(cycle)), key=lambda i: cycle[i])
    return tuple(cycle[min_idx:] + cycle[:min_idx])


def detect_tax_carousel_anomalies(
    entities_df: pd.DataFrame,
    tax_invoices_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Detect VAT/GST carousel cycles, missing-trader sellers, and supplier-vs-buyer tax mismatches."""
    if tax_invoices_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # 1. Supplier reported tax != Buyer claimed tax mismatches
    for _, row in tax_invoices_df.iterrows():
        sup_tax = float(row["supplier_reported_tax_usd"])
        buy_tax = float(row["buyer_claimed_tax_usd"])
        diff = buy_tax - sup_tax
        tol = max(1.0, 0.01 * max(abs(sup_tax), abs(buy_tax)))
        if abs(diff) > tol:
            seller_id = str(row["seller_entity_id"])
            buyer_id = str(row["buyer_entity_id"])
            s_name = entity_lookup.get(seller_id, {}).get("name", seller_id)
            b_name = entity_lookup.get(buyer_id, {}).get("name", buyer_id)
            findings.append(
                {
                    "domain": "R",
                    "finding_type": "tax_reporting_mismatch",
                    "entity_id": seller_id,
                    "entity_name": f"{s_name} -> {b_name}",
                    "detail": (
                        f"Invoice {row['invoice_id']}: supplier_reported=${sup_tax:,.2f} "
                        f"vs buyer_claimed=${buy_tax:,.2f} (diff=${diff:,.2f})"
                    ),
                    "score": 0.89,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="R",
                    hypothesis_id="H_TAX_MISMATCH",
                    title=f"VAT/GST tax mismatch on {row['invoice_id']}: {s_name} -> {b_name}",
                    summary=(
                        f"Buyer {b_name} claimed ${buy_tax:,.2f} input tax credit while seller "
                        f"{s_name} reported ${sup_tax:,.2f} (discrepancy ${diff:,.2f})."
                    ),
                    entity_ids=[seller_id, buyer_id],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=[str(row["source_id"])] if pd.notna(row.get("source_id")) else [],
                    score=0.89,
                    p_value=0.005,
                    legal_relevance="Missing-trader / input-tax-credit fraud where tax is claimed without remittance.",
                    caveats=["Verify timing differences across quarterly VAT filing periods or credit notes."],
                )
            )

    # 2. Directed tax_invoices cycle detection (VAT carousel)
    g = nx.DiGraph()
    for _, row in tax_invoices_df.iterrows():
        u, v = str(row["seller_entity_id"]), str(row["buyer_entity_id"])
        if u == v:
            continue
        cross = bool(row.get("is_cross_border", False))
        net_amt = float(row["net_amount_usd"])
        if g.has_edge(u, v):
            g[u][v]["net_amount_usd"] += net_amt
            g[u][v]["cross_border"] = g[u][v]["cross_border"] or cross
        else:
            g.add_edge(u, v, net_amount_usd=net_amt, cross_border=cross)

    seen_cycles: set[tuple[str, ...]] = set()
    for cyc in nx.simple_cycles(g):
        if 2 <= len(cyc) <= 6:
            canon = _canonical_cycle(cyc)
            if canon in seen_cycles:
                continue
            seen_cycles.add(canon)
            has_cross = any(
                g[canon[i]][canon[(i + 1) % len(canon)]]["cross_border"]
                for i in range(len(canon))
            )
            names = [entity_lookup.get(n, {}).get("name", n) for n in canon]
            score = 0.93 if has_cross else 0.85
            findings.append(
                {
                    "domain": "R",
                    "finding_type": "vat_carousel_cycle",
                    "entity_id": canon[0],
                    "entity_name": " -> ".join(names),
                    "detail": f"Tax invoice cycle of {len(canon)} entities (cross_border={has_cross})",
                    "score": score,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="R",
                    hypothesis_id="H_TAX_CAROUSEL",
                    title=f"VAT/GST carousel cycle ({len(canon)} entities)",
                    summary=(
                        f"Circular tax-invoice chain: {' -> '.join(names)} -> {names[0]} "
                        f"(cross_border={has_cross})."
                    ),
                    entity_ids=list(canon),
                    evidence_tier=EvidenceTier.CORROBORATED,
                    source_ids=sorted(tax_invoices_df["source_id"].dropna().astype(str).unique().tolist()),
                    score=score,
                    p_value=0.005,
                    legal_relevance="Carousel trading scheme designed to generate repeated cross-border VAT refunds.",
                    caveats=["Confirm physical goods movement and distinct serial numbers across legs."],
                )
            )
            if len(seen_cycles) >= 10:
                break

    # 3. Missing-trader / short-lived entity flags
    for seller_id, grp in tax_invoices_df.groupby("seller_entity_id"):
        sid = str(seller_id)
        info = entity_lookup.get(sid, {})
        s_name = info.get("name", sid)
        inc_dt = parse_date_safe(info.get("incorporation_date"))
        is_dormant = bool(info.get("is_dormant", False))
        reasons: list[str] = []
        if is_dormant:
            reasons.append("dormant_seller")
        if inc_dt is not None:
            inv_dates = [parse_date_safe(d) for d in grp["invoice_date"].tolist()]
            valid_dates = [d for d in inv_dates if d is not None]
            if valid_dates and min((d - inc_dt).days for d in valid_dates) <= 180:
                reasons.append("short_lived_entity(<=180d)")
        unreported = grp[(grp["supplier_reported_tax_usd"] <= 0) & (grp["buyer_claimed_tax_usd"] > 0)]
        if not unreported.empty:
            reasons.append(f"non_remitting_seller({len(unreported)}_invoices)")

        if reasons:
            findings.append(
                {
                    "domain": "R",
                    "finding_type": "missing_trader_flag",
                    "entity_id": sid,
                    "entity_name": s_name,
                    "detail": "; ".join(reasons),
                    "score": 0.80,
                }
            )
            alerts.append(
                Alert(
                    pattern_code="R",
                    hypothesis_id="H_TAX_MISSING_TRADER",
                    title=f"Missing-trader risk indicator: {s_name}",
                    summary=f"Seller {s_name} flagged for missing-trader traits: {', '.join(reasons)}.",
                    entity_ids=[sid],
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                    source_ids=sorted(grp["source_id"].dropna().astype(str).unique().tolist()),
                    score=0.80,
                    p_value=0.015,
                    legal_relevance="Short-lived or non-remitting supplier characteristic of MTIC/carousel fraud.",
                    caveats=["Newly incorporated legitimate startups may also invoice within 180 days."],
                )
            )

    return alerts, pd.DataFrame(findings)
