"""Pattern E: Trade-based money laundering (TBML) 4-way match and unit-price benchmarking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup


def detect_trade_anomalies(
    entities_df: pd.DataFrame,
    trade_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Run 3/4-way PO-Invoice-BOL-Receipt match and commodity unit-price benchmarking."""
    if trade_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    # 1. Three/Four-way match per order_id
    for order_id, grp in trade_df.groupby("order_id"):
        doc_types = set(grp["doc_type"].astype(str))
        buyer = str(grp.iloc[0]["buyer_entity_id"])
        supplier = str(grp.iloc[0]["supplier_entity_id"])
        b_name = entity_lookup.get(buyer, {}).get("name", buyer)
        s_name = entity_lookup.get(supplier, {}).get("name", supplier)

        issues: list[str] = []
        if "invoice" in doc_types and not ({"bill_of_lading", "goods_receipt"} & doc_types):
            issues.append("invoice_without_shipping_or_receipt(phantom_shipment_risk)")

        qtys = grp["quantity"].astype(float)
        if qtys.max() > 0 and (qtys.max() - qtys.min()) / qtys.max() > 0.05:
            issues.append(f"quantity_mismatch({qtys.min():.1f}_vs_{qtys.max():.1f})")

        prices = grp["unit_price_usd"].astype(float)
        if prices.max() > 0 and (prices.max() - prices.min()) / prices.max() > 0.05:
            issues.append(f"unit_price_mismatch(${prices.min():.2f}_vs_${prices.max():.2f})")

        ports = {p for p in grp["destination_port"].dropna().astype(str) if p}
        if len(ports) > 1:
            issues.append(f"destination_port_mismatch({','.join(sorted(ports))})")

        if issues:
            findings.append(
                {
                    "order_id": order_id,
                    "buyer": b_name,
                    "supplier": s_name,
                    "commodity_code": str(grp.iloc[0]["commodity_code"]),
                    "issue": "; ".join(issues),
                }
            )
            alerts.append(
                Alert(
                    pattern_code="E",
                    hypothesis_id="H_PATTERN_E_4WAY",
                    title=f"Trade 4-way match discrepancy: {order_id}",
                    summary=f"{b_name} <- {s_name}: {', '.join(issues)}.",
                    entity_ids=[buyer, supplier],
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                    score=min(1.0, 0.55 + 0.15 * len(issues)),
                    p_value=0.015,
                    legal_relevance="FATF TBML indicator (phantom shipment / quantity or price discrepancy).",
                    caveats=["Partial shipments or legitimate contract amendments can cause quantity differences."],
                )
            )

    # 2. Unit-price benchmarking on invoices by commodity_code
    inv_df = trade_df[trade_df["doc_type"] == "invoice"].copy()
    for commodity, cgrp in inv_df.groupby("commodity_code"):
        if len(cgrp) < 4:
            continue
        prices = cgrp["unit_price_usd"].astype(float).values
        q25, q50, q75 = np.percentile(prices, [25, 50, 75])
        iqr = max(q75 - q25, q50 * 0.10, 1e-6)
        upper_fence = q75 + 1.5 * iqr
        lower_fence = max(0.0, q25 - 1.5 * iqr)

        for _, row in cgrp.iterrows():
            up = float(row["unit_price_usd"])
            if up > upper_fence or (lower_fence > 0 and up < lower_fence):
                direction = "over-invoicing" if up > upper_fence else "under-invoicing"
                buyer = str(row["buyer_entity_id"])
                supplier = str(row["supplier_entity_id"])
                z_like = abs(up - q50) / iqr
                findings.append(
                    {
                        "order_id": str(row["order_id"]),
                        "buyer": entity_lookup.get(buyer, {}).get("name", buyer),
                        "supplier": entity_lookup.get(supplier, {}).get("name", supplier),
                        "commodity_code": str(commodity),
                        "issue": f"{direction}(unit=${up:.2f}_vs_median=${q50:.2f})",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="E",
                        hypothesis_id="H_PATTERN_E_PRICE",
                        title=f"Unit-price {direction} anomaly ({commodity}): {row['order_id']}",
                        summary=(
                            f"Invoice unit price ${up:,.2f} vs peer median ${q50:,.2f} "
                            f"(IQR={iqr:,.2f}, ratio={up / q50:.2f}x)."
                        ),
                        entity_ids=[buyer, supplier],
                        evidence_tier=EvidenceTier.CORROBORATED,
                        source_ids=[str(row["source_id"])],
                        score=min(1.0, round(0.5 + 0.1 * z_like, 4)),
                        p_value=0.02,
                        legal_relevance="FATF TBML over/under-invoicing indicator.",
                        caveats=["Quality grades, incoterms, or urgent air-freight can justify unit-price variance."],
                    )
                )

    return alerts, pd.DataFrame(findings)
