"""Domain P: Document forensics — PDF metadata hash reuse, duplicate invoice numbers, date-order, and arithmetic checks."""

from __future__ import annotations

from datetime import date

import pandas as pd

from fin_investigator.models.schemas import Alert, EvidenceTier
from fin_investigator.utils_graph import build_entity_lookup


def _parse_date(val) -> date | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def detect_doc_forensics(
    entities_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    ledger_df: pd.DataFrame | None = None,
) -> tuple[list[Alert], pd.DataFrame]:
    """Run Domain P document-forensic checks on trade documents and invoice numbers."""
    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    findings: list[dict] = []

    if not trade_df.empty:
        # 1. pdf_metadata_hash reuse across distinct orders or distinct suppliers
        if "pdf_metadata_hash" in trade_df.columns:
            hash_df = trade_df[
                trade_df["pdf_metadata_hash"].notna() & (trade_df["pdf_metadata_hash"].astype(str).str.strip() != "")
            ]
            for pdf_hash, grp in hash_df.groupby("pdf_metadata_hash"):
                distinct_orders = sorted(grp["order_id"].astype(str).unique().tolist())
                distinct_suppliers = sorted(grp["supplier_entity_id"].astype(str).unique().tolist())
                if len(distinct_orders) >= 2 or len(distinct_suppliers) >= 2:
                    s_names = [entity_lookup.get(s, {}).get("name", s) for s in distinct_suppliers]
                    findings.append(
                        {
                            "check_type": "pdf_metadata_hash_reuse",
                            "order_id": ", ".join(distinct_orders[:4]),
                            "entities": ", ".join(s_names),
                            "detail": (
                                f"hash={str(pdf_hash)[:16]}... reused across {len(distinct_orders)} orders "
                                f"and {len(distinct_suppliers)} supplier(s)"
                            ),
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="P",
                            hypothesis_id="H_DOC_PDF_HASH_REUSE",
                            title=f"Reused PDF metadata hash across {len(distinct_orders)} orders",
                            summary=(
                                f"PDF metadata fingerprint '{str(pdf_hash)[:16]}...' appears on {len(grp)} documents "
                                f"across orders {', '.join(distinct_orders[:4])} ({', '.join(s_names)})."
                            ),
                            entity_ids=sorted(
                                set(distinct_suppliers) | set(grp["buyer_entity_id"].astype(str).unique())
                            ),
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                            score=0.88 if len(distinct_suppliers) >= 2 else 0.78,
                            p_value=0.01,
                            legal_relevance="Fabricated / template-cloned trade or invoice document indicator (Domain P).",
                            caveats=["Shared ERP billing portals can produce identical PDF producer metadata."],
                        )
                    )

        # 2. Duplicate invoice numbers across distinct orders in trade_documents (if invoice_number column exists)
        if "invoice_number" in trade_df.columns:
            inv_trade = trade_df[
                trade_df["invoice_number"].notna() & (trade_df["invoice_number"].astype(str).str.strip() != "")
            ]
            for inv_num, grp in inv_trade.groupby("invoice_number"):
                orders = sorted(grp["order_id"].astype(str).unique().tolist())
                if len(orders) >= 2:
                    suppliers = sorted(grp["supplier_entity_id"].astype(str).unique().tolist())
                    findings.append(
                        {
                            "check_type": "duplicate_invoice_across_orders",
                            "order_id": ", ".join(orders[:4]),
                            "entities": ", ".join(entity_lookup.get(s, {}).get("name", s) for s in suppliers),
                            "detail": f"Invoice {inv_num} used across {len(orders)} orders",
                        }
                    )
                    alerts.append(
                        Alert(
                            pattern_code="P",
                            hypothesis_id="H_DOC_DUPLICATE_INVOICE",
                            title=f"Duplicate invoice number across orders: {inv_num}",
                            summary=f"Invoice {inv_num} appears in distinct orders: {', '.join(orders)}.",
                            entity_ids=sorted(
                                set(suppliers) | set(grp["buyer_entity_id"].astype(str).unique())
                            ),
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            score=0.84,
                            p_value=0.015,
                            legal_relevance="Double-invoicing / phantom-trade document reuse (Domain P).",
                            caveats=["Consolidated billing across split POs may reference a master invoice number."],
                        )
                    )

        # 3. Cross-document date-order consistency per order_id
        for order_id, grp in trade_df.groupby("order_id"):
            dates_by_type: dict[str, list[date]] = {}
            for _, row in grp.iterrows():
                dt = _parse_date(row.get("doc_date"))
                if dt is not None:
                    dates_by_type.setdefault(str(row["doc_type"]).lower(), []).append(dt)
            po_dates = dates_by_type.get("po", [])
            inv_dates = dates_by_type.get("invoice", [])
            bol_dates = dates_by_type.get("bill_of_lading", [])
            gr_dates = dates_by_type.get("goods_receipt", [])

            date_issues: list[str] = []
            if po_dates:
                min_po = min(po_dates)
                if inv_dates and min(inv_dates) < min_po:
                    date_issues.append(f"invoice({min(inv_dates)})<po({min_po})")
                if bol_dates and min(bol_dates) < min_po:
                    date_issues.append(f"bill_of_lading({min(bol_dates)})<po({min_po})")
                if gr_dates and min(gr_dates) < min_po:
                    date_issues.append(f"goods_receipt({min(gr_dates)})<po({min_po})")
            if bol_dates and gr_dates and min(gr_dates) < min(bol_dates):
                date_issues.append(f"goods_receipt({min(gr_dates)})<bill_of_lading({min(bol_dates)})")

            if date_issues:
                buyer = str(grp.iloc[0]["buyer_entity_id"])
                supplier = str(grp.iloc[0]["supplier_entity_id"])
                findings.append(
                    {
                        "check_type": "date_order_inversion",
                        "order_id": str(order_id),
                        "entities": f"{entity_lookup.get(buyer, {}).get('name', buyer)} <- {entity_lookup.get(supplier, {}).get('name', supplier)}",
                        "detail": "; ".join(date_issues),
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="P",
                        hypothesis_id="H_DOC_DATE_ORDER",
                        title=f"Document date-order inversion: {order_id}",
                        summary=f"Order {order_id} has out-of-sequence document dates: {', '.join(date_issues)}.",
                        entity_ids=[buyer, supplier],
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        source_ids=sorted(grp["source_id"].astype(str).unique().tolist()),
                        score=0.76,
                        p_value=0.025,
                        legal_relevance="Backdated or fabricated trade-document sequence (Domain P).",
                        caveats=["Retroactive blanket POs or timezone differences can cause 1-day inversions."],
                    )
                )

        # 4. Arithmetic consistency: quantity * unit_price_usd == total_value_usd
        for _, row in trade_df.iterrows():
            qty = float(row["quantity"])
            up = float(row["unit_price_usd"])
            tot = float(row["total_value_usd"])
            expected = qty * up
            diff = abs(expected - tot)
            denom = max(abs(expected), abs(tot), 1.0)
            if diff > 1.0 and diff / denom > 0.01:
                buyer = str(row["buyer_entity_id"])
                supplier = str(row["supplier_entity_id"])
                findings.append(
                    {
                        "check_type": "arithmetic_mismatch",
                        "order_id": str(row["order_id"]),
                        "entities": entity_lookup.get(supplier, {}).get("name", supplier),
                        "detail": (
                            f"{row['doc_id']} ({row['doc_type']}): "
                            f"{qty:g} * ${up:,.2f} = ${expected:,.2f} vs total ${tot:,.2f}"
                        ),
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="P",
                        hypothesis_id="H_DOC_ARITHMETIC_MISMATCH",
                        title=f"Line-item arithmetic mismatch: {row['doc_id']}",
                        summary=(
                            f"Order {row['order_id']} ({row['doc_type']}): quantity ({qty:g}) * unit_price "
                            f"(${up:,.2f}) = ${expected:,.2f}, but total_value_usd is ${tot:,.2f}."
                        ),
                        entity_ids=[buyer, supplier],
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        source_ids=[str(row["source_id"])],
                        score=0.82,
                        p_value=0.015,
                        legal_relevance="Altered or manipulated invoice/PO totals (Domain P).",
                        caveats=["Unitemized freight, taxes, or discounts included in total_value_usd may explain gaps."],
                    )
                )

    # 5. Cross-entity duplicate exact invoice_number in ledger_entries
    if ledger_df is not None and not ledger_df.empty and "invoice_number" in ledger_df.columns:
        inv_led = ledger_df[
            ledger_df["invoice_number"].notna() & (ledger_df["invoice_number"].astype(str).str.strip() != "")
        ]
        for inv_num, grp in inv_led.groupby("invoice_number"):
            distinct_entities = sorted(grp["entity_id"].astype(str).unique().tolist())
            distinct_cps = sorted(grp["counterparty_id"].dropna().astype(str).unique().tolist())
            if len(grp) >= 2 and (len(distinct_entities) >= 2 or len(distinct_cps) >= 2):
                findings.append(
                    {
                        "check_type": "cross_entity_duplicate_invoice",
                        "order_id": str(inv_num),
                        "entities": ", ".join(distinct_entities + distinct_cps),
                        "detail": f"Invoice {inv_num} booked across {len(distinct_entities)} entities / {len(distinct_cps)} counterparties",
                    }
                )
                alerts.append(
                    Alert(
                        pattern_code="P",
                        hypothesis_id="H_DOC_DUPLICATE_INVOICE",
                        title=f"Cross-entity duplicate invoice number: {inv_num}",
                        summary=(
                            f"Exact invoice number {inv_num} appears {len(grp)} times across distinct "
                            f"entities/counterparties."
                        ),
                        entity_ids=sorted(set(distinct_entities + distinct_cps)),
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        score=0.85,
                        p_value=0.015,
                        legal_relevance="Duplicate invoice reuse across entities (Domain P).",
                        caveats=["Verify whether intercompany re-billing used the original vendor invoice number."],
                    )
                )

    return alerts, pd.DataFrame(findings)
