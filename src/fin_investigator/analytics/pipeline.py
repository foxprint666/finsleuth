"""End-to-end forensic analysis pipeline with hypothesis registration and FDR control."""

from __future__ import annotations

from typing import Any

import pandas as pd

from fin_investigator.analytics.aml_crypto import detect_aml_and_crypto_anomalies
from fin_investigator.analytics.audit_trail import detect_audit_trail_anomalies
from fin_investigator.analytics.benford import analyze_ledger_forensics
from fin_investigator.analytics.cross_modal_contradiction import detect_cross_modal_contradictions
from fin_investigator.analytics.doc_forensics import detect_doc_forensics
from fin_investigator.analytics.financial_statements import (
    compute_altman_z_score,
    compute_beneish_m_score,
    evaluate_statement_alert,
)
from fin_investigator.analytics.hawkes_excitation import detect_hawkes_excitation
from fin_investigator.analytics.hypergraph import detect_temporal_hypergraph
from fin_investigator.analytics.ngo_grants import detect_ngo_grant_anomalies
from fin_investigator.analytics.null_models import benjamini_hochberg
from fin_investigator.analytics.pattern_a_intermediary import detect_intermediaries
from fin_investigator.analytics.pattern_b_control import detect_common_control
from fin_investigator.analytics.pattern_c_ledger import analyze_stage_aware_ledger
from fin_investigator.analytics.pattern_d_temporal import detect_temporal_coordination
from fin_investigator.analytics.pattern_e_trade import detect_trade_anomalies
from fin_investigator.analytics.payroll_expenses import detect_payroll_and_expense_anomalies
from fin_investigator.analytics.procurement_ap import (
    detect_ap_anomalies,
    detect_procurement_bid_rigging,
    detect_procurement_risks,
)
from fin_investigator.analytics.related_party_shell import detect_related_party_and_shell_entities
from fin_investigator.analytics.sanctions_media import (
    screen_adverse_media,
    screen_entities_against_watchlist,
)
from fin_investigator.analytics.tax_carousel import detect_tax_carousel_anomalies
from fin_investigator.config import DEFAULT_SEED
from fin_investigator.models.schemas import Alert, Hypothesis
from fin_investigator.resolution.entity_resolver import resolve_entities
from fin_investigator.store.db import ForensicStore
from fin_investigator.utils_graph import build_entity_lookup

DEFAULT_HYPOTHESES = [
    Hypothesis(
        hypothesis_id="H_PATTERN_A",
        pattern_code="A",
        title="Intermediary effect",
        description="Entities bridge disconnected funding/delivery groups or pass funds through with minimal retention.",
        null_hypothesis="Entity betweenness centrality is no higher than degree-preserving rewired graphs.",
    ),
    Hypothesis(
        hypothesis_id="H_PATTERN_B_COMMON_CTRL",
        pattern_code="B",
        title="Bitemporal common control",
        description="Transacting entities share a beneficial owner or director at the time of transaction.",
        null_hypothesis="Transacting entities are independently owned and controlled.",
    ),
    Hypothesis(
        hypothesis_id="H_PATTERN_C_OVERSTATE",
        pattern_code="C",
        title="Stage-summation overstatement",
        description="Summing pledges, ceilings, invoices, and payments overstates actual funds moved.",
        null_hypothesis="Records represent distinct, non-overlapping cash disbursements.",
    ),
    Hypothesis(
        hypothesis_id="H_PATTERN_D_TEMPORAL",
        pattern_code="D",
        title="Temporal coordination",
        description="Anchor events (donations/policy) precede awards/payments more often than random alignment.",
        null_hypothesis="Cross-stream timing is explained by circular time-shift permutation.",
    ),
    Hypothesis(
        hypothesis_id="H_PATTERN_E_4WAY",
        pattern_code="E",
        title="Trade & procurement anomalies",
        description="PO, invoice, shipping, and receipt records diverge or unit prices exceed peer benchmarks.",
        null_hypothesis="Documents reconcile and unit prices follow market commodity distributions.",
    ),
    Hypothesis(
        hypothesis_id="H_BENFORD_FIRST_DIGIT",
        pattern_code="F",
        title="Ledger Benford conformity",
        description="Journal-entry leading digits deviate from Benford's Law (Nigrini MAD bands).",
        null_hypothesis="Leading digits conform to Benford's distribution.",
    ),
    Hypothesis(
        hypothesis_id="H_AP_DUPLICATE",
        pattern_code="G",
        title="Accounts payable duplicates & bunching",
        description="Fuzzy duplicate invoices or clustering just below approval thresholds.",
        null_hypothesis="Invoices are unique and amounts are not bunched below approval limits.",
    ),
    Hypothesis(
        hypothesis_id="H_PROCUREMENT_CRI",
        pattern_code="K",
        title="Procurement corruption risk",
        description="Tenders exhibit single-bidding, non-open procedure, short ad windows, or cost overruns.",
        null_hypothesis="Tenders follow competitive open-bidding norms.",
    ),
    Hypothesis(
        hypothesis_id="H_PAYROLL_GHOST",
        pattern_code="H",
        title="Payroll & expense anomalies",
        description="Ghost employees, shared payroll bank accounts, zero-attendance/leave, per-diem outliers, or duplicate receipt pHashes.",
        null_hypothesis="Payroll and expense claims match active HR rosters and peer-group norms.",
    ),
    Hypothesis(
        hypothesis_id="H_BENEISH_M_SCORE",
        pattern_code="I",
        title="Financial statement manipulation",
        description="Beneish 8-variable M-Score exceeds -1.78 threshold or Altman Z-Score indicates distress.",
        null_hypothesis="Year-over-year financial ratios reflect normal operating performance.",
    ),
    Hypothesis(
        hypothesis_id="H_AML_STRUCTURING",
        pattern_code="J",
        title="AML structuring, velocity, hubs, cycles & taint",
        description="Money flows show structuring below $10k, rapid pass-through, fan hubs, round-tripping, or taint propagation.",
        null_hypothesis="Payment flows reflect normal commercial settlement timing and topology.",
    ),
    Hypothesis(
        hypothesis_id="H_RELATED_PARTY",
        pattern_code="L",
        title="Related-party employee-to-vendor overlap",
        description="Employees or insiders share bank accounts, phones, addresses, or emails with awarded vendors.",
        null_hypothesis="Employees and vendors are independent parties.",
    ),
    Hypothesis(
        hypothesis_id="H_SHELL_ENTITY",
        pattern_code="M",
        title="Shell company screening",
        description="Dormant or zero/single-employee entities receive high inflows or share nominee directors.",
        null_hypothesis="Transacting entities possess operational substance commensurate with inflows.",
    ),
    Hypothesis(
        hypothesis_id="H_CRYPTO_CLUSTER",
        pattern_code="O",
        title="Cryptocurrency UTXO clustering, peel chains & mixers",
        description="On-chain transactions exhibit multi-input clustering, sequential peel-chain layering, or mixer/bridge tags.",
        null_hypothesis="Crypto transfers represent standard unrelated wallet activity.",
    ),
    Hypothesis(
        hypothesis_id="H_TAX_CAROUSEL",
        pattern_code="R",
        title="VAT/GST carousel & tax mismatch",
        description="Tax invoices form circular cross-border chains, involve missing traders, or show reported vs claimed tax mismatches.",
        null_hypothesis="Tax invoices reflect acyclical supply chains with matched VAT/GST reporting.",
    ),
    Hypothesis(
        hypothesis_id="H_SANCTIONS_PEP_MATCH",
        pattern_code="N",
        title="Sanctions, PEP & adverse-media screening",
        description="Entities match watchlists via NFKD transliteration / phonetic keys or co-occur with adverse-media risk terms.",
        null_hypothesis="Entity names do not match sanctioned/PEP watchlists or adverse-media reports.",
    ),
    Hypothesis(
        hypothesis_id="H_DOC_FORENSICS",
        pattern_code="P",
        title="Document forensics & metadata reuse",
        description="Trade documents reuse PDF metadata hashes, duplicate invoice numbers, invert dates, or fail line-item arithmetic.",
        null_hypothesis="Trade documents have independent metadata, unique invoices, valid date sequences, and consistent totals.",
    ),
    Hypothesis(
        hypothesis_id="H_NGO_GRANTS",
        pattern_code="Q",
        title="NGO / IATI grant traceability, lag, overhead & circularity",
        description="Grant flows exhibit unspent commitments, excessive grant-to-spend lag, overhead outliers, or circular funding.",
        null_hypothesis="Grant commitments disburse and reconcile to verified expenditures within peer lag and overhead norms.",
    ),
    Hypothesis(
        hypothesis_id="H_AUDIT_TRAIL_SOD",
        pattern_code="S",
        title="Segregation of duties & audit-log timeline anomalies",
        description="3-way SoD overrides across ledger/expenses or off-hours/backdated/burst activity in audit_log.",
        null_hypothesis="Preparer, approver, and payee roles are segregated and audit logs follow normal chronological access.",
    ),
    Hypothesis(
        hypothesis_id="H_CMTHF_HYPERGRAPH",
        pattern_code="T_HYPER",
        title="Temporal hypergraph higher-order coordination motifs",
        description="Entities co-occur in higher-order hyperedges (shared SSL templates, co-authored docs, synchronized incorporations, or shared agents).",
        null_hypothesis="Shared infrastructure/metadata/incorporation clusters occur no more frequently than random attribute assignment.",
    ),
    Hypothesis(
        hypothesis_id="H_CMTHF_CONTRADICTION",
        pattern_code="T_CONTRA",
        title="Cross-modal claim vs proxy contradiction",
        description="Corporate filings or tender awards contradict independent shipping, workforce, or financial ratio proxies.",
        null_hypothesis="Reported operational claims reconcile with independent physical and administrative proxies.",
    ),
    Hypothesis(
        hypothesis_id="H_CMTHF_HAWKES",
        pattern_code="T_HAWKES",
        title="Bivariate Hawkes media-to-market cross-excitation",
        description="Media/social event bursts exhibit significant directional Hawkes excitation preceding market/crypto volume or price spikes.",
        null_hypothesis="Media and market spike streams are independent under circular time-shift permutations.",
    ),
]


def _evaluate_financial_statements(
    entities_df: pd.DataFrame,
    fin_df: pd.DataFrame,
) -> tuple[list[Alert], pd.DataFrame]:
    """Compute Beneish M-Score & Altman Z-Score per entity across consecutive fiscal years."""
    if fin_df.empty:
        return [], pd.DataFrame()

    entity_lookup = build_entity_lookup(entities_df)
    alerts: list[Alert] = []
    rows: list[dict[str, Any]] = []

    for entity_id, grp in fin_df.groupby("entity_id"):
        eid = str(entity_id)
        company_name = entity_lookup.get(eid, {}).get("name", eid)
        grp_sorted = grp.sort_values("fiscal_year", ascending=True)
        recs = grp_sorted.to_dict(orient="records")
        if len(recs) >= 2:
            prev_r, curr_r = recs[-2], recs[-1]
            beneish = compute_beneish_m_score(curr_r, prev_r)
            altman = compute_altman_z_score(curr_r)
            rows.append(
                {
                    "entity_id": eid,
                    "company_name": company_name,
                    "fiscal_year": int(curr_r["fiscal_year"]),
                    "prev_year": int(prev_r["fiscal_year"]),
                    "beneish_m_score": beneish["m_score"],
                    "flag_manipulation": beneish["flag_manipulation"],
                    "altman_z_score": altman["z_score"],
                    "altman_zone": altman["zone"],
                }
            )
            al = evaluate_statement_alert(eid, company_name, beneish)
            if al is not None:
                src = str(curr_r.get("source_id") or "")
                if src:
                    al.source_ids = [src]
                alerts.append(al)
        elif len(recs) == 1:
            curr_r = recs[0]
            altman = compute_altman_z_score(curr_r)
            rows.append(
                {
                    "entity_id": eid,
                    "company_name": company_name,
                    "fiscal_year": int(curr_r["fiscal_year"]),
                    "prev_year": None,
                    "beneish_m_score": None,
                    "flag_manipulation": False,
                    "altman_z_score": altman["z_score"],
                    "altman_zone": altman["zone"],
                }
            )

    return alerts, pd.DataFrame(rows)


def run_full_analysis(
    store: ForensicStore,
    rewiring_iterations: int = 80,
    permutations: int = 200,
    seed: int = DEFAULT_SEED,
    watchlist_df: pd.DataFrame | None = None,
    media_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run ER + Patterns A-E + Benford/AP/Procurement + Domains H/I/J/L/M/N/O/P/Q/R/S + Benjamini-Hochberg FDR."""
    store.add_hypotheses(DEFAULT_HYPOTHESES)

    entities_df = store.get_df("entities")
    rels_df = store.get_df("relationships")
    money_df = store.get_df("money_records")
    trade_df = store.get_df("trade_documents")
    tenders_df = store.get_df("procurement_tenders")
    ledger_df = store.get_df("ledger_entries")
    payroll_df = store.get_df("payroll_records")
    expenses_df = store.get_df("expense_claims")
    crypto_df = store.get_df("crypto_transactions")
    tax_df = store.get_df("tax_invoices")
    fin_df = store.get_df("financial_statements")
    audit_df = store.get_df("audit_log")
    claims_df = store.get_df("cross_modal_claims")
    market_df = store.get_df("market_series")

    # Entity resolution (preserving existing reviewed edges if table already populated)
    existing_same = store.get_df("same_as_edges")
    if existing_same.empty:
        same_edges = resolve_entities(entities_df)
        if same_edges:
            store.add_same_as_edges(same_edges)

    alerts_a, df_a = detect_intermediaries(
        entities_df, rels_df, money_df, rewiring_iterations=rewiring_iterations, seed=seed
    )
    alerts_b, df_b = detect_common_control(entities_df, rels_df, money_df)
    alerts_c, df_c = analyze_stage_aware_ledger(entities_df, money_df)
    alerts_d, df_d = detect_temporal_coordination(
        entities_df, rels_df, money_df, permutations=permutations, seed=seed
    )
    alerts_e, df_e = detect_trade_anomalies(entities_df, trade_df)
    alerts_f, benford_summary = analyze_ledger_forensics(ledger_df)
    alerts_g, df_g = detect_ap_anomalies(entities_df, ledger_df)
    alerts_k, df_k = detect_procurement_risks(entities_df, tenders_df)
    alerts_k_bid, df_k_bid = detect_procurement_bid_rigging(entities_df, tenders_df)
    alerts_k = alerts_k + alerts_k_bid
    alerts_h, df_h = detect_payroll_and_expense_anomalies(entities_df, payroll_df, expenses_df)
    alerts_i, df_i = _evaluate_financial_statements(entities_df, fin_df)
    alerts_jo, df_jo = detect_aml_and_crypto_anomalies(entities_df, money_df, crypto_df)
    alerts_lm, df_lm = detect_related_party_and_shell_entities(
        entities_df, rels_df, money_df, tenders_df, payroll_df=payroll_df
    )
    alerts_p, df_p = detect_doc_forensics(entities_df, trade_df, ledger_df=ledger_df)
    alerts_q, df_q = detect_ngo_grant_anomalies(entities_df, money_df, rels_df=rels_df)
    alerts_r, df_r = detect_tax_carousel_anomalies(entities_df, tax_df)
    alerts_s, df_s = detect_audit_trail_anomalies(entities_df, ledger_df, expenses_df, audit_df)

    if watchlist_df is None:
        watchlist_df = store.get_df("watchlist_hits")
        if not watchlist_df.empty and "name" not in watchlist_df.columns and "matched_name" in watchlist_df.columns:
            watchlist_df = watchlist_df.copy()
            watchlist_df["name"] = watchlist_df["matched_name"]
    if media_df is None:
        media_df = store.get_df("media_mentions")

    alerts_n: list[Alert] = []
    n_frames: list[pd.DataFrame] = []
    if watchlist_df is not None and not watchlist_df.empty:
        al_w, df_w = screen_entities_against_watchlist(entities_df, watchlist_df)
        alerts_n.extend(al_w)
        if not df_w.empty:
            n_frames.append(df_w)
    if media_df is not None and not media_df.empty:
        al_m, df_m = screen_adverse_media(entities_df, media_df)
        alerts_n.extend(al_m)
        if not df_m.empty:
            n_frames.append(df_m)
    df_n = pd.concat(n_frames, ignore_index=True) if n_frames else pd.DataFrame()

    # CM-THF: Hypergraph motifs, Cross-Modal Contradictions, and Bivariate Hawkes Excitation
    alerts_hyper, hyperedges_out, df_hyper = detect_temporal_hypergraph(
        entities_df,
        rels_df,
        claims_df,
        trade_df=trade_df,
        permutations=permutations,
        seed=seed,
    )
    if hyperedges_out:
        existing_he = store.get_df("hyperedges")
        if existing_he.empty:
            store.add_hyperedges(hyperedges_out)
        else:
            existing_he_keys = set(
                zip(
                    existing_he["motif_type"].astype(str),
                    existing_he["shared_attribute_key"].astype(str),
                )
            )
            new_he = [
                he
                for he in hyperedges_out
                if (str(he.motif_type), str(he.shared_attribute_key)) not in existing_he_keys
            ]
            if new_he:
                store.add_hyperedges(new_he)

    alerts_contra, contradictions_out, df_contra = detect_cross_modal_contradictions(
        entities_df,
        claims_df,
        trade_df=trade_df,
        tenders_df=tenders_df,
        fs_df=fin_df,
    )
    if contradictions_out:
        existing_cf = store.get_df("contradiction_findings")
        if existing_cf.empty:
            store.add_contradiction_findings(contradictions_out)
        else:
            existing_cf_keys = set(
                zip(
                    existing_cf["entity_id"].astype(str),
                    existing_cf["claim_a_id"].astype(str),
                    existing_cf["claim_b_id"].astype(str),
                    existing_cf["contradiction_type"].astype(str),
                )
            )
            new_cf = [
                cf
                for cf in contradictions_out
                if (
                    str(cf.entity_id),
                    str(cf.claim_a_id),
                    str(cf.claim_b_id),
                    str(cf.contradiction_type),
                )
                not in existing_cf_keys
            ]
            if new_cf:
                store.add_contradiction_findings(new_cf)

    alerts_hawkes, df_hawkes = detect_hawkes_excitation(
        entities_df,
        media_df if media_df is not None else pd.DataFrame(),
        market_df,
        crypto_df=crypto_df,
        permutations=permutations,
        seed=seed,
    )

    all_alerts: list[Alert] = (
        alerts_a
        + alerts_b
        + alerts_c
        + alerts_d
        + alerts_e
        + alerts_f
        + alerts_g
        + alerts_k
        + alerts_h
        + alerts_i
        + alerts_jo
        + alerts_lm
        + alerts_n
        + alerts_p
        + alerts_q
        + alerts_r
        + alerts_s
        + alerts_hyper
        + alerts_contra
        + alerts_hawkes
    )

    # Apply Benjamini-Hochberg FDR control across all alerts with p-values
    p_indices = [i for i, a in enumerate(all_alerts) if a.p_value is not None]
    if p_indices:
        raw_ps = [float(all_alerts[i].p_value) for i in p_indices]
        q_vals = benjamini_hochberg(raw_ps)
        for idx, q in zip(p_indices, q_vals):
            all_alerts[idx].fdr_adjusted_p = round(q, 6)
            if all_alerts[idx].null_model is not None:
                all_alerts[idx].null_model.fdr_adjusted_p = round(q, 6)

    all_alerts.sort(key=lambda a: a.score, reverse=True)
    store.replace_alerts(all_alerts)

    return {
        "alerts": all_alerts,
        "intermediary_metrics": df_a,
        "ubo_table": df_b,
        "stage_funnel": df_c,
        "temporal_motifs": df_d,
        "trade_findings": df_e,
        "benford_summary": benford_summary,
        "ap_findings": df_g,
        "procurement_table": df_k,
        "procurement_bid_rigging_findings": df_k_bid,
        "payroll_expense_findings": df_h,
        "financial_statement_scores": df_i,
        "aml_crypto_findings": df_jo,
        "related_party_shell_findings": df_lm,
        "sanctions_media_findings": df_n,
        "doc_forensics_findings": df_p,
        "ngo_grant_findings": df_q,
        "tax_carousel_findings": df_r,
        "audit_trail_findings": df_s,
        "hypergraph_findings": df_hyper,
        "contradiction_findings": df_contra,
        "hawkes_findings": df_hawkes,
    }
