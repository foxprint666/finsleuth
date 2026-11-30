"""Generate hashed Markdown and HTML forensic evidence packs."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import pandas as pd
from jinja2 import Template

from fin_investigator.analytics.shapley import compute_entity_shapley_attribution
from fin_investigator.store.db import ForensicStore
from fin_investigator.utils_graph import build_entity_lookup

_MD_TEMPLATE = Template("""# Financial Forensics Evidence Pack
Generated: {{ generated_at }}

> **Methodological & Legal Guardrail:** All findings below are statistical, structural, or documentary *indicators* paired with null-model baselines and evidence tiers. They do **not** constitute legal findings, proof of criminal conduct, or verdicts. Qualified forensic accountants and legal counsel must review primary records before any formal action.

## 1. Dataset & Forensic Table Summary
| Table | Record Count |
|---|---:|
{% for tbl, cnt in table_counts.items() -%}
| `{{ tbl }}` | {{ cnt }} |
{% endfor %}

{% if payroll_summary -%}
### Payroll & Expense Summary (Domain H)
- Payroll records: {{ payroll_summary.payroll_count }} | Non-active HR status: {{ payroll_summary.non_active_count }} | Total Gross Pay: ${{ "%.2f"|format(payroll_summary.total_gross_pay) }}
- Expense claims: {{ payroll_summary.expense_count }} | Total Claims: ${{ "%.2f"|format(payroll_summary.total_expense_usd) }}
{% endif %}
{% if crypto_summary -%}
### Crypto Transactions Summary (Domain O)
- Crypto transactions: {{ crypto_summary.tx_count }} | Total Value: ${{ "%.2f"|format(crypto_summary.total_value_usd) }} | Tagged/Mixer TXs: {{ crypto_summary.tagged_count }}
{% endif %}
{% if tax_summary -%}
### VAT / Tax Invoices Summary (Domain R)
- Tax invoices: {{ tax_summary.invoice_count }} | Net Amount: ${{ "%.2f"|format(tax_summary.total_net_usd) }} | Tax Mismatches: {{ tax_summary.mismatch_count }}
{% endif %}
{% if fin_summary -%}
### Financial Statements Summary (Domain I)
- Persisted statements: {{ fin_summary.statement_count }} | Distinct entities: {{ fin_summary.entity_count }}
{% endif %}
{% if cmthf_summary -%}
### CM-THF Cross-Modal & Hypergraph Summary
- Hyperedges: {{ cmthf_summary.hyperedge_count }} | Contradiction Findings: {{ cmthf_summary.contradiction_count }} | Market Series Points: {{ cmthf_summary.market_series_count }}
{% endif %}

## 2. Source Document Chain of Custody
| Source ID | Title | Type | Reporting Lag (days) | SHA-256 |
|---|---|---|---:|---|
{% for s in sources -%}
| `{{ s.source_id }}` | {{ s.title }} | {{ s.source_type }} | {{ s.reporting_lag_days }} | `{{ s.sha256[:16] }}...` |
{% endfor %}

## 3. Domain / Pattern-Grouped Alert Breakdown
| Pattern / Domain | Alert Count | Max Score | Min FDR q-value | Evidence Tiers |
|---|---:|---:|---:|---|
{% for grp in alert_breakdown -%}
| `{{ grp.pattern_code }}` | {{ grp.count }} | {{ "%.3f"|format(grp.max_score) }} | {{ "%.4f"|format(grp.min_q) if grp.min_q is not none else "n/a" }} | {{ grp.tiers }} |
{% endfor %}

## 4. FDR-Controlled Red-Flag Indicators ({{ alerts|length }} total)
{% for a in alerts -%}
### [Pattern {{ a.pattern_code }}] {{ a.title }}
- **Alert ID:** `{{ a.alert_id }}` | **Status:** `{{ a.review_status }}` | **Evidence Tier:** `{{ a.evidence_tier }}`
- **Score:** {{ "%.3f"|format(a.score) }} | **Raw p-value:** {{ a.p_value if a.p_value is not none else "n/a" }} | **BH FDR q-value:** {{ a.fdr_adjusted_p if a.fdr_adjusted_p is not none else "n/a" }}
- **Summary:** {{ a.summary }}
{% if a.counterfactual_edges %}- **Counterfactual Key Edges:** {{ a.counterfactual_edges | join(", ") }}{% endif %}
{% if a.legal_relevance %}- **Legal/Control Relevance:** {{ a.legal_relevance }}{% endif %}
- **Caveats:** {{ a.caveats | join(" ") }}

{% endfor %}

## 5. Entity Resolution Candidates (`same_as` edges)
| Edge ID | Entity A | Entity B | Score | Status | Reasons |
|---|---|---|---:|---|---|
{% for e in same_as -%}
| `{{ e.edge_id }}` | `{{ e.entity_id_a }}` | `{{ e.entity_id_b }}` | {{ "%.2f"|format(e.match_score) }} | `{{ e.review_status }}` | {{ e.match_reasons }} |
{% endfor %}

{% if crypto_topology or tax_topology or intermediary_topology -%}
## 6. Sub-Graph Topology & Edge-List Summaries

{% if crypto_topology -%}
### 6.1 Crypto UTXO Chain Edge List (Domain O)
- Unique Addresses: {{ crypto_topology.unique_addresses }} | Peel-Shape TXs: {{ crypto_topology.peel_count }} | Mixer/Tagged TXs: {{ crypto_topology.mixer_count }}

| TX Hash | Chain | Inputs | Outputs | Value (USD) | Tag | Peel Shape |
|---|---|---|---|---:|---|---|
{% for e in crypto_topology.edges -%}
| `{{ e.tx_hash_short }}` | {{ e.chain }} | `{{ e.inputs }}` | `{{ e.outputs }}` | ${{ "%.2f"|format(e.total_value_usd) }} | {{ e.tx_tag }} | {{ e.peel_shape }} |
{% endfor %}
{% endif %}

{% if tax_topology -%}
### 6.2 VAT / Tax Carousel Loops & Edge List (Domain R)
{% if tax_topology.cycles -%}
| Cycle Length | Carousel Path | Cross-Border | Net Volume (USD) |
|---:|---|---|---:|
{% for c in tax_topology.cycles -%}
| {{ c.length }} | {{ c.path }} | {{ c.cross_border }} | ${{ "%.2f"|format(c.net_total_usd) }} |
{% endfor %}
{% endif %}

| Invoice ID | Seller | Buyer | Net (USD) | Sup. Tax | Buyer Tax | Tax Diff | In Cycle |
|---|---|---|---:|---:|---:|---:|---|
{% for e in tax_topology.edges -%}
| `{{ e.invoice_id }}` | {{ e.seller }} | {{ e.buyer }} | ${{ "%.2f"|format(e.net_amount_usd) }} | ${{ "%.2f"|format(e.supplier_tax) }} | ${{ "%.2f"|format(e.buyer_tax) }} | ${{ "%.2f"|format(e.diff) }} | {{ e.in_cycle }} |
{% endfor %}
{% endif %}

{% if intermediary_topology -%}
### 6.3 Intermediary Hubs & Shell / Ownership Tree (Pattern A / Domains L-M)
{% if intermediary_topology.hub_nodes -%}
| Entity | Type | In-Deg | Out-Deg | Betweenness | Dormant | Employees |
|---|---|---:|---:|---:|---|---:|
{% for n in intermediary_topology.hub_nodes -%}
| {{ n.name }} | {{ n.entity_type }} | {{ n.in_deg }} | {{ n.out_deg }} | {{ "%.3f"|format(n.betweenness) }} | {{ n.is_dormant }} | {{ n.employee_count }} |
{% endfor %}
{% endif %}

{% if intermediary_topology.tree_edges -%}
| Source | Target | Relation | Ownership % | Amount (USD) |
|---|---|---|---:|---:|
{% for e in intermediary_topology.tree_edges -%}
| {{ e.source }} | {{ e.target }} | `{{ e.rel_type }}` | {{ e.ownership_pct }} | {{ e.amount_usd }} |
{% endfor %}
{% endif %}
{% endif %}
{% endif %}

{% if cmthf_summary -%}
## 7. CM-THF Cross-Modal Contradictions, Hypergraph Motifs & Shapley Attribution
- **Hyperedges:** {{ cmthf_summary.hyperedge_count }} | **Contradiction Findings:** {{ cmthf_summary.contradiction_count }} | **Market Series Points:** {{ cmthf_summary.market_series_count }}

{% if cmthf_summary.hyperedges -%}
### 7.1 Higher-Order Hypergraph Motifs
| Hyperedge ID | Motif Type | Order k | Shared Attribute Key | Null p-value | Member Entities |
|---|---|---:|---|---:|---|
{% for h in cmthf_summary.hyperedges -%}
| `{{ h.hyperedge_id }}` | `{{ h.motif_type }}` | {{ h.order_k }} | `{{ h.shared_attribute_key }}` | {{ "%.4f"|format(h.null_p_value) }} | {{ h.members }} |
{% endfor %}
{% endif %}

{% if cmthf_summary.contradictions -%}
### 7.2 Cross-Modal Contradiction Findings
| Finding ID | Entity | Contradiction Type | Divergence | p-value | Explanation |
|---|---|---|---:|---:|---|
{% for c in cmthf_summary.contradictions -%}
| `{{ c.finding_id }}` | {{ c.entity_name }} | `{{ c.contradiction_type }}` | {{ "%.3f"|format(c.divergence_score) }} | {{ "%.4f"|format(c.p_value) }} | {{ c.explanation }} |
{% endfor %}
{% endif %}

{% if cmthf_summary.shapley_top -%}
### 7.3 Top Shapley Risk Score Attributions
| Entity | Factor Type | Subtype | Label | Shapley Value | Share (%) | Total Risk | Method |
|---|---|---|---|---:|---:|---:|---|
{% for s in cmthf_summary.shapley_top -%}
| {{ s.entity_name }} | {{ s.factor_type }} | `{{ s.factor_subtype }}` | {{ s.label }} | {{ "%.4f"|format(s.shapley_value) }} | {{ "%.1f"|format(s.share_pct) }}% | {{ "%.3f"|format(s.total_score) }} | {{ s.method }} |
{% endfor %}
{% endif %}
{% endif %}
""")

_HTML_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FinInvestigator Evidence Pack</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 1050px; margin: 2rem auto; padding: 0 1.5rem; color: #1e293b; line-height: 1.5; }
  .banner { background: #fef3c7; border-left: 4px solid #d97706; padding: 1rem; margin-bottom: 1.5rem; }
  table { width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; font-size: 0.9rem; }
  th, td { border: 1px solid #cbd5e1; padding: 0.5rem 0.75rem; text-align: left; }
  th { background: #f1f5f9; }
  .card { border: 1px solid #cbd5e1; border-radius: 6px; padding: 1rem 1.25rem; margin-bottom: 1rem; background: #fff; }
  .badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 4px; font-size: 0.8rem; font-weight: 600; background: #e2e8f0; }
  code { background: #f1f5f9; padding: 0.1rem 0.3rem; border-radius: 3px; }
</style>
</head>
<body>
<h1>Financial Forensics Evidence Pack</h1>
<p>Generated: <strong>{{ generated_at }}</strong></p>
<div class="banner">
  <strong>Guardrail:</strong> Findings are statistical, structural, or documentary <em>indicators</em> paired with null models and evidence tiers—never legal verdicts or proof of guilt.
</div>
<h2>1. Dataset &amp; Forensic Table Summary</h2>
<table>
  <tr><th>Table</th><th>Record Count</th></tr>
  {% for tbl, cnt in table_counts.items() %}
  <tr><td><code>{{ tbl }}</code></td><td>{{ cnt }}</td></tr>
  {% endfor %}
</table>
{% if payroll_summary %}
<p><strong>Payroll &amp; Expenses (Domain H):</strong> {{ payroll_summary.payroll_count }} payroll records ({{ payroll_summary.non_active_count }} non-active), ${{ "%.2f"|format(payroll_summary.total_gross_pay) }} gross pay; {{ payroll_summary.expense_count }} expense claims (${{ "%.2f"|format(payroll_summary.total_expense_usd) }}).</p>
{% endif %}
{% if crypto_summary %}
<p><strong>Crypto Transactions (Domain O):</strong> {{ crypto_summary.tx_count }} transactions, ${{ "%.2f"|format(crypto_summary.total_value_usd) }} total value, {{ crypto_summary.tagged_count }} tagged/mixer.</p>
{% endif %}
{% if tax_summary %}
<p><strong>VAT / Tax Invoices (Domain R):</strong> {{ tax_summary.invoice_count }} invoices, ${{ "%.2f"|format(tax_summary.total_net_usd) }} net amount, {{ tax_summary.mismatch_count }} tax mismatches.</p>
{% endif %}
{% if fin_summary %}
<p><strong>Financial Statements (Domain I):</strong> {{ fin_summary.statement_count }} statements across {{ fin_summary.entity_count }} entities.</p>
{% endif %}
{% if cmthf_summary %}
<p><strong>CM-THF Cross-Modal &amp; Hypergraph:</strong> {{ cmthf_summary.hyperedge_count }} hyperedges, {{ cmthf_summary.contradiction_count }} contradiction findings, {{ cmthf_summary.market_series_count }} market series points.</p>
{% endif %}

<h2>2. Source Document Chain of Custody</h2>
<table>
  <tr><th>Source ID</th><th>Title</th><th>Type</th><th>Lag (days)</th><th>SHA-256</th></tr>
  {% for s in sources %}
  <tr><td><code>{{ s.source_id }}</code></td><td>{{ s.title }}</td><td>{{ s.source_type }}</td><td>{{ s.reporting_lag_days }}</td><td><code>{{ s.sha256[:20] }}...</code></td></tr>
  {% endfor %}
</table>

<h2>3. Domain / Pattern-Grouped Alert Breakdown</h2>
<table>
  <tr><th>Pattern / Domain</th><th>Alert Count</th><th>Max Score</th><th>Min FDR q-value</th><th>Evidence Tiers</th></tr>
  {% for grp in alert_breakdown %}
  <tr><td><code>{{ grp.pattern_code }}</code></td><td>{{ grp.count }}</td><td>{{ "%.3f"|format(grp.max_score) }}</td><td>{{ "%.4f"|format(grp.min_q) if grp.min_q is not none else "n/a" }}</td><td>{{ grp.tiers }}</td></tr>
  {% endfor %}
</table>

<h2>4. FDR-Controlled Red-Flag Indicators ({{ alerts|length }})</h2>
{% for a in alerts %}
<div class="card">
  <div><span class="badge">Pattern {{ a.pattern_code }}</span> <span class="badge">{{ a.evidence_tier }}</span> <span class="badge">Score {{ "%.3f"|format(a.score) }}</span> <span class="badge">FDR q={{ a.fdr_adjusted_p if a.fdr_adjusted_p is not none else "n/a" }}</span></div>
  <h3>{{ a.title }}</h3>
  <p>{{ a.summary }}</p>
  <p><strong>Caveats:</strong> {{ a.caveats | join(" ") }}</p>
</div>
{% endfor %}

{% if crypto_topology or tax_topology or intermediary_topology %}
<h2>6. Sub-Graph Topology &amp; Edge-List Summaries</h2>

{% if crypto_topology %}
<h3>6.1 Crypto UTXO Chain Edge List (Domain O)</h3>
<p>Unique Addresses: <strong>{{ crypto_topology.unique_addresses }}</strong> | Peel-Shape TXs: <strong>{{ crypto_topology.peel_count }}</strong> | Mixer/Tagged TXs: <strong>{{ crypto_topology.mixer_count }}</strong></p>
<table>
  <tr><th>TX Hash</th><th>Chain</th><th>Inputs</th><th>Outputs</th><th>Value (USD)</th><th>Tag</th><th>Peel Shape</th></tr>
  {% for e in crypto_topology.edges %}
  <tr><td><code>{{ e.tx_hash_short }}</code></td><td>{{ e.chain }}</td><td><code>{{ e.inputs }}</code></td><td><code>{{ e.outputs }}</code></td><td>${{ "%.2f"|format(e.total_value_usd) }}</td><td>{{ e.tx_tag }}</td><td>{{ e.peel_shape }}</td></tr>
  {% endfor %}
</table>
{% endif %}

{% if tax_topology %}
<h3>6.2 VAT / Tax Carousel Loops &amp; Edge List (Domain R)</h3>
{% if tax_topology.cycles %}
<table>
  <tr><th>Cycle Length</th><th>Carousel Path</th><th>Cross-Border</th><th>Net Volume (USD)</th></tr>
  {% for c in tax_topology.cycles %}
  <tr><td>{{ c.length }}</td><td>{{ c.path }}</td><td>{{ c.cross_border }}</td><td>${{ "%.2f"|format(c.net_total_usd) }}</td></tr>
  {% endfor %}
</table>
{% endif %}
<table>
  <tr><th>Invoice ID</th><th>Seller</th><th>Buyer</th><th>Net (USD)</th><th>Sup. Tax</th><th>Buyer Tax</th><th>Tax Diff</th><th>In Cycle</th></tr>
  {% for e in tax_topology.edges %}
  <tr><td><code>{{ e.invoice_id }}</code></td><td>{{ e.seller }}</td><td>{{ e.buyer }}</td><td>${{ "%.2f"|format(e.net_amount_usd) }}</td><td>${{ "%.2f"|format(e.supplier_tax) }}</td><td>${{ "%.2f"|format(e.buyer_tax) }}</td><td>${{ "%.2f"|format(e.diff) }}</td><td>{{ e.in_cycle }}</td></tr>
  {% endfor %}
</table>
{% endif %}

{% if intermediary_topology %}
<h3>6.3 Intermediary Hubs &amp; Shell / Ownership Tree (Pattern A / Domains L-M)</h3>
{% if intermediary_topology.hub_nodes %}
<table>
  <tr><th>Entity</th><th>Type</th><th>In-Deg</th><th>Out-Deg</th><th>Betweenness</th><th>Dormant</th><th>Employees</th></tr>
  {% for n in intermediary_topology.hub_nodes %}
  <tr><td>{{ n.name }}</td><td>{{ n.entity_type }}</td><td>{{ n.in_deg }}</td><td>{{ n.out_deg }}</td><td>{{ "%.3f"|format(n.betweenness) }}</td><td>{{ n.is_dormant }}</td><td>{{ n.employee_count }}</td></tr>
  {% endfor %}
</table>
{% endif %}
{% if intermediary_topology.tree_edges %}
<table>
  <tr><th>Source</th><th>Target</th><th>Relation</th><th>Ownership %</th><th>Amount (USD)</th></tr>
  {% for e in intermediary_topology.tree_edges %}
  <tr><td>{{ e.source }}</td><td>{{ e.target }}</td><td><code>{{ e.rel_type }}</code></td><td>{{ e.ownership_pct }}</td><td>{{ e.amount_usd }}</td></tr>
  {% endfor %}
</table>
{% endif %}
{% endif %}
{% endif %}

{% if cmthf_summary %}
<h2>7. CM-THF Cross-Modal Contradictions, Hypergraph Motifs &amp; Shapley Attribution</h2>
<p>Hyperedges: <strong>{{ cmthf_summary.hyperedge_count }}</strong> | Contradiction Findings: <strong>{{ cmthf_summary.contradiction_count }}</strong> | Market Series Points: <strong>{{ cmthf_summary.market_series_count }}</strong></p>

{% if cmthf_summary.hyperedges %}
<h3>7.1 Higher-Order Hypergraph Motifs</h3>
<table>
  <tr><th>Hyperedge ID</th><th>Motif Type</th><th>Order k</th><th>Shared Attribute Key</th><th>Null p-value</th><th>Member Entities</th></tr>
  {% for h in cmthf_summary.hyperedges %}
  <tr><td><code>{{ h.hyperedge_id }}</code></td><td><code>{{ h.motif_type }}</code></td><td>{{ h.order_k }}</td><td><code>{{ h.shared_attribute_key }}</code></td><td>{{ "%.4f"|format(h.null_p_value) }}</td><td>{{ h.members }}</td></tr>
  {% endfor %}
</table>
{% endif %}

{% if cmthf_summary.contradictions %}
<h3>7.2 Cross-Modal Contradiction Findings</h3>
<table>
  <tr><th>Finding ID</th><th>Entity</th><th>Contradiction Type</th><th>Divergence</th><th>p-value</th><th>Explanation</th></tr>
  {% for c in cmthf_summary.contradictions %}
  <tr><td><code>{{ c.finding_id }}</code></td><td>{{ c.entity_name }}</td><td><code>{{ c.contradiction_type }}</code></td><td>{{ "%.3f"|format(c.divergence_score) }}</td><td>{{ "%.4f"|format(c.p_value) }}</td><td>{{ c.explanation }}</td></tr>
  {% endfor %}
</table>
{% endif %}

{% if cmthf_summary.shapley_top %}
<h3>7.3 Top Shapley Risk Score Attributions</h3>
<table>
  <tr><th>Entity</th><th>Factor Type</th><th>Subtype</th><th>Label</th><th>Shapley Value</th><th>Share (%)</th><th>Total Risk</th><th>Method</th></tr>
  {% for s in cmthf_summary.shapley_top %}
  <tr><td>{{ s.entity_name }}</td><td>{{ s.factor_type }}</td><td><code>{{ s.factor_subtype }}</code></td><td>{{ s.label }}</td><td>{{ "%.4f"|format(s.shapley_value) }}</td><td>{{ "%.1f"|format(s.share_pct) }}%</td><td>{{ "%.3f"|format(s.total_score) }}</td><td>{{ s.method }}</td></tr>
  {% endfor %}
</table>
{% endif %}
{% endif %}
</body>
</html>
""")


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


def _build_crypto_topology(crypto_df: pd.DataFrame) -> dict | None:
    if crypto_df.empty:
        return None
    mixer_tags = {"mixer", "tumbler", "coinjoin", "bridge"}
    unique_addrs: set[str] = set()
    peel_count = 0
    mixer_count = 0
    edges: list[dict] = []

    for _, row in crypto_df.iterrows():
        txh = str(row.get("tx_hash") or "")
        inputs = [str(a) for a in _parse_json_list(row.get("input_addresses_json"))]
        outputs = [str(a) for a in _parse_json_list(row.get("output_addresses_json"))]
        out_amts = [float(x) for x in _parse_json_list(row.get("output_amounts_json"))]
        unique_addrs.update(inputs)
        unique_addrs.update(outputs)

        total_val = float(row.get("total_value_usd") or 0.0)
        tag = str(row.get("tx_tag") or "").strip().lower()
        is_peel = tag == "peel"
        if not is_peel and len(outputs) == 2 and len(out_amts) == 2 and total_val > 0:
            hi, lo = max(out_amts), min(out_amts)
            if lo / total_val <= 0.25 and hi / total_val >= 0.70:
                is_peel = True
        if is_peel:
            peel_count += 1
        if tag in mixer_tags:
            mixer_count += 1

        if len(edges) < 50:
            in_str = ", ".join(a[:10] for a in inputs[:2]) + ("..." if len(inputs) > 2 else "")
            out_str = ", ".join(a[:10] for a in outputs[:2]) + ("..." if len(outputs) > 2 else "")
            edges.append(
                {
                    "tx_hash_short": f"{txh[:12]}..." if len(txh) > 12 else txh,
                    "chain": str(row.get("chain") or "BTC"),
                    "inputs": in_str or "-",
                    "outputs": out_str or "-",
                    "total_value_usd": total_val,
                    "tx_tag": tag or "-",
                    "peel_shape": "Yes" if is_peel else "No",
                }
            )

    return {
        "unique_addresses": len(unique_addrs),
        "peel_count": peel_count,
        "mixer_count": mixer_count,
        "edges": edges,
    }


def _build_tax_topology(tax_df: pd.DataFrame, entity_lookup: dict[str, dict]) -> dict | None:
    if tax_df.empty:
        return None
    g = nx.DiGraph()
    for _, row in tax_df.iterrows():
        u, v = str(row["seller_entity_id"]), str(row["buyer_entity_id"])
        if u == v:
            continue
        net_amt = float(row.get("net_amount_usd") or 0.0)
        cross = bool(row.get("is_cross_border", False))
        if g.has_edge(u, v):
            g[u][v]["net_amount_usd"] += net_amt
            g[u][v]["cross_border"] = g[u][v]["cross_border"] or cross
        else:
            g.add_edge(u, v, net_amount_usd=net_amt, cross_border=cross)

    cycle_edges: set[tuple[str, str]] = set()
    cycles: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for cyc in nx.simple_cycles(g):
        if 2 <= len(cyc) <= 6:
            min_i = min(range(len(cyc)), key=lambda i: cyc[i])
            canon = tuple(cyc[min_i:] + cyc[:min_i])
            if canon in seen:
                continue
            seen.add(canon)
            net_sum = 0.0
            has_cross = False
            for i in range(len(canon)):
                u, v = canon[i], canon[(i + 1) % len(canon)]
                cycle_edges.add((u, v))
                net_sum += float(g[u][v]["net_amount_usd"])
                has_cross = has_cross or bool(g[u][v]["cross_border"])
            names = [str(entity_lookup.get(n, {}).get("name", n)) for n in canon]
            cycles.append(
                {
                    "length": len(canon),
                    "path": " -> ".join(names) + f" -> {names[0]}",
                    "cross_border": "Yes" if has_cross else "No",
                    "net_total_usd": net_sum,
                }
            )
            if len(cycles) >= 15:
                break

    edges: list[dict] = []
    for _, row in tax_df.head(50).iterrows():
        u, v = str(row["seller_entity_id"]), str(row["buyer_entity_id"])
        sup_tax = float(row.get("supplier_reported_tax_usd") or 0.0)
        buy_tax = float(row.get("buyer_claimed_tax_usd") or 0.0)
        edges.append(
            {
                "invoice_id": str(row.get("invoice_id") or ""),
                "seller": str(entity_lookup.get(u, {}).get("name", u)),
                "buyer": str(entity_lookup.get(v, {}).get("name", v)),
                "net_amount_usd": float(row.get("net_amount_usd") or 0.0),
                "supplier_tax": sup_tax,
                "buyer_tax": buy_tax,
                "diff": buy_tax - sup_tax,
                "in_cycle": "Yes" if (u, v) in cycle_edges else "No",
            }
        )

    return {"cycles": cycles, "edges": edges}


def _build_intermediary_shell_topology(
    entities_df: pd.DataFrame,
    rels_df: pd.DataFrame,
    money_df: pd.DataFrame,
    entity_lookup: dict[str, dict],
) -> dict | None:
    if entities_df.empty and rels_df.empty and money_df.empty:
        return None

    g = nx.DiGraph()
    for eid in entity_lookup:
        g.add_node(eid)

    tree_edges: list[dict] = []
    if not rels_df.empty:
        for _, r in rels_df.iterrows():
            u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
            if u != v and u in g and v in g:
                g.add_edge(u, v)
                if len(tree_edges) < 50:
                    pct = r.get("ownership_pct")
                    amt = r.get("amount_usd")
                    tree_edges.append(
                        {
                            "source": str(entity_lookup.get(u, {}).get("name", u)),
                            "target": str(entity_lookup.get(v, {}).get("name", v)),
                            "rel_type": str(r.get("rel_type") or "relationship"),
                            "ownership_pct": f"{float(pct):.1f}%" if pd.notna(pct) else "-",
                            "amount_usd": f"${float(amt):,.2f}" if pd.notna(amt) else "-",
                        }
                    )

    if not money_df.empty:
        paid_df = money_df[money_df["status"].isin(["paid", "received", "delivered_verified"])] if "status" in money_df.columns else money_df
        for _, m in paid_df.iterrows():
            u, v = str(m["source_entity_id"]), str(m["target_entity_id"])
            if u != v and u in g and v in g:
                g.add_edge(u, v)

    if g.number_of_edges() == 0 and not tree_edges:
        return None

    bc = nx.betweenness_centrality(g.to_undirected(), normalized=True) if g.number_of_edges() > 0 else {}
    hub_nodes: list[dict] = []
    for n in g.nodes():
        info = entity_lookup.get(n, {})
        is_dormant = bool(info.get("is_dormant", False))
        emp_cnt = info.get("employee_count")
        low_emp = emp_cnt is not None and pd.notna(emp_cnt) and float(emp_cnt) <= 1
        deg = g.in_degree(n) + g.out_degree(n)
        if deg >= 2 or is_dormant or low_emp:
            hub_nodes.append(
                {
                    "name": str(info.get("name", n)),
                    "entity_type": str(info.get("entity_type") or "-"),
                    "in_deg": g.in_degree(n),
                    "out_deg": g.out_degree(n),
                    "betweenness": bc.get(n, 0.0),
                    "is_dormant": "Yes" if is_dormant else "No",
                    "employee_count": int(emp_cnt) if pd.notna(emp_cnt) else "-",
                }
            )
    hub_nodes.sort(key=lambda x: (x["betweenness"], x["in_deg"] + x["out_deg"]), reverse=True)
    return {"hub_nodes": hub_nodes[:25], "tree_edges": tree_edges}


def _build_cmthf_summary(
    hyperedges_df: pd.DataFrame,
    contradictions_df: pd.DataFrame,
    market_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    entity_lookup: dict[str, dict],
) -> dict | None:
    if hyperedges_df.empty and contradictions_df.empty and market_df.empty:
        return None

    candidate_entities: set[str] = set()
    he_rows: list[dict] = []
    for _, row in hyperedges_df.head(50).iterrows():
        members = [str(m) for m in _parse_json_list(row.get("member_entity_ids_json"))]
        candidate_entities.update(members)
        member_names = ", ".join(str(entity_lookup.get(m, {}).get("name", m)) for m in members)
        he_rows.append(
            {
                "hyperedge_id": str(row.get("hyperedge_id") or ""),
                "motif_type": str(row.get("motif_type") or ""),
                "order_k": int(row.get("order_k") or len(members)),
                "shared_attribute_key": str(row.get("shared_attribute_key") or ""),
                "null_p_value": float(row.get("null_p_value") if pd.notna(row.get("null_p_value")) else 1.0),
                "members": member_names or "-",
            }
        )

    contra_rows: list[dict] = []
    for _, row in contradictions_df.head(50).iterrows():
        eid = str(row.get("entity_id") or "")
        if eid:
            candidate_entities.add(eid)
        contra_rows.append(
            {
                "finding_id": str(row.get("finding_id") or ""),
                "entity_name": str(entity_lookup.get(eid, {}).get("name", eid)),
                "contradiction_type": str(row.get("contradiction_type") or ""),
                "divergence_score": float(row.get("divergence_score") or 0.0),
                "p_value": float(row.get("p_value") if pd.notna(row.get("p_value")) else 1.0),
                "explanation": str(row.get("explanation") or ""),
            }
        )

    shapley_rows: list[dict] = []
    for eid in sorted(candidate_entities):
        sdf = compute_entity_shapley_attribution(
            entity_id=eid,
            hyperedges_df=hyperedges_df,
            contradictions_df=contradictions_df,
            alerts_df=alerts_df,
        )
        if sdf.empty:
            continue
        ename = str(entity_lookup.get(eid, {}).get("name", eid))
        for _, srow in sdf.iterrows():
            shapley_rows.append(
                {
                    "entity_name": ename,
                    "factor_type": str(srow["factor_type"]),
                    "factor_subtype": str(srow["factor_subtype"]),
                    "label": str(srow["label"]),
                    "shapley_value": float(srow["shapley_value"]),
                    "share_pct": float(srow["share_pct"]),
                    "total_score": float(srow["total_score"]),
                    "method": str(srow["method"]),
                }
            )
    shapley_rows.sort(key=lambda x: x["shapley_value"], reverse=True)

    return {
        "hyperedge_count": len(hyperedges_df),
        "contradiction_count": len(contradictions_df),
        "market_series_count": len(market_df),
        "hyperedges": he_rows,
        "contradictions": contra_rows,
        "shapley_top": shapley_rows[:25],
    }


def export_evidence_pack(store: ForensicStore, out_dir: str | Path = "reports") -> dict[str, str]:
    """Export Markdown, HTML, and SHA-256 checksums for the current investigation."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    sources = store.get_df("source_documents").to_dict(orient="records")
    alerts_df = store.get_df("alerts")
    alerts = []
    for _, row in alerts_df.iterrows():
        d = row.to_dict()
        d["caveats"] = json.loads(d.get("caveats") or "[]")
        d["counterfactual_edges"] = json.loads(d.get("counterfactual_edges") or "[]")
        alerts.append(d)

    same_as = store.get_df("same_as_edges").to_dict(orient="records")

    tracked_tables = [
        "entities",
        "relationships",
        "money_records",
        "ledger_entries",
        "procurement_tenders",
        "payroll_records",
        "expense_claims",
        "crypto_transactions",
        "tax_invoices",
        "financial_statements",
        "hyperedges",
        "cross_modal_claims",
        "contradiction_findings",
        "market_series",
        "alerts",
    ]
    table_counts: dict[str, int] = {}
    dfs: dict[str, object] = {}
    for tbl in tracked_tables:
        df_tbl = store.get_df(tbl)
        dfs[tbl] = df_tbl
        table_counts[tbl] = len(df_tbl)

    payroll_df = dfs["payroll_records"]
    expenses_df = dfs["expense_claims"]
    payroll_summary = None
    if len(payroll_df) > 0 or len(expenses_df) > 0:
        non_active = int((payroll_df["hr_status"].astype(str).str.lower() != "active").sum()) if len(payroll_df) > 0 else 0
        total_gross = float(payroll_df["gross_pay_usd"].fillna(0).sum()) if len(payroll_df) > 0 else 0.0
        total_exp = float(expenses_df["amount_usd"].fillna(0).sum()) if len(expenses_df) > 0 else 0.0
        payroll_summary = {
            "payroll_count": len(payroll_df),
            "non_active_count": non_active,
            "total_gross_pay": total_gross,
            "expense_count": len(expenses_df),
            "total_expense_usd": total_exp,
        }

    crypto_df = dfs["crypto_transactions"]
    crypto_summary = None
    if len(crypto_df) > 0:
        tags_norm = crypto_df["tx_tag"].fillna("").astype(str).str.strip().str.lower()
        tagged = int((~tags_norm.isin({"", "normal", "none"})).sum())
        crypto_summary = {
            "tx_count": len(crypto_df),
            "total_value_usd": float(crypto_df["total_value_usd"].fillna(0).sum()),
            "tagged_count": tagged,
        }

    tax_df = dfs["tax_invoices"]
    tax_summary = None
    if len(tax_df) > 0:
        mismatches = int(
            (tax_df["supplier_reported_tax_usd"].fillna(0) - tax_df["buyer_claimed_tax_usd"].fillna(0)).abs().gt(1.0).sum()
        )
        tax_summary = {
            "invoice_count": len(tax_df),
            "total_net_usd": float(tax_df["net_amount_usd"].fillna(0).sum()),
            "mismatch_count": mismatches,
        }

    fin_df = dfs["financial_statements"]
    fin_summary = None
    if len(fin_df) > 0:
        fin_summary = {
            "statement_count": len(fin_df),
            "entity_count": int(fin_df["entity_id"].nunique()),
        }

    # Group alerts by pattern_code / domain
    grouped: dict[str, list[dict]] = {}
    for a in alerts:
        code = str(a.get("pattern_code") or "UNKNOWN")
        grouped.setdefault(code, []).append(a)

    alert_breakdown = []
    for code in sorted(grouped.keys()):
        items = grouped[code]
        q_vals = [
            float(x["fdr_adjusted_p"])
            for x in items
            if x.get("fdr_adjusted_p") is not None and math.isfinite(float(x["fdr_adjusted_p"]))
        ]
        tiers = sorted({str(x.get("evidence_tier") or "") for x in items if x.get("evidence_tier")})
        alert_breakdown.append(
            {
                "pattern_code": code,
                "count": len(items),
                "max_score": max(float(x.get("score") or 0.0) for x in items),
                "min_q": min(q_vals) if q_vals else None,
                "tiers": ", ".join(tiers),
            }
        )

    entity_lookup = build_entity_lookup(dfs["entities"]) if len(dfs["entities"]) > 0 else {}
    crypto_topology = _build_crypto_topology(crypto_df)
    tax_topology = _build_tax_topology(tax_df, entity_lookup)
    intermediary_topology = _build_intermediary_shell_topology(
        dfs["entities"],
        dfs["relationships"],
        dfs["money_records"],
        entity_lookup,
    )
    cmthf_summary = _build_cmthf_summary(
        dfs["hyperedges"],
        dfs["contradiction_findings"],
        dfs["market_series"],
        alerts_df,
        entity_lookup,
    )

    ctx = {
        "generated_at": generated_at,
        "sources": sources,
        "alerts": alerts,
        "same_as": same_as,
        "table_counts": table_counts,
        "payroll_summary": payroll_summary,
        "crypto_summary": crypto_summary,
        "tax_summary": tax_summary,
        "fin_summary": fin_summary,
        "alert_breakdown": alert_breakdown,
        "crypto_topology": crypto_topology,
        "tax_topology": tax_topology,
        "intermediary_topology": intermediary_topology,
        "cmthf_summary": cmthf_summary,
    }

    md_text = _MD_TEMPLATE.render(**ctx)
    html_text = _HTML_TEMPLATE.render(**ctx)

    md_file = out_path / "evidence_pack.md"
    html_file = out_path / "evidence_pack.html"
    md_file.write_text(md_text, encoding="utf-8")
    html_file.write_text(html_text, encoding="utf-8")

    md_sha = hashlib.sha256(md_text.encode("utf-8")).hexdigest()
    html_sha = hashlib.sha256(html_text.encode("utf-8")).hexdigest()
    (out_path / "evidence_pack.sha256").write_text(
        f"{md_sha}  evidence_pack.md\n{html_sha}  evidence_pack.html\n",
        encoding="utf-8",
    )

    store.log_audit(
        "export_evidence_pack",
        "report",
        str(out_path),
        {"md_sha256": md_sha, "html_sha256": html_sha},
    )
    return {
        "markdown": str(md_file),
        "html": str(html_file),
        "sha256_file": str(out_path / "evidence_pack.sha256"),
    }
