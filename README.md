# FinInvestigator — Financial Forensics & Pattern Investigation Platform

An open-source, hypothesis-testing financial forensics and network investigation platform built on a bitemporal DuckDB knowledge graph, stage-aware money ledger, and probabilistic entity resolution.

> **Methodological & Legal Guardrail:** Every detector outputs a structured *indicator* paired with a null-model baseline, evidence tier (`Documented`, `Corroborated`, `Circumstantial`, `Similarity`), and Benjamini-Hochberg FDR adjustment—never legal verdicts or proof of wrongdoing.

## Implemented Forensic Matrix (Patterns A–E & Domains F–S)

| Code | Domain / Pattern | Key Detectors & Methods | Module |
| :--- | :--- | :--- | :--- |
| **A** | **Intermediary Effect** | Betweenness centrality, Burt's structural-hole constraint, pass-through ratio, counterfactual removal, degree-preserving rewiring null model | `analytics/pattern_a_intermediary.py` |
| **B** | **Common Control & UBO** | Multiplicative UBO traversal (`>= 25%`), circular ownership, nominee-director flags, bitemporal overlap at transaction dates | `analytics/pattern_b_control.py` |
| **C** | **Stage-Aware Money Ledger** | Separates `pledged`, `budgeted`, `contracted_ceiling`, `committed`, `invoiced`, `paid`, `received`, `delivered_verified`; interval bounds | `analytics/pattern_c_ledger.py` |
| **D** | **Temporal Coordination** | Knowable-date adjustment, delta-windowed motif counting, circular time-shift permutation null model | `analytics/pattern_d_temporal.py` |
| **E** | **Trade & Procurement** | 3/4-way PO–Invoice–BOL–Receipt reconciliation, commodity unit-price quantile benchmarking | `analytics/pattern_e_trade.py` |
| **F** | **Ledger & Journal Forensics** | Benford's Law (1st, 2nd, 1st-2-digit with Nigrini MAD bands), period-end clustering, unusual preparers, rare pairs, round-number & weekend postings | `analytics/benford.py` |
| **G** | **Accounts Payable (AP)** | Fuzzy duplicate invoices, threshold-avoidance bunching, vendor-master overlap, invoice-number sequence gaps | `analytics/procurement_ap.py` |
| **H** | **Payroll & Expenses** | Ghost employees, shared payroll bank accounts, zero-attendance/leave, per-diem outliers, duplicate receipt pHashes | `analytics/payroll_expenses.py` |
| **I** | **Financial Statements** | Beneish 8-variable M-Score (`> -1.78`) and Altman Z-Score distress bands | `analytics/financial_statements.py` |
| **J** | **AML & Payment Flows** | Structuring below $10k, rapid pass-through velocity, fan-in/fan-out hubs, round-tripping cycles, taint propagation | `analytics/aml_crypto.py` |
| **K** | **Public Procurement CRI** | Single-bidding, non-open procedure, short ad windows, cost overruns, bidder-price screens, win-rotation, co-bidding networks | `analytics/procurement_ap.py` |
| **L** | **Related-Party Overlap** | Employee-to-vendor shared bank accounts, phones, addresses, or emails | `analytics/related_party_shell.py` |
| **M** | **Shell Entity Screening** | Dormant / zero-employee entities with high inflows, shared nominee directors | `analytics/related_party_shell.py` |
| **N** | **Sanctions & Adverse Media** | Fuzzy, NFKD transliteration & phonetic (Soundex/Metaphone) watchlist matching, adverse-media passage screening | `analytics/sanctions_media.py` |
| **O** | **Crypto UTXO Forensics** | Multi-input CIO clustering, sequential peel-chain layering, mixer/bridge tags | `analytics/aml_crypto.py` |
| **P** | **Document Forensics** | PDF metadata hash reuse/anomalies, duplicate invoice numbers across orders, cross-document arithmetic & date consistency | `analytics/pattern_e_trade.py` |
| **Q** | **NGO & Grant Traceability** | IATI commitment→disbursement→expenditure flows, grant-to-spend lag, overhead ratio vs peers, circular funding, A+B+C chain score | `analytics/ngo_grants.py` |
| **R** | **Tax & VAT Carousel** | Circular cross-border tax invoice chains, missing-trader flags, reported vs claimed VAT/GST mismatches | `analytics/tax_carousel.py` |
| **S** | **SoD & Audit Trail** | 3-way Segregation of Duties (creator/approver/payer) across ledger & expenses, access-log timeline anomalies | `analytics/benford.py` |

### Core Platform Infrastructure
- **Bitemporal Knowledge Graph & Chain of Custody (`store/db.py`, `store/ingest.py`)**: DuckDB persistence with `valid_from`/`valid_to`, `knowable_date`, SHA-256 source-document hashing, and append-only `audit_log`.
- **Probabilistic Entity Resolution (`resolution/entity_resolver.py`)**: `rapidfuzz` name similarity, exact registry/tax/bank matching, inverse-frequency weighted address matching, and reversible `same_as` edges with analyst review status.
- **Evidence-Pack Reporting (`reporting/evidence_pack.py`)**: Hashed Markdown and HTML reports with `.sha256` sidecars.
- **Interactive Workbench (`ui/app.py`)**: Streamlit UI for alert triage, network exploration, stage-aware ledger funnels, entity resolution review, and forensic lab charts.

## Quickstart (Local `uv`)

```bash
# 1. Install dependencies (locked)
uv sync --locked --extra dev

# 2. Run test suite
uv run pytest -v

# 3. Generate synthetic red-team demo & run full analysis
uv run fin-investigator generate-demo

# 4. Export hashed evidence pack
uv run fin-investigator export-report

# 5. Launch interactive Streamlit workbench
uv run fin-investigator ui
```

## Live OSINT & Crypto CLI Examples

```bash
# Search live public registries (GLEIF, USAspending, SEC EDGAR, GDELT)
uv run fin-investigator osint-search "Boeing" --sources gleif,usaspending,sec,gdelt --db data/boeing.duckdb

# Query public IATI aid/grant activities (uses Code for IATI by default, or IATI_API_KEY if set)
uv run fin-investigator osint-search "Red Cross" --sources iati --db data/iati.duckdb

# Trace a Bitcoin UTXO address via public Blockstream/mempool API and run full analysis
uv run fin-investigator crypto-trace 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa --db data/btc.duckdb

# Ingest a FollowTheMoney (.ijson) stream (e.g. OpenSanctions / OCCRP Aleph)
uv run fin-investigator ingest-ftm path/to/entities.ijson --db data/case.duckdb

# Run analysis & export SHA-256 hashed evidence pack
uv run fin-investigator analyze --db data/case.duckdb
uv run fin-investigator export-report --db data/case.duckdb --out-dir reports/case
```

## Docker Build & Run

```bash
# Build the multi-stage container image
docker build -t fin-investigator:latest .

# Run the Streamlit workbench on port 8501 with persistent data & reports volumes
docker run --rm -p 8501:8501 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/reports:/app/reports" \
  fin-investigator:latest

# Run CLI commands inside the container
docker run --rm fin-investigator:latest fin-investigator --help
docker run --rm -v "$(pwd)/data:/app/data" fin-investigator:latest \
  fin-investigator generate-demo --db /app/data/demo.duckdb
```
