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

## Cross-Modal Temporal Hypergraph Forensics (CM-THF v1)

CM-THF v1 extends the bitemporal knowledge graph with multi-entity hypergraphs, cross-modal contradiction checking, point-process lead-lag excitation, and cooperative game-theoretic attribution:

| Component | Purpose | Module |
| :--- | :--- | :--- |
| **Temporal Hypergraph (`T_HYPER`)** | Detects multi-entity motifs (`SHARED_SSL_TEMPLATE`, `CO_AUTHORED_DOC`, `SYNC_INCORPORATION_BURST`, `SHARED_AGENT_CLUSTER`) with bipartite incidence centrality and permutation null p-values | `analytics/hypergraph.py` |
| **Cross-Modal Contradictions (`T_CONTRA`)** | Flags `REVENUE_SHIPPING_DIVERGENCE`, `CAPACITY_WORKFORCE_MISMATCH`, and `FOOTNOTE_RATIO_JUMP` across filings, tenders, and physical/workforce proxies | `analytics/cross_modal_contradiction.py` |
| **Hawkes Excitation (`T_HAWKES`)** | $O(N)$ bivariate exponential-kernel Hawkes MLE estimating directional `Media -> Market` branching ratio (`alpha_10`) vs circular-shift null | `analytics/hawkes_excitation.py` |
| **Shapley Attribution** | Exact (`k <= 8`) and Monte-Carlo (`k > 8`) Shapley attribution over hyperedges and contradictions, summing cleanly to `total_score - baseline` | `analytics/shapley.py` |
| **Gene Extractor & Live Feeds** | Sentence-level filing footnote diffing (`diff_filing_footnotes`), PDF/doc stylometric & metadata genes (`extract_document_genes`), `crt.sh` CT logs (`fetch_crtsh_certificates`), and Yahoo/CoinGecko series (`fetch_market_series`) | `connectors/gene_extractor.py`, `connectors/osint_live.py` |
| **Persistence, UI & Reporting** | DuckDB tables (`hyperedges`, `cross_modal_claims`, `contradiction_findings`, `market_series`), Streamlit **CM-THF Forensics** tab, and Evidence Pack **Section 7** | `store/db.py`, `ui/app.py`, `reporting/evidence_pack.py` |

### CM-THF v1 Real-World & Benchmark Validation Results

Three end-to-end tests were executed across a live Indian listed enterprise (`Infosys`), a sanctioned crypto protocol (`Tornado Cash`), and a multi-table municipal procurement & ledger CSV bundle:

| Metric / Table | Test 1: Infosys (`india` + `crt.sh`) | Test 2: Tornado Cash (`crypto`) | Test 3: Municipal Procurement CSVs |
| :--- | :---: | :---: | :---: |
| **Entities / Relationships** | 43 / 0 | 32 / 28 | 14 / 8 |
| **Financial / Ledger / Tenders** | 6 statements, 49 claims | 29 crypto TXs (\$29,065.78) | 30 money records, 24 ledger, 8 tenders |
| **Hyperedges (`crt.sh` / Registry)** | 5 (`SHARED_SSL_TEMPLATE`) | 0 | 3 (`SHARED_AGENT_CLUSTER`, `SYNC_INCORPORATION_BURST`) |
| **Total / FDR-Significant Alerts ($q \le 0.05$)** | 3 / **3** (`N`) | 2 / **1** (`N`; `A` at $q=1.00$) | 148 / **148** (`G`, `K`, `B`, `L`, `T_HYPER`, `J`, `F`, `S`) |

```mermaid
xychart-beta
    title "CM-THF v1 Test Comparison: Ingested Records vs. FDR Alerts"
    x-axis ["Infosys (India OSINT)", "Tornado Cash (Crypto)", "Municipal CSV (Procurement)"]
    y-axis "Count" 0 --> 160
    bar [43, 32, 14]
    bar [3, 1, 148]
```

#### Key Findings & Shapley Attribution
- **Test 1 — `Infosys` / `infosys.com` (Benign Enterprise Baseline + CT Logs):**
  - Pulled 5 GLEIF records, 1 SEC EDGAR lookup (6 financial statements, 49 `cross_modal_claims`), 10 GDELT mentions, and 4,308 `crt.sh` certificates.
  - Flagged 3 name-similarity watchlist hits (`Pattern N`, $q=0.0100$) for homonym entities (`Tauras Infosys Ltd`, `Om Infosys Pty Ltd`, `Websity Infosys Limited`), while `crt.sh` built 5 `SHARED_SSL_TEMPLATE` hyperedges ($k=2$, null $p=1.0000$) for legitimate cloud subdomains (`ppc-aws-prod-01.ad.infosys.com`, `ppc-az-prod-01`, `ppc-gcp-prod-01`, `ppc-elk-dev-01`, `evocpam-us`) with low Shapley risk (`0.221` each, 100% from their single SSL template).
- **Test 2 — `Tornado Cash` (Live Crypto Protocol & On-Chain Trace):**
  - `--profile auto --auto-trace-crypto` auto-routed to `crypto`, discovered 18 ETH/BTC wallets, and traced 2 primary ETH addresses across 29 on-chain transactions (\$29,065.78 across 16 addresses).
  - Confirmed a 100% corroborated OpenSanctions hit (`Pattern N`, $q=0.0200$) and identified `0xdcbeffbecce100cce9e4b153c4e15cb885643193` as a structural hub (`Pattern A`, degree=13, betweenness=0.168, removing node splits graph by +12 components).
- **Test 3 — Municipal Infrastructure Procurement & Ledger CSVs (Multi-Modal Fraud Cluster):**
  - **Hypergraph & Shapley (`T_HYPER`, $q=0.0121$):** Caught `SHARED_AGENT_CLUSTER` ($k=6$, $p=0.0050$) and `SYNC_INCORPORATION_BURST` ($k=4, 3$, $p=0.0050$) across 4 "competing" contractors incorporated within 3 days at `4500 Harbor Blvd, Wilmington, DE`. Exact Shapley attribution assigned `Vance Corporate Services LLC` and `Marcus Vance` **100.0%** risk from `SHARED_AGENT_CLUSTER`, while splitting the 4 contractors across shared agent (**37.8%–54.1%**) and synchronized incorporation bursts (**29.6%–45.9%**).
  - **Procurement, Ledger & Money Flows:** Caught **bid rotation** and **High Procurement Risk (`CRI=0.75`)** across all 8 tenders (`Pattern K`), **20 threshold-split invoices** just below the \$50,000 approval limit (`Pattern G`), **12 self-approved ledger entries** (`Pattern S`), **29.2% weekend postings** (`Pattern F`), a **4-entity circular kickback loop** (`Pattern J`), and bitemporal common control (`Pattern B`, `L`).

```mermaid
flowchart LR
    V["Vance Corporate Services & Marcus Vance (100% Shared-Agent Shapley)"] -->|Registered Agent & UBO| C1["Apex Civil (54.1% Agent / 45.9% Burst)"]
    V -->|Registered Agent & UBO| C2["Beacon Roadworks (37.8% Agent / 62.3% Bursts)"]
    V -->|Registered Agent & UBO| C3["Crestline Asphalt (37.8% Agent / 62.3% Bursts)"]
    V -->|Registered Agent & UBO| C4["Delta Builders (37.8% Agent / 62.3% Bursts)"]
    C1 -->|"$48.9k Kickback"| C2
    C2 -->|"$48.5k Kickback"| C3
    C3 -->|"$48.2k Kickback"| C4
    C4 -->|"$47.9k Round-Trip"| C1
```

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
