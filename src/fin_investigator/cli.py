"""Typer CLI for FinInvestigator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.config import DEFAULT_DB_PATH
from fin_investigator.connectors.osint_live import run_osint_enrichment
from fin_investigator.connectors.universal_ingest import ingest_ftm_ijson
from fin_investigator.reporting.evidence_pack import export_evidence_pack
from fin_investigator.store.db import ForensicStore
from fin_investigator.store.ingest import ingest_csv_file
from fin_investigator.synthetic.generator import populate_synthetic_investigation

app = typer.Typer(help="FinInvestigator — Universal financial OSINT & forensics platform.")
console = Console()


@app.command()
def osint_search(
    query: str = typer.Argument(..., help="Entity, company, contractor name, or crypto address to investigate."),
    sources: str | None = typer.Option(
        None,
        help="Comma-separated OSINT sources: gleif,usaspending,sec,gdelt,iati,crypto,opensanctions,crtsh,market (omit to auto-route by profile)",
    ),
    profile: str = typer.Option(
        "auto",
        help="Case profile: auto, crypto, accounting, aid, india, corporate",
    ),
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    analyze_after: bool = typer.Option(True, help="Run full forensic analysis after acquisition."),
    auto_trace_crypto: bool = typer.Option(
        False, help="Automatically trace discovered BTC wallet addresses on-chain."
    ),
) -> None:
    """Acquire live public OSINT records (GLEIF, USAspending, SEC EDGAR, GDELT, IATI, Crypto, OpenSanctions, crt.sh, Market) for any target."""
    store = ForensicStore(db)
    try:
        src_list = [s.strip().lower() for s in sources.split(",") if s.strip()] if sources else None
        summary = run_osint_enrichment(
            store, query=query, sources=src_list, auto_trace_crypto=auto_trace_crypto, profile=profile
        )
        resolved_profile = summary.get("profile") or summary.get("resolved_profile")
        if resolved_profile:
            console.print(f"[cyan]Resolved Case Profile:[/cyan] {resolved_profile}")
        console.print(f"[green]OSINT Acquisition Summary:[/green] {summary['sources']}")
        if summary.get("discovered_crypto_addresses"):
            console.print(
                f"[cyan]Discovered Crypto Wallets:[/cyan] {summary['discovered_crypto_addresses']}"
            )
        if summary.get("auto_traced_addresses"):
            console.print(
                f"[cyan]Auto-Traced BTC Addresses:[/cyan] {summary['auto_traced_addresses']}"
            )
        if summary["errors"]:
            console.print(f"[yellow]Connector warnings:[/yellow] {summary['errors']}")
        if analyze_after:
            res = run_full_analysis(store)
            _print_store_summary(store)
            _print_alerts(res["alerts"])
    finally:
        store.close()


@app.command()
def crypto_trace(
    address: str = typer.Argument(..., help="Cryptocurrency wallet address to trace (e.g. BTC address)."),
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    analyze_after: bool = typer.Option(True, help="Run full forensic analysis after tracing."),
) -> None:
    """Trace UTXO transactions for a cryptocurrency address via public Blockstream/mempool API."""
    store = ForensicStore(db)
    try:
        summary = run_osint_enrichment(store, query=address, sources=["crypto"])
        console.print(f"[green]Crypto Trace Summary:[/green] {summary['sources']}")
        if summary["errors"]:
            console.print(f"[yellow]Connector warnings:[/yellow] {summary['errors']}")
        if analyze_after:
            res = run_full_analysis(store)
            _print_store_summary(store)
            _print_alerts(res["alerts"])
    finally:
        store.close()


@app.command()
def crtsh_scan(
    domain_or_org: str = typer.Argument(..., help="Domain or organization name to scan via crt.sh Certificate Transparency logs."),
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    analyze_after: bool = typer.Option(True, help="Run full forensic analysis after scanning."),
) -> None:
    """Scan Certificate Transparency (crt.sh) logs for shared SSL/TLS infrastructure."""
    store = ForensicStore(db)
    try:
        summary = run_osint_enrichment(store, query=domain_or_org, sources=["crtsh"])
        console.print(f"[green]crt.sh Scan Summary:[/green] {summary['sources']}")
        if summary["errors"]:
            console.print(f"[yellow]Connector warnings:[/yellow] {summary['errors']}")
        if analyze_after:
            res = run_full_analysis(store)
            _print_store_summary(store)
            _print_alerts(res["alerts"])
    finally:
        store.close()


@app.command()
def ingest_ftm(
    ijson_path: Path = typer.Argument(..., help="Path to FollowTheMoney (.ijson) file."),
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
) -> None:
    """Ingest a FollowTheMoney (.ijson) stream from OCCRP Aleph, OpenSanctions, or Zavod."""
    store = ForensicStore(db)
    try:
        counts = ingest_ftm_ijson(store, ijson_path)
        console.print(f"[green]Ingested FtM stream:[/green] {counts}")
    finally:
        store.close()


@app.command()
def generate_demo(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Populate database with synthetic red-team benchmark dataset and run analysis."""
    store = ForensicStore(db)
    try:
        counts = populate_synthetic_investigation(store, seed=seed)
        console.print(f"[green]Populated synthetic dataset:[/green] {counts}")
        res = run_full_analysis(store, seed=seed)
        _print_store_summary(store)
        _print_alerts(res["alerts"])
    finally:
        store.close()


@app.command()
def ingest(
    csv_path: Path = typer.Argument(..., help="Path to CSV file."),
    kind: str = typer.Option(..., help="Record kind: entities, relationships, or money_records."),
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    source_id: str | None = typer.Option(None, help="Optional source ID."),
) -> None:
    """Ingest a canonical CSV file with SHA-256 chain-of-custody hashing."""
    store = ForensicStore(db)
    try:
        n = ingest_csv_file(store, csv_path, record_kind=kind, source_id=source_id)
        console.print(f"[green]Ingested {n} {kind} records from {csv_path}[/green]")
    finally:
        store.close()


@app.command()
def analyze(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Run Entity Resolution, Patterns A-E, Domains F-S, and BH FDR control."""
    store = ForensicStore(db)
    try:
        res = run_full_analysis(store, seed=seed)
        _print_store_summary(store)
        _print_alerts(res["alerts"])
    finally:
        store.close()


@app.command()
def export_report(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
    out_dir: Path = typer.Option(Path("reports"), help="Output directory for evidence pack."),
) -> None:
    """Export hashed Markdown and HTML evidence packs."""
    store = ForensicStore(db)
    try:
        paths = export_evidence_pack(store, out_dir=out_dir)
        console.print(f"[green]Exported evidence pack:[/green] {paths}")
    finally:
        store.close()


@app.command()
def ui(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="DuckDB database path."),
) -> None:
    """Launch the universal Streamlit investigation workbench."""
    app_file = Path(__file__).parent / "ui" / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_file), "--", "--db", str(db)],
        check=False,
    )


def _print_store_summary(store: ForensicStore) -> None:
    tables = [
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
    summary_table = Table(title="Forensic Store Summary")
    summary_table.add_column("Table", style="cyan")
    summary_table.add_column("Count", justify="right", style="green")
    for tbl in tables:
        summary_table.add_row(tbl, str(len(store.get_df(tbl))))
    console.print(summary_table)


def _print_alerts(alerts: list) -> None:
    table = Table(title=f"FDR-Controlled Forensic Indicators ({len(alerts)})")
    table.add_column("Pattern", style="cyan")
    table.add_column("Tier", style="magenta")
    table.add_column("Score", justify="right")
    table.add_column("FDR q", justify="right")
    table.add_column("Title")
    for a in alerts:
        q_str = f"{a.fdr_adjusted_p:.4f}" if a.fdr_adjusted_p is not None else "n/a"
        table.add_row(a.pattern_code, a.evidence_tier.value, f"{a.score:.2f}", q_str, a.title)
    console.print(table)


if __name__ == "__main__":
    app()
