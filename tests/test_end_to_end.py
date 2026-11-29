"""End-to-end integration test for pipeline and hashed evidence-pack export."""

from pathlib import Path

from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.reporting.evidence_pack import export_evidence_pack
from fin_investigator.store.db import ForensicStore
from fin_investigator.synthetic.generator import populate_synthetic_investigation


def test_end_to_end_pipeline_and_report(tmp_path: Path) -> None:
    store = ForensicStore(tmp_path / "e2e.duckdb")
    populate_synthetic_investigation(store, seed=42)
    res = run_full_analysis(store, rewiring_iterations=25, permutations=50, seed=42)

    alerts = res["alerts"]
    patterns_found = {a.pattern_code for a in alerts}
    expected_patterns = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "O", "R", "S"}
    assert expected_patterns.issubset(patterns_found)
    assert all(a.fdr_adjusted_p is not None for a in alerts if a.p_value is not None)

    for key in (
        "payroll_expense_findings",
        "financial_statement_scores",
        "aml_crypto_findings",
        "related_party_shell_findings",
        "tax_carousel_findings",
    ):
        assert key in res

    out = export_evidence_pack(store, out_dir=tmp_path / "reports")
    md_path = Path(out["markdown"])
    html_path = Path(out["html"])
    sha_path = Path(out["sha256_file"])
    assert md_path.exists()
    assert html_path.exists()
    assert sha_path.exists()

    md_content = md_path.read_text(encoding="utf-8")
    assert "Dataset & Forensic Table Summary" in md_content
    assert "Domain / Pattern-Grouped Alert Breakdown" in md_content
    for tbl in ("payroll_records", "expense_claims", "crypto_transactions", "tax_invoices", "financial_statements"):
        assert tbl in md_content

    html_content = html_path.read_text(encoding="utf-8")
    assert "Dataset &amp; Forensic Table Summary" in html_content
    assert "Domain / Pattern-Grouped Alert Breakdown" in html_content

    sha_content = sha_path.read_text(encoding="utf-8").strip()
    assert "evidence_pack.md" in sha_content
    assert "evidence_pack.html" in sha_content
    store.close()
