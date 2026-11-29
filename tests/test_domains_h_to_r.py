"""Tests for Phase 2 forensic detectors: Domains H, I, J, L, M, O, and R."""

from datetime import date, datetime, timezone

from fin_investigator.analytics.aml_crypto import detect_aml_and_crypto_anomalies
from fin_investigator.analytics.payroll_expenses import detect_payroll_and_expense_anomalies
from fin_investigator.analytics.pipeline import run_full_analysis
from fin_investigator.analytics.related_party_shell import detect_related_party_and_shell_entities
from fin_investigator.analytics.tax_carousel import detect_tax_carousel_anomalies
from fin_investigator.models.schemas import (
    CryptoTransaction,
    Entity,
    EntityType,
    ExpenseClaim,
    FinancialStatement,
    MoneyRecord,
    MoneyStatus,
    PayrollRecord,
    ProcurementTender,
    Relationship,
    RelationshipType,
    TaxInvoice,
)
from fin_investigator.store.db import ForensicStore


def test_domain_h_payroll_and_expenses() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="ORG_ER", name="Civic Org", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="EMP_GHOST", name="Ghost Worker", entity_type=EntityType.EMPLOYEE, bank_account="BA_1"),
            Entity(entity_id="EMP_A", name="Alice Peer", entity_type=EntityType.EMPLOYEE, bank_account="BA_SHARED"),
            Entity(entity_id="EMP_B", name="Bob Peer", entity_type=EntityType.EMPLOYEE, bank_account="BA_SHARED"),
            Entity(entity_id="EMP_C", name="Carol Peer", entity_type=EntityType.EMPLOYEE, bank_account="BA_C"),
            Entity(entity_id="EMP_D", name="Dave Peer", entity_type=EntityType.EMPLOYEE, bank_account="BA_D"),
            Entity(entity_id="EMP_E", name="Eve Peer", entity_type=EntityType.EMPLOYEE, bank_account="BA_E"),
        ]
    )
    store.add_payroll_records(
        [
            PayrollRecord(
                record_id="PR_1",
                employee_entity_id="EMP_GHOST",
                employer_entity_id="ORG_ER",
                role="consultant",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=4500.0,
                bank_account="BA_1",
                hr_status="terminated",
                leave_days_taken=0,
                attendance_days=0,
            ),
            PayrollRecord(
                record_id="PR_2",
                employee_entity_id="EMP_A",
                employer_entity_id="ORG_ER",
                role="analyst",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=3500.0,
                bank_account="BA_SHARED",
                hr_status="active",
                leave_days_taken=1,
                attendance_days=20,
            ),
            PayrollRecord(
                record_id="PR_3",
                employee_entity_id="EMP_B",
                employer_entity_id="ORG_ER",
                role="analyst",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=3600.0,
                bank_account="BA_SHARED",
                hr_status="active",
                leave_days_taken=2,
                attendance_days=19,
            ),
            PayrollRecord(
                record_id="PR_4",
                employee_entity_id="EMP_C",
                employer_entity_id="ORG_ER",
                role="analyst",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=3400.0,
                bank_account="BA_C",
                hr_status="active",
                leave_days_taken=1,
                attendance_days=21,
            ),
            PayrollRecord(
                record_id="PR_5",
                employee_entity_id="EMP_D",
                employer_entity_id="ORG_ER",
                role="analyst",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=3450.0,
                bank_account="BA_D",
                hr_status="active",
                leave_days_taken=1,
                attendance_days=20,
            ),
            PayrollRecord(
                record_id="PR_6",
                employee_entity_id="EMP_E",
                employer_entity_id="ORG_ER",
                role="analyst",
                pay_period="2026-01",
                pay_date=date(2026, 1, 31),
                gross_pay_usd=3550.0,
                bank_account="BA_E",
                hr_status="active",
                leave_days_taken=1,
                attendance_days=20,
            ),
        ]
    )
    store.add_expense_claims(
        [
            ExpenseClaim(
                claim_id="EXP_1",
                employee_entity_id="EMP_A",
                employer_entity_id="ORG_ER",
                category="per_diem",
                amount_usd=120.0,
                claim_date=date(2026, 1, 10),
                receipt_phash="DUP_PHASH_999",
            ),
            ExpenseClaim(
                claim_id="EXP_2",
                employee_entity_id="EMP_B",
                employer_entity_id="ORG_ER",
                category="per_diem",
                amount_usd=130.0,
                claim_date=date(2026, 1, 11),
                receipt_phash="DUP_PHASH_999",
            ),
            ExpenseClaim(
                claim_id="EXP_3",
                employee_entity_id="EMP_C",
                employer_entity_id="ORG_ER",
                category="per_diem",
                amount_usd=115.0,
                claim_date=date(2026, 1, 12),
                receipt_phash="PH_3",
            ),
            ExpenseClaim(
                claim_id="EXP_4",
                employee_entity_id="EMP_D",
                employer_entity_id="ORG_ER",
                category="per_diem",
                amount_usd=125.0,
                claim_date=date(2026, 1, 13),
                receipt_phash="PH_4",
            ),
            ExpenseClaim(
                claim_id="EXP_5",
                employee_entity_id="EMP_E",
                employer_entity_id="ORG_ER",
                category="per_diem",
                amount_usd=2800.0,
                claim_date=date(2026, 1, 14),
                receipt_phash="PH_5",
            ),
        ]
    )

    alerts, findings_df = detect_payroll_and_expense_anomalies(
        store.get_df("entities"),
        store.get_df("payroll_records"),
        store.get_df("expense_claims"),
    )
    assert len(alerts) >= 4
    assert all(a.pattern_code == "H" for a in alerts)
    ftypes = set(findings_df["finding_type"].tolist())
    assert "ghost_employee_status" in ftypes
    assert "shared_payroll_bank_account" in ftypes
    assert "duplicate_receipt_phash" in ftypes
    store.close()


def test_domains_j_and_o_aml_and_crypto() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(entity_id="A1", name="Smurf Sender", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="A2", name="PassThrough Hub", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="A3", name="Exit Node", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="W1", name="bc1q_w1", entity_type=EntityType.CRYPTO_WALLET),
            Entity(entity_id="W2", name="bc1q_w2", entity_type=EntityType.CRYPTO_WALLET),
            Entity(entity_id="W3", name="bc1q_w3", entity_type=EntityType.CRYPTO_WALLET),
            Entity(entity_id="W4", name="bc1q_w4", entity_type=EntityType.CRYPTO_WALLET),
        ]
    )
    store.add_money_records(
        [
            MoneyRecord(
                record_id="SM_1",
                flow_group_id="FG_SM",
                source_entity_id="A1",
                target_entity_id="A2",
                status=MoneyStatus.PAID,
                amount=9500.0,
                amount_usd=9500.0,
                event_date=date(2026, 2, 1),
            ),
            MoneyRecord(
                record_id="SM_2",
                flow_group_id="FG_SM",
                source_entity_id="A1",
                target_entity_id="A2",
                status=MoneyStatus.PAID,
                amount=9600.0,
                amount_usd=9600.0,
                event_date=date(2026, 2, 2),
            ),
            MoneyRecord(
                record_id="SM_3",
                flow_group_id="FG_SM",
                source_entity_id="A1",
                target_entity_id="A2",
                status=MoneyStatus.PAID,
                amount=9700.0,
                amount_usd=9700.0,
                event_date=date(2026, 2, 3),
            ),
            MoneyRecord(
                record_id="PT_1",
                flow_group_id="FG_PT",
                source_entity_id="A2",
                target_entity_id="A3",
                status=MoneyStatus.PAID,
                amount=28000.0,
                amount_usd=28000.0,
                event_date=date(2026, 2, 4),
            ),
            MoneyRecord(
                record_id="CYC_1",
                flow_group_id="FG_CYC",
                source_entity_id="A3",
                target_entity_id="A1",
                status=MoneyStatus.PAID,
                amount=27500.0,
                amount_usd=27500.0,
                event_date=date(2026, 2, 5),
            ),
        ]
    )
    store.add_crypto_transactions(
        [
            CryptoTransaction(
                tx_hash="ctx_1",
                chain="BTC",
                block_timestamp=datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc),
                input_addresses=["bc1q_w1", "bc1q_w2"],
                output_addresses=["bc1q_w3", "bc1q_w4"],
                output_amounts_usd=[45000.0, 5000.0],
                total_value_usd=50000.0,
                fee_usd=10.0,
                tx_tag="peel",
            ),
            CryptoTransaction(
                tx_hash="ctx_2",
                chain="BTC",
                block_timestamp=datetime(2026, 2, 1, 11, 0, tzinfo=timezone.utc),
                input_addresses=["bc1q_w3"],
                output_addresses=["bc1q_w4"],
                output_amounts_usd=[44000.0],
                total_value_usd=44000.0,
                fee_usd=15.0,
                tx_tag="mixer",
            ),
        ]
    )

    alerts, findings_df = detect_aml_and_crypto_anomalies(
        store.get_df("entities"),
        store.get_df("money_records"),
        store.get_df("crypto_transactions"),
    )
    patterns = {a.pattern_code for a in alerts}
    assert "J" in patterns
    assert "O" in patterns
    assert not findings_df.empty
    store.close()


def test_domains_l_and_m_related_party_and_shell() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(
                entity_id="EMP_INSIDER",
                name="Insider Employee",
                entity_type=EntityType.EMPLOYEE,
                email="insider@shared-domain.test",
                bank_account="BA_SHARED_LV",
                valid_from=date(2025, 1, 10),
            ),
            Entity(
                entity_id="VEND_SHELL",
                name="Dormant Shell Co",
                entity_type=EntityType.ORGANIZATION,
                email="insider@shared-domain.test",
                bank_account="BA_SHARED_LV",
                is_dormant=True,
                employee_count=0,
            ),
        ]
    )
    store.add_procurement_tenders(
        [
            ProcurementTender(
                tender_id="TND_L1",
                buyer_entity_id="ORG_GOV",
                winner_entity_id="VEND_SHELL",
                sector="IT",
                procedure_type="open",
                num_bidders=1,
                advertisement_days=30,
                initial_value_usd=250000.0,
                final_value_usd=250000.0,
                award_date=date(2026, 1, 15),
            )
        ]
    )
    store.add_money_records(
        [
            MoneyRecord(
                record_id="MR_SH_1",
                flow_group_id="FG_SH",
                source_entity_id="ORG_GOV",
                target_entity_id="VEND_SHELL",
                status=MoneyStatus.PAID,
                amount=250000.0,
                amount_usd=250000.0,
                event_date=date(2026, 2, 1),
            )
        ]
    )

    alerts, findings_df = detect_related_party_and_shell_entities(
        store.get_df("entities"),
        store.get_df("relationships"),
        store.get_df("money_records"),
        store.get_df("procurement_tenders"),
        store.get_df("payroll_records"),
    )
    patterns = {a.pattern_code for a in alerts}
    assert "L" in patterns
    assert "M" in patterns
    assert not findings_df.empty
    store.close()


def test_domain_r_tax_carousel_and_mismatch() -> None:
    store = ForensicStore(":memory:")
    store.add_entities(
        [
            Entity(
                entity_id="TX_A",
                name="Missing Trader A",
                entity_type=EntityType.ORGANIZATION,
                valid_from=date(2026, 1, 1),
            ),
            Entity(entity_id="TX_B", name="Buffer Co B", entity_type=EntityType.ORGANIZATION),
            Entity(entity_id="TX_C", name="Broker Co C", entity_type=EntityType.ORGANIZATION),
        ]
    )
    store.add_tax_invoices(
        [
            TaxInvoice(
                invoice_id="INV_1",
                seller_entity_id="TX_A",
                buyer_entity_id="TX_B",
                invoice_date=date(2026, 2, 1),
                commodity_code="8517",
                net_amount_usd=100000.0,
                supplier_reported_tax_usd=0.0,
                buyer_claimed_tax_usd=20000.0,
                is_cross_border=True,
            ),
            TaxInvoice(
                invoice_id="INV_2",
                seller_entity_id="TX_B",
                buyer_entity_id="TX_C",
                invoice_date=date(2026, 2, 2),
                commodity_code="8517",
                net_amount_usd=102000.0,
                supplier_reported_tax_usd=20400.0,
                buyer_claimed_tax_usd=20400.0,
                is_cross_border=False,
            ),
            TaxInvoice(
                invoice_id="INV_3",
                seller_entity_id="TX_C",
                buyer_entity_id="TX_A",
                invoice_date=date(2026, 2, 3),
                commodity_code="8517",
                net_amount_usd=105000.0,
                supplier_reported_tax_usd=21000.0,
                buyer_claimed_tax_usd=21000.0,
                is_cross_border=True,
            ),
        ]
    )

    alerts, findings_df = detect_tax_carousel_anomalies(
        store.get_df("entities"),
        store.get_df("tax_invoices"),
    )
    assert len(alerts) >= 2
    assert all(a.pattern_code == "R" for a in alerts)
    hyps = {a.hypothesis_id for a in alerts}
    assert "H_TAX_MISMATCH" in hyps
    assert "H_TAX_CAROUSEL" in hyps
    assert not findings_df.empty
    store.close()


def test_domain_i_pipeline_persisted_financial_statements() -> None:
    store = ForensicStore(":memory:")
    store.add_entities([Entity(entity_id="ENT_FIN", name="Manipulator Corp", entity_type=EntityType.ORGANIZATION)])
    store.add_financial_statements(
        [
            FinancialStatement(
                statement_id="FS_2024",
                entity_id="ENT_FIN",
                fiscal_year=2024,
                sales=800_000.0,
                cogs=480_000.0,
                sga=160_000.0,
                depreciation=50_000.0,
                net_income=100_000.0,
                cfo=110_000.0,
                receivables=150_000.0,
                current_assets=500_000.0,
                ppe=400_000.0,
                total_assets=1_200_000.0,
                total_debt=400_000.0,
                total_liabilities=500_000.0,
                working_capital=200_000.0,
                retained_earnings=250_000.0,
                ebit=150_000.0,
                market_cap=800_000.0,
            ),
            FinancialStatement(
                statement_id="FS_2025",
                entity_id="ENT_FIN",
                fiscal_year=2025,
                sales=1_000_000.0,
                cogs=600_000.0,
                sga=200_000.0,
                depreciation=50_000.0,
                net_income=250_000.0,
                cfo=20_000.0,
                receivables=400_000.0,
                current_assets=600_000.0,
                ppe=400_000.0,
                total_assets=1_500_000.0,
                total_debt=600_000.0,
                total_liabilities=700_000.0,
                working_capital=250_000.0,
                retained_earnings=350_000.0,
                ebit=270_000.0,
                market_cap=900_000.0,
            ),
        ]
    )

    res = run_full_analysis(store, rewiring_iterations=10, permutations=20, seed=42)
    i_alerts = [a for a in res["alerts"] if a.pattern_code == "I"]
    assert len(i_alerts) == 1
    assert i_alerts[0].fdr_adjusted_p is not None
    assert not res["financial_statement_scores"].empty
    store.close()
