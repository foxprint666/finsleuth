"""DuckDB-backed bitemporal knowledge graph, money ledger, and append-only audit store."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from fin_investigator.models.schemas import (
    Alert,
    AuditEvent,
    ContradictionFinding,
    CrossModalClaim,
    CryptoTransaction,
    Entity,
    ExpenseClaim,
    FinancialStatement,
    Hyperedge,
    Hypothesis,
    LedgerEntry,
    MarketTickOrSeries,
    MediaMention,
    MoneyRecord,
    PayrollRecord,
    ProcurementTender,
    Relationship,
    ReviewStatus,
    SameAsEdge,
    SourceDocument,
    TaxInvoice,
    TradeDocument,
    WatchlistHit,
)


def _iso(val: date | datetime | None) -> str | None:
    if val is None:
        return None
    return val.isoformat()


class ForensicStore:
    """Persistent DuckDB store with bitemporal tables and append-only audit log."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS source_documents (
                source_id VARCHAR PRIMARY KEY,
                title VARCHAR NOT NULL,
                source_type VARCHAR,
                sha256 VARCHAR NOT NULL,
                retrieved_at VARCHAR NOT NULL,
                reporting_lag_days INTEGER DEFAULT 0,
                uri VARCHAR,
                license_note VARCHAR
            );
            CREATE TABLE IF NOT EXISTS entities (
                entity_id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                entity_type VARCHAR NOT NULL,
                jurisdiction VARCHAR,
                registration_number VARCHAR,
                tax_id VARCHAR,
                address VARCHAR,
                phone VARCHAR,
                email VARCHAR,
                bank_account VARCHAR,
                incorporation_date VARCHAR,
                is_dormant BOOLEAN DEFAULT FALSE,
                employee_count INTEGER,
                expected_intermediary BOOLEAN DEFAULT FALSE,
                source_id VARCHAR NOT NULL,
                evidence_tier VARCHAR NOT NULL,
                valid_from VARCHAR,
                valid_to VARCHAR,
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS relationships (
                rel_id VARCHAR PRIMARY KEY,
                source_entity_id VARCHAR NOT NULL,
                target_entity_id VARCHAR NOT NULL,
                rel_type VARCHAR NOT NULL,
                ownership_pct DOUBLE,
                role VARCHAR,
                amount_usd DOUBLE,
                event_date VARCHAR,
                reporting_date VARCHAR,
                knowable_date VARCHAR,
                valid_from VARCHAR,
                valid_to VARCHAR,
                recorded_at VARCHAR NOT NULL,
                source_id VARCHAR NOT NULL,
                evidence_tier VARCHAR NOT NULL,
                notes VARCHAR
            );
            CREATE TABLE IF NOT EXISTS money_records (
                record_id VARCHAR PRIMARY KEY,
                flow_group_id VARCHAR,
                source_entity_id VARCHAR NOT NULL,
                target_entity_id VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                amount DOUBLE NOT NULL,
                currency VARCHAR NOT NULL,
                amount_usd DOUBLE NOT NULL,
                event_date VARCHAR NOT NULL,
                reporting_date VARCHAR,
                knowable_date VARCHAR,
                purpose VARCHAR,
                overlaps_with VARCHAR,
                source_id VARCHAR NOT NULL,
                evidence_tier VARCHAR NOT NULL,
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS same_as_edges (
                edge_id VARCHAR PRIMARY KEY,
                entity_id_a VARCHAR NOT NULL,
                entity_id_b VARCHAR NOT NULL,
                match_score DOUBLE NOT NULL,
                match_reasons VARCHAR NOT NULL,
                review_status VARCHAR NOT NULL,
                reviewed_by VARCHAR,
                reviewed_at VARCHAR,
                created_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hypotheses (
                hypothesis_id VARCHAR PRIMARY KEY,
                pattern_code VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                description VARCHAR NOT NULL,
                null_hypothesis VARCHAR NOT NULL,
                registered_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id VARCHAR PRIMARY KEY,
                pattern_code VARCHAR NOT NULL,
                hypothesis_id VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                summary VARCHAR NOT NULL,
                entity_ids VARCHAR NOT NULL,
                evidence_tier VARCHAR NOT NULL,
                source_ids VARCHAR NOT NULL,
                score DOUBLE NOT NULL,
                p_value DOUBLE,
                fdr_adjusted_p DOUBLE,
                null_model_json VARCHAR,
                counterfactual_edges VARCHAR NOT NULL,
                legal_relevance VARCHAR,
                caveats VARCHAR NOT NULL,
                review_status VARCHAR NOT NULL,
                created_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trade_documents (
                doc_id VARCHAR PRIMARY KEY,
                order_id VARCHAR NOT NULL,
                doc_type VARCHAR NOT NULL,
                buyer_entity_id VARCHAR NOT NULL,
                supplier_entity_id VARCHAR NOT NULL,
                commodity_code VARCHAR NOT NULL,
                description VARCHAR NOT NULL,
                quantity DOUBLE NOT NULL,
                unit_price_usd DOUBLE NOT NULL,
                total_value_usd DOUBLE NOT NULL,
                weight_kg DOUBLE,
                origin_port VARCHAR,
                destination_port VARCHAR,
                doc_date VARCHAR NOT NULL,
                source_id VARCHAR NOT NULL,
                pdf_metadata_hash VARCHAR
            );
            CREATE TABLE IF NOT EXISTS procurement_tenders (
                tender_id VARCHAR PRIMARY KEY,
                buyer_entity_id VARCHAR NOT NULL,
                winner_entity_id VARCHAR NOT NULL,
                sector VARCHAR NOT NULL,
                procedure_type VARCHAR NOT NULL,
                num_bidders INTEGER NOT NULL,
                advertisement_days INTEGER NOT NULL,
                initial_value_usd DOUBLE NOT NULL,
                final_value_usd DOUBLE NOT NULL,
                award_date VARCHAR NOT NULL,
                bidder_prices_json VARCHAR NOT NULL,
                bidder_entity_ids_json VARCHAR NOT NULL DEFAULT '[]',
                source_id VARCHAR NOT NULL
            );
            ALTER TABLE procurement_tenders ADD COLUMN IF NOT EXISTS bidder_entity_ids_json VARCHAR DEFAULT '[]';
            CREATE TABLE IF NOT EXISTS ledger_entries (
                entry_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR NOT NULL,
                account_code VARCHAR NOT NULL,
                counterparty_id VARCHAR,
                amount_usd DOUBLE NOT NULL,
                posting_date VARCHAR NOT NULL,
                preparer_id VARCHAR NOT NULL,
                approver_id VARCHAR,
                invoice_number VARCHAR,
                approval_limit_usd DOUBLE,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS payroll_records (
                record_id VARCHAR PRIMARY KEY,
                employee_entity_id VARCHAR NOT NULL,
                employer_entity_id VARCHAR NOT NULL,
                role VARCHAR NOT NULL,
                department VARCHAR,
                pay_period VARCHAR NOT NULL,
                pay_date VARCHAR NOT NULL,
                gross_pay_usd DOUBLE NOT NULL,
                bank_account VARCHAR,
                hr_status VARCHAR NOT NULL,
                leave_days_taken INTEGER DEFAULT 0,
                attendance_days INTEGER DEFAULT 20,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS expense_claims (
                claim_id VARCHAR PRIMARY KEY,
                employee_entity_id VARCHAR NOT NULL,
                employer_entity_id VARCHAR NOT NULL,
                category VARCHAR NOT NULL,
                amount_usd DOUBLE NOT NULL,
                claim_date VARCHAR NOT NULL,
                merchant VARCHAR,
                receipt_phash VARCHAR,
                approver_id VARCHAR,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS crypto_transactions (
                tx_hash VARCHAR PRIMARY KEY,
                chain VARCHAR NOT NULL,
                block_timestamp VARCHAR NOT NULL,
                input_addresses_json VARCHAR NOT NULL,
                output_addresses_json VARCHAR NOT NULL,
                output_amounts_json VARCHAR NOT NULL,
                total_value_usd DOUBLE NOT NULL,
                fee_usd DOUBLE DEFAULT 0.0,
                tx_tag VARCHAR,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tax_invoices (
                invoice_id VARCHAR PRIMARY KEY,
                seller_entity_id VARCHAR NOT NULL,
                buyer_entity_id VARCHAR NOT NULL,
                invoice_date VARCHAR NOT NULL,
                commodity_code VARCHAR NOT NULL,
                net_amount_usd DOUBLE NOT NULL,
                supplier_reported_tax_usd DOUBLE NOT NULL,
                buyer_claimed_tax_usd DOUBLE NOT NULL,
                is_cross_border BOOLEAN DEFAULT FALSE,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS financial_statements (
                statement_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR NOT NULL,
                fiscal_year INTEGER NOT NULL,
                sales DOUBLE NOT NULL,
                cogs DOUBLE NOT NULL,
                sga DOUBLE NOT NULL,
                depreciation DOUBLE NOT NULL,
                net_income DOUBLE NOT NULL,
                cfo DOUBLE NOT NULL,
                receivables DOUBLE NOT NULL,
                current_assets DOUBLE NOT NULL,
                ppe DOUBLE NOT NULL,
                total_assets DOUBLE NOT NULL,
                total_debt DOUBLE NOT NULL,
                total_liabilities DOUBLE DEFAULT 0.0,
                working_capital DOUBLE DEFAULT 0.0,
                retained_earnings DOUBLE DEFAULT 0.0,
                ebit DOUBLE DEFAULT 0.0,
                market_cap DOUBLE DEFAULT 0.0,
                source_id VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                event_id VARCHAR PRIMARY KEY,
                actor VARCHAR NOT NULL,
                action VARCHAR NOT NULL,
                target_type VARCHAR NOT NULL,
                target_id VARCHAR NOT NULL,
                details_json VARCHAR NOT NULL,
                created_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS media_mentions (
                mention_id VARCHAR PRIMARY KEY,
                query VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                url VARCHAR,
                domain VARCHAR,
                seendate VARCHAR,
                language VARCHAR,
                source_country VARCHAR,
                content VARCHAR DEFAULT '',
                source_id VARCHAR NOT NULL,
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS watchlist_hits (
                hit_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR,
                query_name VARCHAR NOT NULL,
                matched_id VARCHAR,
                matched_name VARCHAR NOT NULL,
                schema_type VARCHAR,
                score DOUBLE NOT NULL,
                is_match BOOLEAN DEFAULT TRUE,
                datasets_json VARCHAR NOT NULL DEFAULT '[]',
                topics_json VARCHAR NOT NULL DEFAULT '[]',
                list_name VARCHAR NOT NULL DEFAULT 'OpenSanctions',
                reason VARCHAR NOT NULL DEFAULT 'Sanctions/PEP/Adverse match',
                source_id VARCHAR NOT NULL DEFAULT 'manual',
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hyperedges (
                hyperedge_id VARCHAR PRIMARY KEY,
                motif_type VARCHAR NOT NULL,
                member_entity_ids_json VARCHAR NOT NULL DEFAULT '[]',
                shared_attribute_key VARCHAR NOT NULL,
                window_start VARCHAR,
                window_end VARCHAR,
                order_k INTEGER NOT NULL,
                null_p_value DOUBLE DEFAULT 1.0,
                source_doc_id VARCHAR NOT NULL DEFAULT 'manual',
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cross_modal_claims (
                claim_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR NOT NULL,
                modality VARCHAR NOT NULL,
                claim_metric VARCHAR NOT NULL,
                claim_value DOUBLE,
                period_start VARCHAR,
                period_end VARCHAR,
                text_excerpt VARCHAR DEFAULT '',
                source_doc_id VARCHAR NOT NULL DEFAULT 'manual',
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS contradiction_findings (
                finding_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR NOT NULL,
                claim_a_id VARCHAR NOT NULL,
                claim_b_id VARCHAR NOT NULL,
                contradiction_type VARCHAR NOT NULL,
                divergence_score DOUBLE NOT NULL,
                p_value DOUBLE DEFAULT 1.0,
                explanation VARCHAR NOT NULL,
                recorded_at VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS market_series (
                series_id VARCHAR PRIMARY KEY,
                entity_id VARCHAR NOT NULL,
                ticker_or_symbol VARCHAR NOT NULL,
                timestamp VARCHAR NOT NULL,
                price DOUBLE NOT NULL,
                volume DOUBLE DEFAULT 0.0,
                source_doc_id VARCHAR NOT NULL DEFAULT 'manual'
            );
        """)

    def log_audit(
        self,
        action: str,
        target_type: str,
        target_id: str,
        details: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> None:
        ev = AuditEvent(
            actor=actor,
            action=action,
            target_type=target_type,
            target_id=target_id,
            details=details or {},
        )
        self.conn.execute(
            "INSERT INTO audit_log VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ev.event_id,
                ev.actor,
                ev.action,
                ev.target_type,
                ev.target_id,
                json.dumps(ev.details),
                ev.created_at.isoformat(),
            ],
        )

    def add_source_documents(self, docs: list[SourceDocument]) -> None:
        for d in docs:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO source_documents
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    d.source_id,
                    d.title,
                    d.source_type,
                    d.sha256,
                    d.retrieved_at.isoformat(),
                    d.reporting_lag_days,
                    d.uri,
                    d.license_note,
                ],
            )
            self.log_audit("register_source", "source_document", d.source_id, {"sha256": d.sha256})

    def add_entities(self, entities: list[Entity]) -> None:
        rows = [
            (
                e.entity_id,
                e.name,
                e.entity_type.value,
                e.jurisdiction,
                e.registration_number,
                e.tax_id,
                e.address,
                e.phone,
                e.email,
                e.bank_account,
                _iso(e.incorporation_date),
                e.is_dormant,
                e.employee_count,
                e.expected_intermediary,
                e.source_id,
                e.evidence_tier.value,
                _iso(e.valid_from),
                _iso(e.valid_to),
                e.recorded_at.isoformat(),
            )
            for e in entities
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO entities VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_relationships(self, rels: list[Relationship]) -> None:
        rows = [
            (
                r.rel_id,
                r.source_entity_id,
                r.target_entity_id,
                r.rel_type.value,
                r.ownership_pct,
                r.role,
                r.amount_usd,
                _iso(r.event_date),
                _iso(r.reporting_date),
                _iso(r.knowable_date or r.event_date),
                _iso(r.valid_from),
                _iso(r.valid_to),
                r.recorded_at.isoformat(),
                r.source_id,
                r.evidence_tier.value,
                r.notes,
            )
            for r in rels
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO relationships VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_money_records(self, records: list[MoneyRecord]) -> None:
        rows = [
            (
                m.record_id,
                m.flow_group_id,
                m.source_entity_id,
                m.target_entity_id,
                m.status.value,
                m.amount,
                m.currency,
                m.amount_usd,
                _iso(m.event_date),
                _iso(m.reporting_date),
                _iso(m.knowable_date or m.event_date),
                m.purpose,
                m.overlaps_with,
                m.source_id,
                m.evidence_tier.value,
                m.recorded_at.isoformat(),
            )
            for m in records
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO money_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_same_as_edges(self, edges: list[SameAsEdge]) -> None:
        rows = [
            (
                e.edge_id,
                e.entity_id_a,
                e.entity_id_b,
                e.match_score,
                json.dumps(e.match_reasons),
                e.review_status.value,
                e.reviewed_by,
                _iso(e.reviewed_at),
                e.created_at.isoformat(),
            )
            for e in edges
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO same_as_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def update_same_as_status(
        self, edge_id: str, status: ReviewStatus, reviewer: str = "analyst"
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "UPDATE same_as_edges SET review_status = ?, reviewed_by = ?, reviewed_at = ? WHERE edge_id = ?",
            [status.value, reviewer, now, edge_id],
        )
        self.log_audit(
            "review_same_as",
            "same_as_edge",
            edge_id,
            {"status": status.value},
            actor=reviewer,
        )

    def add_hypotheses(self, hypotheses: list[Hypothesis]) -> None:
        rows = [
            (
                h.hypothesis_id,
                h.pattern_code,
                h.title,
                h.description,
                h.null_hypothesis,
                h.registered_at.isoformat(),
            )
            for h in hypotheses
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO hypotheses VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )

    def replace_alerts(self, alerts: list[Alert]) -> None:
        self.conn.execute("DELETE FROM alerts")
        rows = [
            (
                a.alert_id,
                a.pattern_code,
                a.hypothesis_id,
                a.title,
                a.summary,
                json.dumps(a.entity_ids),
                a.evidence_tier.value,
                json.dumps(a.source_ids),
                a.score,
                a.p_value,
                a.fdr_adjusted_p,
                a.null_model.model_dump_json() if a.null_model else None,
                json.dumps(a.counterfactual_edges),
                a.legal_relevance,
                json.dumps(a.caveats),
                a.review_status.value,
                a.created_at.isoformat(),
            )
            for a in alerts
        ]
        if rows:
            self.conn.executemany(
                "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        self.log_audit("store_alerts", "alert_batch", "all", {"count": len(alerts)})

    def update_alert_status(
        self, alert_id: str, status: ReviewStatus, reviewer: str = "analyst"
    ) -> None:
        self.conn.execute(
            "UPDATE alerts SET review_status = ? WHERE alert_id = ?",
            [status.value, alert_id],
        )
        self.log_audit("review_alert", "alert", alert_id, {"status": status.value}, actor=reviewer)

    def add_trade_documents(self, docs: list[TradeDocument]) -> None:
        rows = [
            (
                d.doc_id,
                d.order_id,
                d.doc_type,
                d.buyer_entity_id,
                d.supplier_entity_id,
                d.commodity_code,
                d.description,
                d.quantity,
                d.unit_price_usd,
                d.total_value_usd,
                d.weight_kg,
                d.origin_port,
                d.destination_port,
                _iso(d.doc_date),
                d.source_id,
                d.pdf_metadata_hash,
            )
            for d in docs
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO trade_documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_procurement_tenders(self, tenders: list[ProcurementTender]) -> None:
        rows = [
            (
                t.tender_id,
                t.buyer_entity_id,
                t.winner_entity_id,
                t.sector,
                t.procedure_type,
                t.num_bidders,
                t.advertisement_days,
                t.initial_value_usd,
                t.final_value_usd,
                _iso(t.award_date),
                json.dumps(t.bidder_prices_usd),
                json.dumps(t.bidder_entity_ids),
                t.source_id,
            )
            for t in tenders
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO procurement_tenders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_ledger_entries(self, entries: list[LedgerEntry]) -> None:
        rows = [
            (
                e.entry_id,
                e.entity_id,
                e.account_code,
                e.counterparty_id,
                e.amount_usd,
                _iso(e.posting_date),
                e.preparer_id,
                e.approver_id,
                e.invoice_number,
                e.approval_limit_usd,
                e.source_id,
            )
            for e in entries
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO ledger_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_payroll_records(self, records: list[PayrollRecord]) -> None:
        rows = [
            (
                r.record_id,
                r.employee_entity_id,
                r.employer_entity_id,
                r.role,
                r.department,
                r.pay_period,
                _iso(r.pay_date),
                r.gross_pay_usd,
                r.bank_account,
                r.hr_status,
                r.leave_days_taken,
                r.attendance_days,
                r.source_id,
            )
            for r in records
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO payroll_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_expense_claims(self, claims: list[ExpenseClaim]) -> None:
        rows = [
            (
                c.claim_id,
                c.employee_entity_id,
                c.employer_entity_id,
                c.category,
                c.amount_usd,
                _iso(c.claim_date),
                c.merchant,
                c.receipt_phash,
                c.approver_id,
                c.source_id,
            )
            for c in claims
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO expense_claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_crypto_transactions(self, txs: list[CryptoTransaction]) -> None:
        rows = [
            (
                t.tx_hash,
                t.chain,
                t.block_timestamp.isoformat(),
                json.dumps(t.input_addresses),
                json.dumps(t.output_addresses),
                json.dumps(t.output_amounts_usd),
                t.total_value_usd,
                t.fee_usd,
                t.tx_tag,
                t.source_id,
            )
            for t in txs
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO crypto_transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_tax_invoices(self, invoices: list[TaxInvoice]) -> None:
        rows = [
            (
                inv.invoice_id,
                inv.seller_entity_id,
                inv.buyer_entity_id,
                _iso(inv.invoice_date),
                inv.commodity_code,
                inv.net_amount_usd,
                inv.supplier_reported_tax_usd,
                inv.buyer_claimed_tax_usd,
                inv.is_cross_border,
                inv.source_id,
            )
            for inv in invoices
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO tax_invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_financial_statements(self, statements: list[FinancialStatement]) -> None:
        rows = [
            (
                s.statement_id,
                s.entity_id,
                s.fiscal_year,
                s.sales,
                s.cogs,
                s.sga,
                s.depreciation,
                s.net_income,
                s.cfo,
                s.receivables,
                s.current_assets,
                s.ppe,
                s.total_assets,
                s.total_debt,
                s.total_liabilities,
                s.working_capital,
                s.retained_earnings,
                s.ebit,
                s.market_cap,
                s.source_id,
            )
            for s in statements
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO financial_statements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_media_mentions(self, mentions: list[MediaMention]) -> None:
        if not mentions:
            return
        rows = [
            (
                m.mention_id,
                m.query,
                m.title,
                m.url,
                m.domain,
                m.seendate,
                m.language,
                m.source_country,
                m.content,
                m.source_id,
                m.recorded_at.isoformat(),
            )
            for m in mentions
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO media_mentions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_watchlist_hits(self, hits: list[WatchlistHit]) -> None:
        if not hits:
            return
        rows = [
            (
                h.hit_id,
                h.entity_id,
                h.query_name,
                h.matched_id,
                h.matched_name,
                h.schema_type,
                h.score,
                h.is_match,
                json.dumps(h.datasets),
                json.dumps(h.topics),
                h.list_name,
                h.reason,
                h.source_id,
                h.recorded_at.isoformat(),
            )
            for h in hits
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO watchlist_hits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_hyperedges(self, hyperedges: list[Hyperedge]) -> None:
        if not hyperedges:
            return
        rows = [
            (
                h.hyperedge_id,
                h.motif_type,
                json.dumps(h.member_entity_ids),
                h.shared_attribute_key,
                _iso(h.window_start),
                _iso(h.window_end),
                h.order_k,
                h.null_p_value,
                h.source_doc_id,
                h.recorded_at.isoformat(),
            )
            for h in hyperedges
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO hyperedges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_cross_modal_claims(self, claims: list[CrossModalClaim]) -> None:
        if not claims:
            return
        rows = [
            (
                c.claim_id,
                c.entity_id,
                c.modality,
                c.claim_metric,
                c.claim_value,
                _iso(c.period_start),
                _iso(c.period_end),
                c.text_excerpt,
                c.source_doc_id,
                c.recorded_at.isoformat(),
            )
            for c in claims
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO cross_modal_claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_contradiction_findings(self, findings: list[ContradictionFinding]) -> None:
        if not findings:
            return
        rows = [
            (
                f.finding_id,
                f.entity_id,
                f.claim_a_id,
                f.claim_b_id,
                f.contradiction_type,
                f.divergence_score,
                f.p_value,
                f.explanation,
                f.recorded_at.isoformat(),
            )
            for f in findings
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO contradiction_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def add_market_series(self, series: list[MarketTickOrSeries]) -> None:
        if not series:
            return
        rows = [
            (
                s.series_id,
                s.entity_id,
                s.ticker_or_symbol,
                s.timestamp.isoformat(),
                s.price,
                s.volume,
                s.source_doc_id,
            )
            for s in series
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO market_series VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    def get_df(self, table_name: str) -> pd.DataFrame:
        allowed = {
            "source_documents",
            "entities",
            "relationships",
            "money_records",
            "same_as_edges",
            "hypotheses",
            "alerts",
            "trade_documents",
            "procurement_tenders",
            "ledger_entries",
            "payroll_records",
            "expense_claims",
            "crypto_transactions",
            "tax_invoices",
            "financial_statements",
            "audit_log",
            "media_mentions",
            "watchlist_hits",
            "hyperedges",
            "cross_modal_claims",
            "contradiction_findings",
            "market_series",
        }
        if table_name not in allowed:
            raise ValueError(f"Unknown table: {table_name}")
        return self.conn.execute(f"SELECT * FROM {table_name}").df()

    def clear_all(self) -> None:
        for tbl in (
            "alerts",
            "hypotheses",
            "same_as_edges",
            "money_records",
            "relationships",
            "trade_documents",
            "procurement_tenders",
            "ledger_entries",
            "payroll_records",
            "expense_claims",
            "crypto_transactions",
            "tax_invoices",
            "financial_statements",
            "media_mentions",
            "watchlist_hits",
            "hyperedges",
            "cross_modal_claims",
            "contradiction_findings",
            "market_series",
            "entities",
            "source_documents",
        ):
            self.conn.execute(f"DELETE FROM {tbl}")
        self.log_audit("clear_all", "database", "all", {})
