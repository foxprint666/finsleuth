"""Pydantic data models aligned with FollowTheMoney, BODS, OCDS, and IATI."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EvidenceTier(str, Enum):
    """Evidence grading from strongest to weakest."""

    DOCUMENTED = "Documented"
    CORROBORATED = "Corroborated"
    CIRCUMSTANTIAL = "Circumstantial"
    SIMILARITY = "Similarity"


class EntityType(str, Enum):
    ORGANIZATION = "organization"
    PERSON = "person"
    EMPLOYEE = "employee"
    GOVERNMENT = "government"
    NGO = "ngo"
    MEDIA_CHANNEL = "media_channel"
    BANK_ACCOUNT = "bank_account"
    CRYPTO_WALLET = "crypto_wallet"
    ADDRESS = "address"


class RelationshipType(str, Enum):
    OWNERSHIP = "ownership"
    DIRECTORSHIP = "directorship"
    DONATION = "donation"
    CONTRACT = "contract"
    SUBCONTRACT = "subcontract"
    PAYMENT = "payment"
    CRYPTO_TRANSFER = "crypto_transfer"
    TAX_INVOICE = "tax_invoice"
    SHIPMENT = "shipment"
    DELIVERY = "delivery"
    PUBLISHING = "publishing"
    CLIENT_AGENCY = "client_agency"
    EMPLOYMENT = "employment"
    POLICY_EVENT = "policy_event"


class MoneyStatus(str, Enum):
    """Stage-aware money ontology (Pattern C). Never sum across statuses."""

    PLEDGED = "pledged"
    BUDGETED = "budgeted"
    CONTRACTED_CEILING = "contracted_ceiling"
    COMMITTED = "committed"
    INVOICED = "invoiced"
    PAID = "paid"
    RECEIVED = "received"
    DELIVERED_VERIFIED = "delivered_verified"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class SourceDocument(BaseModel):
    source_id: str
    title: str
    source_type: str = "registry"
    sha256: str
    retrieved_at: datetime = Field(default_factory=utc_now)
    reporting_lag_days: int = 0
    uri: str | None = None
    license_note: str | None = None


class Entity(BaseModel):
    entity_id: str
    name: str
    entity_type: EntityType = EntityType.ORGANIZATION
    jurisdiction: str | None = None
    registration_number: str | None = None
    tax_id: str | None = None
    address: str | None = None
    phone: str | None = None
    email: str | None = None
    bank_account: str | None = None
    incorporation_date: date | None = None
    is_dormant: bool = False
    employee_count: int | None = None
    expected_intermediary: bool = False
    source_id: str = "manual"
    evidence_tier: EvidenceTier = EvidenceTier.DOCUMENTED
    valid_from: date | None = None
    valid_to: date | None = None
    recorded_at: datetime = Field(default_factory=utc_now)


class Relationship(BaseModel):
    rel_id: str = Field(default_factory=lambda: f"rel_{uuid4().hex[:12]}")
    source_entity_id: str
    target_entity_id: str
    rel_type: RelationshipType
    ownership_pct: float | None = None
    role: str | None = None
    amount_usd: float | None = None
    event_date: date | None = None
    reporting_date: date | None = None
    knowable_date: date | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    recorded_at: datetime = Field(default_factory=utc_now)
    source_id: str = "manual"
    evidence_tier: EvidenceTier = EvidenceTier.DOCUMENTED
    notes: str | None = None


class MoneyRecord(BaseModel):
    record_id: str = Field(default_factory=lambda: f"mr_{uuid4().hex[:12]}")
    flow_group_id: str | None = None
    source_entity_id: str
    target_entity_id: str
    status: MoneyStatus
    amount: float
    currency: str = "USD"
    amount_usd: float
    event_date: date
    reporting_date: date | None = None
    knowable_date: date | None = None
    purpose: str | None = None
    overlaps_with: str | None = None
    source_id: str = "manual"
    evidence_tier: EvidenceTier = EvidenceTier.DOCUMENTED
    recorded_at: datetime = Field(default_factory=utc_now)


class SameAsEdge(BaseModel):
    edge_id: str = Field(default_factory=lambda: f"same_{uuid4().hex[:12]}")
    entity_id_a: str
    entity_id_b: str
    match_score: float
    match_reasons: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)


class NullModelRun(BaseModel):
    run_id: str = Field(default_factory=lambda: f"null_{uuid4().hex[:12]}")
    null_model_type: str
    iterations: int
    seed: int
    observed_statistic: float
    null_mean: float
    null_std: float
    percentile: float
    p_value: float
    fdr_adjusted_p: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Hypothesis(BaseModel):
    hypothesis_id: str
    pattern_code: str
    title: str
    description: str
    null_hypothesis: str
    registered_at: datetime = Field(default_factory=utc_now)


class Alert(BaseModel):
    alert_id: str = Field(default_factory=lambda: f"al_{uuid4().hex[:12]}")
    pattern_code: str
    hypothesis_id: str
    title: str
    summary: str
    entity_ids: list[str] = Field(default_factory=list)
    evidence_tier: EvidenceTier = EvidenceTier.CIRCUMSTANTIAL
    source_ids: list[str] = Field(default_factory=list)
    score: float
    p_value: float | None = None
    fdr_adjusted_p: float | None = None
    null_model: NullModelRun | None = None
    counterfactual_edges: list[str] = Field(default_factory=list)
    legal_relevance: str | None = None
    caveats: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.PENDING
    created_at: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: f"aud_{uuid4().hex[:12]}")
    actor: str = "system"
    action: str
    target_type: str
    target_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class TradeDocument(BaseModel):
    doc_id: str
    order_id: str
    doc_type: str  # po, invoice, bill_of_lading, goods_receipt
    buyer_entity_id: str
    supplier_entity_id: str
    commodity_code: str
    description: str
    quantity: float
    unit_price_usd: float
    total_value_usd: float
    weight_kg: float | None = None
    origin_port: str | None = None
    destination_port: str | None = None
    doc_date: date
    source_id: str = "manual"
    pdf_metadata_hash: str | None = None


class ProcurementTender(BaseModel):
    tender_id: str
    buyer_entity_id: str
    winner_entity_id: str
    sector: str
    procedure_type: str  # open, selective, direct
    num_bidders: int
    advertisement_days: int
    initial_value_usd: float
    final_value_usd: float
    award_date: date
    bidder_prices_usd: list[float] = Field(default_factory=list)
    bidder_entity_ids: list[str] = Field(default_factory=list)
    source_id: str = "manual"


class LedgerEntry(BaseModel):
    entry_id: str
    entity_id: str
    account_code: str
    counterparty_id: str | None = None
    amount_usd: float
    posting_date: date
    preparer_id: str
    approver_id: str | None = None
    invoice_number: str | None = None
    approval_limit_usd: float | None = None
    source_id: str = "manual"


class PayrollRecord(BaseModel):
    """Domain H: Payroll-to-HR reconciliation record."""

    record_id: str
    employee_entity_id: str
    employer_entity_id: str
    role: str = "staff"
    department: str | None = None
    pay_period: str
    pay_date: date
    gross_pay_usd: float
    bank_account: str | None = None
    hr_status: str = "active"  # active, terminated, unlisted
    leave_days_taken: int = 0
    attendance_days: int = 20
    source_id: str = "manual"


class ExpenseClaim(BaseModel):
    """Domain H: Employee expense & per-diem claim record."""

    claim_id: str
    employee_entity_id: str
    employer_entity_id: str
    category: str  # per_diem, travel, lodging, supplies
    amount_usd: float
    claim_date: date
    merchant: str | None = None
    receipt_phash: str | None = None
    approver_id: str | None = None
    source_id: str = "manual"


class CryptoTransaction(BaseModel):
    """Domain O: UTXO/account-based cryptocurrency transaction record."""

    tx_hash: str
    chain: str = "BTC"
    block_timestamp: datetime
    input_addresses: list[str] = Field(default_factory=list)
    output_addresses: list[str] = Field(default_factory=list)
    output_amounts_usd: list[float] = Field(default_factory=list)
    total_value_usd: float
    fee_usd: float = 0.0
    tx_tag: str | None = None  # normal, peel, mixer, bridge
    source_id: str = "manual"


class TaxInvoice(BaseModel):
    """Domain R: VAT/GST input-credit & carousel trade invoice record."""

    invoice_id: str
    seller_entity_id: str
    buyer_entity_id: str
    invoice_date: date
    commodity_code: str
    net_amount_usd: float
    supplier_reported_tax_usd: float
    buyer_claimed_tax_usd: float
    is_cross_border: bool = False
    source_id: str = "manual"


class FinancialStatement(BaseModel):
    """Domain I: Annual financial statement metrics for Beneish M-Score & Altman Z-Score."""

    statement_id: str
    entity_id: str
    fiscal_year: int
    sales: float
    cogs: float
    sga: float
    depreciation: float
    net_income: float
    cfo: float
    receivables: float
    current_assets: float
    ppe: float
    total_assets: float
    total_debt: float
    total_liabilities: float = 0.0
    working_capital: float = 0.0
    retained_earnings: float = 0.0
    ebit: float = 0.0
    market_cap: float = 0.0
    source_id: str = "manual"


class MediaMention(BaseModel):
    """Domain N: Persisted GDELT / adverse-media article mention."""

    mention_id: str = Field(default_factory=lambda: f"mm_{uuid4().hex[:12]}")
    query: str
    title: str
    url: str | None = None
    domain: str | None = None
    seendate: str | None = None
    language: str | None = None
    source_country: str | None = None
    content: str = ""
    source_id: str = "manual"
    recorded_at: datetime = Field(default_factory=utc_now)


class WatchlistHit(BaseModel):
    """Domain N: Persisted OpenSanctions / Yente / watchlist match."""

    hit_id: str = Field(default_factory=lambda: f"wh_{uuid4().hex[:12]}")
    entity_id: str | None = None
    query_name: str
    matched_id: str | None = None
    matched_name: str
    schema_type: str | None = None
    score: float
    is_match: bool = True
    datasets: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    list_name: str = "OpenSanctions"
    reason: str = "Sanctions/PEP/Adverse match"
    source_id: str = "manual"
    recorded_at: datetime = Field(default_factory=utc_now)


class Hyperedge(BaseModel):
    """CM-THF: Higher-order motif hyperedge connecting multiple entities via a shared attribute."""

    hyperedge_id: str = Field(default_factory=lambda: f"he_{uuid4().hex[:12]}")
    motif_type: str  # e.g. SHARED_SSL_TEMPLATE, CO_AUTHORED_DOC, SYNC_INCORPORATION_BURST, SHARED_AGENT_CLUSTER
    member_entity_ids: list[str] = Field(default_factory=list)
    shared_attribute_key: str
    window_start: date | None = None
    window_end: date | None = None
    order_k: int
    null_p_value: float = 1.0
    source_doc_id: str = "manual"
    recorded_at: datetime = Field(default_factory=utc_now)


class CrossModalClaim(BaseModel):
    """CM-THF: Normalized claim or proxy observation from a specific evidence modality."""

    claim_id: str = Field(default_factory=lambda: f"cmc_{uuid4().hex[:12]}")
    entity_id: str
    modality: str  # e.g. FILING_CLAIM, SHIPPING_PROXY, WORKFORCE_PROXY, SSL_INFRA, DOC_METADATA
    claim_metric: str
    claim_value: float | None = None
    period_start: date | None = None
    period_end: date | None = None
    text_excerpt: str = ""
    source_doc_id: str = "manual"
    recorded_at: datetime = Field(default_factory=utc_now)


class ContradictionFinding(BaseModel):
    """CM-THF: Detected cross-modal contradiction between two claims for an entity."""

    finding_id: str = Field(default_factory=lambda: f"cf_{uuid4().hex[:12]}")
    entity_id: str
    claim_a_id: str
    claim_b_id: str
    contradiction_type: str
    divergence_score: float
    p_value: float = 1.0
    explanation: str
    recorded_at: datetime = Field(default_factory=utc_now)


class MarketTickOrSeries(BaseModel):
    """CM-THF: Market price/volume observation for an entity or ticker."""

    series_id: str = Field(default_factory=lambda: f"mts_{uuid4().hex[:12]}")
    entity_id: str
    ticker_or_symbol: str
    timestamp: datetime
    price: float
    volume: float = 0.0
    source_doc_id: str = "manual"
