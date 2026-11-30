"""Live open-source financial OSINT connectors (GLEIF, USASpending, SEC EDGAR, GDELT, IATI, Crypto, OpenSanctions/Yente)."""

from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

from fin_investigator.connectors.case_router import resolve_case_profile

from fin_investigator.models.schemas import (
    CrossModalClaim,
    CryptoTransaction,
    Entity,
    EntityType,
    EvidenceTier,
    FinancialStatement,
    MarketTickOrSeries,
    MediaMention,
    MoneyRecord,
    MoneyStatus,
    ProcurementTender,
    Relationship,
    RelationshipType,
    SourceDocument,
    WatchlistHit,
)
from fin_investigator.store.db import ForensicStore

_HEADERS = {
    "User-Agent": "FinInvestigator-OSINT/0.2 (contact: open-source-forensics@example.org)",
    "Accept": "application/json",
}

_HOST_LAST_CALL: dict[str, float] = {}
_HOST_MIN_INTERVAL: dict[str, float] = {
    "api.gdeltproject.org": 5.5,
    "crt.sh": 1.0,
}
_MEMORY_CACHE: dict[str, tuple[float, Any, str]] = {}
_CACHE_DIR = Path(tempfile.gettempdir()) / "fin_investigator_osint_cache"


def _hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_date(val: str | None) -> date | None:
    if not val:
        return None
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def _cross_process_gdelt_wait(effective_interval: float) -> None:
    """Serialize api.gdeltproject.org calls across separate OS processes via a lock + timestamp file."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = _CACHE_DIR / "gdelt.lock"
        ts_path = _CACHE_DIR / "gdelt.last"
        with open(lock_path, "a+") as lf:
            if os.name == "nt":
                import msvcrt

                while True:
                    try:
                        lf.seek(0)
                        msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.2)
            else:
                import fcntl

                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                last_ts = 0.0
                if ts_path.exists():
                    try:
                        last_ts = float(ts_path.read_text(encoding="utf-8").strip() or 0.0)
                    except (OSError, ValueError):
                        last_ts = 0.0
                now_wall = time.time()
                wait_for = effective_interval - (now_wall - last_ts)
                if wait_for > 0:
                    time.sleep(wait_for)
                ts_path.write_text(f"{time.time():.6f}", encoding="utf-8")
            finally:
                if os.name == "nt":
                    import msvcrt

                    try:
                        lf.seek(0)
                        msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:
                    import fcntl

                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _rate_limit(url: str, min_interval: float = 0.15) -> None:
    """Enforce a minimum interval between requests to the same host (cross-process for GDELT)."""
    host = url.split("/")[2] if "://" in url else url
    effective_interval = max(min_interval, _HOST_MIN_INTERVAL.get(host, 0.0))
    if effective_interval <= 0:
        return
    if host == "api.gdeltproject.org":
        _cross_process_gdelt_wait(effective_interval)
        _HOST_LAST_CALL[host] = time.monotonic()
        return
    now = time.monotonic()
    last = _HOST_LAST_CALL.get(host)
    if last is not None and (now - last) < effective_interval:
        time.sleep(effective_interval - (now - last))
    _HOST_LAST_CALL[host] = time.monotonic()


def _request_json(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 15,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    min_interval: float = 0.15,
    cache_ttl_seconds: int = 300,
    use_cache: bool = True,
) -> tuple[Any, str, str]:
    """Perform an HTTP JSON request with rate limiting, exponential backoff, and lightweight caching.

    Returns (parsed_json, final_url, sha256_hex).
    """
    cache_key = _hash_payload({"m": method.upper(), "u": url, "p": params, "b": json_body})
    now = time.time()
    if use_cache and cache_ttl_seconds > 0:
        cached = _MEMORY_CACHE.get(cache_key)
        if cached and (now - cached[0]) < cache_ttl_seconds:
            return cached[1], cached[2], _hash_payload(cached[1])
        cache_file = _CACHE_DIR / f"{cache_key}.json"
        if cache_file.exists() and (now - cache_file.stat().st_mtime) < cache_ttl_seconds:
            try:
                blob = json.loads(cache_file.read_text(encoding="utf-8"))
                data = blob["data"]
                final_url = blob.get("url", url)
                _MEMORY_CACHE[cache_key] = (now, data, final_url)
                return data, final_url, _hash_payload(data)
            except (OSError, ValueError, KeyError):
                pass

    req_headers = headers or _HEADERS
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        _rate_limit(url, min_interval=min_interval)
        try:
            if method.upper() == "GET":
                resp = requests.get(url, params=params, headers=req_headers, timeout=timeout)
            else:
                resp = requests.post(url, params=params, json=json_body, headers=req_headers, timeout=timeout)

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                wait: float
                if retry_after:
                    try:
                        wait = float(retry_after)
                    except ValueError:
                        wait = backoff_base * (2**attempt)
                else:
                    wait = backoff_base * (2**attempt)
                if resp.status_code == 429:
                    host = url.split("/")[2] if "://" in url else url
                    wait = max(wait, _HOST_MIN_INTERVAL.get(host, 0.0))
                    # Add jitter and allow up to 45s ceiling on 429 rate limits
                    wait = wait * random.uniform(0.9, 1.25) + random.uniform(0.1, 0.75)
                    time.sleep(min(wait, 45.0))
                else:
                    time.sleep(min(wait, 15.0))
                continue

            resp.raise_for_status()
            data = resp.json()
            final_url = getattr(resp, "url", url) or url
            if use_cache and cache_ttl_seconds > 0:
                _MEMORY_CACHE[cache_key] = (time.time(), data, final_url)
                try:
                    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    (_CACHE_DIR / f"{cache_key}.json").write_text(
                        json.dumps({"url": final_url, "data": data}, default=str),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
            return data, final_url, _hash_payload(data)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (400, 401, 403, 404, 422):
                raise
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(backoff_base * (2**attempt), 10.0))
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(backoff_base * (2**attempt), 10.0))

    assert last_exc is not None
    raise last_exc


def fetch_gleif_entity_and_parents(
    query: str,
    limit: int = 5,
    timeout: int = 15,
) -> dict[str, Any]:
    """Query GLEIF LEI v1 API for matching legal entities and their direct/ultimate parents."""
    url = "https://api.gleif.org/api/v1/lei-records"
    params = {"filter[entity.legalName]": query, "page[size]": limit}
    data, final_url, payload_hash = _request_json("GET", url, params=params, timeout=timeout)
    if not data.get("data"):
        params = {"filter[fulltext]": query, "page[size]": limit}
        data, final_url, payload_hash = _request_json("GET", url, params=params, timeout=timeout)

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    src_id = f"OSINT_GLEIF_{_hash_payload(query)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"GLEIF LEI Search: {query}",
        source_type="osint_registry",
        sha256=payload_hash,
        uri=final_url,
        license_note="CC0 1.0 Public Domain (GLEIF)",
    )

    for item in data.get("data", []):
        lei = item.get("id", "")
        attrs = item.get("attributes", {})
        ent_info = attrs.get("entity", {})
        legal_name = ent_info.get("legalName", {}).get("name", lei)
        hq = ent_info.get("headquartersAddress", {})
        addr_parts = [
            *(hq.get("addressLines") or []),
            hq.get("city", ""),
            hq.get("country", ""),
        ]
        addr = ", ".join(p for p in addr_parts if p)

        eid = f"LEI_{lei}"
        entities.append(
            Entity(
                entity_id=eid,
                name=legal_name,
                entity_type=EntityType.ORGANIZATION,
                jurisdiction=ent_info.get("jurisdiction"),
                registration_number=lei,
                address=addr or None,
                incorporation_date=_safe_date(ent_info.get("creationDate")),
                source_id=src_id,
                evidence_tier=EvidenceTier.DOCUMENTED,
            )
        )

        # Fetch direct parent if link exists
        rels_links = item.get("relationships", {})
        for rel_key, rel_label in [
            ("direct-parent", "direct_parent"),
            ("ultimate-parent", "ultimate_parent"),
        ]:
            link = rels_links.get(rel_key, {}).get("links", {}).get("related")
            if not link:
                continue
            try:
                p_payload, _, _ = _request_json("GET", link, timeout=timeout)
                p_data = p_payload.get("data")
                if isinstance(p_data, dict):
                    p_lei = p_data.get("id", "")
                    p_ent = p_data.get("attributes", {}).get("entity", {})
                    p_name = p_ent.get("legalName", {}).get("name", p_lei)
                    p_eid = f"LEI_{p_lei}"
                    entities.append(
                        Entity(
                            entity_id=p_eid,
                            name=p_name,
                            entity_type=EntityType.ORGANIZATION,
                            jurisdiction=p_ent.get("jurisdiction"),
                            registration_number=p_lei,
                            source_id=src_id,
                            evidence_tier=EvidenceTier.DOCUMENTED,
                        )
                    )
                    relationships.append(
                        Relationship(
                            rel_id=f"GLEIF_{rel_label}_{p_lei}_{lei}",
                            source_entity_id=p_eid,
                            target_entity_id=eid,
                            rel_type=RelationshipType.OWNERSHIP,
                            ownership_pct=50.01,
                            role=rel_label,
                            source_id=src_id,
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            notes=f"GLEIF {rel_label} relationship",
                        )
                    )
            except requests.RequestException:
                pass

    return {
        "source_doc": source_doc,
        "entities": entities,
        "relationships": relationships,
        "raw_count": len(data.get("data", [])),
    }


def fetch_usaspending_awards(
    query: str,
    limit: int = 15,
    timeout: int = 20,
) -> dict[str, Any]:
    """Query USAspending.gov API v2 for federal contracts & grants matching recipient or keyword."""
    url = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
    fields = [
        "Award ID",
        "Recipient Name",
        "Start Date",
        "End Date",
        "Award Amount",
        "Awarding Agency",
        "Awarding Sub Agency",
        "Award Type",
        "Description",
    ]
    # USAspending API v2 rejects mixing contract codes (A-D) and grant codes (02-05) in one request.
    code_groups = (
        ["A", "B", "C", "D"],
        ["02", "03", "04", "05"],
    )

    merged_rows: list[dict[str, Any]] = []
    seen_award_ids: set[str] = set()
    final_url = url
    last_exc: Exception | None = None
    succeeded = 0

    for codes in code_groups:
        payload = {
            "fields": fields,
            "filters": {
                "recipient_search_text": [query],
                "award_type_codes": codes,
            },
            "page": 1,
            "limit": limit,
            "sort": "Award Amount",
            "order": "desc",
        }
        try:
            data, resp_url, _ = _request_json("POST", url, json_body=payload, timeout=timeout)
            final_url = resp_url or final_url
            succeeded += 1
            for row in data.get("results", []):
                award_id = str(row.get("Award ID") or _hash_payload(row)[:10])
                if award_id in seen_award_ids:
                    continue
                seen_award_ids.add(award_id)
                merged_rows.append(row)
        except requests.RequestException as exc:
            last_exc = exc

    if succeeded == 0 and last_exc is not None:
        raise last_exc

    payload_hash = _hash_payload(merged_rows)
    src_id = f"OSINT_USASPEND_{_hash_payload(query)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"USAspending.gov Awards: {query}",
        source_type="osint_procurement",
        sha256=payload_hash,
        uri=final_url,
        license_note="US Public Domain (USAspending.gov)",
    )

    entities: dict[str, Entity] = {}
    relationships: list[Relationship] = []
    money_records: list[MoneyRecord] = []
    tenders: list[ProcurementTender] = []

    for row in merged_rows:
        award_id = str(row.get("Award ID") or _hash_payload(row)[:10])
        agency = str(row.get("Awarding Agency") or "US Federal Agency").strip()
        recipient = str(row.get("Recipient Name") or query).strip()
        amt = float(row.get("Award Amount") or 0.0)
        start_dt = _safe_date(row.get("Start Date")) or date.today()

        agency_id = f"GOV_{hashlib.md5(agency.lower().encode()).hexdigest()[:10]}"
        recip_id = f"ORG_{hashlib.md5(recipient.lower().encode()).hexdigest()[:10]}"

        entities[agency_id] = Entity(
            entity_id=agency_id,
            name=agency,
            entity_type=EntityType.GOVERNMENT,
            jurisdiction="US",
            source_id=src_id,
            evidence_tier=EvidenceTier.DOCUMENTED,
        )
        entities[recip_id] = Entity(
            entity_id=recip_id,
            name=recipient,
            entity_type=EntityType.ORGANIZATION,
            jurisdiction="US",
            source_id=src_id,
            evidence_tier=EvidenceTier.DOCUMENTED,
        )

        relationships.append(
            Relationship(
                rel_id=f"USA_REL_{award_id}",
                source_entity_id=agency_id,
                target_entity_id=recip_id,
                rel_type=RelationshipType.CONTRACT,
                amount_usd=amt,
                event_date=start_dt,
                source_id=src_id,
                evidence_tier=EvidenceTier.DOCUMENTED,
                notes=str(row.get("Description") or "")[:200],
            )
        )
        if amt > 0:
            money_records.append(
                MoneyRecord(
                    record_id=f"USA_MR_{award_id}",
                    flow_group_id=f"USA_AWARD_{award_id}",
                    source_entity_id=agency_id,
                    target_entity_id=recip_id,
                    status=MoneyStatus.COMMITTED,
                    amount=amt,
                    currency="USD",
                    amount_usd=amt,
                    event_date=start_dt,
                    purpose=str(row.get("Description") or row.get("Award Type") or "Federal Award")[:160],
                    source_id=src_id,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                )
            )
            award_type_raw = str(row.get("Award Type") or "").strip()
            sub_agency_raw = str(row.get("Awarding Sub Agency") or "").strip()
            sector_val = sub_agency_raw or award_type_raw or "federal"
            if award_type_raw:
                at_lower = award_type_raw.lower()
                if "delivery order" in at_lower or "bpa call" in at_lower or "sole" in at_lower:
                    proc_type = "selective"
                elif "grant" in at_lower or "cooperative" in at_lower:
                    proc_type = "grant"
                else:
                    proc_type = re.sub(r"[^a-z0-9]+", "_", at_lower).strip("_") or "open"
            else:
                proc_type = "open"
            tenders.append(
                ProcurementTender(
                    tender_id=award_id,
                    buyer_entity_id=agency_id,
                    winner_entity_id=recip_id,
                    sector=sector_val[:80],
                    procedure_type=proc_type,
                    num_bidders=2,
                    advertisement_days=14,
                    initial_value_usd=amt,
                    final_value_usd=amt,
                    award_date=start_dt,
                    source_id=src_id,
                )
            )

    return {
        "source_doc": source_doc,
        "entities": list(entities.values()),
        "relationships": relationships,
        "money_records": money_records,
        "tenders": tenders,
        "raw_count": len(merged_rows),
    }


_REFERENCE_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CHF": 1.13,
    "CAD": 0.73,
    "AUD": 0.66,
    "JPY": 0.0067,
    "INR": 0.012,
    "SEK": 0.095,
    "NOK": 0.093,
    "DKK": 0.145,
    "NZD": 0.60,
    "SGD": 0.74,
    "HKD": 0.128,
    "CNY": 0.138,
    "ZAR": 0.055,
    "BRL": 0.18,
    "KES": 0.0077,
    "NGN": 0.00065,
    "XDR": 1.33,
}


def _to_usd(amount: float, currency: str) -> float:
    """Convert an amount in a given currency to USD using reference FX rates."""
    rate = _REFERENCE_FX_TO_USD.get((currency or "USD").strip().upper(), 1.0)
    return round(amount * rate, 2)


_XBRL_TAG_MAP: dict[str, tuple[str, ...]] = {
    "sales": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenue",
        "RevenueFromContractsWithCustomers",
        "SalesRevenueServicesNet",
    ),
    "cogs": (
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        "CostOfRevenue",
        "CostOfGoodsSold",
        "CostOfSales",
    ),
    "sga": (
        "SellingGeneralAndAdministrativeExpense",
        "SellingGeneralAndAdministrativeExpenses",
        "GeneralAndAdministrativeExpense",
        "AdministrativeExpense",
        "DistributionCosts",
    ),
    "depreciation": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAndAmortisationExpense",
        "DepreciationExpense",
        "Depreciation",
    ),
    "net_income": (
        "NetIncomeLoss",
        "ProfitLoss",
        "ProfitLossAttributableToOwnersOfParent",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ),
    "cfo": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "CashFlowsFromUsedInOperatingActivities",
    ),
    "receivables": (
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "TradeAndOtherCurrentReceivables",
        "AccountsReceivableNet",
    ),
    "current_assets": ("AssetsCurrent", "CurrentAssets"),
    "ppe": ("PropertyPlantAndEquipmentNet", "PropertyPlantAndEquipment"),
    "total_assets": ("Assets",),
    "total_debt": (
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "ShortTermBorrowings",
        "DebtCurrent",
        "Borrowings",
        "NoncurrentFinancialLiabilities",
    ),
    "total_liabilities": ("Liabilities",),
    "current_liabilities": ("LiabilitiesCurrent", "CurrentLiabilities"),
    "retained_earnings": ("RetainedEarningsAccumulatedDeficit", "RetainedEarnings"),
    "ebit": ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities"),
}


def _extract_xbrl_statements(
    us_gaap: dict[str, Any],
    entity_id: str,
    cik: str,
    src_id: str,
    max_years: int = 6,
) -> list[FinancialStatement]:
    """Extract multi-year annual FinancialStatement records from SEC XBRL us-gaap / ifrs-full facts."""
    by_year: dict[int, dict[str, float]] = {}

    for field, tags in _XBRL_TAG_MAP.items():
        for tag in tags:
            units_map = us_gaap.get(tag, {}).get("units", {})
            unit_curr = "USD"
            units = units_map.get("USD", [])
            if not units and units_map:
                for cand_curr in ("EUR", "GBP", "CHF", "CAD", "JPY", "INR"):
                    if units_map.get(cand_curr):
                        unit_curr = cand_curr
                        units = units_map[cand_curr]
                        break
            annual = [u for u in units if u.get("form") in ("10-K", "10-K/A", "20-F", "20-F/A")]
            if not annual:
                continue
            # Keep the latest filing per fiscal year for this tag
            latest_per_fy: dict[int, tuple[str, float]] = {}
            for u in annual:
                fy_raw = u.get("fy") or (str(u.get("end", ""))[:4] if u.get("end") else None)
                val = u.get("val")
                if fy_raw is None or val is None:
                    continue
                try:
                    fy = int(fy_raw)
                    fval = _to_usd(float(val), unit_curr) if unit_curr != "USD" else float(val)
                except (TypeError, ValueError):
                    continue
                end_str = str(u.get("end", ""))
                prev = latest_per_fy.get(fy)
                if prev is None or end_str >= prev[0]:
                    latest_per_fy[fy] = (end_str, fval)

            for fy, (_, fval) in latest_per_fy.items():
                by_year.setdefault(fy, {}).setdefault(field, fval)
            if latest_per_fy:
                break

    statements: list[FinancialStatement] = []
    for fy in sorted(by_year.keys())[-max_years:]:
        m = by_year[fy]
        if not any(k in m for k in ("sales", "total_assets", "net_income")):
            continue
        curr_assets = m.get("current_assets", 0.0)
        curr_liab = m.get("current_liabilities", 0.0)
        working_cap = curr_assets - curr_liab if (curr_assets or curr_liab) else 0.0
        statements.append(
            FinancialStatement(
                statement_id=f"SEC_FS_{cik}_{fy}",
                entity_id=entity_id,
                fiscal_year=fy,
                sales=m.get("sales", 0.0),
                cogs=m.get("cogs", 0.0),
                sga=m.get("sga", 0.0),
                depreciation=m.get("depreciation", 0.0),
                net_income=m.get("net_income", 0.0),
                cfo=m.get("cfo", 0.0),
                receivables=m.get("receivables", 0.0),
                current_assets=curr_assets,
                ppe=m.get("ppe", 0.0),
                total_assets=m.get("total_assets", 0.0),
                total_debt=m.get("total_debt", 0.0),
                total_liabilities=m.get("total_liabilities", 0.0),
                working_capital=working_cap,
                retained_earnings=m.get("retained_earnings", 0.0),
                ebit=m.get("ebit", 0.0),
                market_cap=0.0,
                source_id=src_id,
            )
        )
    return statements


def fetch_sec_edgar_company(
    query: str,
    timeout: int = 15,
) -> dict[str, Any]:
    """Search SEC EDGAR company tickers & fetch XBRL companyfacts (including 2+ fiscal years of FinancialStatement)."""
    sec_headers = {"User-Agent": "FinInvestigatorOSINT research@example.org", "Accept": "application/json"}
    tickers_url = "https://www.sec.gov/files/company_tickers.json"
    tickers_data, final_url, _ = _request_json(
        "GET", tickers_url, headers=sec_headers, timeout=timeout, min_interval=0.12
    )

    q_lower = query.strip().lower()
    matches = []
    for _, entry in tickers_data.items():
        title = str(entry.get("title", ""))
        ticker = str(entry.get("ticker", ""))
        if q_lower in title.lower() or q_lower == ticker.lower():
            matches.append(entry)
        if len(matches) >= 3:
            break

    # EFTS fallback for delisted, foreign 20-F, or historical filers absent from company_tickers.json
    if not matches:
        try:
            efts_url = "https://efts.sec.gov/LATEST/search-index"
            efts_data, efts_final_url, _ = _request_json(
                "GET",
                efts_url,
                params={"q": f'"{query.strip()}"'},
                headers=sec_headers,
                timeout=timeout,
                min_interval=0.12,
            )
            seen_ciks: set[str] = set()
            for hit in efts_data.get("hits", {}).get("hits", []):
                src_obj = hit.get("_source", {}) if isinstance(hit, dict) else {}
                ciks = src_obj.get("ciks") or []
                names = src_obj.get("display_names") or []
                for idx, raw_cik in enumerate(ciks):
                    cik_str = str(raw_cik).strip().lstrip("0") or "0"
                    if cik_str in seen_ciks:
                        continue
                    seen_ciks.add(cik_str)
                    disp = str(names[idx] if idx < len(names) else (names[0] if names else query)).strip()
                    disp = re.sub(r"\s*\(CIK\s*\d+\)\s*$", "", disp, flags=re.IGNORECASE).strip()
                    matches.append({"cik_str": cik_str, "title": disp or query})
                    if len(matches) >= 3:
                        break
                if len(matches) >= 3:
                    break
            if matches and efts_final_url:
                final_url = efts_final_url
        except requests.RequestException:
            pass

    entities: list[Entity] = []
    facts_summary: list[dict[str, Any]] = []
    financial_statements: list[FinancialStatement] = []
    cross_modal_claims: list[CrossModalClaim] = []
    src_id = f"OSINT_SEC_{_hash_payload(query)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"SEC EDGAR Lookup: {query}",
        source_type="osint_sec_edgar",
        sha256=_hash_payload(matches),
        uri=final_url,
        license_note="US Public Domain (SEC EDGAR)",
    )

    for m in matches:
        cik = str(m["cik_str"]).zfill(10)
        eid = f"SEC_CIK_{cik}"
        entities.append(
            Entity(
                entity_id=eid,
                name=str(m["title"]),
                entity_type=EntityType.ORGANIZATION,
                jurisdiction="US",
                registration_number=f"CIK:{cik}",
                source_id=src_id,
                evidence_tier=EvidenceTier.DOCUMENTED,
            )
        )
        # Fetch XBRL companyfacts & recent submissions for the top match
        if len(facts_summary) == 0 and len(financial_statements) == 0:
            try:
                cf_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
                cf, _, _ = _request_json(
                    "GET", cf_url, headers=sec_headers, timeout=timeout, min_interval=0.12
                )
                facts_obj = cf.get("facts", {})
                us_gaap = facts_obj.get("us-gaap", {})
                ifrs_full = facts_obj.get("ifrs-full", {})
                merged_facts = {**ifrs_full, **us_gaap}
                for tag in ("Revenues", "Assets", "NetIncomeLoss", "AccountsReceivableNetCurrent", "Revenue", "ProfitLoss"):
                    units = merged_facts.get(tag, {}).get("units", {}).get("USD", [])
                    annual = [u for u in units if u.get("form") in ("10-K", "10-K/A", "20-F", "20-F/A")]
                    if annual:
                        latest = sorted(annual, key=lambda x: x.get("end", ""))[-1]
                        val_num = latest.get("val")
                        facts_summary.append(
                            {
                                "cik": cik,
                                "company": m["title"],
                                "tag": tag,
                                "val_usd": val_num,
                                "period_end": latest.get("end"),
                            }
                        )
                        try:
                            f_val = float(val_num) if val_num is not None else None
                        except (TypeError, ValueError):
                            f_val = None
                        cross_modal_claims.append(
                            CrossModalClaim(
                                entity_id=eid,
                                modality="FILING_CLAIM",
                                claim_metric=f"xbrl_{tag.lower()}",
                                claim_value=f_val,
                                period_start=_safe_date(latest.get("start")),
                                period_end=_safe_date(latest.get("end")),
                                text_excerpt=f"{latest.get('form', 'FILING')} {tag}={val_num} USD (end={latest.get('end')})",
                                source_doc_id=src_id,
                            )
                        )
                financial_statements.extend(
                    _extract_xbrl_statements(merged_facts, eid, cik, src_id, max_years=6)
                )
            except requests.RequestException:
                pass

            try:
                sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
                sub_data, _, _ = _request_json(
                    "GET", sub_url, headers=sec_headers, timeout=timeout, min_interval=0.12
                )
                recent = sub_data.get("filings", {}).get("recent", {}) if isinstance(sub_data, dict) else {}
                forms = recent.get("form") or []
                dates = recent.get("filingDate") or []
                descs = recent.get("primaryDocDescription") or []
                items_list = recent.get("items") or []
                emitted_filings = 0
                for idx, form_val in enumerate(forms):
                    form_str = str(form_val or "").strip()
                    if form_str not in ("10-K", "10-K/A", "20-F", "20-F/A", "8-K", "8-K/A"):
                        continue
                    f_date = _safe_date(dates[idx] if idx < len(dates) else None)
                    desc = str(descs[idx] if idx < len(descs) else "").strip()
                    items_val = items_list[idx] if idx < len(items_list) else ""
                    items_str = ",".join(str(x) for x in items_val) if isinstance(items_val, list) else str(items_val or "")
                    cross_modal_claims.append(
                        CrossModalClaim(
                            entity_id=eid,
                            modality="FILING_CLAIM",
                            claim_metric="sec_filing_event",
                            claim_value=1.0,
                            period_start=f_date,
                            period_end=f_date,
                            text_excerpt=f"{form_str}: {desc or 'SEC filing'}" + (f" (items={items_str})" if items_str else ""),
                            source_doc_id=src_id,
                        )
                    )
                    emitted_filings += 1
                    if emitted_filings >= 10:
                        break
            except (requests.RequestException, ValueError):
                pass

    return {
        "source_doc": source_doc,
        "entities": entities,
        "xbrl_facts": facts_summary,
        "financial_statements": financial_statements,
        "cross_modal_claims": cross_modal_claims,
        "raw_count": len(matches),
    }


def fetch_gdelt_media(
    query: str,
    max_records: int = 10,
    timespan: str = "2y",
    timeout: int = 15,
) -> dict[str, Any]:
    """Query GDELT Doc 2.0 API for news / adverse media mentions and normalize to MediaMention."""
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params: dict[str, Any] = {
        "query": f'"{query}"',
        "mode": "ArtList",
        "maxrecords": max_records,
        "format": "json",
    }
    if timespan:
        params["timespan"] = timespan
    data, final_url, _ = _request_json(
        "GET",
        url,
        params=params,
        timeout=timeout,
        backoff_base=2.0,
        min_interval=_HOST_MIN_INTERVAL["api.gdeltproject.org"],
    )
    articles = data.get("articles", []) if isinstance(data, dict) else []

    src_id = f"OSINT_GDELT_{_hash_payload(query)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"GDELT Media Mentions: {query}",
        source_type="osint_adverse_media",
        sha256=_hash_payload(articles),
        uri=final_url,
        license_note="GDELT Open Data",
    )

    media_mentions: list[MediaMention] = []
    seen_ids: set[str] = set()
    for art in articles:
        if not isinstance(art, dict):
            continue
        art_url = str(art.get("url") or "").strip() or None
        title = str(art.get("title") or art_url or "Untitled GDELT Article").strip()
        seed = art_url or title or _hash_payload(art)
        mention_id = f"mm_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"
        if mention_id in seen_ids:
            continue
        seen_ids.add(mention_id)
        content = str(art.get("snippet") or art.get("content") or title).strip()
        media_mentions.append(
            MediaMention(
                mention_id=mention_id,
                query=query,
                title=title,
                url=art_url,
                domain=str(art.get("domain") or "").strip() or None,
                seendate=str(art.get("seendate") or "").strip() or None,
                language=str(art.get("language") or "").strip() or None,
                source_country=str(art.get("sourcecountry") or art.get("source_country") or "").strip() or None,
                content=content,
                source_id=src_id,
            )
        )

    return {
        "source_doc": source_doc,
        "articles": articles,
        "media_mentions": media_mentions,
        "raw_count": len(articles),
    }


_BTC_LEGACY_RE = re.compile(r"\b([13][a-km-zA-HJ-NP-Z1-9]{25,34})\b")
_BTC_BECH32_RE = re.compile(r"\b(bc1[a-z0-9]{25,62})\b")
_ETH_RE = re.compile(r"\b(0x[a-fA-F0-9]{40})\b")

_QUERY_STOPWORDS = frozenset(
    {
        "inc",
        "llc",
        "ltd",
        "corp",
        "corporation",
        "co",
        "company",
        "plc",
        "ag",
        "sa",
        "nv",
        "bv",
        "gmbh",
        "pvt",
        "private",
        "limited",
        "group",
        "holdings",
        "international",
        "the",
        "of",
        "and",
        "for",
        "in",
        "on",
        "at",
        "bank",
        "trust",
        "fund",
        "foundation",
    }
)


def _canonicalize_crypto_address(addr: str, chain: str | None = None) -> tuple[str, str, str] | None:
    """Canonicalize a BTC or ETH address to (canonical_addr, chain, entity_id).

    Preserves Base58Check/bech32 case for BTC (rejecting invalid all-lowercase Base58 duplicates)
    and lowercases ETH addresses as ETH_<addr.lower()>.
    """
    clean = (addr or "").strip()
    if not clean:
        return None
    c = (chain or "").strip().upper()
    if c == "ETH" or (not c and _ETH_RE.fullmatch(clean)):
        if not _ETH_RE.fullmatch(clean):
            return None
        canon = clean.lower()
        return canon, "ETH", f"ETH_{canon}"
    if c == "BTC" or (not c and (clean.lower().startswith(("bc1", "tb1")) or clean.startswith(("1", "3")))):
        if clean.lower().startswith(("bc1", "tb1")):
            canon = clean.lower()
            return canon, "BTC", f"BTC_{canon}"
        if clean.startswith(("1", "3")) and 26 <= len(clean) <= 35:
            # Reject invalid lowercased Base58 duplicates (e.g. from URL slugs)
            if any(ch.isalpha() for ch in clean) and clean == clean.lower():
                return None
            return clean, "BTC", f"BTC_{clean}"
    return None


def _extract_crypto_addresses(text: str) -> list[tuple[str, str]]:
    """Extract canonicalized (address, chain) pairs from text/HTML."""
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pat, chain in ((_BTC_BECH32_RE, "BTC"), (_BTC_LEGACY_RE, "BTC"), (_ETH_RE, "ETH")):
        for m in pat.findall(text):
            canon = _canonicalize_crypto_address(m, chain)
            if canon is None:
                continue
            key = (canon[0], canon[1])
            if key not in seen:
                seen.add(key)
                found.append(key)
    return found


def _has_query_token_overlap(query: str, caption: str) -> bool:
    """Return True if at least one meaningful query token appears in caption."""
    q_tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
    meaningful = [t for t in q_tokens if len(t) >= 2 and t not in _QUERY_STOPWORDS]
    if not meaningful:
        meaningful = [t for t in q_tokens if len(t) >= 2] or q_tokens
    cap_lower = (caption or "").lower()
    cap_tokens = set(re.findall(r"[a-z0-9]+", cap_lower))
    return any(tok in cap_tokens or tok in cap_lower for tok in meaningful)


def _detect_opensanctions_schema(detail_html: str) -> str:
    """Detect Person vs Organization schema from an OpenSanctions entity detail page."""
    if not detail_html:
        return "LegalEntity"
    if re.search(
        r'(?:data-schema=["\']Person["\']|"schema"\s*:\s*"Person"|"@type"\s*:\s*"Person"|>\s*Person\s*<)',
        detail_html,
    ):
        return "Person"
    if re.search(
        r'(?:data-schema=["\'](?:Organization|Company)["\']|"schema"\s*:\s*"(?:Organization|Company)"|"@type"\s*:\s*"Organization"|>\s*(?:Organization|Company)\s*<)',
        detail_html,
    ):
        return "Organization"
    return "LegalEntity"


def _opensanctions_public_search(
    name: str,
    timeout: int = 15,
    fetch_details: int = 3,
) -> tuple[list[dict[str, Any]], str]:
    """Best-effort unauthenticated fallback against public OpenSanctions web search."""
    search_url = "https://www.opensanctions.org/search/"
    _rate_limit(search_url, min_interval=0.5)
    headers = {
        "User-Agent": _HEADERS["User-Agent"],
        "Accept": "text/html,application/xhtml+xml,application/json",
    }
    resp = requests.get(search_url, params={"q": name}, headers=headers, timeout=timeout)
    resp.raise_for_status()
    page_html = resp.text or ""

    # Extract entity links like /entities/NK-xxxx/ or /entities/Q12345/
    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ent_id, label in re.findall(
        r'href="/entities/([^/"?#]+)/?"[^>]*>([^<]{2,140})<', page_html, flags=re.IGNORECASE
    ):
        clean_id = ent_id.strip()
        clean_label = html.unescape(re.sub(r"\s+", " ", label)).strip()
        if not clean_id or not clean_label or clean_id in seen:
            continue
        id_lower = clean_id.lower()
        lbl_lower = clean_label.lower()
        if id_lower.startswith(("ofac-pr-", "ofac-ea-")) or any(
            phrase in lbl_lower
            for phrase in ("settlement agreement", "treasury designates", "treasury sanctions")
        ):
            continue
        seen.add(clean_id)
        crypto_addrs: list[tuple[str, str]] = []
        detected_schema = "LegalEntity"
        if len(matches) < fetch_details:
            try:
                detail_url = f"https://www.opensanctions.org/entities/{clean_id}/"
                _rate_limit(detail_url, min_interval=0.4)
                d_resp = requests.get(detail_url, headers=headers, timeout=timeout)
                if d_resp.status_code == 200 and d_resp.text:
                    crypto_addrs = _extract_crypto_addresses(d_resp.text)
                    detected_schema = _detect_opensanctions_schema(d_resp.text)
            except requests.RequestException:
                pass
        has_overlap = _has_query_token_overlap(name, clean_label)
        matches.append(
            {
                "id": clean_id,
                "caption": clean_label,
                "schema": detected_schema,
                "score": 0.75 if has_overlap else 0.40,
                "match": has_overlap,
                "datasets": ["opensanctions_public_search"],
                "topics": ["sanctions"],
                "crypto_addresses": crypto_addrs,
            }
        )
        if len(matches) >= 10:
            break
    return matches, getattr(resp, "url", search_url) or search_url


def fetch_opensanctions_match(
    name: str,
    yente_url: str | None = None,
    api_key: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Query Yente / OpenSanctions matching endpoint, with unauthenticated public fallback."""
    resolved_key = api_key or os.environ.get("OPENSANCTIONS_API_KEY")
    env_yente = os.environ.get("YENTE_URL")
    target_url = yente_url or env_yente or "https://api.opensanctions.org/match/default"

    headers = dict(_HEADERS)
    if resolved_key:
        headers["Authorization"] = f"ApiKey {resolved_key}"
    body = {"queries": {"q1": {"schema": "LegalEntity", "properties": {"name": [name]}}}}

    results: list[dict[str, Any]] = []
    final_url = target_url
    payload_hash = _hash_payload([])
    fallback_note = ""

    try:
        data, final_url, payload_hash = _request_json(
            "POST", target_url, json_body=body, headers=headers, timeout=timeout
        )
        results = data.get("responses", {}).get("q1", {}).get("results", [])
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        is_default_cloud = target_url.startswith("https://api.opensanctions.org")
        if is_default_cloud and not resolved_key and status_code in (401, 403, None):
            try:
                results, final_url = _opensanctions_public_search(name, timeout=timeout)
                payload_hash = _hash_payload(results)
                fallback_note = " (public web search fallback)"
            except requests.RequestException:
                results = []
                fallback_note = " (unauthenticated fallback unavailable)"
        else:
            raise

    src_id = f"OSINT_OPENSANC_{_hash_payload(name)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"OpenSanctions Match{fallback_note}: {name}",
        source_type="osint_watchlist",
        sha256=payload_hash,
        uri=final_url,
        license_note="OpenSanctions (CC BY-NC 4.0 / public index)",
    )

    watchlist_hits: list[WatchlistHit] = []
    os_entities: dict[str, Entity] = {}
    os_relationships: list[Relationship] = []
    discovered_crypto: list[tuple[str, str]] = []

    for item in results:
        if not isinstance(item, dict):
            continue
        matched_id = str(item.get("id") or "").strip() or None
        matched_name = html.unescape(str(item.get("caption") or item.get("name") or name)).strip()
        score = float(item.get("score") or 0.0)
        has_overlap = _has_query_token_overlap(name, matched_name)
        is_match = bool(item.get("match", score >= 0.7)) and (has_overlap or score >= 0.85)
        datasets = [str(d) for d in (item.get("datasets") or []) if d]
        topics = [str(t) for t in (item.get("topics") or []) if t]
        schema_str = str(item.get("schema") or "").strip()
        hit_seed = name + (matched_id or matched_name)
        hit_id = f"wh_{hashlib.sha256(hit_seed.encode('utf-8')).hexdigest()[:12]}"

        ent_id = f"OS_{matched_id}" if matched_id else f"OS_{hit_id}"
        if is_match:
            etype = EntityType.PERSON if schema_str.lower() == "person" else EntityType.ORGANIZATION
            os_entities[ent_id] = Entity(
                entity_id=ent_id,
                name=matched_name,
                entity_type=etype,
                registration_number=matched_id,
                source_id=src_id,
                evidence_tier=EvidenceTier.CORROBORATED,
            )

        # Extract any crypto addresses from Yente properties or public detail scrape
        raw_addrs = list(item.get("crypto_addresses") or [])
        props = item.get("properties") or {}
        if isinstance(props, dict):
            for k in ("publicKey", "cryptoWallet", "address", "notes"):
                vals = props.get(k) or []
                if isinstance(vals, list):
                    for v in vals:
                        raw_addrs.extend(_extract_crypto_addresses(str(v)))

        for raw_addr, raw_chain in raw_addrs:
            canon = _canonicalize_crypto_address(raw_addr, raw_chain)
            if canon is None:
                continue
            addr, chain, w_id = canon
            if (addr, chain) not in discovered_crypto:
                discovered_crypto.append((addr, chain))
            os_entities[w_id] = Entity(
                entity_id=w_id,
                name=addr,
                entity_type=EntityType.CRYPTO_WALLET,
                registration_number=addr,
                source_id=src_id,
                evidence_tier=EvidenceTier.CORROBORATED,
            )
            if ent_id in os_entities:
                os_relationships.append(
                    Relationship(
                        rel_id=f"OS_WAL_{hashlib.sha256((ent_id + addr).encode()).hexdigest()[:10]}",
                        source_entity_id=ent_id,
                        target_entity_id=w_id,
                        rel_type=RelationshipType.OWNERSHIP,
                        ownership_pct=100.0,
                        role=f"sanctioned_{chain}_wallet",
                        source_id=src_id,
                        evidence_tier=EvidenceTier.CORROBORATED,
                    )
                )

        watchlist_hits.append(
            WatchlistHit(
                hit_id=hit_id,
                entity_id=ent_id if is_match else None,
                query_name=name,
                matched_id=matched_id,
                matched_name=matched_name,
                schema_type=schema_str or None,
                score=score,
                is_match=is_match,
                datasets=datasets,
                topics=topics,
                list_name=", ".join(datasets[:3]) if datasets else "OpenSanctions",
                reason=", ".join(topics) if topics else "Sanctions/PEP/Adverse match",
                source_id=src_id,
            )
        )

    return {
        "source_doc": source_doc,
        "matches": results,
        "watchlist_hits": watchlist_hits,
        "entities": list(os_entities.values()),
        "relationships": os_relationships,
        "discovered_crypto_addresses": discovered_crypto,
        "raw_count": len(results),
    }


def _extract_iati_text(val: Any, default: str = "") -> str:
    """Extract clean English (or fallback) text from IATI multilingual dict/list/string fields."""
    if val is None:
        return default
    if isinstance(val, str):
        return val.strip() or default
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, dict):
        if val.get("narrative") is not None:
            res = _extract_iati_text(val["narrative"], "")
            if res:
                return res
        if val.get("text") is not None:
            res = _extract_iati_text(val["text"], "")
            if res:
                return res
        ref = val.get("ref")
        return str(ref).strip() if ref else default
    if isinstance(val, list):
        # Pass 1: prefer English (xml:lang / lang starting with "en")
        for item in val:
            if isinstance(item, dict):
                lang = str(item.get("xml:lang") or item.get("lang") or "").strip().lower()
                if lang.startswith("en"):
                    res = _extract_iati_text(item, "")
                    if res:
                        return res
        # Pass 2: items without explicit non-English language tag
        for item in val:
            if isinstance(item, dict):
                lang = str(item.get("xml:lang") or item.get("lang") or "").strip().lower()
                if not lang:
                    res = _extract_iati_text(item, "")
                    if res:
                        return res
        # Pass 3: any non-empty text
        for item in val:
            res = _extract_iati_text(item, "")
            if res:
                return res
    return default


def _resolve_iati_implementer(act: dict[str, Any], rep_name: str) -> str | None:
    """Resolve receiver/implementer org name from IATI participating-org (preferring role=4)."""
    part_orgs = act.get("participating-org")
    if isinstance(part_orgs, dict):
        part_orgs = [part_orgs]
    if isinstance(part_orgs, list) and part_orgs:
        fallback_non_funding: str | None = None
        for po in part_orgs:
            if not isinstance(po, dict):
                continue
            role = str(po.get("role") or "").strip()
            name = _extract_iati_text(po, "")
            if not name or name.lower() == rep_name.lower():
                continue
            if role == "4":
                return name
            if role != "1" and fallback_non_funding is None:
                fallback_non_funding = name
        if fallback_non_funding:
            return fallback_non_funding

    # Solr flattened arrays fallback
    p_names = act.get("participating_org_narrative") or []
    p_roles = act.get("participating_org_role") or []
    if isinstance(p_names, list) and p_names:
        fallback_solr: str | None = None
        for idx, raw_n in enumerate(p_names):
            name = _extract_iati_text(raw_n, "")
            role = str(p_roles[idx]).strip() if idx < len(p_roles) else ""
            if not name or name.lower() == rep_name.lower():
                continue
            if role == "4":
                return name
            if role != "1" and fallback_solr is None:
                fallback_solr = name
        if fallback_solr:
            return fallback_solr
    return None


def fetch_iati_activities(
    query: str,
    limit: int = 20,
    api_key: str | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    """Query IATI Datastore API for aid/development activities and map transactions to MoneyRecord & Entity."""
    sub_key = api_key or os.environ.get("IATI_API_KEY")
    clean_query = query.strip()
    if sub_key:
        url = "https://api.iatistandard.org/datastore/activity/select"
        params: dict[str, Any] = {"q": clean_query or "*:*", "rows": limit, "wt": "json"}
        headers = {**_HEADERS, "Ocp-Apim-Subscription-Key": sub_key}
        data, final_url, payload_hash = _request_json(
            "GET", url, params=params, headers=headers, timeout=timeout
        )
    else:
        # Code for IATI Classic Datastore does not support ?q=; use valid filter params.
        url = "https://datastore.codeforiati.org/api/1/access/activity.json"
        headers = dict(_HEADERS)
        if not clean_query:
            candidate_params = [{"limit": limit}]
        elif " " not in clean_query and "-" in clean_query:
            candidate_params = [
                {"iati-identifier": clean_query, "limit": limit},
                {"reporting-org": clean_query, "limit": limit},
                {"title": clean_query, "limit": limit},
            ]
        else:
            candidate_params = [
                {"title": clean_query, "limit": limit},
                {"description": clean_query, "limit": limit},
            ]

        data, final_url, payload_hash = {}, url, _hash_payload({})
        for params in candidate_params:
            data, final_url, payload_hash = _request_json(
                "GET", url, params=params, headers=headers, timeout=timeout
            )
            if isinstance(data, dict) and data.get("iati-activities"):
                break

    src_id = f"OSINT_IATI_{_hash_payload(query)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"IATI Activities: {query}",
        source_type="osint_iati",
        sha256=payload_hash,
        uri=final_url,
        license_note="IATI Open Data",
    )

    # Support both Solr response.docs and codeforiati iati-activities shapes
    if isinstance(data, dict) and "response" in data:
        raw_activities = data.get("response", {}).get("docs", [])
    elif isinstance(data, dict) and "iati-activities" in data:
        raw_activities = [
            item.get("iati-activity", item) for item in data.get("iati-activities", [])
        ]
    else:
        raw_activities = data.get("results", []) if isinstance(data, dict) else []

    tx_status_map = {
        "2": MoneyStatus.COMMITTED,
        "11": MoneyStatus.COMMITTED,
        "3": MoneyStatus.PAID,
        "1": MoneyStatus.PAID,
        "4": MoneyStatus.DELIVERED_VERIFIED,
    }

    entities: dict[str, Entity] = {}
    relationships: list[Relationship] = []
    money_records: list[MoneyRecord] = []

    def _ensure_org(name: str, role_hint: str = "org") -> str:
        clean = name.strip() or "Unknown IATI Org"
        eid = f"IATI_ORG_{hashlib.md5(clean.lower().encode('utf-8')).hexdigest()[:10]}"
        if eid not in entities:
            etype = EntityType.GOVERNMENT if "ministry" in clean.lower() or "gov" in clean.lower() else EntityType.NGO
            if role_hint == "provider" and etype != EntityType.GOVERNMENT:
                etype = EntityType.ORGANIZATION
            entities[eid] = Entity(
                entity_id=eid,
                name=clean,
                entity_type=etype,
                source_id=src_id,
                evidence_tier=EvidenceTier.DOCUMENTED,
            )
        return eid

    for a_idx, act in enumerate(raw_activities):
        iati_id = str(act.get("iati_identifier") or act.get("iati-identifier") or f"ACT_{a_idx}")
        rep_raw = act.get("reporting_org_narrative") or act.get("reporting-org", {})
        rep_name = _extract_iati_text(rep_raw, "IATI Donor")
        rep_eid = _ensure_org(rep_name, "provider")

        title_raw = act.get("title_narrative") or act.get("title", "")
        title = _extract_iati_text(title_raw, iati_id)
        implementer_name = _resolve_iati_implementer(act, rep_name)

        default_curr = str(act.get("default_currency") or act.get("default-currency") or "USD").upper()

        # Case 1: nested transaction list (codeforiati / IATI XML-JSON)
        txs = act.get("transaction", [])
        if isinstance(txs, dict):
            txs = [txs]
        if txs:
            for t_idx, tx in enumerate(txs):
                tt = tx.get("transaction-type", {})
                code = str(tt.get("code") if isinstance(tt, dict) else tt or "3")
                status = tx_status_map.get(code)
                if status is None:
                    continue
                val_obj = tx.get("value", {})
                raw_val = val_obj.get("text") if isinstance(val_obj, dict) else val_obj
                try:
                    amt = abs(float(raw_val or 0.0))
                except (TypeError, ValueError):
                    amt = 0.0
                if amt <= 0:
                    continue
                curr = str((val_obj.get("currency") if isinstance(val_obj, dict) else None) or default_curr).upper()
                amt_usd = _to_usd(amt, curr)
                dt_obj = tx.get("transaction-date", {})
                dt_str = dt_obj.get("iso-date") if isinstance(dt_obj, dict) else dt_obj
                ev_dt = _safe_date(str(dt_str) if dt_str else None) or date.today()

                prov_obj = tx.get("provider-org", {})
                prov_name = _extract_iati_text(prov_obj, "") or rep_name
                recv_obj = tx.get("receiver-org", {})
                recv_name = _extract_iati_text(recv_obj, "") or implementer_name or f"Recipient ({iati_id})"

                src_eid = _ensure_org(prov_name, "provider")
                dst_eid = _ensure_org(recv_name, "receiver")
                money_records.append(
                    MoneyRecord(
                        record_id=f"IATI_MR_{_hash_payload(iati_id)[:6]}_{a_idx}_{t_idx}",
                        flow_group_id=f"IATI_{iati_id}",
                        source_entity_id=src_eid,
                        target_entity_id=dst_eid,
                        status=status,
                        amount=amt,
                        currency=curr,
                        amount_usd=amt_usd,
                        event_date=ev_dt,
                        purpose=title[:160],
                        source_id=src_id,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                    )
                )
                relationships.append(
                    Relationship(
                        rel_id=f"IATI_REL_{_hash_payload(iati_id)[:6]}_{a_idx}_{t_idx}",
                        source_entity_id=src_eid,
                        target_entity_id=dst_eid,
                        rel_type=RelationshipType.PAYMENT,
                        amount_usd=amt_usd,
                        event_date=ev_dt,
                        source_id=src_id,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        notes=title[:160],
                    )
                )
        else:
            # Case 2: Solr flattened arrays (transaction_value, transaction_transaction_type_code, ...)
            vals = act.get("transaction_value") or []
            codes = act.get("transaction_transaction_type_code") or []
            dates = act.get("transaction_transaction_date_iso_date") or []
            provs = act.get("transaction_provider_org_narrative") or []
            recvs = act.get("transaction_receiver_org_narrative") or []
            currs = act.get("transaction_value_currency") or []
            for t_idx, raw_val in enumerate(vals):
                code = str(codes[t_idx]) if t_idx < len(codes) else "3"
                status = tx_status_map.get(code)
                if status is None:
                    continue
                try:
                    amt = abs(float(raw_val or 0.0))
                except (TypeError, ValueError):
                    amt = 0.0
                if amt <= 0:
                    continue
                curr = str(currs[t_idx] if t_idx < len(currs) and currs[t_idx] else default_curr).upper()
                amt_usd = _to_usd(amt, curr)
                ev_dt = _safe_date(str(dates[t_idx]) if t_idx < len(dates) else None) or date.today()
                prov_name = _extract_iati_text(provs[t_idx], "") if t_idx < len(provs) and provs[t_idx] else rep_name
                recv_name = (
                    _extract_iati_text(recvs[t_idx], "") if t_idx < len(recvs) and recvs[t_idx] else ""
                ) or implementer_name or f"Recipient ({iati_id})"
                src_eid = _ensure_org(prov_name, "provider") if prov_name != rep_name else rep_eid
                dst_eid = _ensure_org(recv_name, "receiver")
                money_records.append(
                    MoneyRecord(
                        record_id=f"IATI_MR_{_hash_payload(iati_id)[:6]}_{a_idx}_{t_idx}",
                        flow_group_id=f"IATI_{iati_id}",
                        source_entity_id=src_eid,
                        target_entity_id=dst_eid,
                        status=status,
                        amount=amt,
                        currency=curr,
                        amount_usd=amt_usd,
                        event_date=ev_dt,
                        purpose=title[:160],
                        source_id=src_id,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                    )
                )
                relationships.append(
                    Relationship(
                        rel_id=f"IATI_REL_{_hash_payload(iati_id)[:6]}_{a_idx}_{t_idx}",
                        source_entity_id=src_eid,
                        target_entity_id=dst_eid,
                        rel_type=RelationshipType.PAYMENT,
                        amount_usd=amt_usd,
                        event_date=ev_dt,
                        source_id=src_id,
                        evidence_tier=EvidenceTier.DOCUMENTED,
                        notes=title[:160],
                    )
                )

    return {
        "source_doc": source_doc,
        "entities": list(entities.values()),
        "relationships": relationships,
        "money_records": money_records,
        "raw_count": len(raw_activities),
    }


def _parse_iso_dt(val: str | None) -> datetime:
    if not val:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)


def fetch_blockstream_or_crypto_address(
    address: str,
    chain: str = "BTC",
    limit: int = 25,
    btc_usd_rate: float = 65000.0,
    timeout: int = 15,
    eth_usd_rate: float = 3000.0,
) -> dict[str, Any]:
    """Fetch on-chain transactions for a BTC (Blockstream/mempool.space) or ETH (Blockscout) address."""
    raw_addr = address.strip()
    resolved_chain = "ETH" if raw_addr.lower().startswith("0x") else chain.strip().upper()
    canon_root = _canonicalize_crypto_address(raw_addr, resolved_chain)
    clean_addr = canon_root[0] if canon_root else (raw_addr.lower() if resolved_chain == "ETH" else raw_addr)

    entities: dict[str, Entity] = {}
    relationships: list[Relationship] = []
    crypto_transactions: list[CryptoTransaction] = []

    src_id = f"OSINT_CRYPTO_{_hash_payload(clean_addr)[:8]}"

    def _ensure_wallet(addr: str) -> str:
        c = _canonicalize_crypto_address(addr, resolved_chain)
        if c is not None:
            disp_addr, _, eid = c
        else:
            disp_addr = addr.lower() if resolved_chain == "ETH" else addr
            eid = f"{resolved_chain}_{disp_addr}"
        if eid not in entities:
            entities[eid] = Entity(
                entity_id=eid,
                name=disp_addr,
                entity_type=EntityType.CRYPTO_WALLET,
                registration_number=disp_addr,
                source_id=src_id,
                evidence_tier=EvidenceTier.DOCUMENTED,
            )
        return eid

    _ensure_wallet(clean_addr)

    if resolved_chain == "ETH":
        url = f"https://eth.blockscout.com/api/v2/addresses/{clean_addr}/transactions"
        final_url = url
        payload_hash = ""
        items: list[dict[str, Any]] = []
        try:
            data, final_url, payload_hash = _request_json("GET", url, timeout=timeout)
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                items = data["items"][:limit]
        except requests.RequestException:
            items = []

        source_doc = SourceDocument(
            source_id=src_id,
            title=f"Crypto Address Trace (ETH): {clean_addr}",
            source_type="osint_crypto",
            sha256=payload_hash or _hash_payload(items),
            uri=final_url,
            license_note="Public Blockchain Ledger (Blockscout ETH)",
        )

        for tx in items:
            if not isinstance(tx, dict):
                continue
            tx_hash = str(tx.get("hash") or _hash_payload(tx)[:16])
            block_dt = _parse_iso_dt(tx.get("timestamp"))
            from_raw = (tx.get("from") or {}).get("hash") if isinstance(tx.get("from"), dict) else tx.get("from")
            to_raw = (tx.get("to") or {}).get("hash") if isinstance(tx.get("to"), dict) else tx.get("to")
            from_addr = str(from_raw or clean_addr).strip().lower()
            to_addr = str(to_raw or "").strip().lower()
            try:
                val_usd = round((float(tx.get("value") or 0.0) / 1e18) * eth_usd_rate, 2)
            except (TypeError, ValueError):
                val_usd = 0.0
            fee_obj = tx.get("fee") or {}
            fee_raw = fee_obj.get("value") if isinstance(fee_obj, dict) else fee_obj
            try:
                fee_usd = round((float(fee_raw or 0.0) / 1e18) * eth_usd_rate, 2)
            except (TypeError, ValueError):
                fee_usd = 0.0

            from_eid = _ensure_wallet(from_addr)
            out_addrs = [to_addr] if to_addr else []
            out_amts = [val_usd] if to_addr else []
            if to_addr:
                to_eid = _ensure_wallet(to_addr)
                if to_eid != from_eid:
                    relationships.append(
                        Relationship(
                            rel_id=f"CRYPTO_REL_{tx_hash[:10]}_0",
                            source_entity_id=from_eid,
                            target_entity_id=to_eid,
                            rel_type=RelationshipType.CRYPTO_TRANSFER,
                            amount_usd=val_usd,
                            event_date=block_dt.date(),
                            source_id=src_id,
                            evidence_tier=EvidenceTier.DOCUMENTED,
                            notes=f"ETH tx {tx_hash[:12]}",
                        )
                    )

            crypto_transactions.append(
                CryptoTransaction(
                    tx_hash=tx_hash,
                    chain="ETH",
                    block_timestamp=block_dt,
                    input_addresses=[from_addr],
                    output_addresses=out_addrs,
                    output_amounts_usd=out_amts,
                    total_value_usd=val_usd,
                    fee_usd=fee_usd,
                    tx_tag="normal",
                    source_id=src_id,
                )
            )

        return {
            "source_doc": source_doc,
            "entities": list(entities.values()),
            "relationships": relationships,
            "crypto_transactions": crypto_transactions,
            "raw_count": len(items),
        }

    # BTC path (Blockstream with mempool.space fallback)
    urls = [
        f"https://blockstream.info/api/address/{clean_addr}/txs",
        f"https://mempool.space/api/address/{clean_addr}/txs",
    ]
    txs: list[dict[str, Any]] | None = None
    final_url = urls[0]
    payload_hash = ""
    last_exc: Exception | None = None
    for candidate_url in urls:
        try:
            data, final_url, payload_hash = _request_json("GET", candidate_url, timeout=timeout)
            if isinstance(data, list):
                txs = data[:limit]
                break
        except requests.RequestException as exc:
            last_exc = exc
            continue

    if txs is None:
        if last_exc is not None:
            raise last_exc
        txs = []

    source_doc = SourceDocument(
        source_id=src_id,
        title=f"Crypto Address Trace ({resolved_chain}): {clean_addr}",
        source_type="osint_crypto",
        sha256=payload_hash or _hash_payload(txs),
        uri=final_url,
        license_note="Public Blockchain Ledger (Blockstream / mempool.space)",
    )

    for tx in txs:
        txid = str(tx.get("txid") or _hash_payload(tx)[:16])
        status = tx.get("status", {}) or {}
        block_time = status.get("block_time")
        block_dt = (
            datetime.fromtimestamp(int(block_time), tz=timezone.utc)
            if block_time
            else datetime.now(timezone.utc)
        )

        input_addrs: list[str] = []
        for vin in tx.get("vin", []):
            prevout = vin.get("prevout") or {}
            addr = prevout.get("scriptpubkey_address")
            if addr and addr not in input_addrs:
                input_addrs.append(str(addr))
                _ensure_wallet(str(addr))

        output_addrs: list[str] = []
        output_amts: list[float] = []
        for vout in tx.get("vout", []):
            addr = vout.get("scriptpubkey_address")
            sats = float(vout.get("value") or 0.0)
            usd = round((sats / 1e8) * btc_usd_rate, 2)
            if addr:
                output_addrs.append(str(addr))
                output_amts.append(usd)
                _ensure_wallet(str(addr))

        total_usd = round(sum(output_amts), 2)
        fee_usd = round((float(tx.get("fee") or 0.0) / 1e8) * btc_usd_rate, 2)
        tx_tag = "peel" if len(output_addrs) == 2 and len(input_addrs) <= 2 else "normal"

        crypto_transactions.append(
            CryptoTransaction(
                tx_hash=txid,
                chain=resolved_chain,
                block_timestamp=block_dt,
                input_addresses=input_addrs,
                output_addresses=output_addrs,
                output_amounts_usd=output_amts,
                total_value_usd=total_usd,
                fee_usd=fee_usd,
                tx_tag=tx_tag,
                source_id=src_id,
            )
        )

        primary_in = _ensure_wallet(input_addrs[0]) if input_addrs else _ensure_wallet(clean_addr)
        for o_idx, (out_addr, out_usd) in enumerate(zip(output_addrs, output_amts)):
            out_eid = _ensure_wallet(out_addr)
            if out_eid == primary_in:
                continue
            relationships.append(
                Relationship(
                    rel_id=f"CRYPTO_REL_{txid[:10]}_{o_idx}",
                    source_entity_id=primary_in,
                    target_entity_id=out_eid,
                    rel_type=RelationshipType.CRYPTO_TRANSFER,
                    amount_usd=out_usd,
                    event_date=block_dt.date(),
                    source_id=src_id,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    notes=f"{resolved_chain} tx {txid[:12]}",
                )
            )

    return {
        "source_doc": source_doc,
        "entities": list(entities.values()),
        "relationships": relationships,
        "crypto_transactions": crypto_transactions,
        "raw_count": len(txs),
    }


_COINGECKO_SYMBOL_MAP: dict[str, str] = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "usdt": "tether",
    "tether": "tether",
    "usdc": "usd-coin",
    "sol": "solana",
    "solana": "solana",
    "xmr": "monero",
    "monero": "monero",
    "bnb": "binancecoin",
    "xrp": "ripple",
    "ada": "cardano",
    "doge": "dogecoin",
    "ltc": "litecoin",
    "trx": "tron",
}


_VALID_DOMAIN_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,15}$")
_CORP_SUFFIX_TLDS = {"inc", "ltd", "llc", "corp", "gmbh", "plc", "pvt", "co"}


def _clean_san_domain(raw: str) -> str | None:
    dom = raw.strip().lower().lstrip("*.").rstrip(".,;:")
    if not dom or " " in dom or not _VALID_DOMAIN_RE.match(dom):
        return None
    tld = dom.rsplit(".", 1)[-1]
    if tld in _CORP_SUFFIX_TLDS:
        return None
    return dom


def fetch_crtsh_certificates(
    domain_or_org: str,
    limit: int = 30,
    timeout: int = 15,
) -> dict[str, Any]:
    """Query crt.sh Certificate Transparency logs for issuer templates, SAN co-hosted domains, and issuance timestamps."""
    q = domain_or_org.strip()
    url = "https://crt.sh/"
    params = {"q": q, "output": "json"}
    data, final_url, payload_hash = _request_json(
        "GET",
        url,
        params=params,
        timeout=timeout,
        min_interval=_HOST_MIN_INTERVAL.get("crt.sh", 1.0),
        cache_ttl_seconds=600,
    )
    records = [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []

    src_id = f"OSINT_CRTSH_{_hash_payload(q)[:8]}"
    source_doc = SourceDocument(
        source_id=src_id,
        title=f"crt.sh CT Logs: {q}",
        source_type="osint_ct_logs",
        sha256=payload_hash,
        uri=final_url,
        license_note="Certificate Transparency Public Logs (crt.sh)",
    )

    entities: dict[str, Entity] = {}
    claims: list[CrossModalClaim] = []
    all_sans: set[str] = set()
    all_issuers: set[str] = set()
    seen_cert_keys: set[tuple[str, str, str]] = set()

    for rec in records:
        if len(seen_cert_keys) >= limit:
            break
        issuer_name = str(rec.get("issuer_name") or "").strip()
        common_name = str(rec.get("common_name") or "").strip().lower().lstrip("*.")
        name_value = str(rec.get("name_value") or "").strip()
        not_before_raw = str(rec.get("not_before") or "")
        not_before = _safe_date(not_before_raw)
        not_after = _safe_date(rec.get("not_after"))

        cert_key = (common_name, issuer_name, not_before_raw[:10])
        if cert_key in seen_cert_keys:
            continue
        seen_cert_keys.add(cert_key)

        san_domains: list[str] = []
        seen_local_sans: set[str] = set()
        for raw_san in re.split(r"[\n,;]+", f"{common_name}\n{name_value}"):
            dom = _clean_san_domain(raw_san)
            if not dom:
                continue
            if dom not in seen_local_sans:
                seen_local_sans.add(dom)
                san_domains.append(dom)
                all_sans.add(dom)

        if issuer_name:
            all_issuers.add(issuer_name)

        # Emit Entity nodes for SAN co-hosted domains (and fallback target entity if none)
        target_eids: list[str] = []
        for dom in san_domains[:15]:
            eid = f"CRTSH_DOM_{hashlib.md5(dom.encode('utf-8')).hexdigest()[:10]}"
            target_eids.append(eid)
            if eid not in entities:
                entities[eid] = Entity(
                    entity_id=eid,
                    name=dom,
                    entity_type=EntityType.ORGANIZATION,
                    source_id=src_id,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    valid_from=not_before,
                    valid_to=not_after,
                )

        if not target_eids:
            fallback_eid = f"CRTSH_ORG_{hashlib.md5(q.lower().encode('utf-8')).hexdigest()[:10]}"
            target_eids.append(fallback_eid)
            if fallback_eid not in entities:
                entities[fallback_eid] = Entity(
                    entity_id=fallback_eid,
                    name=q,
                    entity_type=EntityType.ORGANIZATION,
                    source_id=src_id,
                    evidence_tier=EvidenceTier.DOCUMENTED,
                    valid_from=not_before,
                    valid_to=not_after,
                )

        if issuer_name:
            excerpt = f"issuer={issuer_name} | cn={common_name or q} | sans={','.join(san_domains[:8])}"
            for eid in target_eids[:5]:
                claims.append(
                    CrossModalClaim(
                        entity_id=eid,
                        modality="SSL_INFRA",
                        claim_metric="cert_issuer_template",
                        claim_value=float(len(san_domains) or 1),
                        period_start=not_before,
                        period_end=not_after,
                        text_excerpt=excerpt[:350],
                        source_doc_id=src_id,
                    )
                )

    return {
        "source_doc": source_doc,
        "entities": list(entities.values()),
        "cross_modal_claims": claims,
        "san_domains": sorted(all_sans),
        "issuer_templates": sorted(all_issuers),
        "raw_count": len(records),
    }


def _fetch_yahoo_market_series(
    symbol: str,
    entity_id: str,
    src_id: str,
    days: int,
    timeout: int,
    interval: str = "1h",
) -> tuple[list[MarketTickOrSeries], str, str]:
    """Fetch hourly (1h, fallback 1d) close/volume series from Yahoo Finance public chart JSON."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    eff_days = min(max(1, days), 60) if interval == "1h" else max(1, days)
    params = {"range": f"{eff_days}d", "interval": interval}
    data, final_url, payload_hash = _request_json(
        "GET", url, params=params, timeout=timeout, min_interval=0.25, cache_ttl_seconds=300
    )
    result_list = data.get("chart", {}).get("result") or [] if isinstance(data, dict) else []
    if not result_list and interval == "1h":
        return _fetch_yahoo_market_series(symbol, entity_id, src_id, days, timeout, interval="1d")
    if not result_list:
        return [], final_url, payload_hash
    res0 = result_list[0] or {}
    timestamps = res0.get("timestamp") or []
    quotes = (res0.get("indicators", {}).get("quote") or [{}])[0] or {}
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or []

    series: list[MarketTickOrSeries] = []
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes) or closes[idx] is None:
            continue
        try:
            dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
            price = float(closes[idx])
            vol = float(volumes[idx]) if idx < len(volumes) and volumes[idx] is not None else 0.0
        except (TypeError, ValueError, OSError):
            continue
        series.append(
            MarketTickOrSeries(
                entity_id=entity_id,
                ticker_or_symbol=symbol,
                timestamp=dt,
                price=price,
                volume=vol,
                source_doc_id=src_id,
            )
        )
    return series, final_url, payload_hash


def _fetch_coingecko_market_series(
    coin_id: str,
    ticker_label: str,
    entity_id: str,
    src_id: str,
    days: int,
    timeout: int,
) -> tuple[list[MarketTickOrSeries], str, str]:
    """Fetch price/volume series from CoinGecko public market_chart JSON."""
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": str(max(1, days))}
    data, final_url, payload_hash = _request_json(
        "GET", url, params=params, timeout=timeout, min_interval=0.5, cache_ttl_seconds=300
    )
    prices = data.get("prices") or [] if isinstance(data, dict) else []
    volumes = data.get("total_volumes") or [] if isinstance(data, dict) else []
    vol_map: dict[int, float] = {}
    for item in volumes:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] is not None and item[1] is not None:
            try:
                vol_map[int(item[0])] = float(item[1])
            except (TypeError, ValueError):
                pass

    series: list[MarketTickOrSeries] = []
    for idx, item in enumerate(prices):
        if not isinstance(item, (list, tuple)) or len(item) < 2 or item[0] is None or item[1] is None:
            continue
        try:
            ts_ms = int(item[0])
            dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            price = float(item[1])
            vol = vol_map.get(ts_ms)
            if vol is None and idx < len(volumes) and isinstance(volumes[idx], (list, tuple)) and len(volumes[idx]) >= 2:
                vol = float(volumes[idx][1] or 0.0)
            series.append(
                MarketTickOrSeries(
                    entity_id=entity_id,
                    ticker_or_symbol=ticker_label,
                    timestamp=dt,
                    price=price,
                    volume=float(vol or 0.0),
                    source_doc_id=src_id,
                )
            )
        except (TypeError, ValueError, OSError):
            continue
    return series, final_url, payload_hash


def fetch_market_series(
    ticker_or_symbol: str,
    entity_id: str = "",
    days: int = 30,
    timeout: int = 15,
) -> dict[str, Any]:
    """Fetch public equity/crypto price-volume series via Yahoo Finance chart JSON or CoinGecko with graceful fallback."""
    sym_raw = ticker_or_symbol.strip()
    sym_lower = sym_raw.lower()
    eid = entity_id.strip() or f"MKT_{re.sub(r'[^A-Za-z0-9_]+', '_', sym_raw.upper()).strip('_') or 'UNKNOWN'}"
    src_id = f"OSINT_MKT_{_hash_payload({'s': sym_raw, 'd': days})[:8]}"

    cg_id = _COINGECKO_SYMBOL_MAP.get(sym_lower)
    series: list[MarketTickOrSeries] = []
    final_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym_raw}"
    payload_hash = _hash_payload({"symbol": sym_raw, "days": days})
    provider = "none"
    errors: list[str] = []

    if cg_id:
        # Try CoinGecko first for known crypto assets, then fall back to Yahoo Finance (<SYM>-USD)
        try:
            series, final_url, payload_hash = _fetch_coingecko_market_series(
                cg_id, sym_raw, eid, src_id, days, timeout
            )
            if series:
                provider = "coingecko"
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"coingecko: {exc}")
        if not series:
            yf_sym = sym_raw if "-" in sym_raw else f"{sym_raw.upper()}-USD"
            try:
                series, final_url, payload_hash = _fetch_yahoo_market_series(
                    yf_sym, eid, src_id, days, timeout
                )
                if series:
                    provider = "yahoo_finance"
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"yahoo: {exc}")
    else:
        # Try Yahoo Finance first for equities/tickers, then fall back to CoinGecko
        try:
            series, final_url, payload_hash = _fetch_yahoo_market_series(
                sym_raw, eid, src_id, days, timeout
            )
            if series:
                provider = "yahoo_finance"
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"yahoo: {exc}")
        if not series:
            try:
                series, final_url, payload_hash = _fetch_coingecko_market_series(
                    sym_lower, sym_raw, eid, src_id, days, timeout
                )
                if series:
                    provider = "coingecko"
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"coingecko: {exc}")

    source_doc = SourceDocument(
        source_id=src_id,
        title=f"Market Series: {sym_raw} ({days}d)",
        source_type="osint_market_series",
        sha256=payload_hash,
        uri=final_url,
        license_note="Public Market Data (Yahoo Finance / CoinGecko)",
    )
    out: dict[str, Any] = {
        "source_doc": source_doc,
        "market_series": series,
        "raw_count": len(series),
        "provider": provider,
    }
    if errors and not series:
        out["errors"] = errors
    return out


def _looks_like_crypto_address(query: str) -> bool:
    q = query.strip()
    if len(q) < 26 or " " in q:
        return False
    return q.startswith(("1", "3", "bc1", "tb1", "0x"))


def run_osint_enrichment(
    store: ForensicStore,
    query: str,
    sources: list[str] | None = None,
    auto_trace_crypto: bool | None = None,
    max_auto_trace: int = 2,
    profile: str = "auto",
) -> dict[str, Any]:
    """Run selected live OSINT connectors for a target query and persist into ForensicStore."""
    case_cfg = resolve_case_profile(query, profile=profile, sources_override=sources)
    selected = set(case_cfg.sources)
    if sources is None and _looks_like_crypto_address(query):
        selected.add("crypto")
    effective_auto_trace = case_cfg.auto_trace_crypto if auto_trace_crypto is None else auto_trace_crypto

    summary: dict[str, Any] = {
        "query": query,
        "profile": case_cfg.profile,
        "case_profile": case_cfg.profile,
        "case_profile_notes": case_cfg.notes,
        "sources": {},
        "errors": {},
        "xbrl_facts": [],
        "financial_statements": 0,
        "cross_modal_claims": 0,
        "market_series": 0,
        "media_articles": [],
        "media_mentions": 0,
        "watchlist_hits": 0,
        "discovered_crypto_addresses": [],
        "auto_traced_addresses": [],
    }

    if "gleif" in selected:
        try:
            res = fetch_gleif_entity_and_parents(query)
            store.add_source_documents([res["source_doc"]])
            if res["entities"]:
                store.add_entities(res["entities"])
            if res["relationships"]:
                store.add_relationships(res["relationships"])
            summary["sources"]["gleif"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["gleif"] = str(exc)

    if "usaspending" in selected:
        try:
            res = fetch_usaspending_awards(query)
            store.add_source_documents([res["source_doc"]])
            if res["entities"]:
                store.add_entities(res["entities"])
            if res["relationships"]:
                store.add_relationships(res["relationships"])
            if res["money_records"]:
                store.add_money_records(res["money_records"])
            if res["tenders"]:
                store.add_procurement_tenders(res["tenders"])
            summary["sources"]["usaspending"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["usaspending"] = str(exc)

    if "sec" in selected:
        try:
            res = fetch_sec_edgar_company(query)
            store.add_source_documents([res["source_doc"]])
            if res["entities"]:
                store.add_entities(res["entities"])
            if res.get("financial_statements"):
                store.add_financial_statements(res["financial_statements"])
                summary["financial_statements"] = len(res["financial_statements"])
            if res.get("cross_modal_claims"):
                store.add_cross_modal_claims(res["cross_modal_claims"])
                summary["cross_modal_claims"] = summary.get("cross_modal_claims", 0) + len(res["cross_modal_claims"])
            summary["sources"]["sec"] = res["raw_count"]
            summary["xbrl_facts"] = res["xbrl_facts"]
        except Exception as exc:
            summary["errors"]["sec"] = str(exc)

    if "gdelt" in selected:
        try:
            res = fetch_gdelt_media(query, timespan=case_cfg.gdelt_timespan)
            store.add_source_documents([res["source_doc"]])
            if res.get("media_mentions"):
                store.add_media_mentions(res["media_mentions"])
                summary["media_mentions"] = len(res["media_mentions"])
            summary["sources"]["gdelt"] = res["raw_count"]
            summary["media_articles"] = res["articles"]
        except Exception as exc:
            summary["errors"]["gdelt"] = str(exc)

    if "opensanctions" in selected:
        try:
            res = fetch_opensanctions_match(query)
            store.add_source_documents([res["source_doc"]])
            if res.get("entities"):
                store.add_entities(res["entities"])
            if res.get("relationships"):
                store.add_relationships(res["relationships"])
            if res.get("watchlist_hits"):
                store.add_watchlist_hits(res["watchlist_hits"])
                summary["watchlist_hits"] = len(res["watchlist_hits"])
            if res.get("discovered_crypto_addresses"):
                summary["discovered_crypto_addresses"].extend(res["discovered_crypto_addresses"])
            summary["sources"]["opensanctions"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["opensanctions"] = str(exc)

    if "iati" in selected:
        try:
            res = fetch_iati_activities(query)
            store.add_source_documents([res["source_doc"]])
            if res["entities"]:
                store.add_entities(res["entities"])
            if res["relationships"]:
                store.add_relationships(res["relationships"])
            if res["money_records"]:
                store.add_money_records(res["money_records"])
            summary["sources"]["iati"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["iati"] = str(exc)

    if "crypto" in selected:
        try:
            res = fetch_blockstream_or_crypto_address(query)
            store.add_source_documents([res["source_doc"]])
            if res["entities"]:
                store.add_entities(res["entities"])
            if res["relationships"]:
                store.add_relationships(res["relationships"])
            if res["crypto_transactions"]:
                store.add_crypto_transactions(res["crypto_transactions"])
            summary["sources"]["crypto"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["crypto"] = str(exc)

    if "crtsh" in selected:
        try:
            crt_target = _clean_san_domain(query)
            if not crt_target:
                ents_df = store.get_df("entities")
                if not ents_df.empty and "email" in ents_df.columns:
                    for em in ents_df["email"].dropna().astype(str):
                        if "@" in em:
                            cand = _clean_san_domain(em.split("@", 1)[1])
                            if cand:
                                crt_target = cand
                                break
                if not crt_target and " " not in query.strip() and query.strip().isalnum():
                    crt_target = f"{query.strip().lower()}.com"
            if crt_target:
                res = fetch_crtsh_certificates(crt_target)
                store.add_source_documents([res["source_doc"]])
                if res["entities"]:
                    store.add_entities(res["entities"])
                if res.get("cross_modal_claims"):
                    store.add_cross_modal_claims(res["cross_modal_claims"])
                    summary["cross_modal_claims"] = summary.get("cross_modal_claims", 0) + len(res["cross_modal_claims"])
                summary["sources"]["crtsh"] = res["raw_count"]
            else:
                summary["sources"]["crtsh"] = 0
        except Exception as exc:
            summary["errors"]["crtsh"] = str(exc)

    if "market" in selected:
        try:
            res = fetch_market_series(query)
            store.add_source_documents([res["source_doc"]])
            if res.get("market_series"):
                store.add_market_series(res["market_series"])
                summary["market_series"] = len(res["market_series"])
            summary["sources"]["market"] = res["raw_count"]
        except Exception as exc:
            summary["errors"]["market"] = str(exc)

    # Ensure a target Entity exists if OSINT returned watchlist_hits or media_mentions
    if (summary["watchlist_hits"] > 0 or summary["media_mentions"] > 0) and store.get_df("entities").empty:
        tgt_id = f"TARGET_{hashlib.md5(query.strip().lower().encode('utf-8')).hexdigest()[:10]}"
        store.add_entities(
            [
                Entity(
                    entity_id=tgt_id,
                    name=query.strip(),
                    entity_type=EntityType.ORGANIZATION,
                    source_id=f"OSINT_TARGET_{_hash_payload(query)[:8]}",
                    evidence_tier=EvidenceTier.CIRCUMSTANTIAL,
                )
            ]
        )

    # Optional automatic chaining: trace discovered BTC and ETH wallets on-chain
    if effective_auto_trace and summary["discovered_crypto_addresses"]:
        trace_targets = [
            (addr, chain)
            for addr, chain in summary["discovered_crypto_addresses"]
            if chain in ("BTC", "ETH")
        ]
        for addr, chain in trace_targets[:max_auto_trace]:
            try:
                c_res = fetch_blockstream_or_crypto_address(addr, chain=chain)
                store.add_source_documents([c_res["source_doc"]])
                if c_res["entities"]:
                    store.add_entities(c_res["entities"])
                if c_res["relationships"]:
                    store.add_relationships(c_res["relationships"])
                if c_res["crypto_transactions"]:
                    store.add_crypto_transactions(c_res["crypto_transactions"])
                summary["auto_traced_addresses"].append(addr)
                summary["sources"]["crypto"] = summary["sources"].get("crypto", 0) + c_res["raw_count"]
            except Exception as exc:
                summary["errors"][f"crypto:{addr}"] = str(exc)

    store.log_audit(
        "osint_enrichment",
        "query",
        query,
        {"sources": summary["sources"], "errors": summary["errors"]},
        actor="osint_connector",
    )
    return summary
