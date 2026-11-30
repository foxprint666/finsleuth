"""Deterministic Adaptive Case-Profile Router for OSINT enrichment."""

from __future__ import annotations

import re
from dataclasses import dataclass

_BTC_ADDR_RE = re.compile(r"\b(?:[13][a-km-zA-HJ-NP-Z1-9]{25,34}|(?:bc1|tb1)[a-z0-9]{25,62})\b")
_ETH_ADDR_RE = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{1,63})+$")

_CRYPTO_KEYWORDS = (
    "tornado",
    "mixer",
    "tumbler",
    "lazarus",
    "garantex",
    "hydra",
    "sinbad",
    "chipmixer",
    "blender.io",
    "crypto",
    "bitcoin",
    "ethereum",
    "usdt",
    "tether",
    "wallet",
    "blockchain",
    "ransomware",
)

_AID_KEYWORDS = (
    "unicef",
    "fund",
    "relief",
    "mercy",
    "charity",
    "red cross",
    "icrc",
    "ifrc",
    "oxfam",
    "usaid",
    "undp",
    "unhcr",
    "wfp",
    "programme",
    "food",
    "refugee",
    "who",
    "world health",
    "ngo",
    "foundation",
    "humanitarian",
    "aid",
    "save the children",
    "doctors without borders",
)

_INDIA_KEYWORDS = (
    "pvt",
    "india",
    "bank",
    "airlines",
    "adani",
    "tata",
    "reliance",
    "infosys",
    "wipro",
    "hdfc",
    "icici",
    "sbi",
    "kingfisher",
    "satyam",
    "nirav",
    "mallya",
    "mumbai",
    "delhi",
    "bharat",
    "hindustan",
)

_ACCOUNTING_KEYWORDS = (
    "enron",
    "worldcom",
    "wirecard",
    "luckin",
    "theranos",
    "tyco",
    "lehman",
    "nmc health",
    "carillion",
    "evergrande",
    "olympus",
    "parmalat",
    "toshiba",
    "accounting",
    "audit",
    "10-k",
    "20-f",
    "restatement",
    "beneish",
    "delisted",
)

VALID_PROFILES = ("auto", "crypto", "accounting", "aid", "india", "corporate")


@dataclass(frozen=True)
class CaseProfileConfig:
    """Resolved OSINT routing configuration for an investigation query."""

    profile: str
    sources: list[str]
    gdelt_timespan: str
    auto_trace_crypto: bool
    notes: str


def _looks_like_crypto_address(query: str) -> bool:
    q = query.strip()
    if len(q) < 26 or " " in q:
        return False
    return bool(_BTC_ADDR_RE.fullmatch(q) or _ETH_ADDR_RE.fullmatch(q))


def _contains_keyword(q_lower: str, tokens: set[str], keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        if " " in kw or "-" in kw or "." in kw:
            if kw in q_lower:
                return True
        elif kw in tokens:
            return True
    return False


def resolve_case_profile(
    query: str,
    profile: str = "auto",
    sources_override: list[str] | None = None,
) -> CaseProfileConfig:
    """Deterministically resolve the OSINT source profile, GDELT timespan, and crypto auto-trace."""
    q_clean = query.strip()
    q_lower = q_clean.lower()
    tokens = set(re.findall(r"[a-z0-9]+", q_lower))
    req_profile = (profile or "auto").strip().lower()

    is_raw_crypto = _looks_like_crypto_address(q_clean)

    if req_profile == "auto":
        if is_raw_crypto or _BTC_ADDR_RE.search(q_clean) or _ETH_ADDR_RE.search(q_clean) or _contains_keyword(q_lower, tokens, _CRYPTO_KEYWORDS):
            resolved = "crypto"
            reason = "auto-detected crypto address, mixer, or crypto-sanctions target"
        elif _contains_keyword(q_lower, tokens, _AID_KEYWORDS):
            resolved = "aid"
            reason = "auto-detected aid/NGO/humanitarian keywords"
        elif _contains_keyword(q_lower, tokens, _INDIA_KEYWORDS):
            resolved = "india"
            reason = "auto-detected Indian entity/jurisdiction keywords"
        elif _contains_keyword(q_lower, tokens, _ACCOUNTING_KEYWORDS):
            resolved = "accounting"
            reason = "auto-detected historical/public accounting target"
        else:
            resolved = "corporate"
            reason = "default general corporate profile"
    elif req_profile in ("crypto", "accounting", "aid", "india", "corporate"):
        resolved = req_profile
        reason = f"explicit profile '{resolved}'"
    else:
        resolved = "corporate"
        reason = f"unknown profile '{req_profile}', fell back to 'corporate'"

    if resolved == "crypto":
        sources = ["crypto", "opensanctions", "gdelt"] if is_raw_crypto else ["opensanctions", "gdelt", "gleif"]
        gdelt_timespan = "2y"
        auto_trace = True
    elif resolved == "aid":
        sources = ["iati", "usaspending", "opensanctions", "gdelt", "gleif"]
        gdelt_timespan = "2y"
        auto_trace = False
    elif resolved == "india":
        sources = ["gleif", "opensanctions", "gdelt", "sec"]
        gdelt_timespan = "5y"
        auto_trace = False
    elif resolved == "accounting":
        sources = ["sec", "gleif", "opensanctions", "gdelt", "usaspending", "crtsh"]
        gdelt_timespan = "5y"
        auto_trace = False
    else:  # corporate
        sources = ["gleif", "usaspending", "sec", "gdelt", "opensanctions", "crtsh"]
        gdelt_timespan = "2y"
        auto_trace = False

    if sources_override is not None:
        sources = list(sources_override)
        reason = f"{reason}; sources overridden"
    elif _DOMAIN_RE.fullmatch(q_lower) and "crtsh" not in sources:
        sources.append("crtsh")

    return CaseProfileConfig(
        profile=resolved,
        sources=sources,
        gdelt_timespan=gdelt_timespan,
        auto_trace_crypto=auto_trace,
        notes=reason,
    )
