"""L1: Anti-memorization masking replacing company names, tickers, years, and dates."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import TICKER_META_PATH

# Legal & generic corporate suffixes stripped when extracting brand stems from SEC titles
LEGAL_STOPWORDS = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies",
    "ltd", "limited", "plc", "llc", "lp", "llp", "nv", "sa", "ag", "se", "group",
    "holdings", "holding", "international", "intl", "global", "technologies",
    "technology", "solutions", "systems", "services", "industries", "industrial",
    "enterprises", "financial", "bancorp", "bank", "trust", "properties", "realty",
    "resources", "energy", "partners", "capital", "management", "america", "american",
    "united", "states", "national", "first", "new", "the", "and", "of", "for", "de",
    "del", "class", "common", "stock", "stores", "brands", "products", "health",
    "healthcare", "medical", "pharma", "pharmaceuticals", "biosciences", "therapeutics",
    "communications", "networks", "semiconductor", "semiconductors", "electronics",
    "electric", "power", "water", "airlines", "motors", "foods", "beverage",
}

# Explicit alias map for major brands whose headline names differ from ticker / legal stem
BRAND_ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple", "iPhone", "iPad", "MacBook"],
    "MSFT": ["Microsoft", "Azure", "Windows"],
    "NVDA": ["Nvidia", "GeForce"],
    "AVGO": ["Broadcom", "Avago"],
    "ORCL": ["Oracle"],
    "CRM": ["Salesforce"],
    "ADBE": ["Adobe"],
    "CSCO": ["Cisco"],
    "ACN": ["Accenture"],
    "INTC": ["Intel"],
    "IBM": ["IBM", "International Business Machines"],
    "TXN": ["Texas Instruments"],
    "QCOM": ["Qualcomm"],
    "AMD": ["AMD", "Advanced Micro Devices"],
    "AMAT": ["Applied Materials"],
    "LRCX": ["Lam Research"],
    "KLAC": ["KLA", "KLA-Tencor"],
    "MU": ["Micron"],
    "ADI": ["Analog Devices"],
    "INTU": ["Intuit", "TurboTax", "QuickBooks"],
    "NOW": ["ServiceNow"],
    "SNPS": ["Synopsys"],
    "CDNS": ["Cadence Design", "Cadence"],
    "HPQ": ["HP", "Hewlett-Packard", "Hewlett Packard"],
    "HPE": ["Hewlett Packard Enterprise", "HPE"],
    "XRX": ["Xerox"],
    "STX": ["Seagate"],
    "WDC": ["Western Digital"],
    "NTAP": ["NetApp"],
    "AKAM": ["Akamai"],
    "UNH": ["UnitedHealth", "United Healthcare", "Optum"],
    "JNJ": ["Johnson & Johnson", "Johnson and Johnson"],
    "LLY": ["Eli Lilly", "Lilly"],
    "ABBV": ["AbbVie"],
    "MRK": ["Merck"],
    "PFE": ["Pfizer"],
    "TMO": ["Thermo Fisher"],
    "ABT": ["Abbott Laboratories", "Abbott"],
    "DHR": ["Danaher"],
    "AMGN": ["Amgen"],
    "BMY": ["Bristol-Myers", "Bristol Myers Squibb"],
    "GILD": ["Gilead"],
    "BIIB": ["Biogen"],
    "CVS": ["CVS Health", "CVS"],
    "CI": ["Cigna"],
    "ELV": ["Elevance", "Anthem"],
    "HUM": ["Humana"],
    "MDT": ["Medtronic"],
    "SYK": ["Stryker"],
    "BSX": ["Boston Scientific"],
    "ISRG": ["Intuitive Surgical"],
    "VRTX": ["Vertex Pharmaceuticals", "Vertex"],
    "REGN": ["Regeneron"],
    "ZTS": ["Zoetis"],
    "BDX": ["Becton Dickinson", "BD"],
    "BAX": ["Baxter"],
    "WBA": ["Walgreens", "Walgreens Boots"],
    "ALGN": ["Align Technology", "Invisalign"],
    "ILMN": ["Illumina"],
    "DXCM": ["DexCom", "Dexcom"],
    "JPM": ["JPMorgan", "JP Morgan", "J.P. Morgan", "Chase"],
    "BAC": ["Bank of America", "BofA"],
    "WFC": ["Wells Fargo"],
    "C": ["Citigroup", "Citibank", "Citi"],
    "GS": ["Goldman Sachs", "Goldman"],
    "MS": ["Morgan Stanley"],
    "BLK": ["BlackRock"],
    "SCHW": ["Charles Schwab", "Schwab"],
    "AXP": ["American Express", "Amex"],
    "V": ["Visa"],
    "MA": ["Mastercard", "MasterCard"],
    "PYPL": ["PayPal", "Venmo"],
    "COF": ["Capital One"],
    "USB": ["U.S. Bancorp", "US Bancorp", "U.S. Bank"],
    "PNC": ["PNC Financial", "PNC Bank"],
    "TFC": ["Truist", "BB&T", "SunTrust"],
    "BK": ["BNY Mellon", "Bank of New York"],
    "STT": ["State Street"],
    "KEY": ["KeyCorp", "KeyBank"],
    "RF": ["Regions Financial", "Regions"],
    "MET": ["MetLife"],
    "PRU": ["Prudential"],
    "AFL": ["Aflac"],
    "AIG": ["AIG", "American International Group"],
    "TRV": ["Travelers"],
    "ALL": ["Allstate"],
    "CB": ["Chubb"],
    "MMC": ["Marsh McLennan", "Marsh & McLennan"],
    "AON": ["Aon"],
    "WU": ["Western Union"],
    "AMZN": ["Amazon", "AWS"],
    "TSLA": ["Tesla"],
    "HD": ["Home Depot"],
    "LOW": ["Lowe's", "Lowes"],
    "MCD": ["McDonald's", "McDonalds"],
    "SBUX": ["Starbucks"],
    "NKE": ["Nike"],
    "TGT": ["Target"],
    "TJX": ["TJX", "T.J. Maxx", "Marshalls"],
    "ROST": ["Ross Stores"],
    "BKNG": ["Booking Holdings", "Booking.com", "Priceline"],
    "MAR": ["Marriott"],
    "HLT": ["Hilton"],
    "CCL": ["Carnival"],
    "RCL": ["Royal Caribbean"],
    "F": ["Ford Motor", "Ford"],
    "GM": ["General Motors"],
    "ORLY": ["O'Reilly Automotive", "O'Reilly"],
    "AZO": ["AutoZone"],
    "DG": ["Dollar General"],
    "DLTR": ["Dollar Tree"],
    "BBY": ["Best Buy"],
    "M": ["Macy's", "Macys"],
    "KSS": ["Kohl's", "Kohls"],
    "VFC": ["VF Corp", "V.F. Corp"],
    "YUM": ["Yum! Brands", "Yum Brands"],
    "CMG": ["Chipotle"],
    "EBAY": ["eBay", "Ebay"],
    "ETSY": ["Etsy"],
    "LEN": ["Lennar"],
    "CAT": ["Caterpillar"],
    "DE": ["Deere & Company", "John Deere", "Deere"],
    "HON": ["Honeywell"],
    "GE": ["General Electric", "GE Aerospace", "GE Vernova"],
    "BA": ["Boeing"],
    "LMT": ["Lockheed Martin", "Lockheed"],
    "RTX": ["Raytheon", "RTX"],
    "NOC": ["Northrop Grumman"],
    "GD": ["General Dynamics"],
    "UNP": ["Union Pacific"],
    "CSX": ["CSX"],
    "NSC": ["Norfolk Southern"],
    "UPS": ["UPS", "United Parcel Service"],
    "FDX": ["FedEx"],
    "MMM": ["3M"],
    "EMR": ["Emerson Electric", "Emerson"],
    "ETN": ["Eaton"],
    "ITW": ["Illinois Tool Works"],
    "PH": ["Parker-Hannifin", "Parker Hannifin"],
    "CMI": ["Cummins"],
    "PCAR": ["PACCAR", "Paccar"],
    "AAL": ["American Airlines"],
    "DAL": ["Delta Air Lines", "Delta"],
    "UAL": ["United Airlines"],
    "LUV": ["Southwest Airlines"],
    "URI": ["United Rentals"],
    "WM": ["Waste Management"],
    "RSG": ["Republic Services"],
    "CTAS": ["Cintas"],
    "FAST": ["Fastenal"],
    "GOOGL": ["Alphabet", "Google", "YouTube"],
    "META": ["Meta Platforms", "Meta", "Facebook", "Instagram"],
    "NFLX": ["Netflix"],
    "DIS": ["Walt Disney", "Disney"],
    "CMCSA": ["Comcast", "NBCUniversal"],
    "T": ["AT&T"],
    "VZ": ["Verizon"],
    "TMUS": ["T-Mobile", "T-Mobile US"],
    "CHTR": ["Charter Communications", "Spectrum"],
    "EA": ["Electronic Arts"],
    "TTWO": ["Take-Two", "Take Two"],
    "OMC": ["Omnicom"],
    "IPG": ["Interpublic"],
    "PARA": ["Paramount", "ViacomCBS", "Viacom", "CBS"],
    "WBD": ["Warner Bros. Discovery", "Warner Bros", "Discovery"],
    "FOX": ["Fox Corp", "Fox Corporation", "21st Century Fox"],
    "NYT": ["New York Times"],
    "MTCH": ["Match Group"],
    "LYV": ["Live Nation"],
    "WMT": ["Walmart", "Wal-Mart"],
    "COST": ["Costco"],
    "PG": ["Procter & Gamble", "Procter and Gamble", "P&G"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke"],
    "PEP": ["PepsiCo", "Pepsi"],
    "PM": ["Philip Morris"],
    "MO": ["Altria"],
    "MDLZ": ["Mondelez", "Kraft Foods"],
    "CL": ["Colgate-Palmolive", "Colgate"],
    "KMB": ["Kimberly-Clark", "Kimberly Clark"],
    "GIS": ["General Mills"],
    "K": ["Kellogg", "Kellogg's", "Kellanova"],
    "CPB": ["Campbell Soup", "Campbell's"],
    "CAG": ["Conagra", "ConAgra"],
    "KHC": ["Kraft Heinz"],
    "HSY": ["Hershey", "Hershey's"],
    "SJM": ["J.M. Smucker", "Smucker"],
    "KR": ["Kroger"],
    "SYY": ["Sysco"],
    "EL": ["Estee Lauder", "Estée Lauder"],
    "CLX": ["Clorox"],
    "NWL": ["Newell Brands", "Newell"],
    "TSN": ["Tyson Foods"],
    "STZ": ["Constellation Brands"],
    "XOM": ["ExxonMobil", "Exxon Mobil", "Exxon"],
    "CVX": ["Chevron"],
    "COP": ["ConocoPhillips"],
    "EOG": ["EOG Resources"],
    "SLB": ["Schlumberger", "SLB"],
    "HAL": ["Halliburton"],
    "BKR": ["Baker Hughes"],
    "OXY": ["Occidental Petroleum", "Occidental"],
    "MPC": ["Marathon Petroleum"],
    "VLO": ["Valero"],
    "PSX": ["Phillips 66"],
    "DVN": ["Devon Energy"],
    "APA": ["APA Corp", "Apache Corp", "Apache"],
    "HES": ["Hess"],
    "KMI": ["Kinder Morgan"],
    "WMB": ["Williams Companies"],
    "OKE": ["ONEOK", "Oneok"],
    "NEE": ["NextEra Energy", "NextEra"],
    "DUK": ["Duke Energy"],
    "SO": ["Southern Company"],
    "D": ["Dominion Energy", "Dominion"],
    "AEP": ["American Electric Power", "AEP"],
    "EXC": ["Exelon"],
    "SRE": ["Sempra"],
    "PCG": ["PG&E", "Pacific Gas"],
    "ED": ["Consolidated Edison", "Con Edison", "ConEd"],
    "XEL": ["Xcel Energy"],
    "PEG": ["PSEG", "Public Service Enterprise"],
    "WEC": ["WEC Energy"],
    "ES": ["Eversource"],
    "ETR": ["Entergy"],
    "FE": ["FirstEnergy"],
    "PPL": ["PPL Corp", "PPL"],
    "LIN": ["Linde", "Praxair"],
    "APD": ["Air Products"],
    "SHW": ["Sherwin-Williams", "Sherwin Williams"],
    "ECL": ["Ecolab"],
    "NEM": ["Newmont"],
    "FCX": ["Freeport-McMoRan", "Freeport McMoRan"],
    "NUE": ["Nucor"],
    "STLD": ["Steel Dynamics"],
    "DD": ["DuPont", "DowDuPont"],
    "PPG": ["PPG Industries"],
    "VMC": ["Vulcan Materials"],
    "MLM": ["Martin Marietta"],
    "ALB": ["Albemarle"],
    "CF": ["CF Industries"],
    "MOS": ["Mosaic"],
    "IP": ["International Paper"],
    "PKG": ["Packaging Corp", "Packaging Corporation"],
    "AMT": ["American Tower"],
    "PLD": ["Prologis"],
    "CCI": ["Crown Castle"],
    "EQIX": ["Equinix"],
    "PSA": ["Public Storage"],
    "SPG": ["Simon Property"],
    "O": ["Realty Income"],
    "WELL": ["Welltower"],
    "DLR": ["Digital Realty"],
    "AVB": ["AvalonBay"],
    "EQR": ["Equity Residential"],
    "VTR": ["Ventas"],
    "WY": ["Weyerhaeuser"],
    "BXP": ["Boston Properties", "BXP"],
    "SLG": ["SL Green"],
}

# Patterns for temporal masking
FULL_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*(?:19|20)\d{2})?\b",
    re.IGNORECASE,
)
NUMERIC_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/(?:19|20)?\d{2})\b")
YEAR_RE = re.compile(r"\b(?:199\d|20[0-2]\d)\b")
FY_RE = re.compile(r"\b(?:FY|CY|Q[1-4])['\-]?(?:199\d|20[0-2]\d|\d{2})\b", re.IGNORECASE)
APOS_YEAR_RE = re.compile(r"(?<!\w)'(?:0\d|1\d|2\d)\b")
PAREN_TICKER_RE = re.compile(
    r"\((?:NYSE|NASDAQ|AMEX|Symbol|Ticker)?:?\s*[A-Z]{1,5}(?:\.[A-Z])?\)"
)
DOLLAR_TICKER_RE = re.compile(r"\$([A-Z]{1,5})\b")


def load_ticker_meta(path: Path = TICKER_META_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_company_stems(title: str) -> list[str]:
    if not title:
        return []
    cleaned = re.sub(r"[/,\.\(\)'\"]", " ", title)
    tokens = [t.strip() for t in cleaned.split() if len(t.strip()) >= 3]
    out: list[str] = []
    # Full cleaned title prefix before legal words
    meaningful = [t for t in tokens if t.lower() not in LEGAL_STOPWORDS]
    if meaningful:
        phrase = " ".join(meaningful[:3])
        if len(phrase) >= 4:
            out.append(phrase)
        for tok in meaningful[:2]:
            if len(tok) >= 4 and tok.lower() not in {"corp", "tech", "home", "best", "auto", "air", "real", "gold", "west", "east", "north", "south", "data", "star", "core", "life", "care", "line", "plus", "next", "high"}:
                out.append(tok)
    return out


class TextMasker:
    """Masks company names, ticker symbols, years, and dates before sending text to an LLM."""

    def __init__(self, ticker_meta: dict[str, dict[str, Any]] | None = None) -> None:
        self.meta = ticker_meta if ticker_meta is not None else load_ticker_meta()
        self._ticker_patterns: dict[str, list[tuple[re.Pattern[str], bool]]] = {}

        # Global unambiguous multi-char brand names (sorted longest-first)
        global_names: set[str] = set()
        for tk, aliases in BRAND_ALIASES.items():
            for a in aliases:
                if len(a) >= 4:
                    global_names.add(a)
        sorted_global = sorted(global_names, key=len, reverse=True)
        self._global_brand_re = re.compile(
            r"\b(?:" + "|".join(re.escape(n) for n in sorted_global) + r")(?:'s|s')?\b",
            re.IGNORECASE,
        )

    def _get_patterns(self, ticker: str) -> list[re.Pattern[str]]:
        tk = ticker.upper().strip()
        if tk in self._ticker_patterns:
            return [p for p, _ in self._ticker_patterns[tk]]

        names: set[str] = set(BRAND_ALIASES.get(tk, []))
        sec_title = self.meta.get(tk, {}).get("title", "")
        names.update(_extract_company_stems(sec_title))

        patterns: list[tuple[re.Pattern[str], bool]] = []
        # 1. Exact ticker pattern (case-sensitive, avoids 10-K/8-K/S&P/U.S.)
        tk_re = re.compile(
            rf"(?<![A-Za-z0-9&/\-])\b{re.escape(tk)}\b(?:'s)?(?![A-Za-z0-9&/\-])"
        )
        patterns.append((tk_re, True))

        # 2. Company aliases/stems (longest first, case-insensitive)
        for nm in sorted(names, key=len, reverse=True):
            if len(nm) >= 2:
                p = re.compile(rf"\b{re.escape(nm)}(?:'s|s')?\b", re.IGNORECASE)
                patterns.append((p, False))

        self._ticker_patterns[tk] = patterns
        return [p for p, _ in patterns]

    def mask_text(self, text: str, ticker: str) -> str:
        """Replace corporate identifiers with [CORP] and dates/years with [DATE]/[YEAR]."""
        if not text:
            return ""
        s = str(text)

        # Mask explicit ticker tags and $TICKER notations first
        s = PAREN_TICKER_RE.sub("([CORP])", s)
        s = DOLLAR_TICKER_RE.sub("[CORP]", s)

        # Mask target ticker & company names/stems
        for pat in self._get_patterns(ticker):
            s = pat.sub("[CORP]", s)

        # Mask global unambiguous brand names
        s = self._global_brand_re.sub("[CORP]", s)

        # Mask dates and years
        s = NUMERIC_DATE_RE.sub("[DATE]", s)
        s = FULL_DATE_RE.sub("[DATE]", s)
        s = FY_RE.sub("[YEAR]", s)
        s = YEAR_RE.sub("[YEAR]", s)
        s = APOS_YEAR_RE.sub("[YEAR]", s)

        # Collapse repeated [CORP] tokens like "[CORP] ([CORP])"
        s = re.sub(r"(\[CORP\]\s*){2,}", "[CORP] ", s)
        s = re.sub(r"\[CORP\]\s*\(\[CORP\]\)", "[CORP]", s)
        return " ".join(s.split())
