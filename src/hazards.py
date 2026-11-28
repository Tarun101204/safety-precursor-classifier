import re
from typing import Dict, List


OUTCOME_PATTERNS: List[re.Pattern] = [
    re.compile(r"\bfatal(?:ly|ity|ities)?\b", re.IGNORECASE),
    re.compile(r"\bdied\b", re.IGNORECASE),
    re.compile(r"\bdeath\b", re.IGNORECASE),
    re.compile(r"\bdead\b", re.IGNORECASE),
    re.compile(r"\bdeceased\b", re.IGNORECASE),
    re.compile(r"\bkill(?:ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bcoroner\b", re.IGNORECASE),
    re.compile(r"\bautopsy\b", re.IGNORECASE),
    re.compile(r"\bmorgue\b", re.IGNORECASE),
    re.compile(r"\bpronounced\b", re.IGNORECASE),
    re.compile(r"\bdoa\b", re.IGNORECASE),
    re.compile(r"\bamputat(?:ed|ion|ions|ing)?\b", re.IGNORECASE),
    re.compile(r"\bsever(?:ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bparalyz(?:ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bparalysis\b", re.IGNORECASE),
    re.compile(r"\bpermanently?\s+(?:disabled|disability)\b", re.IGNORECASE),
    re.compile(r"\bpermanent\s+(?:partial|total)\s+disability\b", re.IGNORECASE),
    re.compile(r"\bloss\s+of\s+(?:life|limb|finger|thumb|hand|arm|leg|eye|sight|vision)\b", re.IGNORECASE),
    re.compile(r"\bairlift(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bmedevac\b", re.IGNORECASE),
    re.compile(r"\blife\s*flight\b", re.IGNORECASE),
    re.compile(r"\bhospital(?:ized|ization)?\b", re.IGNORECASE),
    re.compile(r"\bicu\b", re.IGNORECASE),
    re.compile(r"\bcpr\b", re.IGNORECASE),
    re.compile(r"\bsuccumb(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bexpire(?:d)?\b", re.IGNORECASE),
    re.compile(r"\bfamily\s+notified\b", re.IGNORECASE),
    re.compile(r"\belectrocut(?:ed|ing|ion)\b", re.IGNORECASE),
    re.compile(r"\bvictim(?:s)?\b", re.IGNORECASE),
    re.compile(r"\binvestigat(?:e|ed|ing|ion|ions)\b", re.IGNORECASE),
    re.compile(r"\binjur(?:y|ies|ed)\b", re.IGNORECASE),
    re.compile(r"\bhernia(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bfingertip(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bknuckle(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bpartial(?:ly)?\b", re.IGNORECASE),
    re.compile(r"\bgroin\b", re.IGNORECASE),
    re.compile(r"\babdomen\b", re.IGNORECASE),
    re.compile(r"\bstomach\b", re.IGNORECASE),
    re.compile(r"\b(?:passed\s+away|drown(?:ed|ing)?)\b", re.IGNORECASE),
    re.compile(r"\b(?:umbilical|abdominal|diagnosed)\b", re.IGNORECASE),
    re.compile(r"\btoes\b", re.IGNORECASE),
]

HAZARD_GROUPS: Dict[str, List[str]] = {
    "Struck-By / Falling Object": [
        "roof fall",
        "rib fall",
        "rock fall",
        "falling",
        "fell",
        "struck",
        "boulder",
        "slab",
        "brow",
        "highwall",
        "loose rock",
        "drawpoint",
    ],
    "Caught-In / Machinery & Pinch": [
        "conveyor",
        "roller",
        "pulley",
        "pinch",
        "crushed",
        "caught",
        "entangled",
        "auger",
        "crusher",
        "belt",
        "unguarded",
        "guard",
    ],
    "Mobile Equipment & Haulage": [
        "haulage",
        "haul truck",
        "shuttle car",
        "loader",
        "scoop",
        "bulldozer",
        "dozer",
        "forklift",
        "bolter",
        "continuous miner",
        "brake",
        "runaway",
        "overturn",
        "rolled",
    ],
    "Electrical & Arc Energy": [
        "voltage",
        "volt",
        "energized",
        "electrical",
        "cable",
        "arc",
        "breaker",
        "transformer",
        "shock",
        "electrocution",
        "lockout",
        "tagout",
    ],
    "Fall From Height": [
        "ladder",
        "scaffold",
        "platform",
        "harness",
        "lanyard",
        "catwalk",
        "shaft",
        "raise",
        "edge",
        "elevation",
    ],
    "Fire / Explosion / Gas": [
        "explosion",
        "methane",
        "ignition",
        "fire",
        "blast",
        "detonator",
        "explosive",
        "oxygen",
        "fumes",
        "smoke",
    ],
}

OUTCOME_TOKEN_SET = {
    "fatal",
    "fatally",
    "fatality",
    "fatalities",
    "died",
    "death",
    "dead",
    "deceased",
    "killed",
    "kill",
    "coroner",
    "autopsy",
    "morgue",
    "pronounced",
    "doa",
    "amputated",
    "amputation",
    "amputations",
    "severed",
    "paralyzed",
    "paralysis",
    "airlifted",
    "medevac",
    "hospitalized",
    "hospital",
    "icu",
    "cpr",
    "succumbed",
    "expired",
    "electrocuted",
    "electrocution",
    "victim",
    "victims",
    "investigation",
    "investigating",
    "injury",
    "injuries",
    "injured",
    "hernia",
    "fingertip",
    "knuckle",
    "partial",
    "groin",
    "abdomen",
    "stomach",
    "toes",
    "drowned",
    "drowning",
    "umbilical",
    "abdominal",
    "diagnosed",
    "passed",
}


def clean_narrative(text: str) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def mask_outcome_terms(text: str) -> str:
    masked = clean_narrative(text)
    for pattern in OUTCOME_PATTERNS:
        masked = pattern.sub(" ", masked)
    return re.sub(r"\s+", " ", masked).strip()


def extract_hazards(text: str) -> List[str]:
    lowered = clean_narrative(text).lower()
    matched: List[str] = []
    for category, keywords in HAZARD_GROUPS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in keywords):
            matched.append(category)
    return matched


def classify_feature_type(ngram: str) -> str:
    tokens = ngram.lower().split()
    if any(tok in OUTCOME_TOKEN_SET for tok in tokens):
        return "outcome_leakage"
    all_hazard_words = {
        word
        for keywords in HAZARD_GROUPS.values()
        for kw in keywords
        for word in kw.split()
    }
    if any(tok in all_hazard_words for tok in tokens):
        return "physical_hazard"
    return "operational_context"
