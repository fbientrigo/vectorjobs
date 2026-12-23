"""Regex-based hard-skill detector for Chilean job postings.

Only covers obvious, unambiguous named hard skills. Domain skills
(e.g. "gestión de inventario") require a trained model — not in scope here.
"""

from __future__ import annotations

import re

SKILL_DICT_VERSION = "v0.1"

# (literal_probe, pattern, normalized_name) — order matters for overlapping patterns.
# More specific patterns (e.g. "power bi") come before generic substrings.
# literal_probe is a lowercase substring guaranteed to appear in any match so
# non-matching text skips the regex check.
_RAW_SKILLS: list[tuple[str, str, str]] = [
    ("power", r"\bpower\s*bi\b", "Power BI"),
    ("google", r"\bgoogle\s*workspace\b", "Google Workspace"),
    ("microsoft", r"\bmicrosoft\s*office\b", "Microsoft Office"),
    ("office", r"\bms\s*office\b", "Microsoft Office"),
    ("powerpoint", r"\bpowerpoint\b", "PowerPoint"),
    ("word", r"\bword\b", "Word"),
    ("excel", r"\bexcel\b", "Excel"),
    ("office", r"\boffice\b", "Microsoft Office"),
    ("salesforce", r"\bsalesforce\b", "Salesforce"),
    ("tableau", r"\btableau\b", "Tableau"),
    ("sap", r"\bsap\b", "SAP"),
    ("erp", r"\berp\b", "ERP"),
    ("crm", r"\bcrm\b", "CRM"),
    ("sql", r"\bsql\b", "SQL"),
    ("python", r"\bpython\b", "Python"),
    ("javascript", r"\bjavascript\b", "JavaScript"),
    ("java", r"\bjava\b", "Java"),
    ("git", r"\bgit\b", "Git"),
    ("aws", r"\baws\b", "AWS"),
    ("gcp", r"\bgcp\b", "GCP"),
    ("autocad", r"\bautocad\b", "AutoCAD"),
    ("ingl", r"\bingl[eé]s\b", "Inglés"),
    ("english", r"\benglish\b", "Inglés"),
]

_COMPILED: list[tuple[str, re.Pattern[str], str]] = [
    (probe, re.compile(pattern, re.IGNORECASE), name)
    for probe, pattern, name in _RAW_SKILLS
]


def match_skills(text: str) -> tuple[list[str], list[str]]:
    """Return (raw_matches, normalized_names) found in text.

    Each normalized skill appears at most once per call.
    """
    if not text:
        return [], []
    text_lower = text.lower()
    raw_matches: list[str] = []
    normalized: list[str] = []
    seen: set[str] = set()
    for probe, pattern, name in _COMPILED:
        if name in seen or probe not in text_lower:
            continue
        m = pattern.search(text)
        if m:
            raw_matches.append(m.group())
            normalized.append(name)
            seen.add(name)
    return raw_matches, normalized
