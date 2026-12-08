"""Find personal data and protect it before it is shared."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

import pandas as pd

_VALUE_PATTERNS = {
    "email": re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$"),
    "Egyptian mobile": re.compile(r"^(\+?20|0)1[0125]\d{8}$"),
    "international phone": re.compile(r"^\+\d{9,15}$"),
    "national ID": re.compile(r"^[23]\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{7}$"),
    "IP address": re.compile(r"^((25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(25[0-5]|2[0-4]\d|1?\d?\d)$"),
}
_NAME_PATTERN = re.compile(
    r"(^|_|\s)(name|full.?name|first.?name|last.?name|e.?mail|phone|mobile|address|national.?id|ssn|passport|iban|"
    r"card.?number|birth.?date|dob)($|_|\s)|الاسم|الهاتف|الموبايل|العنوان|الرقم القومي", re.IGNORECASE)


def _is_card(text: str) -> bool:
    digits = re.sub(r"[ -]", "", text)
    if not (digits.isdigit() and 13 <= len(digits) <= 19):
        return False
    total = 0
    for position, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if position % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def find_personal_data(df: pd.DataFrame) -> dict[str, str]:
    """Return {column: reason}. A screening aid: it can miss things."""
    found = {}
    for column in df.columns:
        sample = df[column].dropna().head(300)
        text = sample.map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip())
        for label, pattern in _VALUE_PATTERNS.items():
            if len(text) and text.str.replace(" ", "").map(lambda v: bool(pattern.match(v))).mean() > 0.6:
                found[column] = f"values look like {label}"
                break
        else:
            if len(text) and text.map(_is_card).mean() > 0.8:
                found[column] = "values look like payment card numbers"
            elif _NAME_PATTERN.search(str(column)):
                found[column] = "column name suggests personal data"
    return found


def protect(df: pd.DataFrame, columns: list[str], method: str = "pseudonym", key: bytes | None = None) -> pd.DataFrame:
    """Drop, mask or replace values with keyed pseudonyms (equal values stay equal)."""
    if method not in ("drop", "mask", "pseudonym"):
        raise ValueError("Method must be drop, mask or pseudonym.")
    columns = [c for c in columns if c in df]
    if method == "drop":
        return df.drop(columns=columns)
    key = key or secrets.token_bytes(32)  # not stored, so pseudonyms cannot be rebuilt later
    result = df.copy()
    for column in columns:
        if method == "mask":
            change = lambda v: str(v)[:2] + "•" * max(len(str(v)) - 2, 3)
        else:
            change = lambda v: "id_" + hmac.new(key, str(v).encode(), hashlib.sha256).hexdigest()[:12]
        result[column] = result[column].map(change, na_action="ignore")
    return result
