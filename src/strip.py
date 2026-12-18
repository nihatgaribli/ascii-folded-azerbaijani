"""Controlled spelling interventions for modern Latin-script Azerbaijani."""

import re
import unicodedata


LETTER_PAIRS = {
    "schwa": ("əƏ", "eE"),
    "dotless_i": ("ıİ", "iI"),
    "s_cedilla": ("şŞ", "sS"),
    "c_cedilla": ("çÇ", "cC"),
    "g_breve": ("ğĞ", "gG"),
    "o_diaeresis": ("öÖ", "oO"),
    "u_diaeresis": ("üÜ", "uU"),
}
TABLES = {name: str.maketrans(*pair) for name, pair in LETTER_PAIRS.items()}
TABLES["ascii"] = {key: value for table in TABLES.values() for key, value in table.items()}
DOT_AFTER_I = re.compile(r"(?<=[iIİı])\u0307+")


def standardize(text: str) -> str:
    """Use NFC and remove redundant combining dots after an i-family letter."""
    return DOT_AFTER_I.sub("", unicodedata.normalize("NFC", text))


def strip(text: str, scheme: str = "ascii") -> str:
    return standardize(text).translate(TABLES[scheme])


def az_lower(text: str) -> str:
    return standardize(text).translate(str.maketrans({"İ": "i", "I": "ı"})).lower()
