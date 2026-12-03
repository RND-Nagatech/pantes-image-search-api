"""Compatible with the legacy ASCII-hex field cipher used by Pantes Agent."""

from __future__ import annotations

import re

HEX_PAIRS = re.compile(r"^(?:[0-9a-f]{2})+$", re.IGNORECASE)


def encrypt_legacy_ascii(value: str, key: str) -> str:
    if len(key) < 2:
        raise ValueError("Encryption key must contain at least two characters")
    cursor = 0
    encoded = []
    for character in value:
        encoded.append(format(ord(character) + ord(key[cursor]), "x"))
        if cursor == len(key) - 1:
            cursor = 0
        cursor += 1
    return "".join(encoded).upper()


def decrypt_display_text(value: object, key: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if not HEX_PAIRS.fullmatch(text):
        return text
    if len(key) < 2:
        return None

    cursor = 0
    decoded = []
    for offset in range(0, len(text), 2):
        code = int(text[offset : offset + 2], 16) - ord(key[cursor])
        if code < 0 or code > 0xFFFF:
            return None
        decoded.append(chr(code))
        if cursor == len(key) - 1:
            cursor = 0
        cursor += 1

    result = "".join(decoded)
    if not result.strip() or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in result):
        return None
    if encrypt_legacy_ascii(result, key) != text.upper():
        return None
    return result.strip()
