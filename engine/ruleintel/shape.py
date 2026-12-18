"""Shape abstraction for shadow mining.

The abstractor produces signatures only.  It never rewrites the stored shadow
text: original evidence remains byte-for-byte available on ShadowEvent.text.
"""
from __future__ import annotations

import re


class ShapeAbstractor:
    """Replace numeric values by typed, unit- and dimension-preserving tokens."""

    UNIT_SPECS = {
        "m/s²": ("acceleration", "L/T²"),
        "m/s^2": ("acceleration", "L/T²"),
        "米每二次方秒": ("acceleration", "L/T²"),
        "m/s": ("velocity", "L/T"),
        "kg": ("mass", "M"),
        "千克": ("mass", "M"),
        "N": ("force", "M*L/T²"),
        "牛": ("force", "M*L/T²"),
        "J": ("work", "M*L²/T²"),
        "焦耳": ("work", "M*L²/T²"),
        "W": ("power", "M*L²/T³"),
        "瓦": ("power", "M*L²/T³"),
        "s": ("time", "T"),
        "秒": ("time", "T"),
        "min": ("time", "T"),
        "分钟": ("time", "T"),
        "m": ("length", "L"),
        "米": ("length", "L"),
        "%": ("ratio", "1"),
        "℃": ("temperature", "Θ"),
    }

    CANONICAL_UNITS = {
        "m/s^2": "m/s²",
        "米每二次方秒": "m/s²",
        "千克": "kg",
        "牛": "N",
        "焦耳": "J",
        "瓦": "W",
        "秒": "s",
        "分钟": "min",
        "米": "m",
    }

    _NUMBER = r"-?\d+(?:\.\d+)?"

    def __init__(self) -> None:
        units = sorted(self.UNIT_SPECS, key=len, reverse=True)
        unit_pattern = "|".join(re.escape(unit) for unit in units)
        self.quantity_re = re.compile(rf"(?<![A-Za-z0-9_/])({self._NUMBER})\s*({unit_pattern})")
        self.ordinal_re = re.compile(rf"(?<![A-Za-z0-9_/])({self._NUMBER})\s*号")
        self.bare_number_re = re.compile(rf"(?<![A-Za-z0-9_/<])({self._NUMBER})(?![A-Za-z0-9_>])")

    @staticmethod
    def token(kind: str, unit: str, dimension: str) -> str:
        return f"<NUM:{kind}:{unit}:{dimension}>"

    def abstract(self, text: str) -> str:
        """Return the shape string used for signatures, leaving ``text`` untouched."""

        def quantity_replacement(match: re.Match[str]) -> str:
            unit = match.group(2)
            canonical = self.CANONICAL_UNITS.get(unit, unit)
            kind, dimension = self.UNIT_SPECS[unit]
            return self.token(kind, canonical, dimension)

        shaped = self.quantity_re.sub(quantity_replacement, text)
        shaped = self.ordinal_re.sub(lambda m: self.token("ordinal", "号", "1"), shaped)
        shaped = self.bare_number_re.sub(lambda m: self.token("dimensionless", "1", "1"), shaped)
        return "".join(ch for ch in shaped if not ch.isspace() and ch not in "，。,.？?！!")

    @staticmethod
    def has_measurement_quantity(shaped: str) -> bool:
        return bool(re.search(r"<NUM:(?!ordinal\b|dimensionless\b)", shaped))
