# -*- coding: utf-8 -*-
"""Water-meter query routing and request/response channel.

The channel is deliberately small: the voice thread owns request(), the camera
thread owns publish(). A request means "look again now", not "recall the last
scene answer"; freshness is part of the meter-query semantics.
"""
from __future__ import annotations

import queue
import re
import threading
import time

_METER_PAT = re.compile(r"水表.*(?:读数|多少|几个字|几个字了)|(?:读数|多少|几个字|几个字了).*水表")
_ANSWER_PAT = re.compile(r"读数(?:是|为)[零一二三四五六七八九十百千万亿两\d]")
_PUNCT_PAT = re.compile(r"[\s\u3000，。！？；：、,.!?;:]+")

_CN_DIGITS = "零一二三四五六七八九"


def compact_text(text: str) -> str:
    return _PUNCT_PAT.sub("", text or "")


def canonical_meter_text(text: str) -> str:
    compact = compact_text(text)
    return (compact
            .replace("水标", "水表")
            .replace("随表", "水表")
            .replace("水錶", "水表")
            .replace("读书", "读数")
            .replace("度数", "读数"))


def is_meter_query(text: str) -> bool:
    canonical = canonical_meter_text(text)
    if "立方米" in canonical or _ANSWER_PAT.search(canonical):
        return False
    return bool(_METER_PAT.search(canonical))


def int_to_chinese(n: int) -> str:
    """Convert a non-negative integer to spoken Chinese digits."""
    n = int(n)
    if n == 0:
        return "零"

    def four_section(x: int) -> str:
        units = ("", "十", "百", "千")
        out = []
        zero_pending = False
        digits = []
        while x:
            digits.append(x % 10)
            x //= 10
        for pos in range(len(digits) - 1, -1, -1):
            d = digits[pos]
            if d == 0:
                zero_pending = bool(out)
                continue
            if zero_pending:
                out.append("零")
                zero_pending = False
            if not (pos == 1 and d == 1 and not out):
                out.append(_CN_DIGITS[d])
            out.append(units[pos])
        return "".join(out)

    sections = []
    unit_names = ("", "万", "亿")
    x = n
    while x:
        sections.append(x % 10000)
        x //= 10000
    parts = []
    nonzero_higher = False
    for idx in range(len(sections) - 1, -1, -1):
        sec = sections[idx]
        if sec == 0:
            continue
        if nonzero_higher and sec < 1000:
            parts.append("零")
        parts.append(four_section(sec) + unit_names[idx])
        nonzero_higher = True
    return "".join(parts)


class MeterRequestChannel:
    """One outstanding meter request at a time, voice-thread owned."""

    def __init__(self):
        self.request_event = threading.Event()
        self._responses = queue.Queue()

    def request(self, timeout: float = 60.0) -> dict:
        while True:
            try:
                self._responses.get_nowait()
            except queue.Empty:
                break
        started = time.time()
        self.request_event.set()
        try:
            result = self._responses.get(timeout=timeout)
            result["wait_s"] = round(time.time() - started, 2)
            return result
        except queue.Empty:
            self.request_event.clear()
            return {
                "type": "meter_reading",
                "status": "timeout",
                "refused": True,
                "refusal_reason": "camera daemon did not return a meter reading in time",
                "wait_s": round(time.time() - started, 2),
            }

    def publish(self, result: dict) -> None:
        self._responses.put(result)


def number_to_chinese(value) -> str:
    """Convert an integer or simple decimal reading to spoken Chinese digits."""
    rounded = round(float(value), 3)
    if rounded.is_integer():
        return int_to_chinese(int(rounded))
    text = ("%.3f" % rounded).rstrip("0").rstrip(".")
    integer_text, fraction_text = text.split(".", 1)
    fraction_spoken = "".join(_CN_DIGITS[int(ch)] for ch in fraction_text)
    return int_to_chinese(int(integer_text)) + "点" + fraction_spoken


def format_meter_response(result: dict) -> str:
    value = result.get("value")
    if value is not None and not result.get("refused"):
        spoken = number_to_chinese(value)
        gates = result.get("confidence_gates") or {}
        if gates.get("wheelnet") and int(gates.get("decimal_places") or 0) == 0:
            return "水表整数读数是%s立方米，实时观察。" % spoken
        if gates.get("wheelnet") and not float(value).is_integer():
            return "水表读数约为%s立方米，实时观察。" % spoken
        return "水表读数是%s立方米，实时观察。" % spoken
    reason = result.get("refusal_reason") or result.get("status") or "读数不可靠"
    if result.get("status") == "timeout":
        return "摄像头暂时没有及时回答，我无法可靠读取水表。"
    return "我现在看不清或无法确认水表字轮，所以没有可靠读数。"


def parse_box(text: str | None):
    if not text:
        return None
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 4:
        raise ValueError("box must have four comma-separated integers")
    if not (parts[2] > parts[0] and parts[3] > parts[1]):
        raise ValueError("box has empty area")
    return tuple(parts)


def parse_quad(text: str | None):
    if not text:
        return None
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 8:
        raise ValueError("quad must have eight comma-separated integers")
    return tuple((parts[i], parts[i + 1]) for i in range(0, 8, 2))


def parse_rotations(text: str | None):
    if not text:
        return (0, 90, 180, 270)
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    return vals or (0,)
