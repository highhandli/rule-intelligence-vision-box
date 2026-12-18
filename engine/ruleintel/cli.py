"""Command-line demonstration entry point."""
from __future__ import annotations

import argparse
import json

from .system import RuleIntelligenceSystem


def main() -> int:
    parser = argparse.ArgumentParser(description="rule intelligence clean-room demo")
    parser.add_argument("text", nargs="*", help="input text; omit for the standard demo")
    parser.add_argument("--trace", action="store_true", help="print control-plane trace")
    args = parser.parse_args()
    system = RuleIntelligenceSystem()
    inputs = args.text or [
        "质量2kg，加速度10m/s²，求合力",
        "质量2kg，求合力",
        "3 m/s²",
        "湿度多少",
        "二号",
        "1+1=?",
    ]
    rows = []
    for text in inputs:
        response = system.ask(text)
        row = {"input": text, "status": response.status.value, "output": response.render()}
        if args.trace:
            row["trace"] = response.trace
        rows.append(row)
        print(f"{text}\n  -> [{response.status.value}] {response.render()}")
        if args.trace:
            print("  trace: " + " -> ".join(response.trace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
