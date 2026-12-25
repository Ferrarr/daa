"""
Usage:
    python algorithm.py < input_cases/1.json                # default: lagrangian
    python algorithm.py --greedy       < input_cases/1.json
    python algorithm.py --beam-search  < input_cases/1.json
    python algorithm.py --lagrangian   < input_cases/1.json
    python algorithm.py --beam-search --input input_cases/1.json --output results/beam_search/1.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from core import parse_tree
from source.greedy import greedy
from source.beam_search import beam_search
from source.lagrangian import lagrangian

METHODS = {
    "greedy": greedy,
    "beam-search": beam_search,
    "lagrangian": lagrangian,
}


def main():
    parser = argparse.ArgumentParser(description="Network containment solver")
    parser.add_argument("--greedy", action="store_true", help="use weighted-subtree greedy")
    parser.add_argument("--beam-search", action="store_true", help="use beam search")
    parser.add_argument("--lagrangian", action="store_true", help="use lagrangian (default)")
    parser.add_argument("--input", type=Path, help="input JSON file (default: stdin)")
    parser.add_argument("--output", type=Path, help="write JSONL here instead of stdout")
    args = parser.parse_args()

    if args.greedy:
        method = "greedy"
    elif args.beam_search:
        method = "beam-search"
    elif args.lagrangian:
        method = "lagrangian"
    else:
        method = "lagrangian"

    if args.input:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        raw = json.load(sys.stdin)

    tree = parse_tree(raw)
    schedule = METHODS[method](tree)

    if args.output:
        case_name = args.input.stem if args.input else "case"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({case_name: schedule}, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    else:
        print(json.dumps({"schedule": schedule}, separators=(",", ":")))


if __name__ == "__main__":
    main()
