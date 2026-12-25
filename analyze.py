"""Run every solver method over every case in input_cases/ and produce a report.

Writes:
    results/<method>/<case>.jsonl    one line: {"<case>": [moves]}
    results/summary.md               score + timing tables

Usage:
    python analyze.py
    python analyze.py --methods greedy lagrangian
    python analyze.py --input-dir input_cases --results-dir results
"""

import argparse
import json
import time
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


def score_schedule(data, schedule):
    """Replay a frontier-only schedule; return (saved_value, valid)."""
    n = data["n"]
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[data["parent"][v]].append(v)

    frontier = list(children[0])
    infected = bytearray(n)
    infected[0] = 1
    infected_value = data["values"][0]

    for vertex in schedule:
        if not frontier:
            break
        if type(vertex) is not int or vertex not in frontier:
            return 0, False
        following = []
        for u in frontier:
            if u != vertex:
                infected[u] = 1
                infected_value += data["values"][u]
                following.extend(children[u])
        frontier = following
    if frontier:
        return 0, False
    return sum(data["values"]) - infected_value, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("input_cases"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--methods", nargs="+", default=list(METHODS.keys()))
    args = parser.parse_args()

    case_files = sorted(
        (p for p in args.input_dir.glob("*.json") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    if not case_files:
        print(f"No cases found in {args.input_dir}")
        return

    cases = {int(fp.stem): json.loads(fp.read_text(encoding="utf-8")) for fp in case_files}

    # results[case][method] = (saved, total, elapsed, valid)
    results = {c: {} for c in cases}

    for method_name in args.methods:
        solver = METHODS[method_name]
        out_dir = args.results_dir / method_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for case_num, raw in cases.items():
            tree = parse_tree(raw)
            t0 = time.perf_counter()
            sched = solver(tree)
            elapsed = time.perf_counter() - t0

            (out_dir / f"{case_num}.jsonl").write_text(
                json.dumps({str(case_num): sched}, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )

            saved, valid = score_schedule(raw, sched)
            total = sum(raw["values"])
            results[case_num][method_name] = (saved, total, elapsed, valid)

    # ------------------------------------------------------------------
    # Summary markdown
    # ------------------------------------------------------------------
    methods = list(args.methods)
    lines = ["# Results Summary", ""]
    lines.append(f"Cases: {len(cases)}  |  Methods: {', '.join(methods)}")
    lines.append("")
    lines.append("## Per-case scores (% of total value saved)")
    lines.append("")

    header = "| Case | n | " + " | ".join(f"{m} (%)" for m in methods) + " | Best |"
    sep = "|---:|---:|" + "|".join(["---:"] * len(methods)) + "|---|"
    lines.append(header)
    lines.append(sep)

    totals = {m: 0.0 for m in methods}
    count = 0
    for case_num in sorted(cases.keys()):
        n = cases[case_num]["n"]
        row = results[case_num]
        cells = []
        scores = {}
        for m in methods:
            saved, total, _, valid = row[m]
            pct = (saved / total) if (valid and total > 0) else 0.0
            scores[m] = pct
            totals[m] += pct
            cells.append(f"{pct * 100:.3f}")
        best_m = max(methods, key=lambda m: scores[m])
        lines.append(f"| {case_num} | {n} | " + " | ".join(cells) + f" | {best_m} |")
        count += 1

    if count:
        mean_cells = [f"**{totals[m] / count * 100:.3f}**" for m in methods]
        lines.append("| **Mean** | | " + " | ".join(mean_cells) + " | |")

    lines.append("")
    lines.append("## Timing (seconds)")
    lines.append("")
    lines.append("| Case | " + " | ".join(methods) + " |")
    lines.append("|---:|" + "|".join(["---:"] * len(methods)) + "|")
    for case_num in sorted(cases.keys()):
        row = results[case_num]
        cells = [f"{row[m][2]:.3f}" for m in methods]
        lines.append(f"| {case_num} | " + " | ".join(cells) + " |")

    report_path = args.results_dir / "summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    for m in methods:
        print(f"  {m}: mean = {totals[m] / count * 100:.3f}%")


if __name__ == "__main__":
    main()
