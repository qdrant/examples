#!/usr/bin/env python3
"""Paired bootstrap over the 76 questions in the saved experiment results.

Standard library only. Run from this directory after `run.py` has written its
output, or use the saved results in `results/`.
"""

import argparse
import json
import random
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
COMPARISONS = [
    ("fixed_128_0", "fixed_128_32", "recall"),
    ("fixed_128_0", "fixed_128_32", "full_evidence"),
    ("recursive_128_0", "semantic_128_0", "recall"),
    ("recursive_128_0", "semantic_128_0", "full_evidence"),
]


def scores(results: Path, name: str, metric: str) -> dict[str, float]:
    queries = json.loads((results / f"{name}-queries.json").read_text())
    return {q["question_id"]: float(q["scores"][metric]) for q in queries}


def interval(
    base: dict[str, float], other: dict[str, float], resamples: int, seed: int
) -> tuple[float, float, float]:
    """Mean paired difference (other minus base) and its 95% bootstrap interval."""
    diffs = [other[key] - base[key] for key in sorted(base)]
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(resamples)
    )
    lower = means[int(0.025 * resamples)]
    upper = means[int(0.975 * resamples) - 1]
    return sum(diffs) / len(diffs), lower, upper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    for base, other, metric in COMPARISONS:
        mean, lower, upper = interval(
            scores(args.results, base, metric),
            scores(args.results, other, metric),
            args.resamples,
            args.seed,
        )
        print(
            f"{base} -> {other}, {metric}: "
            f"{mean * 100:+.1f} points (95% interval {lower * 100:+.1f} to {upper * 100:+.1f})"
        )


if __name__ == "__main__":
    main()
