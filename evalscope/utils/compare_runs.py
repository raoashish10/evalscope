"""
compare_runs — compare full vs pruned benchmark results.

Usage::

    python -m evalscope.utils.compare_runs \\
        --full  ./results_full/ \\
        --pruned ./results_pruned/

Loads the JSON report files written by ``evalscope eval --output <dir>`` and
prints a side-by-side comparison: full score, pruned score, delta, and whether
the ranking between models is preserved.

Optional Spearman rank correlation requires scipy; falls back to a pure-Python
implementation if scipy is not installed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Report loading
# ---------------------------------------------------------------------------


def _load_scores(output_dir: str) -> Dict[str, float]:
    """Return {dataset_name: aggregate_score} from an evalscope output directory.

    evalscope writes one JSON file per Report object.  The schema is::

        {
          "dataset_name": "live_code_bench_pruned",
          "model_name":   "my-model",
          "score":        0.7143,   # top-level aggregate (first metric)
          ...
        }
    """
    scores: Dict[str, float] = {}
    report_files = glob.glob(os.path.join(output_dir, '**', '*.json'), recursive=True)
    for path in report_files:
        try:
            with open(path) as fh:
                data = json.load(fh)
            # Use dataset_name as the key; fall back to filename stem
            benchmark = data.get('dataset_name') or os.path.splitext(os.path.basename(path))[0]
            if 'score' in data and isinstance(data['score'], (int, float)):
                scores[benchmark] = float(data['score'])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return scores


# ---------------------------------------------------------------------------
# Rank correlation
# ---------------------------------------------------------------------------


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    """Spearman ρ — uses scipy if available, otherwise pure Python."""
    n = len(xs)
    if n < 2:
        return None
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(xs, ys)
        return float(rho)
    except ImportError:
        pass
    # Pure-Python fallback

    def _ranks(vals: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        for rank, idx in enumerate(order):
            ranks[idx] = float(rank + 1)
        return ranks

    rx, ry = _ranks(xs), _ranks(ys)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    den = (sum((r - mean_rx)**2 for r in rx) * sum((r - mean_ry)**2 for r in ry))**0.5
    return num / den if den else 0.0


# ---------------------------------------------------------------------------
# Main comparison
# ---------------------------------------------------------------------------


def compare(full_dir: str, pruned_dir: str) -> None:
    full_scores = _load_scores(full_dir)
    pruned_scores = _load_scores(pruned_dir)

    common = sorted(set(full_scores) & set(pruned_scores))
    only_full = sorted(set(full_scores) - set(pruned_scores))
    only_pruned = sorted(set(pruned_scores) - set(full_scores))

    if not common:
        print('No matching benchmark names found between the two directories.')
        print(f'  full:   {list(full_scores.keys())}')
        print(f'  pruned: {list(pruned_scores.keys())}')
        return

    # Table
    col_w = max(len(b) for b in common) + 2
    header = f"{'Benchmark':<{col_w}} {'Full':>8} {'Pruned':>8} {'Delta':>8}"
    print(header)
    print('-' * len(header))

    full_vals: List[float] = []
    pruned_vals: List[float] = []
    for b in common:
        f, p = full_scores[b], pruned_scores[b]
        delta = p - f
        sign = '+' if delta >= 0 else ''
        print(f'{b:<{col_w}} {f*100:>7.1f}% {p*100:>7.1f}% {sign}{delta*100:>6.1f}pp')
        full_vals.append(f)
        pruned_vals.append(p)

    # Rank correlation
    if len(common) >= 2:
        rho = _spearman(full_vals, pruned_vals)
        if rho is not None:
            print(f'\nSpearman ρ (full vs pruned): {rho:.3f}')
            if rho >= 0.9:
                print('Rankings are well-preserved (ρ ≥ 0.9).')
            elif rho >= 0.7:
                print('Rankings are mostly preserved (ρ ≥ 0.7) — minor reordering possible.')
            else:
                print('WARNING: ranking divergence detected (ρ < 0.7). Consider increasing prune_ratio.')

    if only_full:
        print(f'\nOnly in full results:   {only_full}')
    if only_pruned:
        print(f'Only in pruned results: {only_pruned}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare full vs pruned evalscope benchmark results.')
    parser.add_argument('--full', required=True, help='Output directory from full benchmark run.')
    parser.add_argument('--pruned', required=True, help='Output directory from pruned benchmark run.')
    args = parser.parse_args()
    compare(args.full, args.pruned)


if __name__ == '__main__':
    main()
