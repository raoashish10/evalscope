"""
Stratified Discriminative Sampler (SDS) — benchmark item-selection utility.

This module provides a general-purpose pruning strategy for reducing benchmark
size while preserving evaluation signal.  It is intentionally framework-agnostic
so it can be reused across any benchmark adapter that calls ``sample_filter``.

Algorithm
---------
Given a calibration score matrix (item × model, binary or continuous):

1. **Difficulty** per item = mean score across calibration models.
2. **Discrimination** per item = pairwise disagreement fraction::

       disc(i) = (# model pairs that disagree on item i) / (# total pairs)

   Preferred over variance for binary scores: equally interpretable, slightly
   more robust to the small (3-model) calibration set, and easier to explain.

3. Partition items into ``n_strata`` contiguous difficulty bands (sorted by
   difficulty ascending: hard → easy).

4. Within each stratum, sample *without replacement* using weights::

       w(i) = disc_weight × disc(i) + 1.0

   The ``+1.0`` baseline ensures consensus items (disc = 0) retain a non-zero
   selection probability, reducing calibration-model bias for unseen models.

5. Enforce ``min_per_stratum`` items from every band regardless of weight, so
   the full difficulty range is covered even when discrimination signal is
   concentrated in one band.

Robustness note
---------------
Discrimination is estimated from a small calibration set (3 models in the
shipped data).  An item may be discriminative for the calibration models but
not for a fourth model with a different capability profile.  The
stratification + ``min_per_stratum`` floor partially compensates for this by
guaranteeing difficulty-range coverage independent of discrimination rank.

Usage::

    from evalscope.utils.pruning import StratifiedDiscriminativePruner

    pruner = StratifiedDiscriminativePruner(
        calibration_scores={0: [1.0, 1.0, 0.0], 1: [0.0, 0.0, 0.0], ...},
        prune_ratio=0.2,
    )
    selected_indices = pruner.select_indices()
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional


def _pairwise_disc(scores: List[float]) -> float:
    """Return the fraction of model pairs that give different scores on this item.

    For binary-scored items with n=3 models this yields 0 (all agree) or 2/3
    (one outlier).  For continuous scores the denominator is the same but
    disagreement is defined as ``scores[i] != scores[j]``.
    """
    n = len(scores)
    if n < 2:
        return 0.0
    n_pairs = n * (n - 1) // 2
    n_disagree = sum(1 for i in range(n) for j in range(i + 1, n) if scores[i] != scores[j])
    return n_disagree / n_pairs


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _weighted_sample_without_replacement(
    rng: random.Random,
    population: List[int],
    weights: List[float],
    k: int,
) -> List[int]:
    """Sample *k* distinct items with probability proportional to *weights*."""
    selected: List[int] = []
    pool = list(zip(population, weights))
    for _ in range(k):
        if not pool:
            break
        total = sum(w for _, w in pool)
        r = rng.random() * total
        cumsum = 0.0
        for j, (item, w) in enumerate(pool):
            cumsum += w
            if r <= cumsum:
                selected.append(item)
                pool.pop(j)
                break
    return selected


class StratifiedDiscriminativePruner:
    """Select a representative subset of benchmark items.

    Parameters
    ----------
    calibration_scores:
        Mapping ``{item_index: [score_model_0, score_model_1, ...]}``.  All
        lists must have the same length.  Values may be binary (0/1) or
        continuous, but the discrimination metric is most interpretable for
        binary pass/fail scores.
    prune_ratio:
        Fraction of items to *keep*.  ``0.2`` keeps 20 % of the benchmark.
        Must be in ``(0, 1]``.
    n_strata:
        Number of difficulty bands.  Default ``3`` (hard / medium / easy).
    disc_weight:
        Multiplier applied to each item's discrimination score when computing
        sampling weights within a stratum.  Higher values concentrate the
        evaluation budget on items where calibration models disagreed.
    min_per_stratum:
        Hard minimum on the number of items selected from each stratum.
        Prevents any difficulty band from being emptied when discrimination
        signal is concentrated elsewhere.
    random_state:
        Integer seed for reproducibility.  Pass ``None`` to use Python's
        global random state (non-deterministic across runs).
    """

    def __init__(
        self,
        calibration_scores: Dict[int, List[float]],
        prune_ratio: float = 0.2,
        n_strata: int = 3,
        disc_weight: float = 3.0,
        min_per_stratum: int = 5,
        random_state: Optional[int] = 42,
    ) -> None:
        if not 0 < prune_ratio <= 1:
            raise ValueError(f'prune_ratio must be in (0, 1], got {prune_ratio}')
        if n_strata < 1:
            raise ValueError(f'n_strata must be >= 1, got {n_strata}')

        self.calibration_scores = calibration_scores
        self.prune_ratio = prune_ratio
        self.n_strata = n_strata
        self.disc_weight = disc_weight
        self.min_per_stratum = min_per_stratum
        self.random_state = random_state

    def select_indices(self) -> List[int]:
        """Return a sorted list of item indices to include in the pruned benchmark."""
        items = sorted(self.calibration_scores.keys())
        n_total = len(items)
        target_n = max(
            self.n_strata * self.min_per_stratum,
            round(n_total * self.prune_ratio),
        )

        difficulty = {i: _mean(self.calibration_scores[i]) for i in items}
        disc = {i: _pairwise_disc(self.calibration_scores[i]) for i in items}

        strata = self._build_strata(items, difficulty)
        selected = self._sample_from_strata(strata, disc, target_n)
        return sorted(selected)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_strata(
        self,
        items: List[int],
        difficulty: Dict[int, float],
    ) -> List[List[int]]:
        """Partition *items* into *n_strata* contiguous difficulty bands."""
        ordered = sorted(items, key=lambda x: difficulty[x])
        n = len(ordered)
        base = n // self.n_strata
        leftover = n % self.n_strata
        strata: List[List[int]] = []
        start = 0
        for s in range(self.n_strata):
            end = start + base + (1 if s < leftover else 0)
            strata.append(ordered[start:end])
            start = end
        return strata

    def _sample_from_strata(
        self,
        strata: List[List[int]],
        disc: Dict[int, float],
        target_n: int,
    ) -> List[int]:
        """Weighted sample without replacement, respecting per-stratum quotas."""
        rng = random.Random(self.random_state)
        n_s = len(strata)
        base_quota = max(self.min_per_stratum, target_n // n_s)
        remainder = target_n - base_quota * n_s

        selected: List[int] = []
        for idx, stratum in enumerate(strata):
            quota = base_quota + (1 if idx < remainder else 0)
            quota = min(quota, len(stratum))
            weights = [self.disc_weight * disc[i] + 1.0 for i in stratum]
            chosen = _weighted_sample_without_replacement(rng, stratum, weights, quota)
            selected.extend(chosen)
        return selected
