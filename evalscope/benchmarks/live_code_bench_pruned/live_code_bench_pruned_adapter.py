# flake8: noqa: E501
"""
LiveCodeBench v5 — Stratified Discriminative pruned variant.

Registers the benchmark name ``live_code_bench_pruned``.

Usage (CLI)
-----------
::

    evalscope eval \\
        --model <model_id> \\
        --datasets live_code_bench_pruned \\
        --dataset-args '{"prune_ratio": 0.2}' \\
        --output ./results_pruned/

dataset-args
------------
All parameters are optional and passed as JSON via ``--dataset-args``.

=================  =======  ================================================
Parameter          Default  Description
=================  =======  ================================================
``prune_ratio``    0.2      Fraction of items to keep (0 < value ≤ 1).
                            Default 0.2 → ~63 items from 315.
``n_strata``       3        Number of difficulty bands.
``disc_weight``    3.0      Over-sampling multiplier for discriminative items.
``min_per_stratum`` 5       Hard floor on items per difficulty band.
``random_state``   42       Integer seed for reproducible selection.
=================  =======  ================================================

How selection works
-------------------
The adapter loads pre-computed calibration scores for 315 LCB v5 items across
three reference models (gpt-oss-120b, kimi-k2.5, minimax-m2.5).
:class:`~evalscope.utils.pruning.StratifiedDiscriminativePruner` partitions
items into ``n_strata`` difficulty bands and samples within each band with
probability proportional to pairwise disagreement fraction — items where
models disagree most are over-sampled; consensus items are under-sampled but
never excluded.

Position-index assumption
--------------------------
Calibration indices 0–314 are sequential row positions in
``evalscope/livecodebench_code_generation_lite_parquet``, subset
``release_v5``, in default (unshuffled) loading order.  Do **not** combine
this adapter with ``start_date`` / ``end_date`` filtering — date filtering
changes which rows are visible and invalidates position mapping.
"""

import json
import threading
from pathlib import Path
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.live_code_bench.live_code_bench_adapter import LiveCodeBenchAdapter
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger
from evalscope.utils.pruning import StratifiedDiscriminativePruner

logger = get_logger()

_CALIBRATION_FILE = Path(__file__).parent / 'calibration' / 'live_code_bench_v5_scores.json'

# Pruning extra_params — mirrored in BenchmarkMeta so they appear in
# ``evalscope benchmark info live_code_bench_pruned`` output.
_PRUNING_EXTRA_PARAMS = {
    'pruning_strategy': {
        'type': 'str',
        'description': 'Item selection strategy. Only "stratified_discriminative" is supported.',
        'value': 'stratified_discriminative',
    },
    'prune_ratio': {
        'type': 'float',
        'description': 'Fraction of benchmark items to keep (0 < value ≤ 1).',
        'value': 0.2,
    },
    'n_strata': {
        'type': 'int',
        'description': 'Number of difficulty bands used for stratification.',
        'value': 3,
    },
    'disc_weight': {
        'type': 'float',
        'description': 'Sampling weight multiplier for discriminative items.',
        'value': 3.0,
    },
    'min_per_stratum': {
        'type': 'int',
        'description': 'Minimum items selected from every difficulty band.',
        'value': 5,
    },
    'random_state': {
        'type': 'int',
        'description': 'Random seed for reproducible item selection.',
        'value': 42,
    },
}


@register_benchmark(
    BenchmarkMeta(
        name='live_code_bench_pruned',
        pretty_name='Live-Code-Bench v5 (Stratified Discriminative, pruned)',
        tags=[Tags.CODING],
        description="""
## Overview

Pruned variant of LiveCodeBench v5 using Stratified Discriminative Sampling (SDS).
Reduces 315 items to ~63 (default ``prune_ratio=0.2``) while preserving difficulty
coverage and prioritising items where calibration models disagree.

Calibrated on: gpt-oss-120b · kimi-k2.5 · minimax-m2.5 (LCB v5, 315 items).

## When to use

Use this benchmark for fast iteration (CI, sweep screening) where a full LCB run
is too expensive.  Run full ``live_code_bench`` once to establish a baseline, then
use the pruned variant for subsequent comparisons.

## Parameters

See ``extra_params`` below.  Pass via ``--dataset-args`` on the CLI or via
``dataset_args`` in :class:`~evalscope.config.TaskConfig`.
""",
        dataset_id='evalscope/livecodebench_code_generation_lite_parquet',
        subset_list=['release_v5'],
        metric_list=['acc'],
        aggregation='mean_and_pass_at_k',
        eval_split='test',
        prompt_template=(
            '### Question:\n{question_content}\n\n'
            '{format_prompt} ### Answer: (use the provided format with backticks)\n\n'
        ),
        extra_params={
            **_PRUNING_EXTRA_PARAMS,
            # Pass through LCB-specific parameters so callers are not surprised.
            'debug': {
                'type': 'bool',
                'description': 'Enable verbose debug logging.',
                'value': False,
            },
        },
        sandbox_config={
            'image': 'python:3.11-slim',
            'tools_config': {
                'shell_executor': {},
                'python_executor': {}
            },
        },
    )
)
class LiveCodeBenchPrunedAdapter(LiveCodeBenchAdapter):
    """LiveCodeBench adapter that restricts evaluation to a pruned item subset."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        strategy = self.extra_params.get('pruning_strategy', 'stratified_discriminative')
        if strategy != 'stratified_discriminative':
            logger.warning(
                f'live_code_bench_pruned: unknown pruning_strategy "{strategy}". '
                'Only "stratified_discriminative" is supported — falling back to it.'
            )

        if self.extra_params.get('start_date') or self.extra_params.get('end_date'):
            logger.warning(
                'live_code_bench_pruned: start_date/end_date are ignored when using the pruned '
                'adapter — date filtering changes the visible row order and invalidates the '
                'calibration position mapping.  Remove these parameters or use the full '
                'live_code_bench benchmark instead.'
            )

        with open(_CALIBRATION_FILE) as fh:
            cal = json.load(fh)
        calibration_scores = {int(k): v for k, v in cal['items'].items()}

        pruner = StratifiedDiscriminativePruner(
            calibration_scores=calibration_scores,
            prune_ratio=float(self.extra_params.get('prune_ratio', 0.2)),
            n_strata=int(self.extra_params.get('n_strata', 3)),
            disc_weight=float(self.extra_params.get('disc_weight', 3.0)),
            min_per_stratum=int(self.extra_params.get('min_per_stratum', 5)),
            random_state=self.extra_params.get('random_state', 42),
        )
        self._selected_positions: frozenset = frozenset(pruner.select_indices())

        # Thread-safe counter tracking sequential dataset row position,
        # used to map each record to its calibration index.
        self._pos_lock = threading.Lock()
        self._pos = 0

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        sample = super().record_to_sample(record)
        with self._pos_lock:
            pos = self._pos
            self._pos += 1
        sample.metadata['_calibration_pos'] = pos
        return sample

    def sample_filter(self, sample: Sample) -> bool:
        pos = sample.metadata.get('_calibration_pos')
        return pos is not None and pos in self._selected_positions
