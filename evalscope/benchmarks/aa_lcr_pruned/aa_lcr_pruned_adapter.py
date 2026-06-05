# flake8: noqa: E501
"""
AA-LCR — Stratified Discriminative pruned variant.

Registers the benchmark name ``aa_lcr_pruned``.

Usage (CLI)
-----------
::

    evalscope eval \\
        --model <model_id> \\
        --datasets aa_lcr_pruned \\
        --dataset-args '{"prune_ratio": 0.4}' \\
        --output ./results_pruned/

dataset-args
------------
All parameters are optional.

=================  =======  ================================================
Parameter          Default  Description
=================  =======  ================================================
``prune_ratio``    0.4      Fraction of items to keep (0 < value ≤ 1).
                            Default 0.4 → ~40 items from 100.
``n_strata``       3        Number of difficulty bands.
``disc_weight``    3.0      Over-sampling multiplier for discriminative items.
``min_per_stratum`` 4       Hard floor on items per difficulty band.
``random_state``   42       Integer seed for reproducible selection.
``text_dir``       null     Local AA-LCR text directory (passed to parent).
=================  =======  ================================================

Why a higher default prune_ratio than LCB?
------------------------------------------
AA-LCR accuracy is graded by an LLM judge, which is non-deterministic.
Per-item discrimination estimates therefore conflate true model variance with
judge noise.  Retaining more items (40 % vs 20 %) dilutes this noise and
produces a more stable aggregate score estimate.
"""

import json
import threading
from pathlib import Path
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.aa_lcr.aa_lcr_adapter import AALCRAdapter
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger
from evalscope.utils.pruning import StratifiedDiscriminativePruner

logger = get_logger()

_CALIBRATION_FILE = Path(__file__).parent / 'calibration' / 'aa_lcr_scores.json'

_PRUNING_EXTRA_PARAMS = {
    'pruning_strategy': {
        'type': 'str',
        'description': 'Item selection strategy. Only "stratified_discriminative" is supported.',
        'value': 'stratified_discriminative',
    },
    'prune_ratio': {
        'type': 'float',
        'description': 'Fraction of benchmark items to keep (0 < value ≤ 1).',
        'value': 0.4,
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
        'value': 4,
    },
    'random_state': {
        'type': 'int',
        'description': 'Random seed for reproducible item selection.',
        'value': 42,
    },
}


@register_benchmark(
    BenchmarkMeta(
        name='aa_lcr_pruned',
        pretty_name='AA-LCR (Stratified Discriminative, pruned)',
        tags=[Tags.KNOWLEDGE, Tags.REASONING, Tags.LONG_CONTEXT],
        description="""
## Overview

Pruned variant of AA-LCR using Stratified Discriminative Sampling (SDS).
Reduces 100 items to ~40 (default ``prune_ratio=0.4``) while preserving
difficulty coverage and prioritising items where calibration models disagree.

The higher default ``prune_ratio`` compared to LCB reflects the LLM judge noise
present in AA-LCR: retaining more items produces a more stable aggregate estimate.

Calibrated on: gpt-oss-120b · kimi-k2.5 · minimax-m2.5 (AA-LCR, 100 items).
""",
        dataset_id='evalscope/AA-LCR',
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        extra_params={
            **_PRUNING_EXTRA_PARAMS,
            'text_dir': {
                'type': 'str | null',
                'description': 'Local directory for AA-LCR extracted text files.',
                'value': None,
            },
        },
    )
)
class AALCRPrunedAdapter(AALCRAdapter):
    """AA-LCR adapter restricted to a stratified-discriminative item subset."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        strategy = self.extra_params.get('pruning_strategy', 'stratified_discriminative')
        if strategy != 'stratified_discriminative':
            logger.warning(
                f'aa_lcr_pruned: unknown pruning_strategy "{strategy}". '
                'Only "stratified_discriminative" is supported — falling back to it.'
            )

        with open(_CALIBRATION_FILE) as fh:
            cal = json.load(fh)
        calibration_scores = {int(k): v for k, v in cal['items'].items()}

        pruner = StratifiedDiscriminativePruner(
            calibration_scores=calibration_scores,
            prune_ratio=float(self.extra_params.get('prune_ratio', 0.4)),
            n_strata=int(self.extra_params.get('n_strata', 3)),
            disc_weight=float(self.extra_params.get('disc_weight', 3.0)),
            min_per_stratum=int(self.extra_params.get('min_per_stratum', 4)),
            random_state=self.extra_params.get('random_state', 42),
        )
        self._selected_positions: frozenset = frozenset(pruner.select_indices())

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
