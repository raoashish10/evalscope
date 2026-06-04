"""Tests for evalscope.utils.pruning and the pruned benchmark adapters."""

import pytest

from evalscope.api.registry import BENCHMARK_REGISTRY
from evalscope.utils.pruning import StratifiedDiscriminativePruner


# ---------------------------------------------------------------------------
# StratifiedDiscriminativePruner unit tests
# ---------------------------------------------------------------------------

def _make_scores(n_items: int, n_models: int = 3, seed: int = 0) -> dict:
    """Generate a deterministic binary calibration score matrix."""
    import random
    rng = random.Random(seed)
    return {i: [float(rng.randint(0, 1)) for _ in range(n_models)] for i in range(n_items)}


def test_select_indices_count():
    """select_indices returns approximately prune_ratio * n_items indices."""
    scores = _make_scores(100)
    pruner = StratifiedDiscriminativePruner(scores, prune_ratio=0.2, random_state=42)
    selected = pruner.select_indices()
    # At least n_strata * min_per_stratum (floor) and at most n_items
    assert len(selected) >= 3 * 5  # default n_strata=3, min_per_stratum=5
    assert len(selected) <= 100


def test_select_indices_sorted():
    """select_indices returns a sorted list."""
    scores = _make_scores(50)
    pruner = StratifiedDiscriminativePruner(scores, prune_ratio=0.4, random_state=1)
    selected = pruner.select_indices()
    assert selected == sorted(selected)


def test_select_indices_unique():
    """No duplicate indices in the selection."""
    scores = _make_scores(80)
    pruner = StratifiedDiscriminativePruner(scores, prune_ratio=0.3, random_state=7)
    selected = pruner.select_indices()
    assert len(selected) == len(set(selected))


def test_select_indices_within_range():
    """All returned indices are valid keys of the calibration dict."""
    scores = _make_scores(60)
    pruner = StratifiedDiscriminativePruner(scores, prune_ratio=0.25, random_state=99)
    selected = pruner.select_indices()
    assert all(i in scores for i in selected)


def test_deterministic_with_seed():
    """Same seed always produces the same selection."""
    scores = _make_scores(100)
    a = StratifiedDiscriminativePruner(scores, prune_ratio=0.2, random_state=42).select_indices()
    b = StratifiedDiscriminativePruner(scores, prune_ratio=0.2, random_state=42).select_indices()
    assert a == b


def test_different_seeds_differ():
    """Different seeds (usually) produce different selections."""
    scores = _make_scores(100)
    a = StratifiedDiscriminativePruner(scores, prune_ratio=0.2, random_state=0).select_indices()
    b = StratifiedDiscriminativePruner(scores, prune_ratio=0.2, random_state=1).select_indices()
    assert a != b


def test_min_per_stratum_respected():
    """Every difficulty band contributes at least min_per_stratum items."""
    # All-easy scores — discrimination is zero everywhere; floor must still hold.
    scores = {i: [1.0, 1.0, 1.0] for i in range(90)}
    pruner = StratifiedDiscriminativePruner(
        scores, prune_ratio=0.2, n_strata=3, min_per_stratum=4, random_state=0
    )
    selected = pruner.select_indices()
    assert len(selected) >= 3 * 4


def test_prune_ratio_one_returns_all():
    """prune_ratio=1.0 returns all items (or at least the floor)."""
    scores = _make_scores(30)
    pruner = StratifiedDiscriminativePruner(scores, prune_ratio=1.0, random_state=0)
    selected = pruner.select_indices()
    assert len(selected) == 30


def test_invalid_prune_ratio_raises():
    scores = _make_scores(10)
    with pytest.raises(ValueError, match='prune_ratio'):
        StratifiedDiscriminativePruner(scores, prune_ratio=0.0)
    with pytest.raises(ValueError, match='prune_ratio'):
        StratifiedDiscriminativePruner(scores, prune_ratio=1.5)


def test_invalid_n_strata_raises():
    scores = _make_scores(10)
    with pytest.raises(ValueError, match='n_strata'):
        StratifiedDiscriminativePruner(scores, n_strata=0)


# ---------------------------------------------------------------------------
# Adapter registration tests
# ---------------------------------------------------------------------------

def test_live_code_bench_pruned_registered():
    """live_code_bench_pruned must appear in BENCHMARK_REGISTRY after import."""
    # Import triggers @register_benchmark
    import evalscope.benchmarks.live_code_bench_pruned.live_code_bench_pruned_adapter  # noqa: F401
    assert 'live_code_bench_pruned' in BENCHMARK_REGISTRY


def test_aa_lcr_pruned_registered():
    """aa_lcr_pruned must appear in BENCHMARK_REGISTRY after import."""
    import evalscope.benchmarks.aa_lcr_pruned.aa_lcr_pruned_adapter  # noqa: F401
    assert 'aa_lcr_pruned' in BENCHMARK_REGISTRY


def test_pruned_adapters_load_calibration():
    """Adapters instantiate without error using default extra_params."""
    from unittest.mock import MagicMock

    from evalscope.benchmarks.live_code_bench_pruned.live_code_bench_pruned_adapter import (
        LiveCodeBenchPrunedAdapter,
    )

    mock_meta = MagicMock()
    mock_meta.name = 'live_code_bench_pruned'
    mock_meta.get_extra_params.return_value = {}
    mock_meta.extra_params = {}
    mock_meta.dataset_id = 'evalscope/livecodebench_code_generation_lite_parquet'
    mock_meta.subset_list = ['release_v5']
    mock_meta.eval_split = 'test'
    mock_meta.train_split = None
    mock_meta.few_shot_num = 0
    mock_meta.shuffle = False
    mock_meta.shuffle_choices = False
    mock_meta.reformat_subset = False
    mock_meta.split_as_subset = False
    mock_meta.default_subset = None
    mock_meta.dataset_hub = None
    mock_meta.force_redownload = False
    mock_meta.dataset_dir = None
    mock_meta.repeats = 1
    mock_meta.save_metadata = True
    mock_meta.limit = None
    mock_meta.review_timeout = None
    mock_meta.aggregation = 'mean_and_pass_at_k'
    mock_meta.metric_list = ['acc']
    mock_meta.filters = None
    mock_meta.prompt_template = ''
    mock_meta.few_shot_prompt_template = ''
    mock_meta.system_prompt = ''
    mock_meta.output_types = None
    mock_meta.sandbox_config = {}
    mock_meta.use_sandbox = False
    mock_meta.judge_strategy = 'auto'

    mock_task = MagicMock()
    mock_task.limit = None

    # Should not raise — calibration file exists and pruner runs
    adapter = LiveCodeBenchPrunedAdapter(benchmark_meta=mock_meta, task_config=mock_task)
    assert len(adapter._selected_positions) > 0
