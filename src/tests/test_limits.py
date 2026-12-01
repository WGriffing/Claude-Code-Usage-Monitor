"""Tests for the limit-weighted utilization measure (core/limits.py)."""

from unittest.mock import patch

from claude_monitor.core.limits import (
    DEFAULT_CACHE_READ_WEIGHT,
    cache_read_weight,
    limit_tokens,
)

_COUNTS = {
    "inputTokens": 100,
    "outputTokens": 50,
    "cacheCreationInputTokens": 10,
    "cacheReadInputTokens": 1000,
}


def test_cache_reads_barely_count() -> None:
    """They are ~95% of raw volume but a rounding error against the limit."""
    # 100 + 50 + 10 + 0.03*1000 = 190
    assert limit_tokens(_COUNTS) == 190


def test_input_output_and_cache_creation_count_in_full() -> None:
    """The documented ITPM rule, plus output for the blended 5h allowance."""
    no_reads = {**_COUNTS, "cacheReadInputTokens": 0}
    assert limit_tokens(no_reads) == 160


def test_weight_can_be_overridden_directly() -> None:
    assert limit_tokens(_COUNTS, weight=0.0) == 160  # documented ITPM rule
    assert limit_tokens(_COUNTS, weight=1.0) == 1160  # the old raw-total measure


def test_weight_reads_the_environment() -> None:
    with patch.dict("os.environ", {"CLAUDE_MONITOR_CACHE_READ_WEIGHT": "0.1"}):
        assert cache_read_weight() == 0.1
        assert limit_tokens(_COUNTS) == 260


def test_bad_weights_fall_back_to_the_default() -> None:
    """A typo in the env var must not silently distort every percentage."""
    for bad in ("abc", "-1", ""):
        with patch.dict("os.environ", {"CLAUDE_MONITOR_CACHE_READ_WEIGHT": bad}):
            assert cache_read_weight() == DEFAULT_CACHE_READ_WEIGHT


def test_tolerates_missing_and_malformed_counts() -> None:
    assert limit_tokens({}) == 0
    assert limit_tokens(None) == 0  # type: ignore[arg-type]
    assert limit_tokens({"inputTokens": "many", "outputTokens": 5}) == 5
    assert limit_tokens({"inputTokens": True, "outputTokens": 5}) == 5
