"""How much of each token type counts against a usage limit.

Anthropic bills every token but does not meter them all the same way against a
rate limit. The published rule for the API's ITPM limits is that
``input_tokens`` and ``cache_creation_input_tokens`` count while
``cache_read_input_tokens`` do not:

    https://platform.claude.com/docs/en/api/rate-limits  ("Cache-aware ITPM")

The subscription's five-hour window is a different system and its accounting is
not published. Measuring it against real 429s shows cache reads are not free
there — a small weight fits, well under the 0.1 price ratio and far under the
1.0 this tool used to assume. Counting them at full weight overstated a window
by roughly 35 points, because cache reads are ~95% of the raw token volume.

The weight is a constant rather than a derived value precisely because it is
fitted to limited evidence; override it as more limit events accumulate.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Mapping

logger = logging.getLogger(__name__)

_WEIGHT_ENV_VAR = "CLAUDE_MONITOR_CACHE_READ_WEIGHT"

# Fraction of a cache-read token that counts toward the five-hour limit.
DEFAULT_CACHE_READ_WEIGHT = 0.03

# Token types that count in full. Output is included because the subscription
# window is a single blended allowance, unlike the API's split ITPM/OTPM limits.
_FULL_WEIGHT_KEYS = (
    "inputTokens",
    "outputTokens",
    "cacheCreationInputTokens",
)
_CACHE_READ_KEY = "cacheReadInputTokens"


def cache_read_weight() -> float:
    """The configured cache-read weight, from the environment or the default."""
    raw = os.environ.get(_WEIGHT_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_CACHE_READ_WEIGHT
    try:
        weight = float(raw)
    except ValueError:
        logger.warning(
            "Ignoring %s=%r: not a number; using %s",
            _WEIGHT_ENV_VAR,
            raw,
            DEFAULT_CACHE_READ_WEIGHT,
        )
        return DEFAULT_CACHE_READ_WEIGHT
    if weight < 0:
        logger.warning(
            "Ignoring %s=%r: must not be negative; using %s",
            _WEIGHT_ENV_VAR,
            raw,
            DEFAULT_CACHE_READ_WEIGHT,
        )
        return DEFAULT_CACHE_READ_WEIGHT
    return weight


def _count(counts: Mapping[str, Any], key: str) -> float:
    value = counts.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def limit_tokens(counts: Dict[str, Any], weight: float | None = None) -> int:
    """Tokens that count toward the usage limit, from a ``tokenCounts`` mapping.

    This is the utilization measure — deliberately not the honest token total,
    which stays available untouched for display.
    """
    if not isinstance(counts, Mapping):
        return 0
    total = sum(_count(counts, key) for key in _FULL_WEIGHT_KEYS)
    factor = cache_read_weight() if weight is None else weight
    total += factor * _count(counts, _CACHE_READ_KEY)
    return int(total)
