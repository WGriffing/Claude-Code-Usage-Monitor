import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import quantiles
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class P90Config:
    common_limits: Sequence[int]
    limit_threshold: float
    default_min_limit: int
    cache_ttl_seconds: int


def _did_hit_limit(tokens: int, common_limits: Sequence[int], threshold: float) -> bool:
    return any(tokens >= limit * threshold for limit in common_limits)


def _hit_real_limit(block: Dict[str, Any]) -> bool:
    """Whether Claude actually told the user the limit was reached in this window."""
    return bool(block.get("limitMessages"))


def _extract_sessions(
    blocks: Sequence[Dict[str, Any]], filter_fn: Callable[[Dict[str, Any]], bool]
) -> List[int]:
    return [
        block["totalTokens"]
        for block in blocks
        if filter_fn(block) and block.get("totalTokens", 0) > 0
    ]


def _p90(values: Sequence[int]) -> Optional[int]:
    """90th percentile, tolerating a single sample (``quantiles`` needs two)."""
    if not values:
        return None
    if len(values) == 1:
        return int(values[0])
    return int(quantiles(sorted(values), n=10)[8])


def _calculate_p90_from_blocks(blocks: Sequence[Dict[str, Any]], cfg: P90Config) -> int:
    """Estimate the token limit from history, calibrating on the best evidence.

    Preference order matters. A window carrying a limit message is one the user
    was actually cut off in, so its total *is* the limit — that is ground truth.
    The ``_did_hit_limit`` threshold is only a proxy for it, and one that stops
    discriminating once totals outgrow ``COMMON_TOKEN_LIMITS``: cache-inclusive
    windows run to tens of millions against a top threshold of 836k, so every
    window "hits" and the P90 sags toward the *typical* window instead of the
    limit — which reads back as usage well above 100% of a too-small limit.
    Falling through to all windows is the last resort for a fresh install with
    no limit history at all.
    """

    def completed(block: Dict[str, Any]) -> bool:
        return not block.get("isGap", False) and not block.get("isActive", False)

    tiers = (
        # Ground truth: Claude reported the limit in this window.
        lambda b: completed(b) and _hit_real_limit(b),
        # Proxy: the total reached a known plan limit.
        lambda b: (
            completed(b)
            and _did_hit_limit(
                b.get("totalTokens", 0), cfg.common_limits, cfg.limit_threshold
            )
        ),
        # Last resort: any finished window.
        completed,
    )
    for tier in tiers:
        p90 = _p90(_extract_sessions(blocks, tier))
        if p90 is not None:
            return max(p90, cfg.default_min_limit)
    return cfg.default_min_limit


class P90Calculator:
    def __init__(self, config: Optional[P90Config] = None) -> None:
        if config is None:
            from claude_monitor.core.plans import (
                COMMON_TOKEN_LIMITS,
                DEFAULT_TOKEN_LIMIT,
                LIMIT_DETECTION_THRESHOLD,
            )

            config = P90Config(
                common_limits=COMMON_TOKEN_LIMITS,
                limit_threshold=LIMIT_DETECTION_THRESHOLD,
                default_min_limit=DEFAULT_TOKEN_LIMIT,
                cache_ttl_seconds=60 * 60,
            )
        self._cfg: P90Config = config

    @lru_cache(maxsize=1)
    def _cached_calc(
        self, key: int, blocks_tuple: Tuple[Tuple[bool, bool, int, bool], ...]
    ) -> int:
        # The tuple carries the limit-message flag, not the messages themselves;
        # a placeholder is enough to rebuild the truthiness the tiers test on.
        blocks: List[Dict[str, Any]] = [
            {
                "isGap": g,
                "isActive": a,
                "totalTokens": t,
                "limitMessages": ["hit"] if h else [],
            }
            for g, a, t, h in blocks_tuple
        ]
        return _calculate_p90_from_blocks(blocks, self._cfg)

    def calculate_p90_limit(
        self,
        blocks: Optional[List[Dict[str, Any]]] = None,
        use_cache: bool = True,
    ) -> Optional[int]:
        if not blocks:
            return None
        if not use_cache:
            return _calculate_p90_from_blocks(blocks, self._cfg)
        ttl: int = self._cfg.cache_ttl_seconds
        expire_key: int = int(time.time() // ttl)
        blocks_tuple: Tuple[Tuple[bool, bool, int, bool], ...] = tuple(
            (
                b.get("isGap", False),
                b.get("isActive", False),
                b.get("totalTokens", 0),
                _hit_real_limit(b),
            )
            for b in blocks
        )
        return self._cached_calc(expire_key, blocks_tuple)
