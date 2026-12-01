"""
Usage analysis functionality for Claude Monitor.
Contains the main analyze_usage function and related analysis components.
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from claude_monitor.core.calculations import BurnRateCalculator
from claude_monitor.core.limits import limit_tokens
from claude_monitor.core.models import CostMode, SessionBlock, UsageEntry
from claude_monitor.data.analyzer import SessionAnalyzer
from claude_monitor.data.reader import load_usage_entries
from claude_monitor.data.warehouse import UsageWarehouse, default_warehouse_path

logger = logging.getLogger(__name__)


def analyze_usage(
    hours_back: Optional[int] = 96,
    use_cache: bool = True,
    quick_start: bool = False,
    data_path: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    filter_models: str = "all",
    write_warehouse: bool = False,
    warehouse_file: Optional[Union[str, Path]] = None,
    warehouse_retention_days: int = 365,
) -> Dict[str, Any]:
    """
    Main entry point to generate response_final.json.

    Algorithm redesigned to:
    1. First divide all outputs into blocks
    2. Save data about outputs (tokens in/out, cache, tokens by model, entries)
    3. Only then check for limits
    4. If limit is detected, add information that it occurred

    Args:
        hours_back: Only analyze data from last N hours (None = all data)
        use_cache: Use cached data when available
        quick_start: Use minimal data for quick startup (last 24h only)
        data_path: Optional path to Claude data directory

    Returns:
        Dictionary with analyzed blocks
    """
    logger.info(
        f"analyze_usage called with hours_back={hours_back}, use_cache={use_cache}, "
        f"quick_start={quick_start}, data_path={data_path}"
    )

    if quick_start and hours_back is None:
        hours_back = 24
        logger.info("Quick start mode: loading only last 24 hours")
    elif quick_start:
        logger.info(f"Quick start mode: loading last {hours_back} hours")

    start_time = datetime.now()
    entries, raw_entries = load_usage_entries(
        data_path=data_path,
        hours_back=hours_back,
        mode=CostMode.AUTO,
        include_raw=True,
        filter_models=filter_models,
    )
    load_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"Data loaded in {load_time:.3f}s")

    start_time = datetime.now()
    analyzer = SessionAnalyzer(session_duration_hours=5)
    blocks = analyzer.transform_to_blocks(entries)
    transform_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"Created {len(blocks)} blocks in {transform_time:.3f}s")

    calculator = BurnRateCalculator()
    _process_burn_rates(blocks, calculator)

    limits_detected = 0
    if raw_entries:
        limit_detections = analyzer.detect_limits(raw_entries)
        limits_detected = len(limit_detections)

        for block in blocks:
            in_block = [
                limit_info
                for limit_info in limit_detections
                if _is_limit_in_block_timerange(limit_info, block)
            ]
            if in_block:
                block.limit_messages = [_format_limit_info(li) for li in in_block]
                # Prefer an explicit reset time from the limit message over the
                # start+5h estimate; take the reset from the most recent limit
                # message (latest timestamp), not the largest reset value.
                with_reset = [li for li in in_block if li.get("reset_time")]
                if with_reset:
                    newest = max(with_reset, key=lambda li: li["timestamp"])
                    block.usage_limit_reset_time = newest["reset_time"]

    if write_warehouse:
        warehouse_path = (
            Path(warehouse_file) if warehouse_file else default_warehouse_path()
        )
        warehouse = UsageWarehouse(
            warehouse_path, retention_days=warehouse_retention_days
        )
        warehouse.upsert_entries(entries)
        if raw_entries and limit_detections:
            warehouse.upsert_limit_events(limit_detections)

    metadata: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hours_analyzed": hours_back or "all",
        "entries_processed": len(entries),
        "blocks_created": len(blocks),
        "limits_detected": limits_detected,
        "load_time_seconds": load_time,
        "transform_time_seconds": transform_time,
        "cache_used": use_cache,
        "quick_start": quick_start,
    }

    result = _create_result(blocks, entries, metadata)
    logger.info(f"analyze_usage returning {len(result['blocks'])} blocks")
    return result


def _process_burn_rates(
    blocks: List[SessionBlock], calculator: BurnRateCalculator
) -> None:
    """Process burn rate data for active blocks."""
    for block in blocks:
        if block.is_active:
            burn_rate = calculator.calculate_burn_rate(block)
            if burn_rate:
                block.burn_rate_snapshot = burn_rate
                projection = calculator.project_block_usage(block)
                if projection:
                    block.projection_data = {
                        "totalTokens": projection.projected_total_tokens,
                        "totalCost": projection.projected_total_cost,
                        "remainingMinutes": projection.remaining_minutes,
                    }


def _create_result(
    blocks: List[SessionBlock], entries: List[UsageEntry], metadata: Dict[str, Any]
) -> Dict[str, Any]:
    """Create the final result dictionary."""
    blocks_data = _convert_blocks_to_dict_format(blocks)

    total_tokens = sum(b.total_tokens for b in blocks)
    total_cost = sum(b.cost_usd for b in blocks)

    return {
        "blocks": blocks_data,
        "metadata": metadata,
        "entries_count": len(entries),
        "total_tokens": total_tokens,
        "total_cost": total_cost,
    }


def _is_limit_in_block_timerange(
    limit_info: Dict[str, Any], block: SessionBlock
) -> bool:
    """Check if limit timestamp falls within block's time range."""
    limit_timestamp = limit_info["timestamp"]

    if limit_timestamp.tzinfo is None:
        limit_timestamp = limit_timestamp.replace(tzinfo=timezone.utc)

    if not (block.start_time <= limit_timestamp <= block.end_time):
        return False

    limit_source = limit_info.get("source")
    if limit_source and block.source and limit_source != block.source:
        return False

    return True


def _format_limit_info(limit_info: Dict[str, Any]) -> Dict[str, Any]:
    """Format limit info for block assignment."""
    formatted = {
        "type": limit_info["type"],
        "timestamp": limit_info["timestamp"].isoformat(),
        "content": limit_info["content"],
        "reset_time": (
            limit_info["reset_time"].isoformat()
            if limit_info.get("reset_time")
            else None
        ),
    }
    if "source" in limit_info:
        formatted["source"] = limit_info["source"]
    return formatted


def _convert_blocks_to_dict_format(blocks: List[SessionBlock]) -> List[Dict[str, Any]]:
    """Convert blocks to dictionary format for JSON output."""
    blocks_data: List[Dict[str, Any]] = []

    for block in blocks:
        block_dict = _create_base_block_dict(block)
        _add_optional_block_data(block, block_dict)
        blocks_data.append(block_dict)

    return blocks_data


# A window boundary is derived by rounding the first message down to the hour, so
# it can sit at most an hour either side of the real one. A reported reset further
# out than that belongs to a different window and must be left alone.
_WINDOW_SKEW_TOLERANCE = timedelta(hours=1)


def apply_reported_window_end(
    blocks: List[Dict[str, Any]],
    reset_epoch: Optional[Union[int, float]],
    now: Optional[datetime] = None,
) -> bool:
    """Re-end the current window at a reported reset time, in place.

    Blocks are cut from the first message rounded down to the hour plus five
    hours, so every locally derived window ends exactly on the hour. Real windows
    need not: a reported reset can land at :30. Two things go wrong when it does.
    The countdown and "limit resets at" are off by the skew, and in the gap
    between the local end and the real reset the block reads as expired — so the
    live window disappears and the UI drops to "no active session".

    Entries are not re-bucketed, so a token counted in this window stays in it;
    only the boundary and the active flag move.

    The live block list is cached and reused between refreshes, so this must be
    idempotent and self-correcting: the active flag is always re-derived from the
    effective end, never latched on.

    Returns:
        True when the window end moved.
    """
    if not blocks:
        return False

    candidates = [b for b in blocks if not b.get("isGap") and b.get("endTime")]
    if not candidates:
        return False
    current = max(candidates, key=lambda b: b.get("startTime") or "")

    local_end = _parse_utc(current.get("endTime"))
    if local_end is None:
        return False

    current_time = now or datetime.now(timezone.utc)
    reset_at = _parse_epoch_utc(reset_epoch)
    moved = False
    # Beyond the tolerance the reported reset describes a different window, so
    # the locally derived end stands.
    if reset_at is not None and abs(reset_at - local_end) <= _WINDOW_SKEW_TOLERANCE:
        if reset_at != local_end:
            logger.debug(
                "Window end moved from %s to reported reset %s", local_end, reset_at
            )
            moved = True
        current["endTime"] = reset_at.isoformat()
        local_end = reset_at

    current["isActive"] = local_end > current_time
    return moved


def _parse_utc(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp as UTC-aware, or None if unusable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _parse_epoch_utc(epoch: Optional[Union[int, float]]) -> Optional[datetime]:
    """Parse an epoch seconds value as UTC-aware, or None if unusable."""
    if epoch is None or isinstance(epoch, bool):
        return None
    try:
        return datetime.fromtimestamp(float(epoch), timezone.utc)
    except (OSError, OverflowError, TypeError, ValueError):
        return None


def _create_base_block_dict(block: SessionBlock) -> Dict[str, Any]:
    """Create base block dictionary with required fields."""
    return {
        "id": block.id,
        "isActive": block.is_active,
        "isGap": block.is_gap,
        "startTime": block.start_time.isoformat(),
        "endTime": block.end_time.isoformat(),
        "actualEndTime": (
            block.actual_end_time.isoformat() if block.actual_end_time else None
        ),
        "tokenCounts": {
            "inputTokens": block.token_counts.input_tokens,
            "outputTokens": block.token_counts.output_tokens,
            "cacheCreationInputTokens": block.token_counts.cache_creation_tokens,
            "cacheReadInputTokens": block.token_counts.cache_read_tokens,
        },
        # Utilization measure, not the honest token total: cache reads are ~95%
        # of raw volume but barely count against the limit, so counting them in
        # full made a window read ~35 points high. The unweighted breakdown
        # above stays intact for display. See core/limits.py.
        "totalTokens": limit_tokens(
            {
                "inputTokens": block.token_counts.input_tokens,
                "outputTokens": block.token_counts.output_tokens,
                "cacheCreationInputTokens": block.token_counts.cache_creation_tokens,
                "cacheReadInputTokens": block.token_counts.cache_read_tokens,
            }
        ),
        "costUSD": block.cost_usd,
        "models": block.models,
        "perModelStats": block.per_model_stats,
        "sentMessagesCount": block.sent_messages_count,
        "durationMinutes": block.duration_minutes,
        "usageLimitResetTime": (
            block.usage_limit_reset_time.isoformat()
            if block.usage_limit_reset_time
            else None
        ),
        "source": block.source,
        "entries": _format_block_entries(block.entries),
        "entries_count": len(block.entries),
    }


def _format_block_entries(entries: List[UsageEntry]) -> List[Dict[str, Any]]:
    """Format block entries for JSON output."""
    return [
        {
            "timestamp": entry.timestamp.isoformat(),
            "inputTokens": entry.input_tokens,
            "outputTokens": entry.output_tokens,
            "cacheCreationTokens": entry.cache_creation_tokens,
            "cacheReadInputTokens": entry.cache_read_tokens,
            "costUSD": entry.cost_usd,
            "model": entry.model,
            "messageId": entry.message_id,
            "requestId": entry.request_id,
            "project": entry.project,
            "source": entry.source,
        }
        for entry in entries
    ]


def _add_optional_block_data(block: SessionBlock, block_dict: Dict[str, Any]) -> None:
    """Add optional burn rate, projection, and limit data to block dict."""
    if hasattr(block, "burn_rate_snapshot") and block.burn_rate_snapshot:
        block_dict["burnRate"] = {
            "tokensPerMinute": block.burn_rate_snapshot.tokens_per_minute,
            "costPerHour": block.burn_rate_snapshot.cost_per_hour,
        }

    if hasattr(block, "projection_data") and block.projection_data:
        block_dict["projection"] = block.projection_data

    if hasattr(block, "limit_messages") and block.limit_messages:
        block_dict["limitMessages"] = block.limit_messages
