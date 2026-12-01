"""Tests for the one-shot usage snapshot builder (#126)."""

import argparse
from datetime import datetime, timedelta, timezone
from typing import Any

from claude_monitor.output.snapshots import SNAPSHOT_SCHEMA_VERSION, build_snapshot


def _args(plan: str = "pro") -> argparse.Namespace:
    return argparse.Namespace(plan=plan, output="json", once=True)


def _data(active: bool = True, **over: Any) -> dict:
    block: dict[str, Any] = {
        "id": "2026-06-27T12:00:00+00:00",
        "isActive": active,
        "isGap": False,
        "startTime": "2026-06-27T12:00:00+00:00",
        "endTime": "2026-06-27T17:00:00+00:00",
        "actualEndTime": None,
        "tokenCounts": {
            "inputTokens": 8500,
            "outputTokens": 3508,
            "cacheCreationInputTokens": 5000,
            "cacheReadInputTokens": 2000,
        },
        "totalTokens": 12008,  # input + output only (matches displayed utilization)
        "costUSD": 4.27,
        "models": ["claude-opus-4-8", "claude-sonnet-4-6"],
        "perModelStats": {
            "claude-opus-4-8": {
                "input_tokens": 6200,
                "output_tokens": 2900,
                "cost_usd": 3.91,
            },
            "claude-sonnet-4-6": {
                "input_tokens": 1900,
                "output_tokens": 540,
                "cost_usd": 0.31,
            },
        },
        "sentMessagesCount": 42,
        "durationMinutes": 100.0,
        "burnRate": {"tokensPerMinute": 158.4, "costPerHour": 1.31},
        "entries": [],
        "entries_count": 0,
    }
    block.update(over)
    return {"blocks": [block]}


def test_build_snapshot_active_block_shape() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    for key in (
        "schema_version",
        "generated_at",
        "source",
        "confidence",
        "stale",
        "plan",
        "limits",
        "local",
        "local_history",
        "pace",
        "forecast",
        "status",
    ):
        assert key in snap, f"missing top-level key {key}"


def test_schema_version_constant() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    assert snap["schema_version"] == SNAPSHOT_SCHEMA_VERSION == "1.0"


def test_top_level_confidence_local_estimate() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    assert snap["confidence"] == "local_estimate"
    assert snap["source"]["kind"] == "claude_code_jsonl"


def test_team_plan_is_labeled_unverified_estimate() -> None:
    snap = build_snapshot(_data(), _args("team"), token_limit=19000)
    info = snap["plan_info"]

    assert snap["plan"] == "team"
    assert info["name"] == "team"
    assert info["confidence"] == "local_estimate"
    assert info["unverified"] is True
    assert "statusline" in info["guidance"]
    assert "--plan custom" in info["guidance"]


def test_total_tokens_is_cache_inclusive() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    # 8500 + 3508 + 5000 + 2000
    assert snap["local"]["tokens"]["total_tokens"] == 19008


def test_five_hour_used_percentage_local_estimate() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    five = snap["limits"]["five_hour"]
    assert five["confidence"] == "local_estimate"
    assert five["used_percentage"] == 63.2  # round(100 * 12008 / 19000, 1)


def test_seven_day_deferred_null_unknown() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    seven = snap["limits"]["seven_day"]
    assert seven["used_percentage"] is None
    assert seven["confidence"] == "unknown"


def test_local_history_is_labeled_history_not_weekly_quota() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)

    assert snap["local_history"]["label"] == "local_history"
    assert snap["local_history"]["confidence"] == "local_estimate"
    assert snap["limits"]["seven_day"]["confidence"] == "unknown"


def test_no_active_block_status_20() -> None:
    snap = build_snapshot(_data(active=False), _args(), token_limit=19000)
    assert snap["status"]["code"] == 20
    assert snap["local"]["is_active"] is False


def test_forecast_token_based_not_cost() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    fc = snap["forecast"]
    assert fc["tokens_remaining"] == 6992  # 19000 - 12008
    assert fc["basis"] == "input_output_tokens_per_minute"


def test_forecast_has_today_display_context() -> None:
    snap = build_snapshot(
        _data(),
        _args(),
        token_limit=19000,
        now=datetime(2026, 6, 27, 12, 0, tzinfo=timezone.utc),
    )

    assert snap["forecast"]["display"] == "Today 12:58 (estimated)"
    assert snap["forecast"]["confidence"] == "local_estimate"


def test_forecast_has_tomorrow_display_context() -> None:
    snap = build_snapshot(
        _data(totalTokens=1000, durationMinutes=60),
        _args(),
        token_limit=19000,
        now=datetime(2026, 6, 27, 12, 0, tzinfo=timezone.utc),
    )

    assert snap["forecast"]["display"] == "Tomorrow 06:00 (estimated)"


def test_forecast_freezes_after_limit_hit() -> None:
    snap = build_snapshot(
        _data(totalTokens=20000),
        _args(),
        token_limit=19000,
        now=datetime(2026, 6, 27, 12, 0, tzinfo=timezone.utc),
    )

    assert snap["status"]["label"] == "limit_hit"
    assert snap["forecast"]["tokens_remaining"] == 0
    assert snap["forecast"]["minutes_remaining"] == 0
    assert snap["forecast"]["predicted_tokens_exhausted_at"] is None
    assert snap["forecast"]["predicted_tokens_exhausted_epoch"] is None
    assert snap["forecast"]["display"] == "limit hit"


def test_local_pace_fallback_is_labeled_estimate() -> None:
    snap = build_snapshot(
        _data(totalTokens=4750),
        _args(),
        token_limit=19000,
        now=datetime(2026, 6, 27, 14, 30, tzinfo=timezone.utc),
    )

    assert snap["pace"]["label"] == "speed up"
    assert snap["pace"]["confidence"] == "local_estimate"
    assert snap["pace"]["source"]["kind"] == "claude_code_jsonl"


def test_over_100_reports_real_pct_and_limit_hit() -> None:
    snap = build_snapshot(_data(totalTokens=20000), _args(), token_limit=19000)
    # real overage is reported (not clamped), and the exit code is limit_hit
    assert snap["limits"]["five_hour"]["used_percentage"] == 105.3
    assert snap["status"]["code"] == 11


def test_rounding_does_not_false_fire_limit_hit() -> None:
    # 18992/19000 = 99.96% -> rounds to 100.0 for display but is NOT a limit hit
    snap = build_snapshot(_data(totalTokens=18992), _args(), token_limit=19000)
    assert snap["status"]["code"] == 10  # near_limit, not 11


def test_no_limit_status_indeterminate() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=0)
    assert snap["limits"]["five_hour"]["used_percentage"] is None
    assert snap["status"]["code"] == 20


def test_limit_messages_force_limit_hit() -> None:
    """A refusal outranks the local percentage — while it is still in force."""
    now = datetime(2026, 6, 27, 16, 0, tzinfo=timezone.utc)
    snap = build_snapshot(
        _data(
            limitMessages=[
                {
                    "type": "rate_limit",
                    "timestamp": (now - timedelta(seconds=30)).isoformat(),
                }
            ]
        ),
        _args(),
        token_limit=19000,
        now=now,
    )
    assert snap["status"]["code"] == 11


def test_model_distribution_includes_all_families() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    dist = snap["local"]["model_distribution"]
    families = {m["family"] for m in dist}
    assert {"opus", "sonnet"} <= families
    # Percentages are model-relative (input+output), so they sum to ~100 — not
    # diluted by cache-read tokens.
    assert round(sum(m["percentage"] for m in dist)) == 100


def test_local_block_keeps_its_own_percentage_under_api_override() -> None:
    """--show-both needs the local estimate after five_hour flips source."""
    api_limits = {
        "five_hour": {"used_percentage": 17.0, "resets_at_epoch": 1782579600},
        "seven_day": {"used_percentage": None, "resets_at_epoch": None},
        "stale": False,
    }
    snap = build_snapshot(_data(), _args(), token_limit=19000, api_limits=api_limits)

    assert snap["limits"]["five_hour"]["used_percentage"] == 17.0
    assert snap["limits"]["five_hour"]["confidence"] == "experimental"
    assert snap["local"]["used_percentage"] == 63.2


def test_limits_block_exposes_only_the_two_contract_windows() -> None:
    """limits.* children are all shaped like rate_limits.{five_hour,seven_day}."""
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    assert set(snap["limits"]) == {"five_hour", "seven_day"}


def test_model_label_prefers_the_reported_name() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000, model="Opus 5")
    assert snap["model"] == "Opus 5"


def test_model_label_falls_back_to_dominant_local_family() -> None:
    """No reported name: the heaviest family in the window, as a family."""
    snap = build_snapshot(_data(), _args(), token_limit=19000)
    # The fixture is opus-heavy (6200+2900 vs 1900+540).
    assert snap["model"] == "Opus"


def test_model_label_is_none_when_nothing_is_known() -> None:
    snap = build_snapshot(_data(active=False), _args(), token_limit=19000)
    assert snap["model"] is None


def test_model_label_ignores_blank_reported_names() -> None:
    snap = build_snapshot(_data(), _args(), token_limit=19000, model="   ")
    assert snap["model"] == "Opus"


def _limit_msg(minutes_ago: int, now: datetime) -> dict:
    stamp = now - timedelta(minutes=minutes_ago)
    return {"type": "api_rate_limit", "timestamp": stamp.isoformat(), "content": "429"}


def test_a_cleared_refusal_does_not_report_as_limit_hit() -> None:
    """A 429 hours ago is still inside the 5h window but has long since cleared.

    Reporting it as limit_hit makes --once exit 11, which anything running the
    command reads as failure — it blanks a statusline.
    """
    now = datetime(2026, 6, 27, 16, 0, tzinfo=timezone.utc)
    snap = build_snapshot(
        _data(limitMessages=[_limit_msg(180, now)]),
        _args(),
        token_limit=19000,
        now=now,
    )
    assert snap["status"] == {"code": 0, "label": "ok"}


def test_a_fresh_refusal_still_reports_limit_hit() -> None:
    now = datetime(2026, 6, 27, 16, 0, tzinfo=timezone.utc)
    snap = build_snapshot(
        _data(limitMessages=[_limit_msg(1, now)]),
        _args(),
        token_limit=19000,
        now=now,
    )
    assert snap["status"] == {"code": 11, "label": "limit_hit"}


def test_exhausted_percentage_still_reports_limit_hit_without_any_message() -> None:
    snap = build_snapshot(_data(totalTokens=20000), _args(), token_limit=19000)
    assert snap["status"]["code"] == 11


def test_malformed_limit_message_timestamps_are_ignored() -> None:
    now = datetime(2026, 6, 27, 16, 0, tzinfo=timezone.utc)
    snap = build_snapshot(
        _data(limitMessages=[{"timestamp": "not-a-date"}, "junk", {}]),
        _args(),
        token_limit=19000,
        now=now,
    )
    assert snap["status"]["code"] == 0
