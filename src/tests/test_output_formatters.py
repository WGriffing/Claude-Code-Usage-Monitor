"""Tests for the one-shot snapshot formatters (#126)."""

import json
from types import SimpleNamespace

from claude_monitor.output import (
    build_snapshot,
    format_compact,
    format_json,
    format_text,
)

_SNAP = {
    "schema_version": "1.0",
    "stale": False,
    "confidence": "local_estimate",
    "limits": {"five_hour": {"used_percentage": 63.2, "resets_at": None}},
    "local": {"model_distribution": [{"family": "opus", "percentage": 71.3}]},
}


def test_format_json_roundtrips() -> None:
    assert json.loads(format_json(_SNAP)) == _SNAP


def test_format_json_rejects_non_finite() -> None:
    """A stray NaN/Infinity must raise, never emit invalid JSON for consumers."""
    import pytest

    with pytest.raises(ValueError):
        format_json({"x": float("nan")})


def test_format_json_indent_and_unicode() -> None:
    out = format_json({"k": "zażółć"})
    assert "\n  " in out  # indent=2
    assert "zażółć" in out  # ensure_ascii=False


def test_format_text_greppable_key_value_lines() -> None:
    out = format_text(_SNAP)
    assert "schema_version=1.0" in out
    assert "limits.five_hour.used_percentage=63.2" in out
    assert "local.model_distribution[0].family=opus" in out
    # None renders as the explicit token 'null' (distinct from an empty string)
    assert "limits.five_hour.resets_at=null" in out
    assert "resets_at=None" not in out


def test_format_text_escapes_newlines_in_values() -> None:
    """A value with a newline must not split into a second, malformed line."""
    out = format_text({"source": {"data_paths": ["/a\nrogue=value"]}})
    assert "/a\\nrogue=value" in out
    # Every emitted line is a single key=value record (no bare continuation line).
    assert all("=" in line for line in out.splitlines())


def test_format_text_no_rich_markup() -> None:
    out = format_text(_SNAP)
    assert "[" not in out.replace("[0]", "").replace("[1]", "")  # no [value] markup


def test_package_exports_build_snapshot() -> None:
    assert callable(build_snapshot)


def test_format_compact_single_line() -> None:
    snap = {
        "limits": {
            "five_hour": {
                "used_percentage": 63.2,
                "tokens_used": 12008,
                "token_limit": 19000,
                "resets_at": "2026-06-27T17:00:00+00:00",
            }
        },
        "local": {"burn_rate_tokens_per_minute": 158.4, "cost_usd": 4.27},
    }
    line = format_compact(snap, SimpleNamespace(timezone="UTC", time_format="24h"))
    assert "\n" not in line
    assert "63.2%" in line
    assert "12.0K/19.0K" in line
    assert "158/min" in line
    assert "reset 17:00" in line
    assert "$4.27" in line


def test_format_compact_reset_uses_display_timezone() -> None:
    """The reset clock follows --timezone/--time-format, not raw ISO UTC (#65)."""
    snap = {
        "limits": {"five_hour": {"resets_at": "2026-06-27T17:00:00+00:00"}},
        "local": {},
    }

    args = SimpleNamespace(timezone="America/New_York", time_format="24h")
    assert "reset 13:00" in format_compact(snap, args)

    args = SimpleNamespace(timezone="America/New_York", time_format="12h")
    assert "reset 1:00 PM" in format_compact(snap, args)


def test_format_compact_reset_falls_back_to_local_window() -> None:
    """An external window carries no reset time; the local one fills the field."""
    snap = {
        "limits": {"five_hour": {"used_percentage": 40.0, "resets_at": None}},
        "local": {"resets_at": "2026-06-27T17:00:00+00:00"},
    }
    line = format_compact(snap, SimpleNamespace(timezone="UTC", time_format="24h"))
    assert "reset 17:00" in line


def test_format_compact_reset_survives_unparseable_value() -> None:
    snap = {"limits": {"five_hour": {"resets_at": 1780000000}}, "local": {}}
    line = format_compact(snap, SimpleNamespace(timezone="UTC", time_format="24h"))
    assert "\n" not in line
    assert "reset" in line


def test_format_compact_handles_missing_fields() -> None:
    line = format_compact({"limits": {"five_hour": {}}, "local": {}})
    assert "\n" not in line
    assert "--%" in line
    assert "reset --:--" in line


def test_format_compact_official_omits_token_detail() -> None:
    """Official limits have no token counts -> no misleading (0/?) parenthetical."""
    snap = {
        "limits": {
            "five_hour": {
                "used_percentage": 73.5,
                "tokens_used": None,
                "token_limit": None,
                "resets_at": "2026-06-27T17:00:00+00:00",
                "confidence": "official",
            }
        },
        "local": {"burn_rate_tokens_per_minute": 200.0, "cost_usd": 9.0},
    }
    line = format_compact(snap)
    assert "73.5%" in line
    assert "(" not in line  # no token parenthetical
    assert "claude 73.5% |" in line


def test_format_compact_includes_pace_token() -> None:
    snap = {
        "limits": {"five_hour": {"used_percentage": 75.0}},
        "local": {},
        "pace": {"label": "slow down", "confidence": "official"},
    }

    line = format_compact(snap)

    assert "pace=slow-down" in line


def test_format_compact_weekly_renders_only_official_seven_day() -> None:
    local_only = {
        "limits": {
            "five_hour": {"used_percentage": 60.0},
            "seven_day": {"used_percentage": None, "confidence": "unknown"},
        },
        "local": {},
    }
    official_weekly = {
        "limits": {
            "five_hour": {"used_percentage": 60.0},
            "seven_day": {"used_percentage": 18.0, "confidence": "official"},
        },
        "local": {},
    }

    assert "7d" not in format_compact(local_only)
    assert "7d 18.0%" in format_compact(official_weekly)


def _both_args(**over: object) -> SimpleNamespace:
    base = {"timezone": "UTC", "time_format": "24h", "show_both": True}
    base.update(over)
    return SimpleNamespace(**base)


def _api_snap(confidence: str = "experimental") -> dict:
    return {
        "limits": {
            "five_hour": {
                "used_percentage": 20.0,
                "tokens_used": None,
                "token_limit": None,
                "resets_at": "2026-06-27T17:00:00+00:00",
                "confidence": confidence,
            }
        },
        "local": {
            "used_percentage": 17.7,
            "tokens_used": 38_100_000,
            "token_limit": 214_940_459,
            "cost_usd": 100.62,
            "burn_rate_tokens_per_minute": 382_400,
        },
    }


def test_format_compact_show_both_leads_with_the_labelled_api_percentage() -> None:
    """--show-both labels both numbers, API first for prominence."""
    line = format_compact(_api_snap(), _both_args())

    assert line.startswith("claude | API 20.0% | local 17.7% (38.1M/214.9M) |")
    # Neither number stands in for the other.
    assert line.count("20.0%") == 1
    assert line.count("17.7%") == 1


def test_format_compact_show_both_names_the_official_source() -> None:
    """A statusline number is not the API; the label must not claim otherwise."""
    line = format_compact(_api_snap(confidence="official"), _both_args())

    assert line.startswith("claude | official 20.0% |")
    assert "API" not in line


def test_format_compact_show_both_keeps_field_when_api_unknown() -> None:
    """A local-only window has no reported number; the API field says so."""
    line = format_compact(_api_snap(confidence="local_estimate"), _both_args())

    assert line.startswith("claude | API --% | local 17.7% (38.1M/214.9M) |")


def test_format_compact_without_show_both_is_unchanged() -> None:
    """The default line keeps the reported headline and hides mixed-source counts."""
    line = format_compact(_api_snap(), _both_args(show_both=False))

    assert line.startswith("claude 20.0% |")
    assert "local" not in line
    assert "38.1M" not in line


def test_format_compact_includes_terse_runout() -> None:
    snap = {
        "generated_at": "2026-06-27T14:00:00+00:00",
        "limits": {"five_hour": {"used_percentage": 60.0}},
        "local": {},
        "forecast": {"predicted_tokens_exhausted_at": "2026-06-27T16:39:00+00:00"},
    }
    line = format_compact(snap, SimpleNamespace(timezone="UTC", time_format="12h"))

    assert "| out 4:39 PM |" in line
    # Same day needs no offset.
    assert "+1d" not in line


def test_format_compact_runout_marks_a_later_day() -> None:
    snap = {
        "generated_at": "2026-06-27T22:00:00+00:00",
        "limits": {"five_hour": {"used_percentage": 60.0}},
        "local": {},
        "forecast": {"predicted_tokens_exhausted_at": "2026-06-28T00:28:00+00:00"},
    }
    line = format_compact(snap, SimpleNamespace(timezone="UTC", time_format="12h"))

    assert "out 12:28 AM +1d" in line


def test_format_compact_runout_reports_a_hit_limit() -> None:
    snap = {
        "limits": {"five_hour": {"used_percentage": 100.0}},
        "local": {},
        "forecast": {"display": "limit hit", "predicted_tokens_exhausted_at": None},
    }
    line = format_compact(snap)
    assert "out now (!)" in line
    assert "[warning]" in line


def test_format_compact_omits_runout_without_an_estimate() -> None:
    snap = {"limits": {"five_hour": {"used_percentage": 60.0}}, "local": {}}
    assert "out" not in format_compact(snap)


def _runout_snap(exhausted: str, resets: str) -> dict:
    return {
        "generated_at": "2026-06-27T14:00:00+00:00",
        "limits": {"five_hour": {"used_percentage": 88.0, "resets_at": resets}},
        "local": {},
        "forecast": {"predicted_tokens_exhausted_at": exhausted},
    }


def test_format_compact_flags_running_out_before_reset() -> None:
    """Running dry before the window resets is the one field worth interrupting."""
    args = SimpleNamespace(timezone="UTC", time_format="24h")
    snap = _runout_snap("2026-06-27T15:30:00+00:00", "2026-06-27T17:00:00+00:00")

    line = format_compact(snap, args)

    assert "out 15:30 (!)" in line
    assert "[warning]" in line and "[bold]" in line


def test_format_compact_does_not_flag_running_out_after_reset() -> None:
    args = SimpleNamespace(timezone="UTC", time_format="24h")
    snap = _runout_snap("2026-06-27T18:30:00+00:00", "2026-06-27T17:00:00+00:00")

    line = format_compact(snap, args)

    assert "out 18:30" in line
    assert "(!)" not in line
    assert "[warning]" not in line


def test_format_compact_runout_warning_renders_and_strips_cleanly() -> None:
    """Styled on a terminal, plain text once piped — statuslines must stay clean."""
    import io

    from rich.console import Console

    from claude_monitor.terminal.themes import get_compact_console

    args = SimpleNamespace(timezone="UTC", time_format="24h")
    line = format_compact(
        _runout_snap("2026-06-27T15:30:00+00:00", "2026-06-27T17:00:00+00:00"), args
    )

    styled = io.StringIO()
    Console(file=styled, force_terminal=True, highlight=False).print(
        line, soft_wrap=True
    )
    assert "\x1b[" in styled.getvalue()
    assert "[warning]" not in styled.getvalue()

    piped = io.StringIO()
    Console(file=piped, highlight=False).print(line, soft_wrap=True)
    assert "\x1b[" not in piped.getvalue()
    assert "out 15:30 (!)" in piped.getvalue()

    # The compact console must not force colour the way the TUI console does.
    assert get_compact_console().is_terminal is False


def test_format_compact_names_the_model_in_use() -> None:
    """The lead tag identifies the model, not the tool."""
    snap = _api_snap()
    snap["model"] = "Opus 5"

    assert format_compact(snap, _both_args()).startswith("Opus 5 | API 20.0% |")
    # And without --show-both the tag still leads the percentage.
    assert format_compact(snap, _both_args(show_both=False)).startswith(
        "Opus 5 20.0% |"
    )


def test_format_compact_falls_back_to_tool_name_without_a_model() -> None:
    """No model known: the line still starts with something identifiable."""
    assert format_compact(_api_snap(), _both_args()).startswith("claude | ")
