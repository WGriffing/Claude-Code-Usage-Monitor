"""Live rich TUI uses the same official-aware snapshot as machine outputs."""

import argparse
import importlib
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from claude_monitor.output.snapshots import build_snapshot
from claude_monitor.ui.display_controller import DisplayController
from claude_monitor.ui.session_display import SessionDisplayComponent
from claude_monitor.utils.display_width import display_width

cli_main = importlib.import_module("claude_monitor.cli.main")


def _payload(total: int = 12008) -> dict[str, Any]:
    return {
        "token_limit": 19000,
        "data": {
            "blocks": [
                {
                    "id": "b1",
                    "isActive": True,
                    "isGap": False,
                    "startTime": "2026-06-27T12:00:00+00:00",
                    "endTime": "2026-06-27T17:00:00+00:00",
                    "durationMinutes": 300,
                    "tokenCounts": {
                        "inputTokens": 8500,
                        "outputTokens": 3508,
                        "cacheCreationInputTokens": 5000,
                        "cacheReadInputTokens": 2000,
                    },
                    "totalTokens": total,
                    "costUSD": 4.27,
                    "sentMessagesCount": 42,
                    "burnRate": {"tokensPerMinute": 40.0, "costPerHour": 1.31},
                }
            ]
        },
    }


def _official_limits() -> dict[str, Any]:
    return {
        "five_hour": {
            "used_percentage": 42.5,
            "resets_at": "2026-06-27T17:00:00+00:00",
            "resets_at_epoch": 1782579600,
            "stale": False,
        }
    }


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        view="realtime",
        theme="dark",
        plan="pro",
        timezone="UTC",
        time_format="24h",
        refresh_per_second=1.0,
        refresh_rate=10,
        compact=False,
        write_state=False,
        set_terminal_title=False,
        custom_limit_tokens=None,
        hide_model_distribution=False,
        no_header=True,
        no_emoji=False,
        api=False,
    )


def test_live_rich_tui_receives_official_snapshot_without_machine_consumers() -> None:
    """Normal interactive TUI must not skip the official-aware snapshot."""

    class LiveOrchestrator:
        def __init__(self, **_: Any) -> None:
            self.callback = None

        def set_args(self, _args: argparse.Namespace) -> None:
            pass

        def register_update_callback(self, callback: Any) -> None:
            self.callback = callback

        def register_session_callback(self, _callback: Any) -> None:
            pass

        def start(self) -> None:
            assert self.callback is not None
            self.callback(_payload())

        def wait_for_initial_data(self, timeout: float) -> bool:
            return True

        def stop(self) -> None:
            pass

    live_display = MagicMock()
    display_controller = Mock()
    display_controller.live_manager.create_live_display.return_value = live_display
    display_controller.create_loading_display.return_value = "loading"
    display_controller.create_data_display.return_value = "display"

    with (
        patch.object(cli_main, "discover_claude_data_paths", return_value=[Path("/x")]),
        patch.object(cli_main, "_get_initial_token_limit", return_value=19000),
        patch.object(cli_main, "get_themed_console", return_value=Mock()),
        patch.object(cli_main, "setup_terminal", return_value=None),
        patch.object(cli_main, "enter_alternate_screen"),
        patch.object(cli_main, "restore_terminal"),
        patch.object(cli_main, "DisplayController", return_value=display_controller),
        patch.object(cli_main, "MonitoringOrchestrator", LiveOrchestrator),
        patch.object(cli_main, "read_official_limits", return_value=_official_limits()),
        patch.object(cli_main.signal, "pause", side_effect=KeyboardInterrupt),
        patch.object(cli_main, "handle_cleanup_and_exit", side_effect=SystemExit(0)),
    ):
        with pytest.raises(SystemExit):
            cli_main._run_monitoring(_args())

    snapshot = display_controller.create_data_display.call_args.kwargs["snapshot"]
    five = snapshot["limits"]["five_hour"]
    assert five["confidence"] == "official"
    assert five["used_percentage"] == 42.5


def test_display_controller_uses_official_snapshot_percentage_for_token_bar() -> None:
    args = _args()
    payload = _payload()
    snapshot = build_snapshot(
        payload["data"], args, payload["token_limit"], official=_official_limits()
    )

    with patch("claude_monitor.ui.display_controller.NotificationManager"):
        controller = DisplayController()

    with (
        patch.object(
            controller.session_display, "format_active_session_screen"
        ) as mock_format,
        patch.object(
            controller.buffer_manager, "create_screen_renderable"
        ) as mock_render,
    ):
        mock_format.return_value = ["screen"]
        mock_render.return_value = "rendered"

        result = controller.create_data_display(
            payload["data"], args, payload["token_limit"], snapshot=snapshot
        )

    assert result == "rendered"
    rendered_kwargs = mock_format.call_args.kwargs
    assert rendered_kwargs["usage_percentage"] == 42.5
    assert rendered_kwargs["limit_confidence"] == "official"


def test_no_active_screen_uses_official_snapshot_percentage() -> None:
    args = _args()
    snapshot = build_snapshot({"blocks": []}, args, 19000, official=_official_limits())

    lines = SessionDisplayComponent().format_no_active_session_screen(
        plan="pro",
        timezone="UTC",
        token_limit=19000,
        current_time=None,
        args=args,
        snapshot=snapshot,
    )
    joined = "\n".join(lines)

    assert "42.5%" in joined
    assert "(official)" in joined
    assert "--" in next(line for line in lines if "Tokens:" in line)


def _api_limits(pct: float = 17.0, stale: bool = False) -> dict[str, Any]:
    return {
        "five_hour": {
            "used_percentage": pct,
            "resets_at_epoch": 1782579600,
        },
        "seven_day": {"used_percentage": None, "resets_at_epoch": None},
        "stale": stale,
    }


def _rendered_kwargs(args: argparse.Namespace, snapshot: dict) -> dict[str, Any]:
    payload = _payload()
    with patch("claude_monitor.ui.display_controller.NotificationManager"):
        controller = DisplayController()
    with (
        patch.object(
            controller.session_display, "format_active_session_screen"
        ) as mock_format,
        patch.object(controller.buffer_manager, "create_screen_renderable"),
    ):
        mock_format.return_value = ["screen"]
        controller.create_data_display(
            payload["data"], args, payload["token_limit"], snapshot=snapshot
        )
    return mock_format.call_args.kwargs


def test_show_both_keeps_headline_on_local_estimate() -> None:
    """--show-both must compare the two sources, not print one twice."""
    args = _args()
    args.show_both = True
    payload = _payload()
    snapshot = build_snapshot(
        payload["data"], args, payload["token_limit"], official=_official_limits()
    )

    kwargs = _rendered_kwargs(args, snapshot)

    # 12008/19000 locally; the statusline reports 42.5%.
    assert kwargs["usage_percentage"] == 63.2
    assert kwargs["limit_confidence"] == "local_estimate"
    assert kwargs["api_usage_percentage"] == 42.5
    assert kwargs["api_limit_confidence"] == "official"
    assert kwargs["show_api_row"] is True


def test_show_both_reports_experimental_api_percentage() -> None:
    args = _args()
    args.show_both = True
    payload = _payload()
    snapshot = build_snapshot(
        payload["data"], args, payload["token_limit"], api_limits=_api_limits()
    )

    kwargs = _rendered_kwargs(args, snapshot)

    assert kwargs["usage_percentage"] == 63.2
    assert kwargs["api_usage_percentage"] == 17.0
    assert kwargs["api_limit_confidence"] == "experimental"


def test_show_both_never_invents_a_percentage_when_unavailable() -> None:
    """A stale API window has no trustworthy number; 0.0% would be a lie."""
    args = _args()
    args.show_both = True
    payload = _payload()
    snapshot = build_snapshot(
        payload["data"],
        args,
        payload["token_limit"],
        api_limits=_api_limits(stale=True),
    )

    kwargs = _rendered_kwargs(args, snapshot)

    assert kwargs["show_api_row"] is True
    assert kwargs["api_usage_percentage"] is None
    # Headline falls back to the local estimate, as it does without --show-both.
    assert kwargs["usage_percentage"] == 63.2
    assert kwargs["limit_confidence"] == "local_estimate"


def test_show_both_off_leaves_official_headline_untouched() -> None:
    """The default path must behave exactly as before the flag existed."""
    args = _args()
    payload = _payload()
    snapshot = build_snapshot(
        payload["data"], args, payload["token_limit"], official=_official_limits()
    )

    kwargs = _rendered_kwargs(args, snapshot)

    assert kwargs["usage_percentage"] == 42.5
    assert kwargs["limit_confidence"] == "official"
    assert "show_api_row" not in kwargs
    assert "api_usage_percentage" not in kwargs


def test_overlay_survives_snapshot_without_any_percentage() -> None:
    """Regression: a missing percentage must not raise (unbound confidence)."""
    with patch("claude_monitor.ui.display_controller.NotificationManager"):
        controller = DisplayController()

    processed: dict[str, Any] = {}
    snapshot = {
        "stale": False,
        "limits": {"five_hour": {"used_percentage": None, "confidence": "unknown"}},
        "local": {},
    }
    controller._apply_snapshot_limit_overlay(processed, snapshot, show_both=True)

    assert processed["api_usage_percentage"] is None
    assert "limit_tokens_label" not in processed


def test_session_display_renders_api_row_aligned() -> None:
    """The API row shares the Token Usage row's bar column."""
    comp = SessionDisplayComponent()
    line = comp._api_usage_line(17.0, "experimental", stale=False)

    assert "API Usage" in line
    assert "17.0%" in line
    assert "(experimental)" in line

    def bar_column(text: str) -> int:
        """Display cells before the bar's status marker."""
        plain = re.sub(r"\[(/|[a-z][^\]]*)\]", "", text)
        marker = re.search(r"[🟢🟡🔴⚪!]", plain)
        assert marker is not None
        return display_width(plain[: marker.start()])

    token_row = f"{comp._metric_prefix('📊', 'Token Usage')}{comp._render_wide_progress_bar(63.2)}"
    assert bar_column(line) == bar_column(token_row)
    # And the unavailable variant keeps the same column.
    assert bar_column(comp._api_usage_line(None, None, stale=True)) == bar_column(
        token_row
    )


def test_session_display_api_row_shows_dashes_when_unavailable() -> None:
    comp = SessionDisplayComponent()
    line = comp._api_usage_line(None, None, stale=True)

    assert "--" in line
    assert "(stale)" in line
    assert "0.0%" not in line

    fresh_missing = comp._api_usage_line(None, None, stale=False)
    assert "(unavailable)" in fresh_missing
