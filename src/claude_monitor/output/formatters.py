"""Formatters for the one-shot snapshot (#126): json and greppable text."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, List, Optional

import pytz

from claude_monitor.utils.time_utils import (
    format_display_time,
    get_time_format_preference,
)


def format_json(snapshot: dict) -> str:
    """Pretty, stable JSON (indent=2, unicode preserved).

    ``allow_nan=False`` so a stray non-finite value raises here rather than
    emitting ``NaN``/``Infinity`` literals that are invalid JSON for consumers.
    """
    return json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False)


def _abbrev(n: float) -> str:
    n = float(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(int(n))


def _compact_pace_label(label: Any) -> str:
    return str(label).strip().lower().replace(" ", "-")


def _compact_token_detail(window: dict) -> str:
    """The ``(used/limit)`` parenthetical, empty when there is no token count."""
    tokens_used = window.get("tokens_used")
    if tokens_used is None:
        return ""
    limit = window.get("token_limit")
    return f" ({_abbrev(tokens_used)}/{_abbrev(limit) if limit else '?'})"


def _compact_display_dt(value: Any, args: Any = None) -> Optional[datetime]:
    """Parse an ISO snapshot timestamp into the display timezone."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    tz_name = getattr(args, "timezone", None)
    try:
        return parsed.astimezone(pytz.timezone(tz_name)) if tz_name else parsed
    except (pytz.exceptions.UnknownTimeZoneError, ValueError):
        return parsed


def _compact_clock(moment: datetime, args: Any = None) -> str:
    return format_display_time(
        moment, use_12h_format=get_time_format_preference(args), include_seconds=False
    )


def _compact_reset_clock(resets_at: Any, args: Any = None) -> str:
    """Reset clock in the display timezone, honouring --timezone/--time-format.

    Snapshot times are ISO UTC; slicing ``resets_at[11:16]`` would print UTC and
    ignore both flags. That slice stays as the fallback for anything unparseable.
    """
    if not resets_at:
        return "--:--"
    parsed = _compact_display_dt(resets_at, args)
    if parsed is None:
        return str(resets_at)[11:16] or "--:--"
    return _compact_clock(parsed, args)


def _compact_runout(
    snapshot: dict, args: Any = None, reset_at: Optional[datetime] = None
) -> Optional[str]:
    """Terse run-out estimate, or None when there is nothing to project.

    A day offset is appended only when the estimate is not today, so the common
    case stays as short as the ``reset`` field it sits beside.

    Running out *before* the window resets is the one thing in this line worth
    interrupting a glance for, so that case is marked ``(!)`` and styled. The
    marker is plain text so it survives being piped somewhere without colour.
    """
    forecast = snapshot.get("forecast") or {}
    if str(forecast.get("display") or "").strip().lower() == "limit hit":
        return "[warning][bold]out now (!)[/bold][/warning]"

    exhausted = _compact_display_dt(forecast.get("predicted_tokens_exhausted_at"), args)
    if exhausted is None:
        return None

    field = f"out {_compact_clock(exhausted, args)}"
    now = _compact_display_dt(snapshot.get("generated_at"), args)
    if now is not None:
        days = (exhausted.date() - now.date()).days
        if days:
            field = f"{field} {days:+d}d"

    if reset_at is not None and exhausted < reset_at:
        return f"[warning][bold]{field} (!)[/bold][/warning]"
    return field


def format_compact(snapshot: dict, args: Any = None) -> str:
    """One glanceable line from the snapshot: usage, burn rate, reset, cost (#65)."""
    limits = snapshot.get("limits", {})
    five = limits.get("five_hour", {})
    local = snapshot.get("local", {})

    headline_pct = five.get("used_percentage")
    tokens_used = five.get("tokens_used")
    token_limit = five.get("token_limit")

    confidence = five.get("confidence")
    show_both = getattr(args, "show_both", False)
    external = confidence in {"official", "experimental"}
    reported_field = local_field = None
    if show_both:
        # Both numbers get an explicit label, reported one first for prominence,
        # so neither can be mistaken for the other. "claude" is then just the
        # name tag, which is why it carries no percentage of its own.
        reported_pct = five.get("used_percentage") if external else None
        reported_label = "official" if confidence == "official" else "API"
        reported_pct_s = f"{reported_pct:.1f}%" if reported_pct is not None else "--%"
        reported_field = f"{reported_label} {reported_pct_s}"

        local_pct = local.get("used_percentage")
        local_pct_s = f"{local_pct:.1f}%" if local_pct is not None else "--%"
        local_field = f"local {local_pct_s}{_compact_token_detail(local)}"
        tokens_used = None  # counts belong to the local field now

    pct_s = f"{headline_pct:.1f}%" if headline_pct is not None else "--%"

    # Official limits report a percentage but no token counts; only show the
    # (used/limit) detail when we actually have a local token count.
    used_s = ""
    if tokens_used is not None:
        used_s = (
            f" ({_abbrev(tokens_used)}/{_abbrev(token_limit) if token_limit else '?'})"
        )

    bpm = local.get("burn_rate_tokens_per_minute")
    bpm_s = f"{_abbrev(bpm)}/min" if bpm is not None else "--/min"

    # An official/experimental window may carry no reset time; fall back to the
    # local one so the field is not blank when the headline flips source.
    resets_at = five.get("resets_at") or local.get("resets_at")
    reset_s = _compact_reset_clock(resets_at, args)

    cost = local.get("cost_usd") or 0.0
    # The name tag says which model is in use when that is known, falling back to
    # the tool's own name so the line always starts with something identifiable.
    name = snapshot.get("model") or "claude"
    parts = [name if show_both else f"{name} {pct_s}{used_s}"]
    if reported_field:
        parts.append(reported_field)
    if local_field:
        parts.append(local_field)
    parts += [bpm_s, f"reset {reset_s}"]

    runout = _compact_runout(snapshot, args, _compact_display_dt(resets_at, args))
    if runout:
        parts.append(runout)

    seven = limits.get("seven_day") or {}
    if (
        seven.get("confidence") == "official"
        and seven.get("used_percentage") is not None
    ):
        parts.append(f"7d {seven['used_percentage']:.1f}%")

    pace = snapshot.get("pace") or {}
    pace_label = _compact_pace_label(pace.get("label", ""))
    if pace_label and pace_label != "unknown":
        parts.append(f"pace={pace_label}")

    parts.append(f"${cost:.2f}")
    return " | ".join(parts)


class _MissingTitleValue:
    def __format__(self, _format_spec: str) -> str:
        return "--"

    def __str__(self) -> str:
        return "--"


_MISSING_TITLE_VALUE = _MissingTitleValue()


def _title_number(value: Any) -> Any:
    if value is None:
        return _MISSING_TITLE_VALUE
    if isinstance(value, (int, float)) and not math.isfinite(value):
        return _MISSING_TITLE_VALUE
    return value


def _title_reset(value: Any) -> str:
    if isinstance(value, str) and len(value) >= 16:
        return value[11:16]
    return "--:--"


def format_terminal_title(snapshot: dict, template: str) -> str:
    """Format a terminal title from the canonical snapshot fields (#142)."""
    five = snapshot.get("limits", {}).get("five_hour", {})
    local = snapshot.get("local", {})
    values = {
        "pct": _title_number(five.get("used_percentage")),
        "plan": snapshot.get("plan") or "unknown",
        "used": _title_number(five.get("tokens_used")),
        "limit": _title_number(five.get("token_limit")),
        "cost": _title_number(local.get("cost_usd")),
        "reset": _title_reset(five.get("resets_at")),
    }
    return template.format(**values)


def format_text(snapshot: dict) -> str:
    """Flat, greppable ``dotted.key=value`` lines with no Rich markup."""
    lines: List[str] = []

    def scalar(value: Any) -> str:
        if value is None:
            return "null"
        # Keep one record per line: escape control chars so a value containing a
        # newline can't split into a second, malformed key=value line.
        return (
            str(value).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")
        )

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, val in value.items():
                walk(f"{prefix}.{key}" if prefix else key, val)
        elif isinstance(value, list):
            for i, val in enumerate(value):
                walk(f"{prefix}[{i}]", val)
        else:
            lines.append(f"{prefix}={scalar(value)}")

    walk("", snapshot)
    return "\n".join(lines)
