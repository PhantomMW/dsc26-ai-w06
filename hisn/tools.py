"""Hisn's three tools: asset lookup, runbook search, related-alert count. You write this file."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Callable

from hisn.retrieval import search_runbooks  # re-exported: tests import it from here too

__all__ = ["lookup_asset", "related_alerts", "search_runbooks", "TOOLS", "TOOL_SCHEMAS"]

_DATA_DIR = Path(__file__).resolve().parent / "data"
_ASSETS_PATH = _DATA_DIR / "assets.json"
_ALERTS_PATH = _DATA_DIR / "alerts.jsonl"


def _parse_iso_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def lookup_asset(host: str) -> dict:
    """Owner, criticality and environment of a host.

    Match ignoring case and surrounding spaces. Known host: the asset's fields (from
    hisn/data/assets.json) plus `"known": True`. Unknown host: `{"host": host, "known": False}`.
    """
    needle = host.strip().lower()
    assets = json.loads(_ASSETS_PATH.read_text(encoding="utf-8"))
    for asset in assets:
        if str(asset.get("host", "")).strip().lower() == needle:
            return {**asset, "known": True}
    return {"host": host, "known": False}


def related_alerts(rule_id: str, agent: str, around: str, window_minutes: int = 60) -> dict:
    """Count alerts with the same rule on the same agent in the window before a time.

    Alerts from hisn/data/alerts.jsonl with the same `rule.id` and `agent.name` (agent compared
    ignoring case), with `around - window_minutes <= timestamp <= around` (both ends inclusive).
    Returns `{"count": int, "alert_ids": [...]}` in file order.
    `ValueError` unless `1 <= window_minutes <= 1440`.
    """
    if isinstance(window_minutes, bool) or not isinstance(window_minutes, int) or not (1 <= window_minutes <= 1440):
        raise ValueError("window_minutes must be an integer between 1 and 1440")

    end_dt = _parse_iso_utc(around)
    start_dt = end_dt - timedelta(minutes=window_minutes)
    target_rule = str(rule_id)
    target_agent = agent.lower()

    alert_ids: list[str] = []
    with _ALERTS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            alert = json.loads(stripped)
            alert_rule = str(alert.get("rule", {}).get("id", ""))
            alert_agent = str(alert.get("agent", {}).get("name", "")).lower()
            if alert_rule != target_rule or alert_agent != target_agent:
                continue
            alert_dt = _parse_iso_utc(alert["timestamp"])
            if start_dt <= alert_dt <= end_dt:
                alert_ids.append(alert["id"])

    return {"count": len(alert_ids), "alert_ids": alert_ids}


TOOLS: dict[str, Callable[..., Any]] = {
    "lookup_asset": lookup_asset,
    "search_runbooks": search_runbooks,
    "related_alerts": related_alerts,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_asset",
        "description": "Look up the owner, criticality, and environment for a host.",
        "input_schema": {
            "type": "object",
            "properties": {
                "host": {
                    "type": "string",
                    "description": "Hostname or agent name to look up.",
                },
            },
            "required": ["host"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_runbooks",
        "description": "Search Hisn's SOC runbooks and return top matches with citable IDs.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query describing the alert or observed activity.",
                },
                "k": {
                    "type": "integer",
                    "description": "Maximum number of runbooks to return (1-10, default 3).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "related_alerts",
        "description": "Count recent alerts with the same rule ID and agent name within a lookback window.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rule_id": {
                    "type": "string",
                    "description": "Wazuh rule ID to match.",
                },
                "agent": {
                    "type": "string",
                    "description": "Agent or host name to match.",
                },
                "around": {
                    "type": "string",
                    "description": "Reference ISO-8601 UTC timestamp marking the end of the window.",
                },
                "window_minutes": {
                    "type": "integer",
                    "description": "Lookback window size in minutes (1-1440, default 60).",
                },
            },
            "required": ["rule_id", "agent", "around"],
            "additionalProperties": False,
        },
    },
]
