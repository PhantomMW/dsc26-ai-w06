"""MCP server exposing Hisn's three tools. You write this file (mcp 2.2.0, the v2 SDK)."""
from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from hisn.retrieval import search_runbooks as _search_runbooks
from hisn.tools import lookup_asset as _lookup_asset
from hisn.tools import related_alerts as _related_alerts

server = MCPServer("hisn-triage")


@server.tool()
def lookup_asset(host: str) -> dict[str, Any]:
    """Look up the owner, criticality, and environment for a host."""
    return _lookup_asset(host)


@server.tool()
def search_runbooks(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Search Hisn's SOC runbooks. Returns matching runbooks with citable IDs."""
    return _search_runbooks(query, k=k)


@server.tool()
def related_alerts(
    rule_id: str,
    agent: str,
    around: str,
    window_minutes: int = 60,
) -> dict[str, Any]:
    """Count alerts with the same rule and agent inside the lookback window."""
    return _related_alerts(rule_id, agent, around, window_minutes=window_minutes)


if __name__ == "__main__":
    server.run()  # stdio transport by default
