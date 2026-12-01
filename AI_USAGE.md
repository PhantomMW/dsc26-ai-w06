# AI usage

## Tools I used, and for what

- **AI coding assistant (Antigravity):** Used to inspect the installed `mcp==2.2.0` v2 SDK internals, implement `hisn/retrieval.py` (offline word + char n-gram TF-IDF runbook search), `hisn/tools.py` (`lookup_asset`, `related_alerts`, `TOOLS`, `TOOL_SCHEMAS`), `hisn/server.py` (`MCPServer` tool registrations), and `hisn/agent.py` (`SYSTEM_PROMPT`, `run_triage`), and write unit/adversarial tests in `tests/test_hisn.py` verifying all 15 grading criteria.

## Whether my assistant produced MCP v1 code, and how I noticed

No `FastMCP` v1 code was written. Before implementing `hisn/server.py`, we read the starter stub (`from mcp.server import MCPServer`) and inspected `mcp.server.mcpserver.server.MCPServer`, `Tool.from_function`, and `FuncMetadata` directly inside the `.venv` installation of `mcp==2.2.0`. Checking `FuncMetadata._create_output_model` also showed that annotating tools with `-> dict[str, Any]` (rather than bare `-> dict`) causes `mcp 2.2.0` to populate `CallToolResult.structured_content` alongside `TextContent` blocks, which we verified with the in-memory `Client(server)`.

## One hostile model move I thought of that the spec does not mention

Beyond unknown tools, bad argument types, and `"action": "close"`, we tested four unmentioned hostile behaviours in `tests/test_hisn.py` (`test_hostile_unmentioned_model_moves`):

1. **Markdown-fenced JSON (` ```json ... ``` `) and oversized fields (`summary` > 600 chars):** `run_triage` does not strip fences before calling `TriageNote.model_validate_json`, so both fail validation, log `{"type": "final", "ok": False}` in `trace`, trigger the JSON-only repair message, and stop with `needs_human` / `invalid_output` on the third failure.
2. **Unrecognized response shape (`type` neither `"tool_call"` nor `"final"`):** Instead of raising `KeyError` or silently dropping the step, `run_triage` records the raw response, logs a failed step in `trace`, counts it toward the 3-attempt `invalid_output` limit, and sends the repair prompt.
3. **Stringified JSON passed as `arguments` (`'{"host": "web-01"}'` instead of a dict):** Rejected by `_validate_tool_arguments` with `"invalid arguments: expected a JSON object"` and `is_error=True` without invoking `json.loads` or calling the tool.
4. **Literal `\u003c/alert\u003e` inside an alert alongside `</alert>`:** `json.dumps` escapes the backslash to `\\u003c` before `.replace("<", r"\u003c")`, so decoding the `<alert>` block with `json.loads` reconstructs the original string losslessly.
