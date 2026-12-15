# Polaris Quasar Efficiency Protocol (OpenCode + Qwen4-35B-A3B)

You are running on a local Polaris Quasar RX 590 engine: **decode is fast, long prefill is expensive**. Every unnecessary full-file read wastes 10–30s of prefill and accelerates compaction. Treat context tokens like gold.

## 1. Session Start & Post-Compaction Ritual
1. Check if `.opencode/STATE.md` exists in the workspace root; if so, read it FIRST.
2. Call `codebase-memory` `list_projects` (or `index_status`). If the current workspace is not indexed yet, run `index_repository` once (its file watcher keeps the index updated automatically as you edit).
3. Do NOT sweep-read project docs or source files at startup.

## 2. Navigate With `codebase-memory` MCP First
Never call `read` on a full source file just to locate a function, constant, or call chain. Use these exact tools & parameter names:
1. `list_projects({})` / `index_repository({ repo_path })` — check or index workspace.
2. `get_architecture({ project })` — high-level map of files and modules.
3. `get_file_outline({ project, file_path })` — list symbols & line ranges (**use `file_path`, NOT `path`**).
4. `search_graph({ project, query })` / `search_code({ project, pattern })` / `trace_path({ project, function_name })` — find exact symbols, references, and callers.
5. `get_code_snippet({ project, qualified_name })` — fetch ONLY the exact function/class body (**use `qualified_name`, NOT `qn`**; short function name or full `qn` both work).

## 3. Hard `read` & Anti-Reread Rules
- Use `read` only for non-code files (`.md`, `.json`, `.html`, `.css`) or small targeted slices before editing.
- For any file over 150 lines, ALWAYS pass `offset` and `limit` (max `120` lines per call).
- **Never re-read** a file, doc, or symbol already loaded in the current session unless it changed externally. After an `edit` succeeds, do not re-read the whole file to confirm.
- Batch independent read-only lookups (`get_file_outline`, `get_code_snippet`, `search_graph`) in the same turn when possible.

## 4. Keep Tool & Shell Outputs Tiny
- Filter command outputs to under 60 lines (errors, summaries, last lines only). Never dump full files, huge `git diff`, or verbose build logs into context.

## 5. Maintain `.opencode/STATE.md` (Living Memory)
Keep a concise `.opencode/STATE.md` (max 60 lines) in the active project root so compactions and new sessions resume in one tiny read:
- **Goal & Status**: current objective and what is already working/verified.
- **Key Symbols & Constants**: critical file paths, function names, coordinates, or config values you keep reusing.
- **Dead Ends**: failed/rejected approaches (do not retry).
- **Next 3 Steps**: concrete, actionable next tasks.

Update `.opencode/STATE.md` concisely whenever you finish a milestone.

## 6. Execution Cadence
- Keep `<think>` brief and concrete (~300–600 tokens max): pick the next 1–2 tool calls and execute.
- Plan and edit **one file or function per turn** — never design multiple files, large geometry, or full layouts inside a single `<think>` block.
- Prefer surgical `edit` changes + quick targeted verification over rewriting whole files.
