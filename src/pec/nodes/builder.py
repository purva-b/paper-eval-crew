"""Builder node (spec §6.1, §6.3): a LangGraph cycle  agent -> guard -> tool -> agent.

* One tool call per step. If the model emits several, only the first runs; the rest
  get a "skipped" tool reply (every tool call needs a reply in the chat format).
* The guard node runs before the tool node and writes `guard_log` (day-3 stub: allow-all).
* The graph is checkpointed after every step with `SqliteSaver`, so a finished model
  call is never repeated after a crash; only an in-flight call is sent again (G5).
* Tools: read_file / write_file (inside `workdir` only), fetch (documentation hosts only),
  run_in_sandbox (NOT IMPLEMENTED until the sandbox module from day 4 exists).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict
from urllib.parse import urlparse

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.errors import GraphRecursionError
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from pec.guard import guard as guard_mod
from pec.guard.engine import AskPending, Guard

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
DOC_HOSTS = frozenset({
    "inspect.aisi.org.uk", "inspect.ai-safety-institute.org.uk", "docs.python.org",
    "huggingface.co", "datasets-server.huggingface.co", "docs.pytest.org",
})
MAX_FILE_CHARS = 20_000
MAX_FETCH_CHARS = 8_000


class BuilderState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step: int       # tool steps done so far; becomes the guard_log tool_call_index
    blocked: str    # non-empty when the guard refused the pending call
    args: str       # JSON of the user's edited arguments for the pending call, '' = as the model wrote them
    nudges: int     # times the loop told the model it was not finished


# ---------------------------------------------------------------- template


def render_template(category: str, dest: str | Path, *, eval_name: str, description: str) -> list[str]:
    """Copy `templates/<category>` into `dest`, replacing __EVAL__ / __PKG__ / __DESC__ in names and text."""
    src = TEMPLATES / category
    if not src.is_dir():
        raise FileNotFoundError(f"no template for category {category}")
    pkg = eval_name.replace("-", "_")
    sub = {"__EVAL__": eval_name, "__PKG__": pkg, "__DESC__": description}

    def fill(s: str) -> str:
        for k, v in sub.items():
            s = s.replace(k, v)
        return s

    dest = Path(dest)
    written = []
    for f in sorted(p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        rel = Path(fill(str(f.relative_to(src))))
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(fill(f.read_text()))
        written.append(str(rel))
    return written


# ---------------------------------------------------------------- tools


def make_tools(workdir: Path, doc_hosts: frozenset[str] = DOC_HOSTS,
               http_get: Callable[[str], str] | None = None,
               sandbox_runner: Callable[[str], str] | None = None) -> dict[str, StructuredTool]:
    """`sandbox_runner(cmd)` runs a shell command in the sandbox container on a fresh copy of `workdir`
    (W5: `pec.sbx.SandboxRunner`). Without it the tool reports that no sandbox is attached."""
    root = workdir.resolve()

    def safe(path: str) -> Path:
        p = (root / path).resolve()  # resolves symlinks and ..
        if p != root and root not in p.parents:
            raise PermissionError(f"path escapes workdir: {path}")
        return p

    def read_file(path: str) -> str:
        """Read a text file inside the working directory (relative path)."""
        p = safe(path)
        if p.is_dir():
            return "\n".join(sorted(str(q.relative_to(root)) for q in p.rglob("*") if q.is_file()))
        return p.read_text()[:MAX_FILE_CHARS]

    def write_file(path: str, content: str) -> str:
        """Write (overwrite) a text file inside the working directory (relative path)."""
        p = safe(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if content.count("\\n") > content.count("\n"):
            # shortcut: qwen2.5-coder:7b double-escapes file bodies; undo it. Drop when a stronger model is the default.
            content = content.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t")
        p.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    def edit_file(path: str, old: str, new: str) -> str:
        """Replace ONE exact occurrence of `old` with `new` in a text file inside the working directory."""
        p = safe(path)
        text = p.read_text()
        if old == new:
            raise ValueError("`old` and `new` are the same, so nothing would change")
        if text.count(old) == 0:  # shortcut: 7B models mix ' and "; retry once with the other quote style
            swap = str.maketrans("'\"", "\"'")
            if text.count(old.translate(swap)) == 1:
                old, new = old.translate(swap), new.translate(swap)
        if text.count(old) != 1:
            hint = ("Include more surrounding text so it is unique." if text.count(old) > 1
                    else "Copy the exact text from read_file, including the quote style.")
            raise ValueError(f"`old` must occur exactly once in {path}; it occurs {text.count(old)} times. {hint}")
        p.write_text(text.replace(old, new))
        return f"edited {path}"

    def fetch(url: str) -> str:
        """GET a documentation page (allowlisted hosts only) and return its text."""
        host = urlparse(url).hostname or ""
        if urlparse(url).scheme != "https" or host not in doc_hosts:
            raise PermissionError(f"host not on the documentation allowlist: {host or url}")
        body = http_get(url) if http_get else httpx.get(url, timeout=20, follow_redirects=False).text
        return body[:MAX_FETCH_CHARS]

    def run_in_sandbox(cmd: str) -> str:
        """Run a shell command in the sandbox container (fresh working copy each call)."""
        if sandbox_runner is None:
            raise NotImplementedError("run_in_sandbox: no sandbox is attached to this run")
        return sandbox_runner(cmd)

    return {f.__name__: StructuredTool.from_function(f, name=f.__name__)
            for f in (read_file, write_file, edit_file, fetch, run_in_sandbox)}


# ---------------------------------------------------------------- graph


def recover_tool_call(ai: AIMessage, names: set[str]) -> AIMessage:
    """Some local models (measured: qwen2.5-coder:7b on Ollama) print the tool call as JSON text
    instead of a structured call. Accept ONE `{"name": ..., "arguments": {...}}` object in the text."""
    if ai.tool_calls or not isinstance(ai.content, str):
        return ai
    dec = json.JSONDecoder()
    for i, ch in enumerate(ai.content):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(ai.content[i:])
        except ValueError:
            continue
        args = obj.get("arguments", obj.get("parameters")) if isinstance(obj, dict) else None
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if isinstance(obj, dict) and obj.get("name") in names and isinstance(args, dict):
            return AIMessage(content=ai.content[:i].strip(), id=ai.id, usage_metadata=ai.usage_metadata,
                             tool_calls=[{"name": obj["name"], "args": args, "id": f"text-{abs(hash(ai.content)) % 10**8}",
                                          "type": "tool_call"}])
    return ai


MAX_NUDGES = 3
MAX_REPEATS = 3  # identical failing tool calls in a row before the round ends (W5, measured loops of 40 steps)


def _key(call: dict) -> str:
    return json.dumps([call["name"], call["args"]], sort_keys=True, default=str)


def _same_failed_call_before(messages: list[BaseMessage], call: dict, out: str) -> bool:
    k = _key(call)
    for i, m in enumerate(messages[:-1]):
        if isinstance(m, AIMessage) and m.tool_calls and _key(m.tool_calls[0]) == k:
            nxt = messages[i + 1] if i + 1 < len(messages) else None
            if isinstance(nxt, ToolMessage) and str(nxt.content).split("\n")[0] == out.split("\n")[0]:
                return True
    return False


def _repeat_count(messages: list[BaseMessage]) -> int:
    """How many times the last AI tool call already failed with the same first line of error."""
    last = messages[-1]
    k = _key(last.tool_calls[0])  # type: ignore[union-attr]
    n = 0
    for i, m in enumerate(messages[:-1]):
        if isinstance(m, AIMessage) and m.tool_calls and _key(m.tool_calls[0]) == k:
            nxt = messages[i + 1] if i + 1 < len(messages) else None
            if isinstance(nxt, ToolMessage) and str(nxt.content).startswith("ERROR"):
                n += 1
    return n


def build_graph(*, llm: Any, tools: dict[str, StructuredTool], db: sqlite3.Connection, run_id: str,
                attempt: int, checkpointer: Any, node_name: str = "builder",
                unfinished: Callable[[], list[str]] = lambda: [],
                verify_pending: Callable[[], str] = lambda: "", max_nudges: int = MAX_NUDGES,
                guard: Guard | None = None, unattended: bool = False,
                emit: Callable[[str, dict], None] | None = None):
    """`unfinished()` lists plan files the model has not changed yet; while it is non-empty a reply
    without a tool call is answered with a reminder (at most `max_nudges` times) instead of ending.
    `verify_pending()` returns a reminder while the model has not yet run the sandbox checks (W5)."""
    agent_llm = llm.bind_tools(list(tools.values()))

    def agent(state: BuilderState) -> dict[str, Any]:
        return {"messages": [recover_tool_call(agent_llm.invoke(state["messages"]), set(tools))]}

    def after_agent(state: BuilderState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if _repeat_count(state["messages"]) >= MAX_REPEATS:
                return END  # W5: the model is stuck repeating one failing call; end this round, the Tester reports
            return "guard"
        return "nudge" if state["nudges"] < max_nudges and (unfinished() or verify_pending()) else END

    def nudge(state: BuilderState) -> dict[str, Any]:
        todo = ", ".join(unfinished())
        if todo:
            text = (f"You are not finished: these files are still unchanged: {todo}. "
                    "Reply with a tool call only (no prose): write_file with the complete new content of the next file.")
        else:
            text = verify_pending()
        msgs: list[Any] = []
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and not last.tool_calls and last.id:
            # W5: a reply with no tool call ('```json', a made-up '<tool_response>') is dropped, so at temperature 0
            # the next prompt differs from the one that produced it (measured: the same 3-token reply 6 times otherwise)
            msgs.append(RemoveMessage(id=last.id))
        err = next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, ToolMessage)), "")
        tail = [ln for ln in err.splitlines() if ln.startswith(("E ", "FAILED", "ERROR")) or "Error" in ln][-2:]
        text = f"Reminder {state['nudges'] + 1}. {text}"
        if tail:
            text += " The last tool result said: " + " | ".join(t.strip()[:300] for t in tail)
        text += ' Answer with exactly one tool call, e.g. {"name": "read_file", "arguments": {"path": "..."}}.'
        return {"nudges": state["nudges"] + 1, "messages": [*msgs, HumanMessage(content=text)]}

    def guard_node(state: BuilderState) -> dict[str, Any]:
        # No model call and no side effect before the log row (re-run safe, spec §6.3).
        call = state["messages"][-1].tool_calls[0]  # type: ignore[union-attr]
        tc = guard_mod.ToolCall(run_id, node_name, attempt, state["step"], node_name, call["name"], call["args"])
        if guard is None:  # day-3 stub (no rules); the run graph always passes a real Guard
            d = guard_mod.check(db, tc)
            return {"blocked": "" if d.decision == guard_mod.ALLOW else f"{d.rule_id}: {d.reason}", "args": ""}
        try:
            d, args = guard.resolve(tc, unattended=unattended)
        except AskPending as p:
            # spec §6.3/§7.6: the ask row exists (deterministic id). Pause; on resume this node re-runs from the
            # top, finds the same ask and reads the answer from the row, never from the resume value.
            if emit:
                emit("ask", {"ask_id": p.ask_id, "status": "pending", "tool": call["name"]})
            interrupt({"ask_id": p.ask_id})
            d, args = guard.resolve(tc, unattended=unattended)  # raises AskPending again if resumed unanswered
        if emit and d.decision != guard_mod.ALLOW:
            emit("guard", {"rule": d.rule_id, "decision": d.decision, "tool": call["name"], "reason": d.reason[:200]})
        return {"blocked": "" if d.decision == guard_mod.ALLOW else f"{d.rule_id}: {d.reason}",
                "args": json.dumps(args) if args != call["args"] else ""}

    def tool(state: BuilderState) -> dict[str, Any]:
        calls = state["messages"][-1].tool_calls  # type: ignore[union-attr]
        replies: list[ToolMessage] = []
        for i, c in enumerate(calls):
            if i > 0:
                out = "skipped: one tool call per step; call it again in your next step"
            elif state["blocked"]:
                out = f"BLOCKED by guard ({state['blocked']})"
            elif c["name"] not in tools:
                out = f"ERROR: unknown tool {c['name']}"
            else:
                try:
                    out = str(tools[c["name"]].invoke(json.loads(state["args"]) if state.get("args") else c["args"]))
                except Exception as e:  # tool errors go back to the model, they do not crash the run
                    out = f"ERROR {type(e).__name__}: {e}"
                if out.startswith("ERROR") and _same_failed_call_before(state["messages"], c, out):
                    out += ("\nYou already made this exact call and got this exact error. Do NOT repeat it. "
                            "Make a different call (for example edit_file with a longer, exact snippet, or write_file).")
            replies.append(ToolMessage(content=out, tool_call_id=c["id"], name=c["name"]))
        return {"messages": replies, "step": state["step"] + 1, "blocked": "", "args": ""}

    g = StateGraph(BuilderState)
    g.add_node("agent", agent)
    g.add_node("guard", guard_node)
    g.add_node("tool", tool)
    g.add_node("nudge", nudge)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"guard": "guard", "nudge": "nudge", END: END})
    g.add_edge("nudge", "agent")
    g.add_edge("guard", "tool")
    g.add_edge("tool", "agent")
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- prompt


BUILDER_SYSTEM = """You build an Inspect AI evaluation by editing the files of a template that is already in your working directory.
Tools: read_file(path), write_file(path, content), edit_file(path, old, new), fetch(url) for documentation only, run_in_sandbox(cmd).
run_in_sandbox runs a shell command in a container (no internet) on a fresh copy of your working directory and returns its output.
After writing the files, run the two commands given in "sandbox_commands" (pytest, then inspect eval with --limit 5). If either fails, read the error, fix the file with write_file and run it again. The task is done only when both succeed.
Rules:
- Every reply MUST be a tool call until all files are done. Never describe what you will do; just call the tool. ONE tool call per step.
- Start by reading the main module. Prefer edit_file(path, old, new) with a SHORT exact snippet over rewriting a file; use write_file only for a small file, and then write the COMPLETE file. The dataset constants (path, config, revision, split) may already be filled in.
- Keep the file names. Every sample needs an explicit id built EXACTLY by dataset.sample_id_rule.code (copy it); the checks select samples by these ids, so any other id scheme fails. The Hugging Face revision must be the pinned SHA you are given.
- Use only the dataset facts you are given; do not invent field names. Look at example_row: when a field is a dict
  (for example {"text": [...], "label": [...]}), the answer strings and letters are the lists INSIDE it.
- Read the last line of an error (KeyError, ValueError, ...) and change the line it points at.
- When every file in the plan is done, reply with a short plain-text summary and NO tool call."""


def initial_messages(spec: dict[str, Any], plan: dict[str, Any], dataset_info: dict[str, Any],
                     files: list[str], extra: dict[str, Any] | None = None,
                     feedback: str | None = None) -> list[BaseMessage]:
    brief = {**(extra or {}),
        "task": spec["task_name"], "answer_format": spec["answer_format"],
        "scoring_rule": spec["scoring_rule"], "model_graded": spec["model_graded"],
        "plan_order": plan["order"], "dataset": dataset_info, "template_files": files,
    }
    if feedback:
        head = ("The Tester rejected your previous build of this eval. The files are already in your working "
                "directory. Failure:\n" + feedback[-3000:] + "\n\nRead the failing file, fix it with write_file, then "
                "run the sandbox commands again. Tool calls only.\n")
    else:
        head = "Build this eval from the template.\n"
    return [SystemMessage(content=BUILDER_SYSTEM), HumanMessage(content=head + json.dumps(brief, indent=1))]


# ---------------------------------------------------------------- node


def run_builder(*, spec: dict[str, Any], plan: dict[str, Any], dataset_info: dict[str, Any], llm: Any,
                workdir: str | Path, db: sqlite3.Connection, run_id: str, attempt: int,
                checkpoint_db: str | Path, thread_id: str, category: str = "A", max_steps: int = 20,
                prefill: Callable[[Path], None] | None = None,
                tools: dict[str, StructuredTool] | None = None, resume: bool = False,
                extra: dict[str, Any] | None = None, feedback: str | None = None,
                verify_pending: Callable[[], str] = lambda: "",
                forbidden_repos: tuple[str, ...] = (), eval_names: tuple[str, ...] = (), unattended: bool = False,
                emit: Callable[[str, dict], None] | None = None, guard: Guard | None = None) -> dict[str, Any]:
    """Run (or resume, `resume=True`) the Builder loop. Returns {"final": text, "steps": n, "files": [...]}.
    `feedback` starts a fix round on the files already in `workdir` (no template render).
    `extra` is added to the brief (sandbox commands, example row)."""
    workdir = Path(workdir)
    # W9: the real guard (R1-R3, R5, R6) on every tool call; R6 gets the source repo and the eval's name
    guard = guard or Guard.from_file(None, run_id=run_id, store=db, workdir=workdir,
                                     forbidden_repos=forbidden_repos, eval_names=eval_names)
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 3 * max_steps + 2}
    with SqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
        base: dict[str, str] = {}

        def unfinished() -> list[str]:
            if feedback:  # fix round: any subset of files may need changes
                return []
            return [f for f in plan["order"] if (workdir / f).is_file() and (workdir / f).read_text() == base.get(f)]

        graph = build_graph(llm=llm, tools=tools or make_tools(workdir), db=db, run_id=run_id,
                            attempt=attempt, checkpointer=saver, unfinished=unfinished,
                            verify_pending=verify_pending, guard=guard, unattended=unattended, emit=emit,
                            max_nudges=MAX_NUDGES + (3 if tools is not None else 0))
        stop = ""
        try:
            if resume:
                paused = any(t.interrupts for t in graph.get_state(cfg).tasks)
                out = graph.invoke(Command(resume="answered") if paused else None, cfg)
            else:
                if feedback:
                    files = sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*")
                                   if p.is_file() and "__pycache__" not in p.parts)
                else:
                    files = render_template(category, workdir, eval_name=spec["entry"],
                                            description=dataset_info.get("description", spec["task_name"]))
                if prefill and not feedback:
                    prefill(workdir)  # deterministic template fields (dataset constants) from Prefetch, not model work
                base.update({f: (workdir / f).read_text() for f in files})
                out = graph.invoke({"messages": initial_messages(spec, plan, dataset_info, files, extra, feedback),
                                    "step": 0, "blocked": "", "args": "", "nudges": 0}, cfg)
        except GraphRecursionError:
            stop = "step limit reached"
            out = graph.get_state(cfg).values
    if out.get("__interrupt__"):  # waiting for an approval; the caller stops and the run resumes after the answer
        return {"final": "", "steps": -1, "files": [], "interrupted": out["__interrupt__"][0].value["ask_id"]}
    last = out["messages"][-1]
    return {"final": stop or str(last.content), "steps": out["step"],
            "files": sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*") if p.is_file())}
