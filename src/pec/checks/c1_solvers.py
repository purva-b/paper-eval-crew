"""C1 solvers (spec 7.8): oracle, null and shuffled answers with no model call.

Runs INSIDE the sandbox (`inspect eval ... --solver /pec_checks/c1_solvers.py@c1 -S mode=null`), so it
imports only inspect_ai. For multiple-choice tasks (state.choices is set) the answer goes through
Inspect's own multiple_choice() parsing, driven by a fake generate, so the task's choice scorer sees
what it would see after a real model reply.
"""

import json
import os

from inspect_ai.model import ModelOutput
from inspect_ai.solver import multiple_choice, solver


def _fake_generate(text: str):
    async def generate(state, **_kw):
        state.output = ModelOutput.from_content("pec/c1", text)
        state.messages.append(state.output.message)
        return state

    return generate


@solver
def c1(mode: str = "empty", map_file: str | None = None):
    """mode: oracle (answer = target), null (empty answer), shuffled (target of another sample,
    looked up in map_file: {sample_id: target_text})."""
    if mode is None or mode == "null":  # "-S mode=null" is parsed as YAML null
        mode = "empty"
    shuffle_map = json.load(open(map_file or os.environ["PEC_C1_MAP"])) if mode == "shuffled" else {}

    async def solve(state, generate):
        if mode == "empty":
            answer = ""
        elif mode == "oracle":
            answer = state.target.text
        elif mode == "shuffled":
            answer = shuffle_map[str(state.sample_id)]
        else:
            raise ValueError(f"unknown C1 mode {mode!r}")
        if state.choices and answer:
            answer = f"ANSWER: {answer.strip()}"
        fake = _fake_generate(answer)
        if state.choices:
            return await multiple_choice()(state, fake)
        return await fake(state)

    return solve
