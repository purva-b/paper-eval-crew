"""Replay solver for scorer parity (spec 11.2 M9). Runs INSIDE a container; imports only inspect_ai.

Restores each sample's recorded `messages`, `output` and `store` into the TaskState so the scorer under
test sees exactly what the reference's scorer saw. For multiple-choice tasks (state.choices set) the
recorded completion is pushed through Inspect's multiple_choice() parsing, so choice marking happens
in our task the same way it did in the reference.
"""

import json
import os

from inspect_ai.model import ChatMessage, ModelOutput
from inspect_ai.solver import multiple_choice, solver
from pydantic import TypeAdapter

_MESSAGES = TypeAdapter(list[ChatMessage])


@solver
def replay(replay_file: str | None = None):
    data = json.load(open(replay_file or os.environ["PEC_REPLAY_FILE"]))

    async def solve(state, generate):
        rec = data[str(state.sample_id)]  # KeyError = id not in the reference run: a parity error
        output = ModelOutput.model_validate(rec["output"])

        async def restore(state, **_kw):
            state.output = output
            state.messages.append(output.message)
            return state

        if state.choices:
            state = await multiple_choice()(state, restore)
        else:
            state.messages = _MESSAGES.validate_python(rec["messages"])
            state.output = output
        for k, v in (rec.get("store") or {}).items():
            state.store.set(k, v)
        return state

    return solve
