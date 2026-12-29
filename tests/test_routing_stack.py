"""The proxy container the real run starts gets ROUTES, and keys by name only."""

import json

from pec import run


def test_published_stack_passes_routes_and_key_names(monkeypatch):
    calls = []

    class R:
        stdout = stderr = ""

    def fake_docker(*args, **kw):
        calls.append(args)
        return R()

    monkeypatch.setattr(run, "docker", fake_docker)
    monkeypatch.setattr(run.PublishedStack, "_wait_proxy", lambda self: None)
    monkeypatch.setattr(run.PublishedStack, "stop", lambda self: None)
    st = run.PublishedStack(run_id="t1", routes={"gemini-3.5-flash-lite": ["https://g/openai", "GEMINI_API_KEY"]},
                            key_names=["GEMINI_API_KEY"], allowed_models=["gemini-3.5-flash-lite"])
    st.start()
    proxy_run = next(a for a in calls if a[:1] == ("run",))
    flat = list(proxy_run)
    routes_arg = next(x for x in flat if x.startswith("ROUTES="))
    assert json.loads(routes_arg[len("ROUTES="):]) == {"gemini-3.5-flash-lite": ["https://g/openai", "GEMINI_API_KEY"]}
    i = flat.index("GEMINI_API_KEY")
    assert flat[i - 1] == "-e"  # passed by name, so the value never appears on the command line
    assert not any(x.startswith("GEMINI_API_KEY=") for x in flat)
