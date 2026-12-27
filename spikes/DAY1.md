# Day 1 results (2026-12-26)

Machine: Apple M4 Pro, 24 GB RAM, macOS 26.6.2, Docker Desktop 29.2.1.

| Check | Result | Evidence |
|---|---|---|
| Spike A: LangGraph pauses at `interrupt`, resumes with `Command(resume=...)` | Pass | `spikes/a/test_spike_a.py::test_pause_and_resume_without_duplicate_ask` |
| Spike A: interrupted node re-runs from its first line on resume | Confirmed (guard ran 2×) | same test |
| Spike A: `INSERT OR IGNORE` with a deterministic `ask_id` keeps one ask row | Pass | same test |
| Spike A: `kill -9` mid-node, then resume | Pass. Finished node not repeated; in-flight node repeated once (spec G5). | `test_kill_9_mid_node_then_resume` |
| Spike B: model call from sandbox through proxy sidecar | Pass | `spikes/b/test_spike_b.py::test_model_call_through_proxy_works` |
| Spike B: sandbox never holds the real key; proxy swaps it in | Pass | `test_sandbox_has_no_real_key`, `auth_seen` check |
| Spike B: wrong secret → 401; model not in run → 403 (R7) | Pass | `test_wrong_secret_rejected`, `test_model_not_in_run_rejected` |
| Spike B: sandbox cannot reach the internet | Pass | `test_internet_unreachable_from_sandbox` |
| Spike B: sandbox cannot reach the host machine | Pass | `test_host_machine_unreachable_from_sandbox` |
| Spike B: host agents reach the proxy on 127.0.0.1 | Pass | `test_host_agents_reach_proxy_on_loopback` |
| Docker Desktop enforces `internal: true` networks | **Yes, on this Mac.** Colima is not needed. | Spike B internet and host tests |
| Proxy sidecar reaches a host service bound to 127.0.0.1 via `host.docker.internal` (Docker Desktop) | Yes | mock upstream on 127.0.0.1:18089 |

## Not done today, and why

| Item | Status | What unblocks it |
|---|---|---|
| Ollama through the proxy | **Done.** Ollama v0.40.26 (official release, SHA-256 checked) in `~/.local/ollama`, model `qwen2.5:0.5b`. Sandbox → proxy → Ollama returned "pong" in 0.04 s with token usage; sandbox cannot reach Ollama directly. | `spikes/b/test_spike_b_ollama.py` (2 tests) |
| One real free hosted provider | **Done.** Gemini free tier, `gemini-3.5-flash-lite`: sandbox → proxy → Gemini returned "pong" in 0.66 s with token usage (9 tokens); key never entered the sandbox. `gemini-2.5-flash-lite` is retired for new users (404). | `spikes/b/test_spike_b_hosted.py`, run by the owner with her own key |
| Spike B on Linux (host-gateway) | Workflow written (`.github/workflows/spikes.yml`), not run | A GitHub repo to push to |

## Spec changes from these results

- §12: Docker Desktop enforces internal networks here, so Colima is not needed on this Mac.
- The mock upstream (`spikes/b/mock_upstream.py`) stands in for a free provider in tests.
