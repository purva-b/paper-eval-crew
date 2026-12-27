import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiErr, Ev, RunView, api, download, emptyView, fold, streamEvents } from "./api";
import { AskCards, Badge, Err, GuardPanel, Head, SpendPanel, TERMINAL, Timeline, useLoad } from "./panels";

export function Home() {
  const { data, err } = useLoad<{ runs: any[]; next_cursor: number | null }>("/runs?limit=50");
  return (
    <>
      <Head title="Runs" sub="Past runs on this machine." />
      <Err msg={err} />
      <div className="row" style={{ marginBottom: 14 }}>
        <a href="#/new"><button>New run</button></a>
        <a href="#/demo/sample"><button className="ghost">Watch the demo</button></a>
      </div>
      <div className="card">
        <table>
          <thead><tr><th>Paper</th><th>Status</th><th>Created</th><th /></tr></thead>
          <tbody>
            {data?.runs.map((r) => (
              <tr key={r.run_id}>
                <td>{r.entry ?? r.paper_url}<div className="muted"><code>{r.run_id}</code></div></td>
                <td><Badge k={r.status} /></td>
                <td className="muted">{r.created_at}</td>
                <td><a href={`#/run/${r.run_id}`}>Open</a></td>
              </tr>
            ))}
            {data && data.runs.length === 0 && <tr><td colSpan={4} className="muted">No runs yet.</td></tr>}
          </tbody>
        </table>
      </div>
    </>
  );
}

const ROLE_LABEL: Record<string, string> = {
  reader: "Reader", builder: "Builder", targets: "Targets (at least two, comma separated)", grader: "Grader", baseline: "Baseline",
};

const badgeFor = (s: string) => {
  const [p, ...rest] = s.trim().split(":");
  const m = rest.join(":");
  if (p === "fake" || p === "ollama" || (p === "openrouter" && m.endsWith(":free"))) return "free";
  if (p === "groq" || p === "gemini") return "free_if_no_billing";
  return "paid";
};

export function NewRun() {
  const { data, err } = useLoad<{ roles: { role: string; default: string[]; badges: string[] }[]; providers: string[] }>("/models");
  const [url, setUrl] = useState("");
  const [benchmark, setBenchmark] = useState(false);
  const [entry, setEntry] = useState("");
  const [budget, setBudget] = useState("0");
  const [vals, setVals] = useState<Record<string, string>>({});
  const [keys, setKeys] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const idem = useRef(crypto.randomUUID()); // same key + same body returns the same run (double click safe)

  const paidish = Object.values(vals).some((v) => v.split(",").some((s) => badgeFor(s) !== "free"));

  async function submit() {
    setBusy(true); setMsg(null);
    const models: Record<string, string | string[]> = {};
    for (const [role, v] of Object.entries(vals)) {
      if (!v.trim()) continue;
      models[role] = role === "targets" ? v.split(",").map((s) => s.trim()).filter(Boolean) : v.trim();
    }
    const body: Record<string, unknown> = { paper_url: url.trim(), benchmark, models, budget_usd: Number(budget) || 0 };
    if (benchmark && entry.trim()) body.entry = entry.trim();
    const k = Object.fromEntries(Object.entries(keys).filter(([, v]) => v));
    if (Object.keys(k).length) body.keys = k;
    try {
      const r = await api("/runs", { json: body, idem: idem.current });
      location.hash = `#/run/${r.run_id}`;
    } catch (e) {
      setMsg((e as ApiErr).message); idem.current = crypto.randomUUID(); setBusy(false);
    }
  }

  return (
    <>
      <Head title="New run" sub="Paste a paper link. Every role starts on a free model and a $0 budget." />
      <Err msg={err ?? msg} />
      <div className="card">
        <label>Paper link</label>
        <input type="text" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://arxiv.org/abs/..." />
        <label className="row"><input type="checkbox" checked={benchmark} onChange={(e) => setBenchmark(e.target.checked)} /> Benchmark mode (the paper is already in the Register)</label>
        {benchmark && (<><label>Register entry name</label><input type="text" value={entry} onChange={(e) => setEntry(e.target.value)} placeholder="openbookqa" /></>)}
        <label>Budget in USD (0 means free models only)</label>
        <input type="number" min="0" step="0.5" value={budget} onChange={(e) => setBudget(e.target.value)} />
      </div>
      <div className="card">
        <h3>Models</h3>
        {data?.roles.map((r) => {
          const current = vals[r.role] ?? r.default.join(", ");
          return (
            <div key={r.role}>
              <label>{ROLE_LABEL[r.role]} {current.split(",").map((s, i) => <Badge key={i} k={badgeFor(s)} />)}</label>
              <div className="row">
                <select style={{ width: 160 }} value="" onChange={(e) => e.target.value && setVals({ ...vals, [r.role]: e.target.value })}>
                  <option value="">Choose…</option>
                  <option value={r.default.join(", ")}>Free default</option>
                </select>
                <input type="text" style={{ flex: 1 }} value={current} onChange={(e) => setVals({ ...vals, [r.role]: e.target.value })} />
              </div>
            </div>
          );
        })}
        <p className="muted">Write any model as <code>provider:model</code>. Known providers: {data?.providers.join(", ")}.</p>
      </div>
      {paidish && (
        <div className="card">
          <h3>Keys</h3>
          <p className="muted">Kept in memory for this run only, never written to disk. Gemini's free tier uses prompts to improve Google products; only public paper data is sent.</p>
          {["groq", "gemini", "openrouter"].map((p) => (
            <div key={p}><label>{p} key</label><input type="password" autoComplete="off" value={keys[p] ?? ""} onChange={(e) => setKeys({ ...keys, [p]: e.target.value })} /></div>
          ))}
        </div>
      )}
      <button disabled={busy || !url.trim()} onClick={submit}>Start run</button>
    </>
  );
}

export function RunPage({ id }: { id: string }) {
  const [run, setRun] = useState<any>(null);
  const [view, setView] = useState<RunView>(emptyView());
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(() => api(`/runs/${id}`).then(setRun).catch((e: ApiErr) => setErr(e.message)), [id]);
  useEffect(() => {
    setView(emptyView()); load();
    const ac = new AbortController();
    streamEvents(id, (e: Ev) => setView((v) => fold(v, e)), ac.signal);
    return () => ac.abort();
  }, [id, load]);
  useEffect(() => { load(); }, [view.status, load]);

  const status = view.status !== "queued" ? view.status : run?.status ?? "queued";
  const act = async (what: "cancel" | "resume") => {
    try { await api(`/runs/${id}/${what}`, { method: "POST" }); load(); } catch (e) { setErr((e as ApiErr).message); }
  };
  const probe = view.logs.filter((l) => l.startsWith("probe:")).slice(-1)[0];

  return (
    <>
      <Head title={run?.entry ?? run?.paper_url ?? id} sub={id} />
      <Err msg={err} />
      <div className="row" style={{ marginBottom: 14 }}>
        <Badge k={status} />
        {!TERMINAL.includes(status) && <button className="danger" onClick={() => act("cancel")}>Cancel</button>}
        {["interrupted", "stopped_at_cap"].includes(status) && <button onClick={() => act("resume")}>Resume</button>}
        {status === "done" && <a href={`#/results/${id}`}><button>Results</button></a>}
      </div>
      <AskCards runId={id} view={view} onChange={load} />
      {probe && <div className="card"><h3>Probe estimate</h3><p>{probe.slice(6)}</p></div>}
      <div className="grid2">
        <Timeline view={view} />
        <div><SpendPanel view={view} budget={run?.budget_usd ?? 0} /><GuardPanel view={view} /></div>
      </div>
    </>
  );
}

export function Results({ id }: { id: string }) {
  const { data, err } = useLoad<any>(`/runs/${id}/results`);
  const run = useLoad<any>(`/runs/${id}`).data;
  const byTask = useMemo(() => {
    const m: Record<string, any[]> = {};
    data?.scores.forEach((s: any) => (m[s.task] ??= []).push(s));
    return m;
  }, [data]);
  const f = (s: any) => (s ? `${s.mean.toFixed(3)}${s.sem != null ? " ± " + s.sem.toFixed(3) : ""}` : "–");
  return (
    <>
      <Head title="Results" sub={run?.entry ?? run?.paper_url ?? id} />
      <Err msg={err} />
      <div className="card">
        <h3>Scores (mean ± SEM over eval runs)</h3>
        <table>
          <thead><tr><th>Task</th><th>Model</th><th>Ours</th><th>Reference</th><th>Paper</th></tr></thead>
          <tbody>
            {Object.entries(byTask).flatMap(([task, rows]) =>
              [...new Set(rows.map((r) => r.model))].map((m) => (
                <tr key={task + m}>
                  <td>{task}</td><td>{m}</td>
                  <td>{f(rows.find((r) => r.model === m && r.side === "ours"))}</td>
                  <td>{f(rows.find((r) => r.model === m && r.side === "reference"))}</td>
                  <td>{data?.paper?.[task] ?? "–"}</td>
                </tr>
              )))}
            {data && !data.scores.length && <tr><td colSpan={5} className="muted">No scores recorded.</td></tr>}
          </tbody>
        </table>
      </div>
      {data?.reasons?.length > 0 && <div className="card"><h3>Judge reasons</h3><ul>{data.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul></div>}
      {data?.missing_details?.length > 0 && <div className="card"><h3>Details the paper does not give</h3><ul>{data.missing_details.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul></div>}
      <div className="row">
        <button disabled={!run?.has_package} onClick={() => download(`/runs/${id}/package`, `${id}-package.zip`)}>Download package</button>
        {!run?.has_package && <span className="muted">The package is not built yet.</span>}
      </div>
    </>
  );
}
