import { useEffect, useRef, useState } from "react";
import { Ev, RunView, api, emptyView, fold } from "./api";
import { AskCards, Badge, Err, GuardPanel, Head, SpendPanel, Timeline, useLoad } from "./panels";

export function Coverage() {
  const { data, err } = useLoad<any>("/coverage");
  return (
    <>
      <Head title="Coverage" sub={data ? `${data.covered} of ${data.total} Register entries covered` : undefined} />
      <Err msg={err} />
      <div className="card">
        <h3>By category</h3>
        <table>
          <thead><tr><th>Category</th><th>Covered</th><th /></tr></thead>
          <tbody>
            {data?.categories.map((c: any) => (
              <tr key={c.category}>
                <td><b>{c.category}</b> <span className="muted">{c.label}</span></td>
                <td>{c.covered} / {c.total}</td>
                <td style={{ width: 200 }}><div className="bar"><i style={{ width: (c.total ? (100 * c.covered) / c.total : 0) + "%" }} /></div></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="card">
        <h3>Entries</h3>
        <table>
          <thead><tr><th>Entry</th><th>Cat.</th><th>Result</th><th>Failed at</th></tr></thead>
          <tbody>
            {data?.entries.map((e: any) => (
              <tr key={e.entry}>
                <td>{e.run_id ? <a href={`#/run/${e.run_id}`}>{e.entry}</a> : e.entry}</td>
                <td>{e.category ?? "?"}</td>
                <td>{e.covered ? <Badge k="done" text="covered" /> : e.status ? <Badge k={e.status} /> : <span className="muted">not run</span>}</td>
                <td className="muted">{e.covered ? "" : e.failed_step ?? e.static_reason ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function Models() {
  const { data, err } = useLoad<any>("/models");
  const [custom, setCustom] = useState("");
  const [res, setRes] = useState<Record<string, any>>({});
  const test = async (m: string) => {
    setRes((r) => ({ ...r, [m]: { busy: true } }));
    try { const out = await api("/models/test", { json: { model: m } }); setRes((r) => ({ ...r, [m]: out })); }
    catch (e) { setRes((r) => ({ ...r, [m]: { error: (e as Error).message } })); }
  };
  const status = (m: string) => {
    const r = res[m];
    if (!r) return null;
    if (r.error) return <span className="badge block">{r.error}</span>;
    if (r.busy) return <span className="muted">testing…</span>;
    if (r.reachable === null) return <span className="muted">format OK; test hosted models with <code>pec models check</code></span>;
    if (!r.reachable) return <Badge k="block" text="Ollama not reachable" />;
    return r.pulled ? <Badge k="done" text="ready" /> : <Badge k="warn" text="server up, model not pulled" />;
  };
  const rows: [string, string, string][] = data?.roles.flatMap((r: any) => r.default.map((m: string, i: number) => [r.role, m, r.badges[i]])) ?? [];
  return (
    <>
      <Head title="Models" sub="Free defaults per role. A model you name in New run replaces the default for that role." />
      <Err msg={err} />
      <div className="card">
        <table>
          <thead><tr><th>Role</th><th>Default</th><th>Cost</th><th /><th /></tr></thead>
          <tbody>
            {rows.map(([role, m, b], i) => (
              <tr key={role + i}>
                <td>{role}</td><td><code>{m}</code></td><td><Badge k={b} /></td>
                <td><button className="ghost" onClick={() => test(m)}>Test</button></td><td>{status(m)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="card">
        <h3>Try another model</h3>
        <div className="row">
          <input type="text" style={{ flex: 1 }} placeholder="provider:model" value={custom} onChange={(e) => setCustom(e.target.value)} />
          <button onClick={() => test(custom)}>Test</button>
        </div>
        <div style={{ marginTop: 8 }}>{status(custom)}</div>
      </div>
    </>
  );
}

export function Rules() {
  const { data, err } = useLoad<any>("/rules");
  return (
    <>
      <Head title="Rules" sub={data ? `Read-only. Source: ${data.source}` : undefined} />
      <Err msg={err} />
      <div className="card">
        <table>
          <thead><tr><th>ID</th><th>Rule</th><th>On break</th><th>Times fired</th></tr></thead>
          <tbody>
            {data?.rules.map((r: any) => (
              <tr key={r.id}>
                <td><b>{r.id}</b></td><td>{r.rule}</td><td>{r.on_break}</td>
                <td>{r.fired_total}{r.fired_total > 0 && <span className="muted"> ({Object.entries(r.fired).map(([k, v]) => `${k} ${v}`).join(", ")})</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

// Static JSON replay. No key, no model calls, no code runs.
export function Demo({ name, authed }: { name?: string; authed: boolean }) {
  const [files, setFiles] = useState<string[]>(["sample"]);
  const [view, setView] = useState<RunView>(emptyView());
  const [speed, setSpeed] = useState(4);
  const [playing, setPlaying] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const chosen = name ?? "sample";

  useEffect(() => { if (authed) api("/demo").then((d) => setFiles(d.demos.length ? d.demos : ["sample"])).catch(() => {}); }, [authed]);

  const load = async (): Promise<Ev[]> => {
    // Local app: /v1/demo/<name>. The hosted demo has no API: the same file is a static asset.
    if (authed) { try { return (await api(`/demo/${chosen}`)).events; } catch { /* fall back to the static file */ } }
    const r = await fetch(`./demos/${chosen}.json`);
    if (!r.ok) throw new Error("demo not found");
    return (await r.json()).events;
  };

  const play = async () => {
    window.clearTimeout(timer.current);
    setErr(null); setView(emptyView()); setPlaying(true);
    let evs: Ev[];
    try { evs = await load(); } catch (e) { setErr((e as Error).message); setPlaying(false); return; }
    let i = 0;
    const step = () => {
      if (i >= evs.length) { setPlaying(false); return; }
      const e = evs[i++];
      setView((v) => fold(v, e));
      const gap = i < evs.length ? Math.max(0, Date.parse(evs[i].ts) - Date.parse(e.ts)) || 400 : 0;
      timer.current = window.setTimeout(step, Math.min(gap, 3000) / speed);
    };
    step();
  };
  useEffect(() => () => window.clearTimeout(timer.current), []);

  return (
    <>
      <Head title="Demo" sub="Replays a recorded run. No key, no model calls, no code runs." />
      <Err msg={err} />
      <div className="row" style={{ marginBottom: 14 }}>
        <select style={{ width: 200 }} value={chosen} onChange={(e) => (location.hash = `#/demo/${e.target.value}`)}>
          {files.map((f) => <option key={f}>{f}</option>)}
        </select>
        <select style={{ width: 130 }} value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
          <option value={1}>Real time</option><option value={4}>4× faster</option><option value={20}>20× faster</option>
        </select>
        <button disabled={playing} onClick={play}>{playing ? "Playing…" : "Play"}</button>
        <Badge k={view.status} />
      </div>
      <AskCards runId="demo" view={view} readOnly />
      <div className="grid2">
        <Timeline view={view} />
        <div><SpendPanel view={view} budget={0} /><GuardPanel view={view} /></div>
      </div>
    </>
  );
}
