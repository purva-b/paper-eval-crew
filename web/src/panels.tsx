import { useCallback, useEffect, useState } from "react";
import { ApiErr, RunView, api } from "./api";

export const TERMINAL = ["done", "failed", "cancelled", "stopped_at_cap"];
const NODES = ["scout", "prefetch", "reader", "classify", "scorecheck", "builder", "tester", "reference", "judge", "reporter"];
const BADGE_TEXT: Record<string, string> = { free: "Free", free_if_no_billing: "Free if your key has no billing", paid: "Paid" };

export const Badge = ({ k, text }: { k: string; text?: string }) => (
  <span className={"badge " + k}>{text ?? BADGE_TEXT[k] ?? k.replace(/_/g, " ")}</span>
);

export function Head({ title, sub }: { title: string; sub?: string }) {
  return <div className="head"><h2>{title}</h2>{sub && <p>{sub}</p>}</div>;
}

export function useLoad<T>(path: string) {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const reload = useCallback(() => { api<T>(path).then(setData).catch((e: ApiErr) => setErr(e.message)); }, [path]);
  useEffect(reload, [reload]);
  return { data, err, reload };
}

export const Err = ({ msg }: { msg: string | null }) => (msg ? <div className="err">{msg}</div> : null);

export function SpendPanel({ view, budget }: { view: RunView; budget: number }) {
  const roles = Object.entries(view.spend);
  return (
    <div className="card">
      <h3>Spend</h3>
      {roles.length === 0 && <p className="muted">No model calls yet.</p>}
      {roles.map(([role, s]) => {
        const pct = budget > 0 ? Math.min(100, (s.usd / budget) * 100) : 0;
        return (
          <div key={role} style={{ marginBottom: 8 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span>{role}</span><span className="muted">${s.usd.toFixed(4)} · {s.tokens.toLocaleString()} tokens</span>
            </div>
            <div className={"bar" + (pct >= 80 ? " hot" : "")}><i style={{ width: pct + "%" }} /></div>
          </div>
        );
      })}
      <p className="muted">Budget ${budget.toFixed(2)}. Warns at 80%, asks at 100%.</p>
    </div>
  );
}

export function Timeline({ view }: { view: RunView }) {
  const seen = new Map(view.nodes.map((n) => [n.node, n]));
  const extra = view.nodes.filter((n) => !NODES.includes(n.node));
  return (
    <div className="card">
      <h3>Timeline</h3>
      <div className="timeline">
        {[...NODES.map((n) => seen.get(n) ?? { node: n, status: "pending", attempt: 0 }), ...extra].map((n, i) => (
          <div key={n.node + i} className={"step " + n.status}>
            <span className="dot" /><span style={{ flex: 1 }}>{n.node}</span>
            {n.attempt > 1 && <span className="muted">attempt {n.attempt}</span>}
            <span className="muted">{n.status}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function GuardPanel({ view }: { view: RunView }) {
  return (
    <div className="card">
      <h3>Guard</h3>
      {view.guard.length === 0 && <p className="muted">Nothing blocked.</p>}
      {view.guard.map((g, i) => (
        <div key={i} className="row" style={{ marginBottom: 4 }}>
          <Badge k={g.decision} /> <b>{g.rule_id}</b> <span>{g.tool}</span> <span className="muted">{g.reason}</span>
        </div>
      ))}
    </div>
  );
}

export function AskCards({ runId, view, onChange, readOnly }: { runId: string; view: RunView; onChange?: () => void; readOnly?: boolean }) {
  const [err, setErr] = useState<string | null>(null);
  const [edit, setEdit] = useState<Record<string, string>>({});
  const pending = Object.values(view.asks).filter((a) => a.status === "pending");
  async function answer(id: string, decision: string, args?: unknown) {
    setErr(null);
    try { await api(`/runs/${runId}/asks/${id}`, { json: { decision, ...(args ? { args } : {}) } }); onChange?.(); }
    catch (e) { const x = e as ApiErr; setErr(x.status === 409 ? "Already answered." : x.message); }
  }
  if (!pending.length && !err) return null;
  return (
    <>
      <Err msg={err} />
      {pending.map((a) => (
        <div key={a.ask_id} className="card ask">
          <h3>Approval needed · {a.rule_id}</h3>
          <p>{a.summary}</p>
          {a.args ? <pre>{JSON.stringify(a.args, null, 2)}</pre> : null}
          {readOnly ? <p className="muted">Shown for the replay only.</p> : (
            <>
              <div className="row">
                <button onClick={() => answer(a.ask_id, "approve")}>Approve</button>
                <button className="danger" onClick={() => answer(a.ask_id, "deny")}>Deny</button>
                <button className="ghost" onClick={() => setEdit({ ...edit, [a.ask_id]: edit[a.ask_id] ?? JSON.stringify(a.args ?? {}, null, 2) })}>Edit</button>
              </div>
              {edit[a.ask_id] !== undefined && (
                <>
                  <textarea style={{ width: "100%", height: 90, margin: "8px 0", font: "inherit" }} value={edit[a.ask_id]}
                    onChange={(e) => setEdit({ ...edit, [a.ask_id]: e.target.value })} />
                  <button onClick={() => { try { answer(a.ask_id, "edit", JSON.parse(edit[a.ask_id])); } catch { setErr("Edited args must be valid JSON."); } }}>Send edit</button>
                </>
              )}
            </>
          )}
        </div>
      ))}
    </>
  );
}
