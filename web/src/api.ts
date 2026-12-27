// API client. The token lives in module memory only (spec §7.7): never localStorage, never a cookie.
let token: string | null = null;

export class ApiErr extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

export const hasToken = () => token !== null;

export async function bootstrap(code: string): Promise<void> {
  const r = await fetch("/v1/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code }),
  });
  if (!r.ok) throw await toErr(r);
  token = (await r.json()).token;
}

async function toErr(r: Response): Promise<ApiErr> {
  try {
    const j = await r.json();
    return new ApiErr(r.status, j.error?.code ?? "error", j.error?.message ?? r.statusText);
  } catch {
    return new ApiErr(r.status, "error", r.statusText);
  }
}

export async function api<T = any>(path: string, init: RequestInit & { json?: unknown; idem?: string } = {}): Promise<T> {
  const headers: Record<string, string> = { "X-PEC-Token": token ?? "" };
  if (init.json !== undefined) headers["Content-Type"] = "application/json";
  if (init.idem) headers["Idempotency-Key"] = init.idem;
  const r = await fetch("/v1" + path, {
    method: init.method ?? (init.json !== undefined ? "POST" : "GET"),
    headers,
    body: init.json !== undefined ? JSON.stringify(init.json) : undefined,
    signal: init.signal,
  });
  if (!r.ok) throw await toErr(r);
  return r.json();
}

export async function download(path: string, name: string) {
  const r = await fetch("/v1" + path, { headers: { "X-PEC-Token": token ?? "" } });
  if (!r.ok) throw await toErr(r);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await r.blob());
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

export interface Ev { seq: number; ts: string; type: string; payload: Record<string, any> }

/** SSE read with fetch (EventSource cannot send headers). Reconnects with Last-Event-ID until the run ends. */
export function streamEvents(runId: string, onEvent: (e: Ev) => void, signal: AbortSignal, after = 0) {
  (async () => {
    let last = after;
    while (!signal.aborted) {
      try {
        const r = await fetch(`/v1/runs/${runId}/events`, {
          headers: { "X-PEC-Token": token ?? "", ...(last ? { "Last-Event-ID": String(last) } : {}) },
          signal,
        });
        if (!r.ok || !r.body) throw new Error("stream " + r.status);
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i: number;
          while ((i = buf.indexOf("\n\n")) >= 0) {
            const block = buf.slice(0, i);
            buf = buf.slice(i + 2);
            const data = block.split("\n").find((l) => l.startsWith("data: "));
            if (data) {
              const ev: Ev = JSON.parse(data.slice(6));
              if (ev.seq > last) { last = ev.seq; onEvent(ev); }
            }
          }
        }
        return; // server closed after a terminal status
      } catch {
        if (signal.aborted) return;
        await new Promise((res) => setTimeout(res, 1500)); // reconnect from Last-Event-ID
      }
    }
  })();
}

// ---- event fold shared by the Run page and the Demo replay ----
export interface RunView {
  status: string;
  nodes: { node: string; status: string; attempt: number }[];
  guard: { rule_id: string; decision: string; tool?: string; reason?: string }[];
  asks: Record<string, { ask_id: string; summary: string; rule_id: string; status: string; decision?: string; args?: any }>;
  spend: Record<string, { usd: number; tokens: number }>;
  logs: string[];
  covered?: boolean;
}
export const emptyView = (): RunView => ({ status: "queued", nodes: [], guard: [], asks: {}, spend: {}, logs: [] });

export function fold(v: RunView, e: Ev): RunView {
  const p = e.payload;
  const n = { ...v };
  switch (e.type) {
    case "node_start":
      n.nodes = [...v.nodes.filter((x) => !(x.node === p.node && x.attempt === p.attempt)), { node: p.node, status: "running", attempt: p.attempt ?? 1 }];
      break;
    case "node_end":
      n.nodes = v.nodes.map((x) => (x.node === p.node && x.attempt === (p.attempt ?? 1) ? { ...x, status: p.status ?? "done" } : x));
      break;
    case "guard": n.guard = [...v.guard, p as any]; break;
    case "ask": n.asks = { ...v.asks, [p.ask_id]: { ...v.asks[p.ask_id], ...(p as any) } }; break;
    case "spend": n.spend = { ...v.spend, [p.role]: { usd: p.usd ?? 0, tokens: p.tokens ?? 0 } }; break;
    case "log": n.logs = [...v.logs.slice(-199), String(p.message ?? "")]; break;
    case "run_status":
      n.status = p.status;
      if ("covered" in p) n.covered = !!p.covered;
      break;
  }
  return n;
}
