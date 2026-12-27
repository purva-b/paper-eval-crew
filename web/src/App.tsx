import { useEffect, useState } from "react";
import { ApiErr, api, bootstrap, hasToken } from "./api";
import { Home, NewRun, Results, RunPage } from "./pages";
import { Coverage, Demo, Models, Rules } from "./pages2";

const NAV: [string, string][] = [
  ["#/", "Home"], ["#/new", "New run"], ["#/coverage", "Coverage"], ["#/models", "Models"], ["#/rules", "Rules"], ["#/demo", "Demo"],
];

function useHash() {
  const [h, setH] = useState(location.hash || "#/");
  useEffect(() => {
    const f = () => setH(location.hash || "#/");
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  return h;
}

export function App() {
  const hash = useHash();
  const [ready, setReady] = useState(hasToken());
  const [authErr, setAuthErr] = useState<string | null>(null);

  // One-time bootstrap code arrives in the URL fragment (#code=...); exchange it, then remove it from the URL.
  useEffect(() => {
    const m = /^#code=([\w-]+)/.exec(location.hash);
    if (!m || hasToken()) return;
    bootstrap(m[1])
      .then(() => { history.replaceState(null, "", location.pathname); location.hash = "#/"; setReady(true); })
      .catch((e: ApiErr) => setAuthErr(e.message));
  }, []);

  // A 401 anywhere means the in-memory token is gone (page reload); say so instead of failing quietly.
  useEffect(() => {
    if (ready) api("/health").catch((e) => e.status === 401 && setReady(false));
  }, [ready]);

  const route = hash.replace(/^#/, "").split("/").filter(Boolean);
  let page;
  if (!ready && route[0] !== "demo") {
    page = (
      <div className="card">
        <h3>Session needed</h3>
        <p>{authErr ?? "The session token is kept in memory only, so a reload ends it."} Run <code>pec serve</code> to open a fresh link. The Demo works without a session.</p>
      </div>
    );
  } else if (route[0] === "new") page = <NewRun />;
  else if (route[0] === "run") page = <RunPage id={route[1]} />;
  else if (route[0] === "results") page = <Results id={route[1]} />;
  else if (route[0] === "coverage") page = <Coverage />;
  else if (route[0] === "models") page = <Models />;
  else if (route[0] === "rules") page = <Rules />;
  else if (route[0] === "demo") page = <Demo name={route[1]} authed={ready} />;
  else page = <Home />;

  return (
    <div className="shell">
      <nav>
        <h1>Paper-to-Eval Crew</h1>
        {NAV.map(([h, t]) => (
          <a key={h} href={h} className={hash === h || (h !== "#/" && hash.startsWith(h)) ? "on" : ""}>{t}</a>
        ))}
      </nav>
      <main>{page}</main>
    </div>
  );
}
