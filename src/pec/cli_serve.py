"""`pec serve` (W7): start the local API + UI on 127.0.0.1 and open the page with a one-time code (spec §7.7)."""

from __future__ import annotations

import argparse
import os
import secrets
import threading
import webbrowser
from pathlib import Path


def add_parser(sub: argparse._SubParsersAction) -> None:
    c = sub.add_parser("serve", help="start the local web app on 127.0.0.1")
    c.add_argument("--port", type=int, default=8765)
    c.add_argument("--db", default="runs/pec.sqlite")
    c.add_argument("--fake", action="store_true", help="use a fake background run (UI development; no models)")
    c.add_argument("--no-open", action="store_true")
    c.add_argument("--token-file", default=None, help="write the API token here, mode 0600 (for the CLI)")
    c.set_defaults(fn=_cmd_serve)


def _cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from pec.api import create_app

    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    code = secrets.token_urlsafe(24)
    if a.fake:
        from pec.api_fake import fake_start_run
        hooks: dict = {"start_run": fake_start_run}
    else:
        from pec.run import api_hooks  # W9: the real engine; run, resume, cancel and ask answers reach pec.run
        hooks = api_hooks(a.db)
    app = create_app(a.db, bootstrap_code=code, **hooks)
    tf = Path(a.token_file) if a.token_file else Path(a.db).parent / "token"
    fd = os.open(tf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(app.state.pec["token"])
    url = f"http://127.0.0.1:{a.port}/#code={code}"  # fragment: never sent to the server
    print(f"pec serve: {url}", flush=True)
    if not a.no_open:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0
