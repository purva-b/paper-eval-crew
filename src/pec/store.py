"""Run store: one SQLite file, WAL mode, opened only by the host process (spec §7.5, §8)."""

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, paper_url TEXT, entry TEXT, config_json TEXT, thread_id TEXT,
  status TEXT, budget_usd REAL DEFAULT 0, spent_usd REAL DEFAULT 0, reserved_usd REAL DEFAULT 0,
  spent_tokens_json TEXT, error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS stages (
  run_id TEXT, stage TEXT, attempt INTEGER, input_hash TEXT, output_path TEXT, status TEXT,
  cost_usd REAL DEFAULT 0, tokens INTEGER DEFAULT 0, started_at TEXT, ended_at TEXT,
  PRIMARY KEY (run_id, stage, attempt));
CREATE TABLE IF NOT EXISTS substages (
  run_id TEXT, stage TEXT, attempt INTEGER, substage TEXT, log_path TEXT, status TEXT,
  started_at TEXT, ended_at TEXT, PRIMARY KEY (run_id, stage, attempt, substage));
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT, seq INTEGER, ts TEXT DEFAULT CURRENT_TIMESTAMP, type TEXT, payload_json TEXT,
  PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS guard_log (
  run_id TEXT, node TEXT, attempt INTEGER, tool_call_index INTEGER, ts TEXT DEFAULT CURRENT_TIMESTAMP,
  agent TEXT, tool TEXT, args_hash TEXT, url TEXT, rule_id TEXT, decision TEXT, reason TEXT,
  latency_ms REAL, user_answer TEXT, UNIQUE (run_id, node, attempt, tool_call_index));
CREATE INDEX IF NOT EXISTS guard_log_run ON guard_log (run_id, ts);
CREATE INDEX IF NOT EXISTS guard_log_rule ON guard_log (rule_id, decision);
CREATE TABLE IF NOT EXISTS asks (
  ask_id TEXT PRIMARY KEY, run_id TEXT, node TEXT, attempt INTEGER, rule_id TEXT, summary TEXT,
  args_json TEXT, status TEXT, decision TEXT, edited_args_json TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP, answered_at TEXT);
CREATE INDEX IF NOT EXISTS asks_run ON asks (run_id, status);
CREATE TABLE IF NOT EXISTS scores (
  run_id TEXT, side TEXT, task TEXT, model TEXT, eval_run INTEGER, sample_id TEXT, score TEXT,
  PRIMARY KEY (run_id, side, task, model, eval_run, sample_id));
CREATE TABLE IF NOT EXISTS sample_ids (
  run_id TEXT, sample_id TEXT, source TEXT, PRIMARY KEY (run_id, sample_id));
CREATE TABLE IF NOT EXISTS reservations (
  reservation_id TEXT PRIMARY KEY, run_id TEXT, role TEXT, model TEXT, est_usd REAL, est_tokens INTEGER,
  real_usd REAL, real_tokens INTEGER, open INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP, closed_at TEXT);
CREATE INDEX IF NOT EXISTS reservations_open ON reservations (run_id, open);
CREATE TABLE IF NOT EXISTS batches (
  batch_id TEXT PRIMARY KEY, entries_file TEXT, status TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS batch_entries (
  batch_id TEXT, entry TEXT, run_id TEXT, category TEXT, status TEXT, reason TEXT,
  started_at TEXT, ended_at TEXT, PRIMARY KEY (batch_id, entry));
CREATE TABLE IF NOT EXISTS register_checks (
  entry TEXT PRIMARY KEY, scan_category TEXT, static_status TEXT, reason TEXT, license TEXT,
  arxiv TEXT, grader_choice TEXT, reference_status TEXT, checked_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, isolation_level=None, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=30000")
    if db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
        db.executescript(SCHEMA)
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return db
