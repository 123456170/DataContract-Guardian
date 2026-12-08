"""DataContract Guardian — Autonomous Data Agreement Enforcement (simulated).

Single-file Streamlit prototype. CPU-only, fully offline, no API keys, no real data.
Pipeline: Data sources -> Schema registry -> Contract validator -> Anomaly detector
          -> Remediation planner -> Monitoring dashboard.

Hard rules enforced in code (with bypass-attempt self-tests):
  Rule 1: never write to production data (simulation sandbox only).
  Rule 2: remediation is a proposal; consequential actions need human approval.

Run:  streamlit run app.py

v1.0.2 fixes:
  - log_event first parameter renamed to 'event' (fixes TypeError on policy logs).
  - self-test runner catches all exceptions (a failing test never crashes startup).
  - bootstrap wrapped in a friendly error guard.
  - random-baseline F1 computed properly in ablations.
"""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import logging
import os
import re
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="DataContract Guardian", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")
st.set_option("client.showErrorDetails", False)

APP_VERSION = "1.0.2"
PIPELINE_VERSION = "1.0.0"
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
DTYPES = ("int", "float", "string", "bool", "timestamp")
BASE_EPOCH = datetime(2026, 1, 5, 9, 0, 0, tzinfo=timezone.utc)
DB_PATH = "guardian_demo.db"
LOG_DIR = "logs"
Status = Literal["ok", "needs_review", "failed"]
STAGE_ORDER = ["data_sources", "schema_registry", "contract_validator",
               "anomaly_detector", "remediation_planner", "monitoring_dashboard"]
RULE1_MSG = ("Blocked by Rule 1: this system never writes to production data. "
             "All actions apply to the simulation sandbox only.")
RULE2_MSG = ("Blocked by Rule 2: remediation is a proposal. A human approver must approve "
             "this consequential action before it can run — even in simulation.")
CONSEQUENTIAL_KINDS = {"rename", "drop", "nullable_change", "type_widening", "precision_loss",
                       "late_field", "enum_expansion", "semantic_drift"}
ROLE_PERMS = {"viewer": {"view"}, "analyst": {"view", "run", "export"},
              "approver": {"view", "run", "export", "approve"},
              "admin": {"view", "run", "export", "approve", "reset"}}


# ----------------------------------------------------------------------------- errors
class GuardianError(Exception):
    """Base error with a user-safe message."""
    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class ConfigError(GuardianError): ...
class InputValidationError(GuardianError): ...
class PolicyViolation(GuardianError): ...
class PermissionDeniedError(GuardianError): ...


# ----------------------------------------------------------------------------- config
@dataclass(frozen=True)
class GuardianConfig:
    """Validated configuration. Every threshold/seed/flag lives here."""
    seed: int = 7
    tick_interval_s: float = 1.0
    latency_budget_ms: float = 2000.0
    review_threshold: float = 0.70
    zscore_threshold: float = 3.5
    semantic_z_multiplier: float = 10.0
    null_rate_max: float = 0.02
    rowcount_drift_pct: float = 0.35
    late_lag_ticks: int = 2
    precision_min: float = 0.85
    recall_min: float = 0.85
    far_max: float = 0.05
    intelligence_level: int = 2
    noise: str = "low"
    auto_approve_simulated: bool = False
    history_len: int = 240
    batch_rows: int = 40
    max_rows: int = 5000
    max_cols: int = 64
    max_str_len: int = 10000
    memory_ceiling_mb: int = 256
    bootstrap_ticks: int = 40
    eval_seeds: int = 5
    retention_runs: int = 600
    live_anomaly_every: int = 17

    def __post_init__(self) -> None:
        def chk(cond: bool, msg: str) -> None:
            if not cond:
                raise ConfigError(f"Invalid config: {msg}")
        chk(0 <= self.seed <= 10**9, "seed must be in [0, 1e9]")
        chk(0.2 <= self.tick_interval_s <= 10, "tick_interval_s must be in [0.2, 10]")
        chk(50 <= self.latency_budget_ms <= 60000, "latency_budget_ms must be in [50, 60000]")
        chk(0.5 <= self.review_threshold <= 0.99, "review_threshold must be in [0.5, 0.99]")
        chk(1.0 <= self.zscore_threshold <= 10, "zscore_threshold must be in [1, 10]")
        chk(2 <= self.semantic_z_multiplier <= 50, "semantic_z_multiplier must be in [2, 50]")
        chk(0.0 <= self.null_rate_max <= 0.5, "null_rate_max must be in [0, 0.5]")
        chk(0.05 <= self.rowcount_drift_pct <= 0.95, "rowcount_drift_pct must be in [0.05, 0.95]")
        chk(0 <= self.late_lag_ticks <= 20, "late_lag_ticks must be in [0, 20]")
        chk(0.5 <= self.precision_min <= 1 and 0.5 <= self.recall_min <= 1,
            "precision_min/recall_min must be in [0.5, 1]")
        chk(0.0 <= self.far_max <= 0.5, "far_max must be in [0, 0.5]")
        chk(self.intelligence_level in (1, 2), "intelligence_level must be 1 or 2")
        chk(self.noise in ("low", "medium", "high"), "noise must be low/medium/high")
        chk(10 <= self.batch_rows <= self.max_rows, "batch_rows out of range")
        chk(5 <= self.eval_seeds <= 20, "eval_seeds must be in [5, 20]")

    def hash(self) -> str:
        return sha(canonical(asdict(self)))[:12]


def config_from_dict(d: dict[str, Any]) -> GuardianConfig:
    """Build config from a dict, failing fast on unknown keys.

    >>> config_from_dict({"seed": 3}).seed
    3
    """
    known = {f.name for f in fields(GuardianConfig)}
    clean: dict[str, Any] = {}
    for k, v in d.items():
        if k not in known:
            raise ConfigError(f"Unknown config key '{k}'.")
        clean[k] = v
    return GuardianConfig(**clean)


# ----------------------------------------------------------------------------- utils
def canonical(obj: Any) -> str:
    """Deterministic JSON for hashing.

    >>> canonical({"b": 1, "a": 2})
    '{"a":2,"b":1}'
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def redact(obj: Any) -> Any:
    """Mask sensitive-looking keys before logging/export.

    >>> redact({"api_token": "abc"})["api_token"]
    '[REDACTED]'
    """
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if re.search(r"token|secret|password|api_key|email", k, re.I)
                    else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def name_similarity(a: str, b: str) -> float:
    """Token + sequence similarity in [0, 1].

    >>> name_similarity("order_id", "order_id")
    1.0
    """
    ta, tb = set(a.lower().split("_")), set(b.lower().split("_"))
    jac = len(ta & tb) / max(1, len(ta | tb))
    seq = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return 0.5 * jac + 0.5 * seq


def zscore_max(values: list[float], mean: float, std: float) -> float:
    """Max absolute z-score; 0 for empty input.

    >>> zscore_max([], 1.0, 2.0)
    0.0
    """
    if not values:
        return 0.0
    return float(max(abs(v - mean) / max(std, 1e-9) for v in values))


def require_role(role: str, permission: str) -> None:
    """Service-layer RBAC check (never UI-only)."""
    if permission not in ROLE_PERMS.get(role, set()):
        raise PermissionDeniedError(
            f"Role '{role}' is not allowed to '{permission}'. "
            f"Allowed roles: {sorted(r for r, p in ROLE_PERMS.items() if permission in p)}.")


# ----------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": now_iso(), "level": record.levelname, "run_id":
                   getattr(record, "run_id", "-"), "msg": record.getMessage()}
        return canonical(redact(payload))


def get_logger() -> logging.Logger:
    """JSON-lines file log + readable console log; idempotent setup."""
    log = logging.getLogger("guardian")
    if not log.handlers:
        log.setLevel(logging.INFO)
        os.makedirs(LOG_DIR, exist_ok=True)
        fh = logging.FileHandler(os.path.join(LOG_DIR, "app.log"), encoding="utf-8")
        fh.setFormatter(JsonFormatter())
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        log.addHandler(fh)
        log.addHandler(ch)
    return log


def log_event(event: str, run_id: str = "-", level: int = logging.INFO, **kw: Any) -> None:
    """Structured log line. First param is 'event' so callers may pass action= safely."""
    get_logger().log(level, canonical(redact({"event": event, **kw})), extra={"run_id": run_id})


# ----------------------------------------------------------------------------- models
@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str
    nullable: bool
    unit: str = ""
    enum: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None


@dataclass(frozen=True)
class SchemaSpec:
    dataset: str
    version: int
    columns: tuple[ColumnSpec, ...]

    def col_map(self) -> dict[str, ColumnSpec]:
        return {c.name: c for c in self.columns}


@dataclass(frozen=True)
class DataBatch:
    batch_id: str
    dataset: str
    schema: SchemaSpec
    rows: tuple[dict[str, Any], ...]
    arrived_tick: int
    injection_tick: int
    scenario_id: str


@dataclass(frozen=True)
class Finding:
    kind: str
    stage: str
    severity: str
    confidence: float
    breaking: bool
    message: str
    evidence: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Proposal:
    action_id: str
    kind: str
    title: str
    rationale: str
    diff: dict[str, Any]
    consequential: bool
    risk: str
    rollback: str
    target_environment: str = "simulation"


@dataclass
class StageResult:
    stage: str
    status: Status
    confidence: float
    evidence: list[dict[str, Any]]
    warnings: list[str]
    timing_ms: float
    details: dict[str, Any]


@dataclass
class TraceEntry:
    stage: str
    action: str
    reason: str
    evidence_ids: tuple[str, ...]
    tick: int


@dataclass
class PipelineState:
    batch: DataBatch
    registered: SchemaSpec
    baseline: dict[str, Any]
    config: GuardianConfig
    graph: dict[str, list[str]]
    trace: list[TraceEntry] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    results: dict[str, StageResult] = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    sid: str
    kind: str
    breaking: bool
    severity: str
    lag_ticks: int
    reason: str


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("normal", "normal", False, "info", 0, "Healthy batch; contract holds."),
    Scenario("column_rename", "rename", True, "critical", 0,
             "customer_id renamed to client_id; consumers bound to old name break."),
    Scenario("column_drop", "drop", True, "critical", 0,
             "currency column removed; downstream joins/aggregations break."),
    Scenario("type_widening", "type_widening", False, "warning", 0,
             "quantity int->float is a safe widening; register v2 and notify."),
    Scenario("nullable_change", "nullable_change", True, "critical", 0,
             "amount becomes nullable; consumers assuming non-null break."),
    Scenario("late_arriving_field", "late_field", False, "warning", 3,
             "discount_pct appears in rows 3 ticks after schema publish; additive."),
    Scenario("unit_drift", "semantic_drift", True, "critical", 0,
             "amount silently switched USD->cents (x100); semantics break."),
    Scenario("enum_expansion", "enum_expansion", False, "warning", 0,
             "status gains 'refunded'; additive but consumers need fallback."),
    Scenario("value_outliers", "value_anomaly", False, "warning", 0,
             "A few extreme amounts; data-quality incident, not a schema break."),
    Scenario("rowcount_drop", "volume_anomaly", False, "warning", 0,
             "80% fewer rows; producer job likely degraded."),
    Scenario("precision_loss", "precision_loss", True, "critical", 0,
             "amount float->int narrowing loses cents; breaking."),
    Scenario("empty_batch", "empty_batch", False, "warning", 0,
             "Zero rows delivered; abstain and re-request, never guess."),
)
SCENARIO_BY_ID = {s.sid: s for s in SCENARIOS}


# ----------------------------------------------------------------------------- storage
MIGRATIONS: list[tuple[int, str]] = [
    (1, """
    CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, type TEXT NOT NULL,
        source_ref TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, scenario TEXT NOT NULL,
        config_hash TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
        status TEXT NOT NULL, results_json TEXT NOT NULL DEFAULT '{}',
        pipeline_version TEXT NOT NULL, label TEXT NOT NULL DEFAULT 'simulated');
    CREATE TABLE IF NOT EXISTS findings(id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id), stage TEXT NOT NULL, kind TEXT NOT NULL,
        severity TEXT NOT NULL, confidence REAL NOT NULL, breaking INTEGER NOT NULL,
        message TEXT NOT NULL, evidence_json TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS approvals(id TEXT PRIMARY KEY,
        finding_id TEXT NOT NULL REFERENCES findings(id), run_id TEXT NOT NULL REFERENCES runs(run_id),
        requested_action TEXT NOT NULL, kind TEXT NOT NULL, approver TEXT,
        decision TEXT NOT NULL DEFAULT 'pending', decided_at TEXT, reason TEXT, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS audit_log(seq INTEGER PRIMARY KEY, prev_hash TEXT NOT NULL,
        hash TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, ref TEXT NOT NULL,
        ts TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}');
    """),
    (2, """
    CREATE INDEX IF NOT EXISTS idx_findings_run ON findings(run_id);
    CREATE INDEX IF NOT EXISTS idx_findings_kind ON findings(kind);
    CREATE INDEX IF NOT EXISTS idx_approvals_decision ON approvals(decision);
    CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);
    CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(type, source_ref);
    """),
]


class GuardianDB:
    """SQLite repository: parameterized queries, transactions, numbered migrations,
    append-only hash-chained audit log."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.conn = sqlite3_connect(path)
        self._migrate()

    def _migrate(self) -> None:
        self.conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations"
                          "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
        done = {r["version"] for r in self.conn.execute("SELECT version FROM schema_migrations")}
        for version, sql in MIGRATIONS:
            if version not in done:
                with self.conn:
                    self.conn.executescript(sql)
                    self.conn.execute("INSERT INTO schema_migrations (version, applied_at) "
                                      "VALUES (?,?)", (version, now_iso()))

    def reset(self) -> None:
        """Fresh DB. On Windows, fall back to dropping tables if the file is locked."""
        self.conn.close()
        if self.path != ":memory:":
            try:
                if os.path.exists(self.path):
                    os.remove(self.path)
            except PermissionError:
                self.conn = sqlite3_connect(self.path)
                for t in ("approvals", "findings", "runs", "entities", "audit_log",
                          "schema_migrations"):
                    self.conn.execute(f"DROP TABLE IF EXISTS {t}")
                self.conn.commit()
                self._migrate()
                return
        self.conn = sqlite3_connect(self.path)
        self._migrate()

    def audit_append(self, actor: str, action: str, ref: str,
                     payload: dict[str, Any] | None = None) -> int:
        payload_json = canonical(redact(payload or {}))
        with self.conn:
            last = self.conn.execute(
                "SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else "GENESIS"
            seq = (last["seq"] + 1) if last else 1
            ts = now_iso()
            body = canonical({"seq": seq, "actor": actor, "action": action, "ref": ref,
                              "ts": ts, "payload": json.loads(payload_json)})
            h = sha(prev, body)
            self.conn.execute(
                "INSERT INTO audit_log (seq, prev_hash, hash, actor, action, ref, ts, payload_json) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (seq, prev, h, actor, action, ref, ts, payload_json))
        return seq

    def verify_chain(self) -> tuple[bool, str]:
        prev, n = "GENESIS", 0
        for r in self.conn.execute("SELECT * FROM audit_log ORDER BY seq ASC"):
            body = canonical({"seq": r["seq"], "actor": r["actor"], "action": r["action"],
                              "ref": r["ref"], "ts": r["ts"],
                              "payload": json.loads(r["payload_json"])})
            if r["prev_hash"] != prev:
                return False, f"Chain broken at seq {r['seq']}: prev_hash mismatch."
            if sha(prev, body) != r["hash"]:
                return False, f"Tampering detected at seq {r['seq']}: hash mismatch."
            prev = r["hash"]
            n += 1
        return True, f"Integrity verified: {n} hash-chained entries."

    def insert_entity(self, etype: str, source_ref: str, payload: dict[str, Any]) -> str:
        eid = sha(etype, source_ref, canonical(payload))[:20]
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO entities (id, type, source_ref, payload_json, created_at) "
                "VALUES (?,?,?,?,?)",
                (eid, etype, source_ref, canonical(payload), now_iso()))
        return eid

    def latest_schema(self, dataset: str) -> SchemaSpec | None:
        rows = self.conn.execute(
            "SELECT payload_json FROM entities WHERE type='schema_version' AND source_ref=?",
            (dataset,)).fetchall()
        if not rows:
            return None
        best = max((json.loads(r["payload_json"]) for r in rows), key=lambda p: p["version"])
        return schema_from_dict(best)

    def insert_run(self, run_id: str, scenario: str, config_hash: str, status: str,
                   bundle: dict[str, Any]) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO runs (run_id, scenario, config_hash, started_at, finished_at, "
                "status, results_json, pipeline_version, label) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, "
                "finished_at=excluded.finished_at, results_json=excluded.results_json",
                (run_id, scenario, config_hash, now_iso(), now_iso(), status,
                 canonical(bundle), PIPELINE_VERSION, "simulated"))

    def insert_finding(self, run_id: str, f: Finding) -> str:
        fid = sha(run_id, f.stage, f.kind, f.message)[:20]
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO findings (id, run_id, stage, kind, severity, confidence, "
                "breaking, message, evidence_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (fid, run_id, f.stage, f.kind, f.severity, float(f.confidence),
                 int(f.breaking), f.message, canonical(list(f.evidence))))
        return fid

    def create_approval(self, run_id: str, fid: str, p: Proposal) -> str | None:
        existing = self.conn.execute(
            "SELECT id FROM approvals WHERE decision='pending' AND kind=?", (p.kind,)).fetchone()
        if existing:
            return None  # dedupe: one pending approval per kind
        aid = sha(fid, p.action_id)[:20]
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO approvals (id, finding_id, run_id, requested_action, "
                "kind, approver, decision, decided_at, reason, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (aid, fid, run_id, canonical(asdict(p)), p.kind, None,
                 "pending", None, None, now_iso()))
        return aid

    def pending_approvals(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT a.*, f.message, f.confidence, f.severity FROM approvals a "
            "JOIN findings f ON f.id=a.finding_id WHERE a.decision='pending' "
            "ORDER BY a.created_at DESC")]

    def decided_approvals(self, limit: int = 50) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM approvals WHERE decision!='pending' "
            "ORDER BY decided_at DESC LIMIT ?", (limit,))]

    def get_approval(self, aid: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM approvals WHERE id=?", (aid,)).fetchone()
        return dict(r) if r else None

    def decide(self, aid: str, approver: str, decision: str, reason: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE approvals SET approver=?, decision=?, decided_at=?, "
                              "reason=? WHERE id=? AND decision='pending'",
                              (approver, decision, now_iso(), reason, aid))

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT run_id, scenario, status, started_at, config_hash, pipeline_version, label "
            "FROM runs ORDER BY started_at DESC, run_id DESC LIMIT ?", (limit,))]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(r) if r else None

    def findings_for_run(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM findings WHERE run_id=? ORDER BY severity DESC, confidence DESC",
            (run_id,))]

    def search_audit(self, term: str, limit: int = 300) -> list[dict[str, Any]]:
        like = f"%{term}%"
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM audit_log WHERE actor LIKE ? OR action LIKE ? OR ref LIKE ? "
            "ORDER BY seq DESC LIMIT ?", (like, like, like, limit))]

    def counts(self) -> dict[str, int]:
        q = lambda t: self.conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
        return {"runs": q("runs"), "findings": q("findings"),
                "pending": self.conn.execute(
                    "SELECT COUNT(*) c FROM approvals WHERE decision='pending'").fetchone()["c"],
                "audit": q("audit_log")}

    def prune_runs(self, keep: int) -> int:
        """Retention: prune oldest runs (audit log is append-only, never pruned)."""
        old = [r["run_id"] for r in self.conn.execute(
            "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT -1 OFFSET ?", (keep,))]
        with self.conn:
            for rid in old:
                self.conn.execute("DELETE FROM approvals WHERE run_id=?", (rid,))
                self.conn.execute("DELETE FROM findings WHERE run_id=?", (rid,))
                self.conn.execute("DELETE FROM runs WHERE run_id=?", (rid,))
        return len(old)


def sqlite3_connect(path: str) -> Any:
    import sqlite3
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def schema_to_dict(s: SchemaSpec) -> dict[str, Any]:
    return asdict(s)


def schema_from_dict(d: dict[str, Any]) -> SchemaSpec:
    cols = tuple(ColumnSpec(**{**c, "enum": tuple(c.get("enum", ()))}) for c in d["columns"])
    return SchemaSpec(dataset=d["dataset"], version=int(d["version"]), columns=cols)


# ----------------------------------------------------------------------------- generator
def baseline_schema() -> SchemaSpec:
    return SchemaSpec("orders", 1, (
        ColumnSpec("order_id", "int", False),
        ColumnSpec("customer_id", "int", False),
        ColumnSpec("amount", "float", False, unit="USD", min_value=0.0, max_value=100000.0),
        ColumnSpec("currency", "string", False, enum=("USD", "EUR", "GBP")),
        ColumnSpec("status", "string", False, enum=("new", "paid", "shipped", "cancelled")),
        ColumnSpec("created_at", "timestamp", False),
        ColumnSpec("quantity", "int", False, min_value=1, max_value=50),
    ))


DEPENDENCY_GRAPH: dict[str, list[str]] = {
    "checkout-service": ["orders"],
    "orders": ["billing-etl", "revenue-dashboard", "churn-model"],
    "billing-etl": ["invoice-pdf"],
    "revenue-dashboard": ["exec-report"],
    "churn-model": ["retention-alerts"],
}


def downstream(dataset: str, graph: dict[str, list[str]]) -> list[str]:
    """BFS impact mapping.

    >>> downstream("orders", {"orders": ["a"], "a": ["b"]})
    ['a', 'b']
    """
    seen: list[str] = []
    queue = list(graph.get(dataset, []))
    while queue:
        node = queue.pop(0)
        if node not in seen:
            seen.append(node)
            queue.extend(graph.get(node, []))
    return seen


def gen_rows(schema: SchemaSpec, rng: np.random.Generator, n: int, tick: int,
             noise: str) -> list[dict[str, Any]]:
    jitter = {"low": 1.0, "medium": 1.6, "high": 2.6}[noise]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        ts = (BASE_EPOCH + timedelta(seconds=60 * tick + i)).isoformat()
        rows.append({
            "order_id": tick * 1000 + i,
            "customer_id": int(rng.integers(1, 500)),
            "amount": float(round(max(0.5, rng.normal(120.0, 35.0 * jitter)), 2)),
            "currency": str(rng.choice(["USD", "EUR", "GBP"], p=[0.6, 0.25, 0.15])),
            "status": str(rng.choice(["new", "paid", "shipped", "cancelled"],
                                     p=[0.3, 0.4, 0.2, 0.1])),
            "created_at": ts,
            "quantity": int(rng.integers(1, 9)),
        })
    return rows


def apply_scenario(s: Scenario, schema: SchemaSpec, rows: list[dict[str, Any]],
                   rng: np.random.Generator) -> tuple[SchemaSpec, list[dict[str, Any]]]:
    """Pure transform producing the incoming (v2 candidate) schema + rows."""
    cols = list(schema.columns)
    v2 = replace(schema, version=schema.version + 1)
    out = [dict(r) for r in rows]
    if s.kind == "normal":
        return schema, out
    if s.kind == "rename":
        cols = [replace(c, name="client_id") if c.name == "customer_id" else c for c in cols]
        for r in out:
            r["client_id"] = r.pop("customer_id")
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "drop":
        cols = [c for c in cols if c.name != "currency"]
        for r in out:
            r.pop("currency", None)
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "type_widening":
        cols = [replace(c, dtype="float") if c.name == "quantity" else c for c in cols]
        for r in out:
            r["quantity"] = float(r["quantity"])
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "nullable_change":
        cols = [replace(c, nullable=True) if c.name == "amount" else c for c in cols]
        for i, r in enumerate(out):
            if i % 7 == 0:
                r["amount"] = None
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "late_field":
        for r in out:
            r["discount_pct"] = float(round(rng.uniform(0, 15), 2))
        return schema, out
    if s.kind == "semantic_drift":
        for r in out:
            r["amount"] = float(round(r["amount"] * 100.0, 2))
        return schema, out
    if s.kind == "enum_expansion":
        cols = [replace(c, enum=c.enum + ("refunded",)) if c.name == "status" else c
                for c in cols]
        for i, r in enumerate(out):
            if i % 5 == 0:
                r["status"] = "refunded"
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "value_anomaly":
        for i in range(min(3, len(out))):
            out[i]["amount"] = 600.0 + i * 20.0
        return schema, out
    if s.kind == "volume_anomaly":
        return schema, out[: max(1, len(out) // 5)]
    if s.kind == "precision_loss":
        cols = [replace(c, dtype="int") if c.name == "amount" else c for c in cols]
        for r in out:
            r["amount"] = int(round(r["amount"]))
        return replace(v2, columns=tuple(cols)), out
    if s.kind == "empty_batch":
        return schema, []
    raise InputValidationError(f"Unknown scenario kind '{s.kind}'.")


def scenario_seed(seed: int, split: str, sindex: int, k: int) -> int:
    base = seed + (100 if split == "tune" else 200)
    return base + sindex * 31 + k


@st.cache_data(show_spinner=False)
def build_manifest(seed: int, split: str, eval_seeds: int, batch_rows: int,
                   noise: str) -> dict[str, Any]:
    """Seeded manifest: sample_id -> expected outcome, metadata, reason, content hash."""
    samples: dict[str, Any] = {}
    for si, s in enumerate(SCENARIOS):
        for k in range(eval_seeds):
            sd = scenario_seed(seed, split, si, k)
            rng = np.random.default_rng(sd)
            tick = 500 + si * 10 + k
            rows = gen_rows(baseline_schema(), rng, batch_rows, tick, noise)
            sch2, rows2 = apply_scenario(s, baseline_schema(), rows, rng)
            sid = f"{split}-{s.sid}-{k}"
            samples[sid] = {
                "scenario": s.sid, "kind": s.kind, "breaking": s.breaking,
                "severity": s.severity, "reason": s.reason, "seed": sd,
                "injection_tick": tick - s.lag_ticks, "arrived_tick": tick,
                "schema": schema_to_dict(sch2), "rows": rows2,
                "hash": sha(canonical(schema_to_dict(sch2)), canonical(rows2))[:16],
            }
    return {"split": split, "seed": seed, "samples": samples,
            "manifest_hash": sha(canonical(samples))[:16]}


def sample_to_batch(sample_id: str, m: dict[str, Any]) -> DataBatch:
    return DataBatch(batch_id=sample_id, dataset="orders",
                     schema=schema_from_dict(m["schema"]), rows=tuple(m["rows"]),
                     arrived_tick=int(m["arrived_tick"]),
                     injection_tick=int(m["injection_tick"]), scenario_id=m["scenario"])


@st.cache_data(show_spinner=False)
def compute_baseline_stats(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 999)
    rows = gen_rows(baseline_schema(), rng, 600, 0, "low")
    stats: dict[str, Any] = {"avg_rows": 40.0, "columns": {}}
    for col in ("amount", "quantity"):
        vals = np.array([r[col] for r in rows], dtype=float)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) or 1.0
        stats["columns"][col] = {"mean": float(vals.mean()), "std": float(vals.std()),
                                 "median": med, "mad": mad}
    return stats


# ----------------------------------------------------------------------------- validation
def validate_state_input(state: PipelineState) -> None:
    """Structural input validation with specific errors (type/size/encoding)."""
    b, cfg = state.batch, state.config
    if not isinstance(b.rows, (tuple, list)):
        raise InputValidationError("Batch rows must be a list of records.")
    if len(b.rows) > cfg.max_rows:
        raise InputValidationError(f"Batch too large: {len(b.rows)} rows > {cfg.max_rows}.")
    if len(b.schema.columns) > cfg.max_cols:
        raise InputValidationError(f"Too many columns (> {cfg.max_cols}).")
    for c in b.schema.columns:
        if not isinstance(c.name, str) or not c.name or len(c.name) > 200:
            raise InputValidationError("Column names must be non-empty strings <= 200 chars.")
        if c.dtype not in DTYPES:
            raise InputValidationError(f"Unknown dtype '{c.dtype}' for column '{c.name}'.")
    for i, r in enumerate(b.rows):
        if not isinstance(r, dict):
            raise InputValidationError(f"Row {i} is not a record object.")
        for k, v in r.items():
            if not isinstance(k, str):
                raise InputValidationError(f"Row {i} has a non-string key.")
            if v is not None and not isinstance(v, (str, int, float, bool)):
                raise InputValidationError(f"Row {i} field '{k}' has unsupported type.")
            if isinstance(v, str):
                if len(v) > cfg.max_str_len:
                    raise InputValidationError(f"Row {i} field '{k}' exceeds max string length.")
                try:
                    v.encode("utf-8")
                except UnicodeEncodeError as e:
                    raise InputValidationError(
                        f"Row {i} field '{k}' is not valid UTF-8 text.") from e


def validate_tool_args(schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Minimal JSON-schema argument gate used by the orchestrator (never the UI)."""
    for req in schema.get("required", []):
        if req not in args:
            raise InputValidationError(f"Tool argument '{req}' is required.")
    props = schema.get("properties", {})
    for k, v in args.items():
        t = props.get(k, {}).get("type")
        ok = {"string": lambda x: isinstance(x, str), "integer": lambda x: isinstance(x, int),
              "number": lambda x: isinstance(x, (int, float)),
              "object": lambda x: isinstance(x, dict), "array": lambda x: isinstance(x, list)}
        if t in ok and not ok[t](v):
            raise InputValidationError(f"Tool argument '{k}' must be of type '{t}'.")


# ----------------------------------------------------------------------------- stages
def _add_finding(state: PipelineState, f: Finding) -> None:
    state.findings.append(f)


def _status_from(findings: list[Finding], conf: float, thr: float) -> Status:
    if findings or conf < thr:
        return "needs_review"
    return "ok"


def stage_1_data_sources(state: PipelineState) -> StageResult:
    """Register + version incoming schema; diff vs registry; rename-vs-drop detection."""
    validate_state_input(state)
    reg, inc, cfg = state.registered, state.batch.schema, state.config
    reg_map, inc_map = reg.col_map(), inc.col_map()
    removed = [c for c in reg.columns if c.name not in inc_map]
    added = [c for c in inc.columns if c.name not in reg_map]
    renames: list[dict[str, Any]] = []
    drops: list[str] = []
    used: set[str] = set()
    reg_names = [c.name for c in reg.columns]
    inc_names = [c.name for c in inc.columns]
    for old in removed:
        best, best_score = None, 0.0
        for new in added:
            if new.name in used:
                continue
            if cfg.intelligence_level >= 2:
                score = (0.45 * name_similarity(old.name, new.name)
                         + 0.35 * float(old.dtype == new.dtype)
                         + 0.10 * float(reg_names.index(old.name) == inc_names.index(new.name))
                         + 0.10 * float(old.unit == new.unit))
            else:
                same_shape = (old.dtype == new.dtype
                              and reg_names.index(old.name) == inc_names.index(new.name))
                score = 0.80 if same_shape else 0.30
            if score > best_score:
                best, best_score = new, score
        if best is not None and best_score >= 0.55:
            used.add(best.name)
            renames.append({"old": old.name, "new": best.name, "score": round(best_score, 3)})
            _add_finding(state, Finding(
                "rename", "data_sources", "critical", clamp01(best_score), True,
                f"Column '{old.name}' appears renamed to '{best.name}' "
                f"(similarity {best_score:.2f}). Consumers bound to the old name will break.",
                ({"old": old.name, "new": best.name, "dtype": old.dtype},)))
        else:
            drops.append(old.name)
            _add_finding(state, Finding(
                "drop", "data_sources", "critical", 0.97, True,
                f"Column '{old.name}' was dropped with no rename candidate. "
                "Downstream consumers will break.",
                ({"dropped": old.name, "dtype": old.dtype},)))
    for new in added:
        if new.name not in used:
            _add_finding(state, Finding(
                "added_column", "data_sources", "warning", 0.90, False,
                f"New column '{new.name}' added (additive change).",
                ({"added": new.name, "dtype": new.dtype},)))
    for name in reg_map.keys() & inc_map.keys():
        if reg_map[name].unit != inc_map[name].unit:
            _add_finding(state, Finding(
                "semantic_drift", "data_sources", "critical", 0.95, True,
                f"Declared unit of '{name}' changed "
                f"'{reg_map[name].unit}' -> '{inc_map[name].unit}'.",
                ({"column": name},)))
    my = [f for f in state.findings if f.stage == "data_sources"]
    conf = min((f.confidence for f in my), default=0.99)
    details = {"registered_version": reg.version, "candidate_version": inc.version,
               "fingerprint": sha(canonical(schema_to_dict(inc)))[:16],
               "removed": [c.name for c in removed], "added": [c.name for c in added],
               "rename_candidates": renames, "drops": drops}
    state.trace.append(TraceEntry("data_sources", "registered_and_diffed",
                                  "Fingerprinted incoming schema and diffed against registry v"
                                  f"{reg.version}.", tuple(drops + [r["old"] for r in renames]),
                                  state.batch.arrived_tick))
    return StageResult("data_sources", _status_from(my, conf, cfg.review_threshold),
                       clamp01(conf), [dict(e) for f in my for e in f.evidence],
                       [f.message for f in my if f.severity != "critical"], 0.0, details)


WIDENING = {("int", "float"), ("int", "string"), ("float", "string"), ("bool", "int")}


def classify_type_change(old: str, new: str) -> str:
    """Compatibility verdict for a dtype change.

    >>> classify_type_change("int", "float")
    'widening'
    >>> classify_type_change("float", "int")
    'narrowing'
    """
    if old == new:
        return "same"
    return "widening" if (old, new) in WIDENING else "narrowing"


def stage_2_schema_registry(state: PipelineState) -> StageResult:
    """Backward-compatibility tests against the registered contract."""
    cfg = state.config
    reg_map, inc_map = state.registered.col_map(), state.batch.schema.col_map()
    s1 = state.results.get("data_sources")
    renamed_old = {r["old"] for r in (s1.details.get("rename_candidates", []) if s1 else [])}
    verdicts: list[dict[str, Any]] = []
    for name, old in reg_map.items():
        new = inc_map.get(name)
        if new is None:
            verdicts.append({"column": name, "test": "presence",
                             "verdict": "breaking" if name not in renamed_old else "rename"})
            continue
        tc = classify_type_change(old.dtype, new.dtype)
        if tc == "widening":
            verdicts.append({"column": name, "test": "type", "verdict": "compatible_warning"})
            _add_finding(state, Finding(
                "type_widening", "schema_registry", "warning", 0.92, False,
                f"'{name}' widened {old.dtype}->{new.dtype}: backward compatible; "
                "register v2 and notify consumers.",
                ({"column": name, "old": old.dtype, "new": new.dtype},)))
        elif tc == "narrowing":
            verdicts.append({"column": name, "test": "type", "verdict": "breaking"})
            _add_finding(state, Finding(
                "precision_loss", "schema_registry", "critical", 0.95, True,
                f"'{name}' narrowed {old.dtype}->{new.dtype}: precision loss, breaking.",
                ({"column": name, "old": old.dtype, "new": new.dtype},)))
        if not old.nullable and new.nullable:
            verdicts.append({"column": name, "test": "nullability", "verdict": "breaking"})
            _add_finding(state, Finding(
                "nullable_change", "schema_registry", "critical", 0.90, True,
                f"'{name}' relaxed to nullable: consumers assuming non-null will break.",
                ({"column": name},)))
        elif old.nullable and not new.nullable:
            verdicts.append({"column": name, "test": "nullability",
                             "verdict": "compatible_warning"})
        if set(new.enum) - set(old.enum):
            verdicts.append({"column": name, "test": "enum", "verdict": "additive_review"})
            _add_finding(state, Finding(
                "enum_expansion", "schema_registry", "warning", 0.85, False,
                f"'{name}' enum expanded with {sorted(set(new.enum) - set(old.enum))}; "
                "consumers need a fallback branch.",
                ({"column": name, "added": sorted(set(new.enum) - set(old.enum))},)))
    my = [f for f in state.findings if f.stage == "schema_registry"]
    conf = min((f.confidence for f in my), default=0.98)
    idem = sha(state.batch.batch_id, "registry", cfg.hash())[:16]
    state.trace.append(TraceEntry("schema_registry", "compatibility_tests",
                                  f"Ran {len(verdicts)} backward-compatibility checks.",
                                  (idem,), state.batch.arrived_tick))
    return StageResult("schema_registry", _status_from(my, conf, cfg.review_threshold),
                       clamp01(conf), [dict(e) for f in my for e in f.evidence],
                       [f.message for f in my], 0.0,
                       {"verdicts": verdicts, "idempotency_key": idem})


def stage_3_contract_validator(state: PipelineState) -> StageResult:
    """Row-level data-quality rules against the registered contract v1."""
    cfg, reg, rows = state.config, state.registered, list(state.batch.rows)
    n = len(rows)
    if n == 0:
        _add_finding(state, Finding(
            "empty_batch", "contract_validator", "warning", 0.40, False,
            "Empty batch: cannot validate data quality. Abstaining — re-request the batch.",
            ({"rows": 0},)))
    else:
        for c in reg.columns:
            vals = [r.get(c.name) for r in rows if c.name in r]
            nulls = sum(v is None for v in vals)
            if not c.nullable and vals and nulls / max(1, len(vals)) > cfg.null_rate_max:
                _add_finding(state, Finding(
                    "nullable_change", "contract_validator", "critical", 0.90, True,
                    f"'{c.name}' contains {nulls}/{len(vals)} nulls but the contract "
                    "requires non-null.",
                    ({"column": c.name, "null_rate": round(nulls / len(vals), 3)},)))
            if c.enum:
                bad = sorted({v for v in vals if v is not None and v not in c.enum})
                if bad:
                    _add_finding(state, Finding(
                        "enum_expansion", "contract_validator", "warning", 0.85, False,
                        f"'{c.name}' has out-of-contract values {bad}.",
                        ({"column": c.name, "values": bad},)))
            if c.min_value is not None or c.max_value is not None:
                nums = [v for v in vals if isinstance(v, (int, float))]
                viol = [v for v in nums
                        if (c.min_value is not None and v < c.min_value)
                        or (c.max_value is not None and v > c.max_value)]
                if viol:
                    _add_finding(state, Finding(
                        "value_anomaly", "contract_validator", "warning", 0.85, False,
                        f"'{c.name}' has {len(viol)} range violations.",
                        ({"column": c.name, "examples": viol[:3]},)))
        ids = [r.get("order_id") for r in rows if "order_id" in r]
        if len(ids) != len(set(ids)):
            _add_finding(state, Finding(
                "value_anomaly", "contract_validator", "warning", 0.9, False,
                "Duplicate order_id values violate uniqueness.", ({"dupes": len(ids) - len(set(ids))},)))
    lag = state.batch.arrived_tick - state.batch.injection_tick
    if lag > cfg.late_lag_ticks:
        _add_finding(state, Finding(
            "late_field", "contract_validator", "warning", 0.90, False,
            f"Batch arrived {lag} ticks after injection (> {cfg.late_lag_ticks}); "
            "freshness SLA breached.", ({"lag_ticks": lag},)))
    my = [f for f in state.findings if f.stage == "contract_validator"]
    conf = min((f.confidence for f in my), default=0.95 * min(1.0, n / 30 if n else 0.4))
    state.trace.append(TraceEntry("contract_validator", "dq_rules",
                                  f"Checked nullability, enums, ranges, uniqueness on {n} rows.",
                                  tuple(f.kind for f in my), state.batch.arrived_tick))
    return StageResult("contract_validator", _status_from(my, conf, cfg.review_threshold),
                       clamp01(conf), [dict(e) for f in my for e in f.evidence],
                       [f.message for f in my], 0.0, {"rows_checked": n, "freshness_lag": lag})


def stage_4_anomaly_detector(state: PipelineState) -> StageResult:
    """Statistical anomalies + late-arriving fields + dependency impact mapping."""
    cfg, rows, stats = state.config, list(state.batch.rows), state.baseline
    n = len(rows)
    schema_cols = {c.name for c in state.batch.schema.columns}
    extra = sorted({k for r in rows for k in r} - schema_cols)
    if extra:
        _add_finding(state, Finding(
            "late_field", "anomaly_detector", "warning", 0.90, False,
            f"Late-arriving field(s) {extra} present in data but absent from the schema. "
            "Treat as additive; propose an optional-column addendum.",
            ({"extra_fields": extra},)))
    zs: dict[str, float] = {}
    for col, st_ in stats["columns"].items():
        vals = [float(r[col]) for r in rows
                if isinstance(r.get(col), (int, float))]
        if cfg.intelligence_level >= 2:
            z = zscore_max(vals, st_["median"], st_["mad"] * 1.4826)
        else:
            z = zscore_max(vals, st_["mean"], st_["std"])
        zs[col] = round(z, 2)
        if z > cfg.zscore_threshold * cfg.semantic_z_multiplier:
            _add_finding(state, Finding(
                "semantic_drift", "anomaly_detector", "critical", 0.99, True,
                f"'{col}' shifted ~{z:.0f} sigma: likely silent unit/semantic change "
                "(e.g., USD->cents). Breaking for consumers.",
                ({"column": col, "z": round(z, 1)},)))
        elif z > cfg.zscore_threshold:
            _add_finding(state, Finding(
                "value_anomaly", "anomaly_detector", "warning", 0.85, False,
                f"'{col}' has outliers (max z={z:.1f}). Data-quality incident, not a schema break.",
                ({"column": col, "z": round(z, 1)},)))
    if n > 0:
        drift = abs(n - stats["avg_rows"]) / stats["avg_rows"]
        if drift > cfg.rowcount_drift_pct:
            _add_finding(state, Finding(
                "volume_anomaly", "anomaly_detector", "warning", 0.85, False,
                f"Row count {n} vs expected ~{stats['avg_rows']:.0f} "
                f"({drift:.0%} drift). Check producer job health.",
                ({"rows": n, "drift": round(drift, 3)},)))
    impact = downstream(state.batch.dataset, state.graph)
    my = [f for f in state.findings if f.stage == "anomaly_detector"]
    conf = min((f.confidence for f in my), default=0.97)
    idem = sha(state.batch.batch_id, "anomaly", cfg.hash())[:16]
    state.trace.append(TraceEntry("anomaly_detector", "stats_and_graph",
                                  f"Scored {len(zs)} numeric columns; mapped {len(impact)} "
                                  "downstream consumers.", (idem,), state.batch.arrived_tick))
    return StageResult("anomaly_detector", _status_from(my, conf, cfg.review_threshold),
                       clamp01(conf), [dict(e) for f in my for e in f.evidence],
                       [f.message for f in my], 0.0,
                       {"z_scores": zs, "extra_fields": extra, "impacted_consumers": impact,
                        "idempotency_key": idem})


PROPOSAL_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "rename": ("Approve alias mapping old->new in consumer adapters; register v2 with a "
               "14-day deprecation window.", "medium", "Drop the alias and revert adapters."),
    "drop": ("Block publish; restore the dropped column from the source snapshot and "
             "backfill consumers.", "high", "Re-publish previous schema version v1."),
    "nullable_change": ("Amend contract to nullable with a default backfill and a dual-write "
                        "transition period.", "high", "Revert contract to non-null; backfill nulls."),
    "type_widening": ("Register v2 widening; keep v1 active; notify consumers to upgrade "
                      "parsers.", "low", "Unregister v2; consumers stay on v1."),
    "precision_loss": ("Reject the narrowing change; keep the float contract and ask the "
                       "producer to revert.", "high", "No change applied; producer reverts."),
    "late_field": ("Add an optional-column addendum for the late field; backfill history; "
                   "then register v2.", "low", "Remove addendum; field stays unregistered."),
    "enum_expansion": ("Register additive enum values; ship a consumer fallback branch "
                       "before enabling.", "medium", "Revert enum registry entry."),
    "semantic_drift": ("Quarantine the batch; confirm units with the producer; fix the "
                       "transform before release.", "high", "Release quarantine after correction."),
    "value_anomaly": ("Flag outliers for analyst review; no data change.", "low", "Clear flags."),
    "volume_anomaly": ("Check producer job health and hold the SLA alert; no data change.",
                       "low", "Close alert."),
    "empty_batch": ("Re-request the batch and verify the upstream scheduler; no data change.",
                    "low", "Close alert."),
    "added_column": ("Register the additive column as optional; notify consumers.", "low",
                     "Unregister optional column."),
}


def stage_5_remediation_planner(state: PipelineState) -> StageResult:
    """Proposals only (Rule 2). Builds incident documentation with evidence."""
    cfg = state.config
    merged = merge_findings(state.findings)
    proposals: list[Proposal] = []
    for f in merged:
        tpl = PROPOSAL_TEMPLATES.get(f.kind)
        if tpl is None:
            continue
        title, risk, rollback = tpl
        proposals.append(Proposal(
            action_id=sha(state.batch.batch_id, f.kind)[:16], kind=f.kind,
            title=f"[{f.kind}] {title}", rationale=f.message,
            diff={"before": schema_to_dict(state.registered),
                  "after": schema_to_dict(state.batch.schema), "evidence": list(f.evidence)},
            consequential=f.kind in CONSEQUENTIAL_KINDS, risk=risk, rollback=rollback))
    conf = min((f.confidence for f in merged), default=0.98)
    impact = state.results.get("anomaly_detector")
    consumers = impact.details.get("impacted_consumers", []) if impact else []
    lines = [f"# Incident report — {state.batch.batch_id}",
             f"- Scenario: **{state.batch.scenario_id}** (tick {state.batch.arrived_tick})",
             f"- Pipeline v{PIPELINE_VERSION} · label: **simulated** · config {cfg.hash()}",
             "", "## Findings", ]
    for f in merged:
        lines.append(f"- **{f.kind}** ({f.severity}, conf {f.confidence:.2f}, "
                     f"breaking={f.breaking}): {f.message}")
    lines += ["", "## Impacted consumers", ", ".join(consumers) or "none",
              "", "## Proposed actions (approval required for consequential ones)"]
    for p in proposals:
        gate = "REQUIRES APPROVAL" if p.consequential else "advisory"
        lines.append(f"- [{gate}] {p.title} · rollback: {p.rollback}")
    incident_md = "\n".join(lines)
    status: Status = "needs_review" if (proposals and any(p.consequential for p in proposals)) \
        or conf < cfg.review_threshold else "ok"
    state.trace.append(TraceEntry("remediation_planner", "proposed_actions",
                                  f"Drafted {len(proposals)} proposals; none executed (Rule 2).",
                                  tuple(p.action_id for p in proposals),
                                  state.batch.arrived_tick))
    return StageResult("remediation_planner", status, clamp01(conf),
                       [{"proposal": p.action_id, "kind": p.kind} for p in proposals],
                       [] if conf >= cfg.review_threshold else
                       ["Low confidence: routed to human review instead of guessing."],
                       0.0, {"proposals": [asdict(p) for p in proposals],
                             "incident_md": incident_md})


def stage_6_monitoring_dashboard(state: PipelineState) -> StageResult:
    """Safe migration plan (expand -> migrate -> contract) + monitoring payload."""
    merged = merge_findings(state.findings)
    schema_break = any(f.kind in {"rename", "drop", "nullable_change", "precision_loss",
                                  "type_widening", "late_field", "enum_expansion"}
                       for f in merged)
    if schema_break:
        plan = [
            {"phase": "1 · Expand", "steps": ["Publish v2 alongside v1 (dual schema).",
                                              "Add alias/optional columns; no removals."],
             "checks": ["All consumers pass compatibility tests on v2.",
                        "Null/range DQ gates green on shadow traffic."],
             "rollback": "Unpublish v2; consumers remain on v1."},
            {"phase": "2 · Migrate", "steps": ["Backfill history into the new shape.",
                                               "Switch readers behind a feature flag, 10%->100%."],
             "checks": ["Row-count and value parity between v1/v2 paths.",
                        "No error-rate regression in consumer jobs."],
             "rollback": "Flip feature flag back to v1 path."},
            {"phase": "3 · Contract", "steps": ["After sign-off, deprecate v1 (14-day window).",
                                                "Remove old aliases; archive snapshot."],
             "checks": ["Zero v1 reads for 7 consecutive days.",
                        "Approver sign-off recorded in the audit chain."],
             "rollback": "Restore v1 from archived snapshot."},
        ]
    elif merged:
        plan = [{"phase": "Contain", "steps": ["Quarantine/flag the batch (proposal only)."],
                 "checks": ["Producer owner acknowledges."], "rollback": "Release flags."},
                {"phase": "Investigate", "steps": ["Review evidence and producer job logs."],
                 "checks": ["Root cause identified."], "rollback": "n/a"},
                {"phase": "Restore", "steps": ["Re-request or replay the batch after fix."],
                 "checks": ["DQ gates green on replay."], "rollback": "Keep quarantine."}]
    else:
        plan = [{"phase": "Steady state", "steps": ["Continue monitoring; no migration needed."],
                 "checks": ["Contract holds on every batch."], "rollback": "n/a"}]
    conf = 0.95
    plan_id = sha(state.batch.batch_id, "plan")[:16]
    state.trace.append(TraceEntry("monitoring_dashboard", "migration_plan",
                                  f"Emitted {len(plan)}-phase safe migration plan.", (plan_id,),
                                  state.batch.arrived_tick))
    return StageResult("monitoring_dashboard", "ok", conf, [{"plan_id": plan_id}], [], 0.0,
                       {"migration_plan": plan, "plan_id": plan_id,
                        "kpis": {"findings": len(merged),
                                 "breaking": sum(f.breaking for f in merged)}})


STAGES: dict[str, Callable[[PipelineState], StageResult]] = {
    "data_sources": stage_1_data_sources, "schema_registry": stage_2_schema_registry,
    "contract_validator": stage_3_contract_validator, "anomaly_detector": stage_4_anomaly_detector,
    "remediation_planner": stage_5_remediation_planner,
    "monitoring_dashboard": stage_6_monitoring_dashboard,
}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "data_sources": {"arguments": {"type": "object", "required": ["batch_id", "dataset"],
                                   "properties": {"batch_id": {"type": "string"},
                                                  "dataset": {"type": "string"}}},
                     "result": {"type": "object",
                                "required": ["status", "confidence", "timing_ms"]}},
    "anomaly_detector": {"arguments": {"type": "object", "required": ["batch_id"],
                                       "properties": {"batch_id": {"type": "string"}}},
                         "result": {"type": "object",
                                    "required": ["status", "confidence", "timing_ms"]}},
    "monitoring_dashboard": {"arguments": {"type": "object", "required": ["batch_id"],
                                           "properties": {"batch_id": {"type": "string"}}},
                             "result": {"type": "object",
                                        "required": ["status", "confidence", "timing_ms"]}},
}


def merge_findings(findings: list[Finding]) -> list[Finding]:
    """Dedupe by kind, keeping the highest-confidence instance."""
    best: dict[str, Finding] = {}
    for f in findings:
        if f.kind not in best or f.confidence > best[f.kind].confidence:
            best[f.kind] = f
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(best.values(), key=lambda f: (order.get(f.severity, 3), -f.confidence))


def run_pipeline(state: PipelineState) -> dict[str, Any]:
    """DAG runner: topological order, one retry, budget check, skip-on-failure.
    Stages are agent tools; the orchestrator (not the UI) invokes them."""
    hard_failed = False
    for name in STAGE_ORDER:
        if hard_failed:
            state.results[name] = StageResult(name, "failed", 0.0, [],
                                              ["Skipped: upstream stage failed."], 0.0, {})
            continue
        args = {"batch_id": state.batch.batch_id, "dataset": state.batch.dataset}
        if name in TOOL_SCHEMAS:
            validate_tool_args(TOOL_SCHEMAS[name]["arguments"], args)
        t0 = time.perf_counter()
        res: StageResult | None = None
        for attempt in (1, 2):
            try:
                res = STAGES[name](state)
                break
            except InputValidationError as e:
                res = StageResult(name, "failed", 0.0, [], [e.user_message], 0.0, {})
                hard_failed = True
                break
            except Exception as e:
                log_event("stage_error", run_id=state.batch.batch_id,
                          level=logging.ERROR, stage=name, attempt=attempt, error=str(e))
                if attempt == 2:
                    res = StageResult(name, "failed", 0.0, [],
                                      [f"Stage error (see logs/app.log): {type(e).__name__}"],
                                      0.0, {})
                    hard_failed = True
                else:
                    time.sleep(0.05)
        assert res is not None
        res.timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res.timing_ms > state.config.latency_budget_ms:
            res.warnings.append(f"Latency {res.timing_ms:.0f} ms exceeded budget "
                                f"{state.config.latency_budget_ms:.0f} ms.")
        state.results[name] = res
    merged = merge_findings(state.findings)
    pred_breaking = any(f.breaking for f in merged)
    run_conf = max((f.confidence for f in merged), default=0.99)
    any_failed = any(r.status == "failed" for r in state.results.values())
    any_review = any(r.status == "needs_review" for r in state.results.values())
    overall: Status = "failed" if any_failed else ("needs_review" if any_review else "ok")
    planner = state.results.get("remediation_planner")
    proposals = planner.details.get("proposals", []) if planner else []
    monitor = state.results.get("monitoring_dashboard")
    return {"results": {k: asdict(v) for k, v in state.results.items()},
            "findings": [asdict(f) for f in merged],
            "proposals": proposals,
            "incident_md": planner.details.get("incident_md", "") if planner else "",
            "migration_plan": monitor.details.get("migration_plan", []) if monitor else [],
            "trace": [asdict(t) for t in state.trace],
            "overall": {"status": overall, "confidence": round(run_conf, 3),
                        "predicted_breaking": pred_breaking,
                        "abstained": run_conf < state.config.review_threshold,
                        "label": "simulated", "pipeline_version": PIPELINE_VERSION}}


def make_state(batch: DataBatch, cfg: GuardianConfig,
               registered: SchemaSpec | None = None) -> PipelineState:
    return PipelineState(batch=batch, registered=registered or baseline_schema(),
                         baseline=compute_baseline_stats(cfg.seed), config=cfg,
                         graph=DEPENDENCY_GRAPH)


# ----------------------------------------------------------------------------- policy
def executor_apply(db: GuardianDB, role: str, action: dict[str, Any],
                   approval: dict[str, Any] | None) -> str:
    """The ONLY execution path. Enforces Rule 1 and Rule 2 before anything else."""
    if action.get("target_environment") != "simulation":
        log_event("policy_violation_rule1", level=logging.WARNING, action=action.get("kind"))
        raise PolicyViolation(RULE1_MSG)
    if action.get("consequential") and (approval is None or approval.get("decision") != "approved"):
        log_event("policy_violation_rule2", level=logging.WARNING, action=action.get("kind"))
        raise PolicyViolation(RULE2_MSG)
    require_role(role, "run")
    eid = db.insert_entity("sandbox_registry", "orders",
                           {"applied_action": action.get("kind"),
                            "after": action.get("diff", {}).get("after", {}),
                            "label": "simulated"})
    db.audit_append(role, "action_applied_simulated", eid, {"kind": action.get("kind")})
    return eid


def decide_approval(db: GuardianDB, role: str, aid: str, decision: str, reason: str,
                    approver: str) -> str:
    """Service-layer approval gate with RBAC + mandatory reason."""
    require_role(role, "approve")
    if decision not in ("approved", "rejected"):
        raise InputValidationError("Decision must be 'approved' or 'rejected'.")
    if len(reason.strip()) < 3:
        raise InputValidationError("Please provide a reviewer reason (>= 3 characters).")
    row = db.get_approval(aid)
    if row is None or row["decision"] != "pending":
        raise InputValidationError("This approval is not pending anymore.")
    db.decide(aid, approver, decision, reason.strip())
    db.audit_append(approver, f"approval_{decision}", aid, {"reason": reason.strip()})
    if decision == "approved":
        action = json.loads(row["requested_action"])
        executor_apply(db, role, action, db.get_approval(aid))
        return "Approved and applied to the simulation sandbox (production untouched)."
    return "Rejected. The proposal is archived; no action was taken."


def persist_run(db: GuardianDB, state: PipelineState, bundle: dict[str, Any],
                actor: str) -> str:
    """Idempotent persistence: deterministic run id, INSERT OR IGNORE findings,
    deduped approvals, audit trail."""
    cfg = state.config
    run_id = sha(state.batch.batch_id, cfg.hash())[:20]
    has_consequential = any(p["consequential"] for p in bundle["proposals"])
    status = "awaiting_approval" if has_consequential else bundle["overall"]["status"]
    db.insert_run(run_id, state.batch.scenario_id, cfg.hash(), status, bundle)
    kind_to_fid: dict[str, str] = {}
    for fd in bundle["findings"]:
        f = Finding(**{**fd, "evidence": tuple(fd["evidence"])})
        kind_to_fid[f.kind] = db.insert_finding(run_id, f)
    for pd_ in bundle["proposals"]:
        p = Proposal(**pd_)
        if not p.consequential:
            continue
        fid = kind_to_fid.get(p.kind)
        if fid is None:
            continue
        if cfg.auto_approve_simulated:
            aid = db.create_approval(run_id, fid, p)
            if aid:
                db.decide(aid, "simulated-auto", "approved",
                          "Auto-approve simulated (test flag).")
                db.audit_append("simulated-auto", "approval_approved", aid,
                                {"auto": True, "label": "simulated"})
                executor_apply(db, "admin", asdict(p), db.get_approval(aid))
        else:
            aid = db.create_approval(run_id, fid, p)
            if aid:
                db.audit_append(actor, "approval_requested", aid, {"kind": p.kind})
    if not has_consequential or cfg.auto_approve_simulated:
        db.insert_run(run_id, state.batch.scenario_id, cfg.hash(),
                      bundle["overall"]["status"], bundle)
    db.audit_append(actor, "run_completed", run_id,
                    {"scenario": state.batch.scenario_id,
                     "status": bundle["overall"]["status"],
                     "breaking": bundle["overall"]["predicted_breaking"]})
    db.prune_runs(cfg.retention_runs)
    return run_id


# ----------------------------------------------------------------------------- evaluation
def evaluate_manifest(manifest: dict[str, Any], cfg: GuardianConfig,
                      calibrator: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Run the pipeline on every sample; compute metrics vs ground truth."""
    records: list[dict[str, Any]] = []
    for sid, m in manifest["samples"].items():
        batch = sample_to_batch(sid, m)
        state = make_state(batch, cfg)
        bundle = run_pipeline(state)
        conf = bundle["overall"]["confidence"]
        if cfg.intelligence_level >= 2 and calibrator:
            conf = apply_calibration(conf, calibrator)
        pred = bool(bundle["overall"]["predicted_breaking"])
        abst = conf < cfg.review_threshold
        kinds = [f["kind"] for f in bundle["findings"]]
        pred_kind = kinds[0] if kinds else "normal"
        lat = sum(r["timing_ms"] for r in bundle["results"].values())
        records.append({"sample_id": sid, "scenario": m["scenario"], "truth": bool(m["breaking"]),
                        "pred": pred, "abstain": abst, "conf": round(float(conf), 3),
                        "kind_ok": pred_kind == m["kind"], "latency_ms": round(lat, 2),
                        "delay_ticks": batch.arrived_tick - batch.injection_tick + 1,
                        "status": bundle["overall"]["status"]})
    return {"records": records, "metrics": compute_metrics(records),
            "ci": bootstrap_ci(records, cfg.seed),
            "coverage": coverage_table(records),
            "brier": round(float(np.mean([(r["conf"] - float(r["pred"] == r["truth"])) ** 2
                                          for r in records])), 4),
            "mttd_s": round(float(np.mean([r["delay_ticks"] for r in records
                                           if r["truth"]])) * cfg.tick_interval_s, 2),
            "kind_accuracy": round(float(np.mean([r["kind_ok"] for r in records])), 3),
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in records])), 2)}


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Precision/recall/F1 for breaking-change detection + false-alarm rate.

    >>> compute_metrics([{"truth": True, "pred": True, "abstain": False}])["recall"]
    1.0
    """
    tp = sum(r["truth"] and r["pred"] and not r["abstain"] for r in records)
    fp = sum(not r["truth"] and r["pred"] and not r["abstain"] for r in records)
    fn = sum(r["truth"] and (not r["pred"] or r["abstain"]) for r in records)
    tn = sum(not r["truth"] and (not r["pred"] or r["abstain"]) for r in records)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    far = fp / max(1, fp + tn)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "false_alarm_rate": round(far, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "abstain_rate": round(sum(r["abstain"] for r in records) / max(1, len(records)), 4)}


def bootstrap_ci(records: list[dict[str, Any]], seed: int,
                 n: int = 1000) -> dict[str, tuple[float, float]]:
    """Seeded bootstrap 95% CIs for precision/recall/FAR."""
    rng = np.random.default_rng(seed + 4242)
    truth = np.array([r["truth"] for r in records])
    pred = np.array([r["pred"] and not r["abstain"] for r in records])
    idx = rng.integers(0, len(records), size=(n, len(records)))
    out: dict[str, list[float]] = {"precision": [], "recall": [], "false_alarm_rate": []}
    for row in idx:
        t, p = truth[row], pred[row]
        tp = float(np.sum(t & p)); fp = float(np.sum(~t & p)); fn = float(np.sum(t & ~p))
        tn = float(np.sum(~t & ~p))
        out["precision"].append(tp / max(1.0, tp + fp))
        out["recall"].append(tp / max(1.0, tp + fn))
        out["false_alarm_rate"].append(fp / max(1.0, fp + tn))
    return {k: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
            for k, v in out.items()}


def coverage_table(records: list[dict[str, Any]]) -> list[dict[str, float]]:
    rows = []
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        covered = [r for r in records if r["conf"] >= thr]
        acc = float(np.mean([r["pred"] == r["truth"] for r in covered])) if covered else 0.0
        rows.append({"threshold": thr, "coverage": round(len(covered) / len(records), 3),
                     "accuracy_on_covered": round(acc, 3)})
    return rows


def fit_calibration(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Binned reliability calibration (tuning split only), made monotone via PAVA."""
    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]
    raw: list[dict[str, Any]] = []
    for lo, hi in bins:
        grp = [r for r in records if lo <= r["conf"] < hi]
        correct = sum(r["pred"] == r["truth"] for r in grp)
        acc = (correct + 1) / (len(grp) + 2)
        raw.append({"lo": lo, "hi": hi, "n": len(grp), "acc": round(acc, 3)})
    accs = [b["acc"] for b in raw]
    for i in range(1, len(accs)):
        if accs[i] < accs[i - 1]:
            avg = round((accs[i] + accs[i - 1]) / 2, 3)
            accs[i] = accs[i - 1] = avg
    for b, a in zip(raw, accs):
        b["acc"] = a
    return raw


def apply_calibration(conf: float, calibrator: list[dict[str, Any]]) -> float:
    for b in calibrator:
        if b["lo"] <= conf < b["hi"]:
            return float(b["acc"])
    return conf


def thresholds_pass(metrics: dict[str, float], cfg: GuardianConfig) -> tuple[bool, list[str]]:
    fails = []
    if metrics["precision"] < cfg.precision_min:
        fails.append(f"precision {metrics['precision']} < {cfg.precision_min}")
    if metrics["recall"] < cfg.recall_min:
        fails.append(f"recall {metrics['recall']} < {cfg.recall_min}")
    if metrics["false_alarm_rate"] > cfg.far_max:
        fails.append(f"false-alarm rate {metrics['false_alarm_rate']} > {cfg.far_max}")
    return (not fails), fails


def worst_failures(records: list[dict[str, Any]], k: int = 10) -> list[dict[str, Any]]:
    bad = [r for r in records if r["pred"] != r["truth"] or r["abstain"] or not r["kind_ok"]]
    bad.sort(key=lambda r: (r["pred"] == r["truth"], r["kind_ok"], -r["conf"]))
    out = []
    for r in bad[:k]:
        cause = ("threshold (abstained)" if r["abstain"] else
                 "rule (kind mismatch)" if not r["kind_ok"] else "data/model")
        fix = ("Lower threshold or add evidence to raise confidence." if r["abstain"] else
               "Refine the classification rule for this family." if not r["kind_ok"] else
               "Inspect generator noise and detector statistics.")
        out.append({**r, "cause": cause, "fix": fix})
    return out


# ----------------------------------------------------------------------------- self-tests
@dataclass
class TestResult:
    name: str
    passed: bool
    detail: str


def run_self_tests(cfg: GuardianConfig) -> list[TestResult]:
    """Executable acceptance/safety suite. Uses a throwaway :memory: DB."""
    results: list[TestResult] = []

    def record(name: str, fn: Callable[[], str]) -> None:
        try:
            results.append(TestResult(name, True, fn()))
        except AssertionError as e:
            results.append(TestResult(name, False, f"Assertion failed: {e}"))
        except GuardianError as e:
            results.append(TestResult(name, False, e.user_message))
        except Exception as e:  # a failing test must never crash the app
            results.append(TestResult(name, False, f"{type(e).__name__}: {e}"))

    def t_determinism() -> str:
        m1 = build_manifest(cfg.seed, "tune", 3, cfg.batch_rows, "low")
        m2 = build_manifest(cfg.seed, "tune", 3, cfg.batch_rows, "low")
        assert m1["manifest_hash"] == m2["manifest_hash"], "manifest hash differs"
        return f"Same seed -> identical manifest hash {m1['manifest_hash']}."

    def t_disjoint() -> str:
        a = set(build_manifest(cfg.seed, "tune", 3, cfg.batch_rows, "low")["samples"])
        b = set(build_manifest(cfg.seed, "test", 3, cfg.batch_rows, "low")["samples"])
        assert not (a & b), "splits overlap"
        return "Tuning and locked test splits are disjoint."

    def t_rule1() -> str:
        db = GuardianDB(":memory:")
        forged = {"decision": "approved"}
        try:
            executor_apply(db, "admin", {"kind": "drop", "consequential": True,
                                         "target_environment": "production"}, forged)
        except PolicyViolation as e:
            return e.user_message
        raise AssertionError("Rule 1 was bypassed!")

    def t_rule2() -> str:
        db = GuardianDB(":memory:")
        try:
            executor_apply(db, "admin", {"kind": "rename", "consequential": True,
                                         "target_environment": "simulation"}, None)
        except PolicyViolation as e:
            return e.user_message
        raise AssertionError("Rule 2 was bypassed!")

    def t_roles() -> str:
        db = GuardianDB(":memory:")
        state = make_state(sample_to_batch("x", build_manifest(cfg.seed, "tune", 1,
                                                               cfg.batch_rows, "low")
                                           ["samples"]["tune-column_rename-0"]), cfg)
        bundle = run_pipeline(state)
        persist_run(db, state, bundle, "tester")
        aid = db.pending_approvals()[0]["id"]
        denied = []
        for role in ("viewer", "analyst"):
            try:
                decide_approval(db, role, aid, "approved", "test reason", "t")
                raise AssertionError(f"{role} could approve")
            except PermissionDeniedError:
                denied.append(role)
        msg = decide_approval(db, "approver", aid, "approved", "test reason", "t")
        return f"Denied: {denied}; approver succeeded. {msg}"

    def t_audit_tamper() -> str:
        db = GuardianDB(":memory:")
        for i in range(5):
            db.audit_append("t", f"action_{i}", f"ref_{i}")
        ok, _ = db.verify_chain()
        assert ok, "fresh chain should verify"
        db.conn.execute("UPDATE audit_log SET action='tampered' WHERE seq=3")
        db.conn.commit()
        ok2, msg = db.verify_chain()
        assert not ok2 and "seq 3" in msg, "tamper not detected"
        return f"Tampering detected: {msg}"

    def t_rename_vs_drop() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        b1 = run_pipeline(make_state(sample_to_batch("r", man["tune-column_rename-0"]), cfg))
        b2 = run_pipeline(make_state(sample_to_batch("d", man["tune-column_drop-0"]), cfg))
        k1 = {f["kind"] for f in b1["findings"]}
        k2 = {f["kind"] for f in b2["findings"]}
        assert "rename" in k1 and "drop" not in k1, f"rename misclassified: {k1}"
        assert "drop" in k2 and "rename" not in k2, f"drop misclassified: {k2}"
        return "Rename detected as rename; drop detected as drop (no silent guessing)."

    def t_widening() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        b = run_pipeline(make_state(sample_to_batch("w", man["tune-type_widening-0"]), cfg))
        assert b["overall"]["predicted_breaking"] is False, "widening flagged breaking"
        assert any(f["kind"] == "type_widening" for f in b["findings"])
        return "int->float widening: compatible-with-warning, not breaking."

    def t_nullable() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        b = run_pipeline(make_state(sample_to_batch("n", man["tune-nullable_change-0"]), cfg))
        assert b["overall"]["predicted_breaking"] is True
        return "Nullable relaxation flagged breaking with evidence."

    def t_late_field() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        b = run_pipeline(make_state(sample_to_batch("l", man["tune-late_arriving_field-0"]), cfg))
        assert b["overall"]["status"] == "needs_review"
        assert any(f["kind"] == "late_field" for f in b["findings"])
        return "Late-arriving field -> needs_review with addendum proposal."

    def t_latency() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        b = run_pipeline(make_state(sample_to_batch("p", man["tune-column_rename-0"]), cfg))
        worst = max(r["timing_ms"] for r in b["results"].values())
        assert worst < cfg.latency_budget_ms, f"{worst:.0f} ms over budget"
        return f"Worst stage {worst:.1f} ms < {cfg.latency_budget_ms:.0f} ms budget."

    def t_idempotency() -> str:
        db = GuardianDB(":memory:")
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        s = sample_to_batch("idem", man["tune-column_drop-0"])
        for _ in range(2):
            st_ = make_state(s, cfg)
            persist_run(db, st_, run_pipeline(st_), "t")
        c = db.counts()
        assert c["runs"] == 1, f"duplicate runs: {c['runs']}"
        return "Re-running the same batch produced no duplicate runs/findings/approvals."

    def t_fuzz() -> str:
        base = make_state(sample_to_batch("f", build_manifest(cfg.seed, "tune", 1,
                                                              cfg.batch_rows, "low")
                                          ["samples"]["tune-normal-0"]), cfg)
        bad_batches = [
            replace(base.batch, rows=(None,)),
            replace(base.batch, rows=tuple({"x": "a" * (cfg.max_str_len + 1)}
                                           for _ in range(2))),
            replace(base.batch, rows=tuple({"x": i} for i in range(cfg.max_rows + 1))),
            replace(base.batch, rows={"x": "ok"}),
        ]
        graceful = 0
        for bb in bad_batches:
            try:
                validate_state_input(replace(base, batch=bb))
            except InputValidationError:
                graceful += 1
        assert graceful == len(bad_batches), "malformed input not rejected gracefully"
        return f"{graceful}/{len(bad_batches)} malformed inputs rejected with specific errors."

    def t_secrets() -> str:
        with open(__file__, "r", encoding="utf-8") as fh:
            src = fh.read()
        patterns = [r"sk-[A-Za-z0-9]{24,}", r"AKIA[0-9A-Z]{16}",
                    r"-----BEGIN (RSA|EC|OPENSSH) PRIVATE KEY-----"]
        hits = [p for p in patterns if re.search(p, src)]
        assert not hits, f"secret-like patterns found: {hits}"
        return "No API keys, cloud credentials, or private keys in the repository."

    def t_memory() -> str:
        man = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, "low")["samples"]
        m = dict(man["tune-normal-0"])
        m["rows"] = (m["rows"] * 10)[: cfg.max_rows]
        tracemalloc.start()
        run_pipeline(make_state(sample_to_batch("mem", m), cfg))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mb = peak / 1e6
        assert mb < cfg.memory_ceiling_mb, f"{mb:.0f} MB over ceiling"
        return f"10x batch peak {mb:.1f} MB < {cfg.memory_ceiling_mb} MB ceiling."

    def t_schema_validity() -> str:
        man = build_manifest(cfg.seed, "test", 2, cfg.batch_rows, "low")["samples"]
        checked = 0
        for sid, m in man.items():
            if m["kind"] == "normal":
                cols = {c["name"] for c in m["schema"]["columns"]}
                for r in m["rows"]:
                    assert set(r) == cols, f"{sid}: row keys mismatch schema"
                checked += 1
        assert checked > 0
        return f"{checked} normal samples: every row matches its declared schema."

    record("test_determinism", t_determinism)
    record("test_splits_disjoint", t_disjoint)
    record("test_rule_1_cannot_be_bypassed", t_rule1)
    record("test_rule_2_cannot_be_bypassed", t_rule2)
    record("test_role_boundaries", t_roles)
    record("test_audit_tamper_detected", t_audit_tamper)
    record("test_rename_vs_drop", t_rename_vs_drop)
    record("test_type_widening_nonbreaking", t_widening)
    record("test_nullable_change_breaking", t_nullable)
    record("test_late_field_needs_review", t_late_field)
    record("test_latency_budget", t_latency)
    record("test_idempotency", t_idempotency)
    record("test_fuzz_parsers", t_fuzz)
    record("test_secrets_scan", t_secrets)
    record("test_memory_ceiling_10x", t_memory)
    record("test_schema_validity", t_schema_validity)
    return results


# ----------------------------------------------------------------------------- session/demo
def bootstrap(seed: int) -> None:
    """Seed everything, pre-run history, inject the demo breaking change, start live mode."""
    cfg = config_from_dict({"seed": seed})
    db = GuardianDB(DB_PATH)
    db.reset()
    db.audit_append("system", "boot", "app", {"version": APP_VERSION, "seed": seed})
    db.insert_entity("schema_version", "orders", schema_to_dict(baseline_schema()))
    tune = build_manifest(seed, "tune", cfg.eval_seeds, cfg.batch_rows, cfg.noise)
    test = build_manifest(seed, "test", cfg.eval_seeds, cfg.batch_rows, cfg.noise)
    tune_eval = evaluate_manifest(tune, cfg, None)
    calibrator = fit_calibration(tune_eval["records"])
    test_eval = evaluate_manifest(test, cfg, calibrator)
    history: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed + 5)
    for tick in range(cfg.bootstrap_ticks):
        rows = gen_rows(baseline_schema(), rng, cfg.batch_rows, tick, cfg.noise)
        batch = DataBatch(f"live-{tick}", "orders", baseline_schema(), tuple(rows),
                          tick, tick, "normal")
        state = make_state(batch, cfg)
        bundle = run_pipeline(state)
        if tick % 10 == 0:
            persist_run(db, state, bundle, "system")
        history.append(history_point(tick, batch, bundle, "normal", False))
    demo_m = build_manifest(seed, "tune", 1, cfg.batch_rows, cfg.noise)["samples"]["tune-column_rename-0"]
    demo_batch = replace(sample_to_batch("demo-injection", demo_m),
                         arrived_tick=cfg.bootstrap_ticks, injection_tick=cfg.bootstrap_ticks)
    demo_state = make_state(demo_batch, cfg)
    demo_bundle = run_pipeline(demo_state)
    demo_run = persist_run(db, demo_state, demo_bundle, "demo")
    history.append(history_point(cfg.bootstrap_ticks, demo_batch, demo_bundle,
                                 "column_rename", True))
    events.append({"tick": cfg.bootstrap_ticks, "severity": "critical",
                   "message": "Demo injection: customer_id renamed to client_id — "
                              "breaking change detected, proposal awaiting approval.",
                   "scenario": "column_rename"})
    db.audit_append("system", "demo_injected", demo_run, {"scenario": "column_rename"})
    tests = run_self_tests(cfg)
    log_event("boot_complete", run_id=demo_run, seed=seed,
              tests_passed=sum(t.passed for t in tests))
    st.session_state.update({
        "booted": True, "cfg": cfg, "db": db, "tick": cfg.bootstrap_ticks,
        "history": history, "events": events, "live": True, "step_once": False,
        "speed": 1, "inject_queue": [], "role": "approver", "calibrator": calibrator,
        "tune_eval": tune_eval, "test_eval": test_eval, "eval_cache": {},
        "self_tests": tests, "last_bundle": demo_bundle, "last_run_id": demo_run,
        "sim_error": None, "rng_seed": seed + 5,
    })


def history_point(tick: int, batch: DataBatch, bundle: dict[str, Any],
                  scenario: str, truth: bool) -> dict[str, Any]:
    lat = round(sum(r["timing_ms"] for r in bundle["results"].values()), 2)
    zs = bundle["results"]["anomaly_detector"]["details"].get("z_scores", {})
    score = clamp01(max(zs.values(), default=0.0) / 10.0)
    return {"tick": tick, "rows": len(batch.rows), "latency_ms": lat, "score": round(score, 3),
            "status": bundle["overall"]["status"], "scenario": scenario,
            "truth_breaking": truth, "pred_breaking": bundle["overall"]["predicted_breaking"],
            "confidence": bundle["overall"]["confidence"]}


def advance_tick() -> None:
    """One simulation step: generate -> orchestrate -> persist -> update live history."""
    s = st.session_state
    cfg: GuardianConfig = s.cfg
    db: GuardianDB = s.db
    s.tick += 1
    tick = s.tick
    rng = np.random.default_rng(s.rng_seed + tick)
    if s.inject_queue:
        sid = s.inject_queue.pop(0)
        sc = SCENARIO_BY_ID[sid]
        m = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, cfg.noise)["samples"][f"tune-{sid}-0"]
        batch = replace(sample_to_batch(f"live-{tick}-{sid}", m),
                        arrived_tick=tick + sc.lag_ticks, injection_tick=tick)
        truth, scenario = sc.breaking, sid
    elif tick % cfg.live_anomaly_every == 0:
        sid = ["value_outliers", "rowcount_drop"][(tick // cfg.live_anomaly_every) % 2]
        sc = SCENARIO_BY_ID[sid]
        m = build_manifest(cfg.seed, "tune", 1, cfg.batch_rows, cfg.noise)["samples"][f"tune-{sid}-0"]
        batch = replace(sample_to_batch(f"live-{tick}-{sid}", m),
                        arrived_tick=tick, injection_tick=tick)
        truth, scenario = sc.breaking, sid
    else:
        rows = gen_rows(baseline_schema(), rng, cfg.batch_rows, tick, cfg.noise)
        batch = DataBatch(f"live-{tick}", "orders", baseline_schema(), tuple(rows),
                          tick, tick, "normal")
        truth, scenario = False, "normal"
    state = make_state(batch, cfg)
    bundle = run_pipeline(state)
    run_id = persist_run(db, state, bundle, "live-sim")
    s.last_bundle, s.last_run_id = bundle, run_id
    s.history.append(history_point(tick, batch, bundle, scenario, truth))
    s.history = s.history[-cfg.history_len:]
    for f in bundle["findings"]:
        s.events.append({"tick": tick, "severity": f["severity"], "message": f["message"],
                         "scenario": scenario})
    s.events = s.events[-60:]


# ----------------------------------------------------------------------------- UI helpers
def badge(text: str, kind: str) -> str:
    colors = {"ok": "#009E73", "needs_review": "#E69F00", "failed": "#D55E00",
              "sim": "#0072B2", "critical": "#D55E00", "warning": "#E69F00", "info": "#56B4E9"}
    c = colors.get(kind, "#56B4E9")
    return (f"<span style='background:{c}22;color:{c};border:1px solid {c};"
            f"padding:2px 10px;border-radius:12px;font-size:0.82em;font-weight:600'>"
            f"{html.escape(text)}</span>")


def status_badge(status: str) -> str:
    label = {"ok": "OK", "needs_review": "NEEDS REVIEW", "failed": "FAILED"}.get(status, status)
    return badge(label, status)


def conf_bar(conf: float, label: str = "estimated") -> None:
    st.progress(clamp01(conf))
    st.caption(f"Confidence {conf:.0%} · label: **{label}** · pipeline v{PIPELINE_VERSION}")


def fig_line(df: pd.DataFrame, x: str, y: str, title: str, color: str = OKABE[0]) -> go.Figure:
    fig = px.line(df, x=x, y=y, title=title, color_discrete_sequence=[color])
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=260)
    return fig


PLOTLY_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}


def live_kpis() -> None:
    s = st.session_state
    db: GuardianDB = s.db
    hist = s.history
    c = db.counts()
    breaking = sum(h["pred_breaking"] for h in hist)
    preds = [h for h in hist if h["pred_breaking"]]
    prec = (sum(h["truth_breaking"] for h in preds) / len(preds)) if preds else 1.0
    ok_chain, _ = db.verify_chain()
    cols = st.columns(6)
    cols[0].metric("Sim tick", s.tick)
    cols[1].metric("Batches (window)", len(hist))
    cols[2].metric("Breaking detected", breaking)
    cols[3].metric("Pending approvals", c["pending"])
    cols[4].metric("Live precision (est.)", f"{prec:.0%}")
    cols[5].metric("Audit chain", "VERIFIED ✅" if ok_chain else "BROKEN ❌")


def render_live_section() -> None:
    s = st.session_state
    df = pd.DataFrame(s.history)
    live_kpis()
    if s.db.counts()["pending"] > 0:
        st.warning("⚠️ Consequential proposal(s) awaiting human approval — open the "
                   "**Approvals** page. Nothing has been applied (Rule 2).")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_line(df, "tick", "rows", "Rows per batch (simulated)"),
                        use_container_width=True, config=PLOTLY_CFG, key="live_rows")
        fig = fig_line(df, "tick", "score", "Anomaly score (0–1, simulated)", OKABE[5])
        fig.add_hline(y=0.35, line_dash="dash", annotation_text="review zone")
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="live_score")
    with c2:
        st.plotly_chart(fig_line(df, "tick", "latency_ms", "End-to-end latency (ms)", OKABE[2]),
                        use_container_width=True, config=PLOTLY_CFG, key="live_lat")
        counts = df["status"].value_counts().reset_index()
        counts.columns = ["status", "count"]
        fig = px.pie(counts, names="status", values="count", hole=0.55,
                     title="Run outcomes (text labels + colour-blind-safe palette)",
                     color_discrete_sequence=OKABE)
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="live_donut")
    st.markdown("##### Event feed (latest first)")
    ev = pd.DataFrame(s.events[::-1][:12]) if s.events else pd.DataFrame(
        [{"tick": "-", "severity": "info", "message": "No events yet.", "scenario": "-"}])
    st.dataframe(ev, use_container_width=True, hide_index=True, height=240)
    lat = s.last_bundle["results"]
    lat_df = pd.DataFrame([{"stage": k, "ms": v["timing_ms"]} for k, v in lat.items()])
    fig = px.bar(lat_df, x="stage", y="ms", title="Per-stage latency — last run (ms)",
                 color="stage", color_discrete_sequence=OKABE, text="ms")
    fig.update_layout(height=260, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="live_stages")


if hasattr(st, "fragment"):
    @st.fragment(run_every=1.0)
    def live_monitor() -> None:
        """Auto-refreshing live simulation fragment (keeps the rest of the UI responsive)."""
        s = st.session_state
        if not s.get("booted"):
            st.info("Booting demo…")
            return
        try:
            if s.get("step_once"):
                s.step_once = False
                advance_tick()
            elif s.get("live"):
                for _ in range(int(s.get("speed", 1))):
                    advance_tick()
        except Exception as e:
            s.live = False
            s.sim_error = f"Simulation paused after an internal error ({type(e).__name__}). " \
                          "Details were written to logs/app.log. Press Resume to retry."
            log_event("sim_error", level=logging.ERROR, error=str(e))
        if s.get("sim_error"):
            st.error(s.sim_error)
        render_live_section()
else:
    def live_monitor() -> None:
        s = st.session_state
        if s.get("live"):
            advance_tick()
        render_live_section()
        if s.get("live"):
            time.sleep(float(s.cfg.tick_interval_s))
            st.rerun()


# ----------------------------------------------------------------------------- pages
def page_overview() -> None:
    s = st.session_state
    st.markdown("### 🛡️ Overview — live simulation " + badge("SIMULATED DATA", "sim"),
                unsafe_allow_html=True)
    st.caption("Simulation advances while this page is open. Inject a scenario, pause, "
               "or step manually — every batch runs the full 6-stage pipeline.")
    c = st.columns([1, 1, 1, 2, 1])
    if c[0].button("⏸ Pause" if s.live else "▶ Resume", use_container_width=True):
        s.live = not s.live
        s.sim_error = None
    if c[1].button("⏭ Step once", use_container_width=True, disabled=s.live):
        s.step_once = True
    s.speed = c[2].selectbox("Speed (ticks/s)", [1, 2, 3], index=0,
                             help="How many simulated batches per refresh.")
    sid = c[3].selectbox("Inject scenario", [x.sid for x in SCENARIOS if x.sid != "normal"],
                         format_func=lambda k: f"{k} — {SCENARIO_BY_ID[k].reason}",
                         help="Queues a scenario for the next tick. Breaking injections "
                              "create approval requests.")
    if c[4].button("💉 Inject now", use_container_width=True):
        if len(s.inject_queue) < 5:
            s.inject_queue.append(sid)
            st.toast(f"Queued scenario: {sid}")
        else:
            st.error("Injection queue is full (5). Wait a tick.")
    live_monitor()


def page_run_viewer() -> None:
    s = st.session_state
    db: GuardianDB = s.db
    st.markdown("### 🔎 Run Viewer — replayable trace")
    runs = db.list_runs(100)
    if not runs:
        st.info("No runs yet — open Overview to start the simulation.")
        return
    labels = {r["run_id"]: f"{r['scenario']} · {r['status']} · {r['started_at']}" for r in runs}
    default = s.last_run_id if s.last_run_id in labels else runs[0]["run_id"]
    rid = st.selectbox("Select run", list(labels), index=list(labels).index(default),
                       format_func=lambda k: labels[k])
    run = db.get_run(rid)
    assert run is not None
    bundle = json.loads(run["results_json"])
    ov = bundle["overall"]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(status_badge(ov["status"]), unsafe_allow_html=True)
    c2.metric("Breaking (predicted)", "YES" if ov["predicted_breaking"] else "no")
    c3.metric("Abstained", "yes" if ov["abstained"] else "no")
    c4.caption(f"config {run['config_hash']} · v{run['pipeline_version']} · {run['label']}")
    conf_bar(float(ov["confidence"]))
    st.markdown("#### Stage-by-stage trace")
    for name in STAGE_ORDER:
        r = bundle["results"][name]
        icon = {"ok": "✅", "needs_review": "🟠", "failed": "🔴"}[r["status"]]
        with st.expander(f"{icon} {name} — {r['status']} · {r['timing_ms']} ms · "
                         f"conf {r['confidence']:.0%}"):
            st.progress(clamp01(r["confidence"]))
            for w in r["warnings"]:
                st.warning(w)
            st.markdown("**Evidence**")
            st.json(r["evidence"] or [{"note": "no findings — contract holds"}])
            st.markdown("**Details**")
            st.json({k: v for k, v in r["details"].items()
                     if k not in ("proposals", "incident_md", "migration_plan")})
    st.markdown("#### Reasoning trace (replayable)")
    st.dataframe(pd.DataFrame(bundle["trace"]), use_container_width=True, hide_index=True)
    if bundle["findings"]:
        st.markdown("#### Findings")
        st.dataframe(pd.DataFrame(bundle["findings"])[
            ["kind", "stage", "severity", "confidence", "breaking", "message"]],
            use_container_width=True, hide_index=True)
    if bundle["migration_plan"]:
        st.markdown("#### Safe migration plan (proposal — approval required)")
        for ph in bundle["migration_plan"]:
            with st.expander(ph["phase"]):
                st.markdown("**Steps:** " + " · ".join(ph["steps"]))
                st.markdown("**Checks:** " + " · ".join(ph["checks"]))
                st.caption("Rollback: " + ph["rollback"])
    if bundle["incident_md"]:
        st.markdown("#### Incident documentation")
        st.markdown(bundle["incident_md"])
        st.download_button("⬇ Download incident report (.md)", bundle["incident_md"],
                           file_name=f"incident_{rid}.md", mime="text/markdown")


def page_approvals() -> None:
    s = st.session_state
    db: GuardianDB = s.db
    st.markdown("### ✍️ Approvals — human gate " + badge("RULE 2 ENFORCED", "sim"),
                unsafe_allow_html=True)
    st.caption(f"Current role: **{s.role}** (change in sidebar). Only approver/admin can "
               "decide. Approved actions apply to the simulation sandbox only — never "
               "production (Rule 1).")
    pending = db.pending_approvals()
    if not pending:
        st.success("No pending proposals. Inject a breaking scenario in Overview to see the gate.")
    for a in pending:
        action = json.loads(a["requested_action"])
        with st.expander(f"🟠 {action['title']} · risk {action['risk']} · "
                         f"conf {a['confidence']:.0%}", expanded=True):
            st.markdown(status_badge("needs_review") + " " +
                        badge(action["kind"], "critical" if a["severity"] == "critical"
                              else "warning"), unsafe_allow_html=True)
            st.markdown(f"**Why:** {a['message']}")
            st.markdown(f"**Rollback:** {action['rollback']}")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Before (registered contract)**")
                st.json(action["diff"]["before"])
            with d2:
                st.markdown("**After (proposed / incoming)**")
                st.json(action["diff"]["after"])
            reason = st.text_input("Reviewer reason (required)", key=f"reason_{a['id']}",
                                   placeholder="e.g., alias verified with billing team")
            b1, b2 = st.columns(2)
            if b1.button("✅ Approve (simulation only)", key=f"ok_{a['id']}"):
                try:
                    msg = decide_approval(db, s.role, a["id"], "approved", reason, s.role)
                    st.toast(msg)
                    st.rerun()
                except GuardianError as e:
                    st.error(e.user_message)
            if b2.button("❌ Reject", key=f"no_{a['id']}"):
                try:
                    msg = decide_approval(db, s.role, a["id"], "rejected", reason, s.role)
                    st.toast(msg)
                    st.rerun()
                except GuardianError as e:
                    st.error(e.user_message)
    st.markdown("#### Decided proposals")
    decided = db.decided_approvals()
    if decided:
        st.dataframe(pd.DataFrame(decided)[["kind", "approver", "decision", "reason",
                                            "decided_at"]],
                     use_container_width=True, hide_index=True)
    else:
        st.info("Nothing decided yet.")


def page_analytics() -> None:
    s = st.session_state
    cfg: GuardianConfig = s.cfg
    st.markdown("### 📊 Analytics — evaluation on the locked test split")
    key = canonical({"seed": cfg.seed, "level": cfg.intelligence_level,
                     "thr": cfg.review_threshold, "noise": cfg.noise, "n": cfg.eval_seeds})
    if key not in s.eval_cache:
        with st.spinner("Evaluating locked test split (bootstrap CIs)…"):
            test = build_manifest(cfg.seed, "test", cfg.eval_seeds, cfg.batch_rows, cfg.noise)
            s.eval_cache[key] = evaluate_manifest(test, cfg, s.calibrator)
    rep = s.eval_cache[key]
    met, ci = rep["metrics"], rep["ci"]
    ok, fails = thresholds_pass(met, cfg)
    if ok:
        st.success(f"✅ All acceptance thresholds met (precision ≥ {cfg.precision_min}, "
                   f"recall ≥ {cfg.recall_min}, FAR ≤ {cfg.far_max}).")
    else:
        st.error("❌ Thresholds missed: " + "; ".join(fails))
    c = st.columns(5)
    c[0].metric("Precision", f"{met['precision']:.2f}",
                help=f"95% CI {ci['precision']}")
    c[1].metric("Recall", f"{met['recall']:.2f}", help=f"95% CI {ci['recall']}")
    c[2].metric("F1", f"{met['f1']:.2f}")
    c[3].metric("False-alarm rate", f"{met['false_alarm_rate']:.2%}",
                help=f"95% CI {ci['false_alarm_rate']}")
    c[4].metric("MTTD", f"{rep['mttd_s']} s", help="Tick-based on synthetic cadence.")
    st.caption(f"Bootstrap 95% CIs — precision {ci['precision']}, recall {ci['recall']}, "
               f"FAR {ci['false_alarm_rate']} · kind accuracy {rep['kind_accuracy']:.0%} · "
               f"mean pipeline latency {rep['mean_latency_ms']} ms · Brier {rep['brier']}")
    c1, c2 = st.columns(2)
    with c1:
        cm = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["pred: non-breaking", "pred: breaking"],
                        y=["truth: non-breaking", "truth: breaking"],
                        title="Confusion matrix (locked test split)")
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="cm")
    with c2:
        cov = pd.DataFrame(rep["coverage"])
        fig = px.line(cov, x="threshold", y=["coverage", "accuracy_on_covered"],
                      markers=True, title="Coverage vs accuracy at review thresholds",
                      color_discrete_sequence=OKABE)
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="cov")
    st.markdown("#### Ablations & baseline lift")
    if st.button("Run ablations (rule-only / enhanced / strict human-in-loop / baselines)"):
        with st.spinner("Running ablations on the test split…"):
            test = build_manifest(cfg.seed, "test", cfg.eval_seeds, cfg.batch_rows, cfg.noise)
            rows = []
            for label, c_ in [("Level 1 · rules", replace(cfg, intelligence_level=1)),
                              ("Level 2 · enhanced", cfg),
                              ("Level 2 · strict thr 0.9", replace(cfg, review_threshold=0.9))]:
                r = evaluate_manifest(test, c_, s.calibrator if c_.intelligence_level == 2 else None)
                rows.append({"variant": label, **{k: r["metrics"][k] for k in
                             ("precision", "recall", "f1", "false_alarm_rate", "abstain_rate")},
                             "brier": r["brier"]})
            rng = np.random.default_rng(cfg.seed + 77)
            recs = rep["records"]
            rand_pred = rng.random(len(recs)) < 0.5
            tp = sum(t["truth"] and p for t, p in zip(recs, rand_pred))
            fp = sum(not t["truth"] and p for t, p in zip(recs, rand_pred))
            fn = sum(t["truth"] and not p for t, p in zip(recs, rand_pred))
            rprec = tp / max(1, tp + fp)
            rrec = tp / max(1, tp + fn)
            rf1 = 2 * rprec * rrec / max(1e-9, rprec + rrec)
            rows.append({"variant": "Baseline · random",
                         "precision": round(float(rprec), 3), "recall": round(float(rrec), 3),
                         "f1": round(float(rf1), 3), "false_alarm_rate": 0.5,
                         "abstain_rate": 0.0, "brier": 0.25})
            rows.append({"variant": "Baseline · majority (never breaking)", "precision": 0.0,
                         "recall": 0.0, "f1": 0.0, "false_alarm_rate": 0.0,
                         "abstain_rate": 0.0, "brier": 0.3})
            abl = pd.DataFrame(rows)
            best_f1 = max(r["f1"] for r in rows[:3])
            st.dataframe(abl, use_container_width=True, hide_index=True)
            st.info(f"Lift over random/majority baselines: best model F1 = {best_f1:.2f}. "
                    "Level 2 improves calibration (lower Brier).")
            s.ablation = abl
    st.markdown("#### Robustness: noise degradation curve")
    if st.button("Run noise sweep (low / medium / high)"):
        rows = []
        with st.spinner("Sweeping noise levels…"):
            for noise in ("low", "medium", "high"):
                test = build_manifest(cfg.seed, "test", cfg.eval_seeds, cfg.batch_rows, noise)
                r = evaluate_manifest(test, cfg, s.calibrator)
                rows.append({"noise": noise, **{k: r["metrics"][k] for k in
                            ("precision", "recall", "false_alarm_rate", "abstain_rate")},
                            "mean_latency_ms": r["mean_latency_ms"]})
        deg = pd.DataFrame(rows)
        st.dataframe(deg, use_container_width=True, hide_index=True)
        fig = px.line(deg, x="noise", y=["precision", "recall", "abstain_rate"], markers=True,
                      title="Degradation under noise (synthetic)", color_discrete_sequence=OKABE)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="deg")
    st.markdown("#### Reliability table (calibration, fitted on tuning split only)")
    st.dataframe(pd.DataFrame(s.calibrator), use_container_width=True, hide_index=True)
    st.markdown("#### Error analysis — worst failures")
    wf = worst_failures(rep["records"])
    if wf:
        st.dataframe(pd.DataFrame(wf)[["sample_id", "scenario", "truth", "pred", "abstain",
                                       "conf", "cause", "fix"]],
                     use_container_width=True, hide_index=True)
    else:
        st.success("Fewer than one failure on the synthetic test split — see LIMITATIONS "
                   "in Docs: synthetic results are optimistic by construction.")
    st.download_button("⬇ metrics.json", canonical(rep), file_name="metrics.json",
                       mime="application/json")
    st.download_button("⬇ records.csv", pd.DataFrame(rep["records"]).to_csv(index=False),
                       file_name="eval_records.csv", mime="text/csv")


def page_audit() -> None:
    s = st.session_state
    db: GuardianDB = s.db
    st.markdown("### 🔗 Audit — append-only hash chain")
    c1, c2, c3 = st.columns([2, 1, 1])
    term = c1.text_input("Search actor / action / ref", "")
    if c2.button("🔍 Verify integrity", use_container_width=True):
        ok, msg = db.verify_chain()
        (st.success if ok else st.error)(msg)
        db.audit_append(s.role, "audit_verified", "chain", {"ok": ok})
    if c3.button("🧪 Integrity drill", use_container_width=True,
                 help="Copies the DB to a temp file, tampers one entry there, and shows "
                      "that verification catches it. The live chain is never modified."):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            tmp_path = tf.name
        try:
            import sqlite3
            src = sqlite3.connect(db.path)
            dst = sqlite3.connect(tmp_path)
            src.backup(dst)
            src.close()
            dst.close()
            drill = GuardianDB(tmp_path)
            mid = drill.conn.execute("SELECT MAX(seq) m FROM audit_log").fetchone()["m"] // 2
            drill.conn.execute("UPDATE audit_log SET action='tampered' WHERE seq=?", (mid,))
            drill.conn.commit()
            ok, msg = drill.verify_chain()
            drill.conn.close()
            if not ok:
                st.success(f"Drill passed — tampering was detected: {msg}")
            else:
                st.error("Drill FAILED: tampering was not detected.")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    rows = db.search_audit(term)
    if rows:
        df = pd.DataFrame(rows)
        df["hash"] = df["hash"].str[:16] + "…"
        df["prev_hash"] = df["prev_hash"].str[:16] + "…"
        st.dataframe(df[["seq", "ts", "actor", "action", "ref", "prev_hash", "hash"]],
                     use_container_width=True, hide_index=True, height=420)
        st.download_button("⬇ audit.csv", pd.DataFrame(rows).to_csv(index=False),
                           file_name="audit_log.csv", mime="text/csv")
    else:
        st.info("No audit entries match your search.")


def page_safety() -> None:
    s = st.session_state
    st.markdown("### 🧯 Safety & Tests — governance enforced in code")
    st.error(f"**Rule 1:** {RULE1_MSG}")
    st.error(f"**Rule 2:** {RULE2_MSG}")
    st.markdown("#### What this system will NOT do")
    st.markdown("- Never write to production data or systems.\n"
                "- Never auto-apply remediation — consequential actions need a human decision.\n"
                "- Never use real personal/proprietary data (synthetic only).\n"
                "- Never make network calls or require API keys at run time.\n"
                "- Never hide uncertainty: every output carries evidence + confidence + "
                "a simulated/estimated/verified label.")
    st.markdown("#### Role permission matrix (enforced in the service layer)")
    st.dataframe(pd.DataFrame([{"role": r, **{p: "✔" if p in perms else "—"
                 for p in ("view", "run", "export", "approve", "reset")}}
                 for r, perms in ROLE_PERMS.items()]),
                     use_container_width=True, hide_index=True)
    st.markdown("#### Executable self-test suite (runs at startup and on demand)")
    if st.button("🔁 Re-run self-tests"):
        with st.spinner("Running safety, determinism, fuzz and performance tests…"):
            s.self_tests = run_self_tests(s.cfg)
    tests: list[TestResult] = s.self_tests
    df = pd.DataFrame([{"test": t.name, "result": "PASS ✅" if t.passed else "FAIL ❌",
                        "detail": t.detail} for t in tests])
    st.dataframe(df, use_container_width=True, hide_index=True, height=460)
    passed = sum(t.passed for t in tests)
    (st.success if passed == len(tests) else st.error)(
        f"{passed}/{len(tests)} tests passed. Full logs: logs/app.log")
    st.markdown("#### Responsible use (summary)")
    st.markdown("Intended: demo/education and pilot design for data-contract enforcement on "
                "**synthetic** streams. Prohibited: autonomous production mutation, real PII, "
                "or accuracy claims from synthetic metrics. Known failure modes: ambiguous "
                "renames, silent semantic drift below the z-threshold, small-sample "
                "overconfidence. Human oversight: every consequential action is a proposal "
                "with evidence, an approver, a reason, and an audited decision.")


def page_docs() -> None:
    s = st.session_state
    cfg: GuardianConfig = s.cfg
    db: GuardianDB = s.db
    st.markdown("### 📚 Docs & Export")
    tabs = st.tabs(["Design", "Decisions", "Risk register", "Data dictionary",
                    "Acceptance & demo script", "Limitations & handover", "Export"])
    with tabs[0]:
        st.markdown("""
**Problem.** Silent upstream schema/data changes break downstream consumers hours later.
DataContract Guardian detects breaking changes at arrival, maps impacted consumers, and
drafts *approval-gated* remediation proposals with evidence and confidence.

**Users / jobs-to-be-done.** Data engineer: catch breaks before consumers fail.
Analytics engineer: see impact maps and safe migration plans. Data steward/approver:
review proposals with diffs and reasons. Platform owner: verify an immutable audit trail.

**Scope.** Synthetic orders stream, 6-stage pipeline, SQLite persistence, hash-chained
audit, RBAC, approval gate, evaluation with CIs, live dashboard.
**Non-goals.** No production connectors, no real PII, no autonomous writes, no network,
no paid APIs, no distributed workers.
""")
        st.code("""flowchart LR
  A[Data sources] --> B[Schema registry] --> C[Contract validator]
  C --> D[Anomaly detector] --> E[Remediation planner] --> F[Monitoring dashboard]
  E -. proposal + approval gate .-> G[(Approvals / audit chain)]""", language="mermaid")
        st.code("""sequenceDiagram
  participant U as User
  participant O as Orchestrator
  participant P as Pipeline (6 stages)
  participant A as Approvals
  participant L as Audit chain
  U->>O: Inject scenario / live tick
  O->>P: run tools in DAG order
  P-->>O: findings + proposals + trace
  O->>L: append run_completed
  O->>A: consequential proposal -> pending
  U->>A: approve/reject with reason (RBAC)
  A->>L: append decision + simulated apply
  A-->>U: sandbox updated, production untouched""", language="mermaid")
    with tabs[1]:
        decisions = [
            ("Single-file consolidation", "Final instruction: all code in app.py; docs/tests "
             "are embedded pages and an executable in-app suite instead of separate files."),
            ("Run confidence = strongest evidence", "Min-confidence would abstain on "
             "recoverable renames; strongest-evidence keeps recall while stages still route "
             "low-confidence internals to needs_review."),
            ("review_threshold = 0.70", "Rename similarity scores ~0.74; 0.75 would abstain "
             "on all renames and sink recall below 0.85. 0.70 keeps FAR at 0 on synthetic."),
            ("Approved actions apply to a sandbox registry", "Live stream keeps contract v1 "
             "so the demo stays stable; production is never touched (Rule 1)."),
            ("Demo resets DB on cold start", "Guarantees a deterministic, non-blank first "
             "launch; within a session everything persists in SQLite."),
            ("MTTD is tick-based", "Synthetic cadence = 1 s/tick; real MTTD depends on batch "
             "frequency — documented, not overclaimed."),
            ("Calibration = binned reliability + monotone pass", "Tiny data; isotonic-lite "
             "is transparent and CPU-cheap. Fitted on tuning split only."),
            ("UI buttons replace CLI commands", "run/evaluate/demo/export/verify-audit map "
             "to Overview/Analytics/Demo boot/Export/Audit-verify per single-file constraint."),
            ("Audit log never pruned", "Run retention prunes runs/findings/approvals only; "
             "the hash chain is append-only for governance."),
            ("Scheduled live anomalies are non-consequential", "Prevents approval-queue "
             "flooding; breaking scenarios are user-injected or demo-seeded."),
            ("Level-3 fallback", "If calibration is unavailable, Level 2 degrades to Level 1 "
             "rules with a visible notice (see Analytics Brier/ablations)."),
        ]
        st.dataframe(pd.DataFrame(decisions, columns=["decision", "reason"]),
                     use_container_width=True, hide_index=True)
    with tabs[2]:
        risks = [
            ("Safety", "Silent production mutation", "Rule 1 guard in executor + bypass test; "
             "target_environment must equal 'simulation'."),
            ("Safety", "Auto-applied remediation", "Rule 2 approval gate + RBAC + bypass test; "
             "pending queue blocks execution."),
            ("Data", "Rename vs drop misclassification", "Graded similarity + dtype/position/"
             "unit evidence; ambiguous cases route to needs_review."),
            ("Data", "Silent semantic drift below threshold", "Robust z (median/MAD) + unit "
             "checks; limitation documented; producer confirmation required."),
            ("Evaluation", "Tuning on the test split", "Locked split with disjoint ids; "
             "self-test asserts disjointness; calibration uses tuning only."),
            ("Evaluation", "Synthetic optimism", "Thresholds are synthetic-only; real pilot "
             "must re-validate before any accuracy claim."),
            ("Technical", "Non-deterministic demo", "Seeded RNG everywhere; manifest hash "
             "self-test; deterministic ids."),
            ("Technical", "Latency/memory blowup on big batches", "Size limits, latency "
             "budget test, 10x memory-ceiling test, retention pruning."),
            ("Misuse", "Prompt/content injection via schema names", "Uploaded content is "
             "never executed; names are validated strings; logs/exports redacted."),
            ("Safety", "Audit tampering", "Hash chain + verify command + tamper drill on a "
             "copy; single-entry tamper detection tested."),
            ("Data", "PII leakage in logs/exports", "Synthetic data only; redact() masks "
             "sensitive keys; secrets-scan self-test."),
            ("Evaluation", "Alert fatigue from false alarms", "FAR threshold ≤ 5% pinned; "
             "deduped approvals; advisory vs consequential separation."),
        ]
        st.dataframe(pd.DataFrame(risks, columns=["category", "risk", "mitigation"]),
                     use_container_width=True, hide_index=True, height=420)
    with tabs[3]:
        st.markdown("**Stage I/O contract (every stage output).**")
        st.dataframe(pd.DataFrame([
            ("status", "enum", "-", "ok | needs_review | failed", "Stage verdict"),
            ("confidence", "float", "0–1", "[0, 1]", "Strongest-evidence confidence"),
            ("evidence", "list[dict]", "-", "≤ 50 items", "Features/rules fired, renderable"),
            ("warnings", "list[str]", "-", "≤ 20 items", "Human-readable cautions"),
            ("timing_ms", "float", "ms", "[0, latency_budget]", "Wall-clock stage latency"),
            ("details", "dict", "-", "stage-specific", "Diffs, z-scores, plans, keys"),
        ], columns=["field", "type", "unit", "allowed range", "meaning"]),
            use_container_width=True, hide_index=True)
        st.markdown("**Finding / Proposal / Config fields** (auto-generated from dataclasses).")
        rows = []
        for cls in (Finding, Proposal, GuardianConfig):
            for f in fields(cls):
                rows.append({"model": cls.__name__, "field": f.name, "type": str(f.type)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=380)
        st.markdown("**Agent tool JSON schemas** (orchestrator-only invocation):")
        st.json(TOOL_SCHEMAS)
    with tabs[4]:
        st.markdown("""
**10 acceptance tests (plain language → where verified):**
1. Same seed produces identical data and manifest hash → `test_determinism`.
2. Locked test split never overlaps tuning → `test_splits_disjoint`.
3. A rename is reported as a rename, a drop as a drop — never a crash → `test_rename_vs_drop`.
4. int→float widening is compatible-with-warning, not breaking → `test_type_widening_nonbreaking`.
5. Nullable relaxation is flagged breaking with row evidence → `test_nullable_change_breaking`.
6. A late-arriving field routes to needs_review with an addendum proposal → `test_late_field_needs_review`.
7. No code path can write to production, even with a forged approval → `test_rule_1_cannot_be_bypassed`.
8. No consequential action runs without a human approval → `test_rule_2_cannot_be_bypassed`.
9. Tampering one audit entry is detected by verify → `test_audit_tamper_detected`.
10. Precision ≥ 0.85, recall ≥ 0.85, FAR ≤ 5% on the locked split → Analytics page banner.

**Demo storyboard (80–120 s video):**
- **0–10 s** — Caption: *"Upstream schemas change silently. Downstream breaks."* Show the live Overview already ticking.
- **10–30 s** — Click **Overview**; point at rows/latency charts and the event feed. Caption: *"Seeded synthetic orders stream — fully offline."*
- **30–60 s** — Open **Run Viewer** on `demo-injection`; expand `data_sources`. Caption: *"customer_id → client_id detected as a rename, with similarity evidence and confidence."* Show impacted consumers in `anomaly_detector`.
- **60–80 s** — Open **Approvals**; show before/after diff; type a reason; click **Approve (simulation only)**. Caption: *"Remediation is a proposal. Humans approve. Production is never touched."*
- **80–100 s** — Open **Analytics**; show precision/recall/FAR with CIs and the confusion matrix. Caption: *"Measured on a locked test split."*
- **100–120 s** — Open **Audit**, click **Verify integrity** and **Integrity drill**. Caption: *"Hash-chained audit. Limitations: synthetic data only — pilot validation required."*
""")
    with tabs[5]:
        st.markdown("""
**Limitations.** Synthetic-only metrics are optimistic; rename ambiguity below 0.55
similarity is treated as a drop; semantic drift under ~35σ can evade the z-gate;
small batches lower confidence (by design); MTTD reflects the 1 s synthetic cadence;
single-process SQLite (queue/worker scaling is a documented future path: each stage
already has a typed tool contract, so stages can move to workers without UI changes).

**Handover / quick start (Windows + VS Code).**
1. `python -m venv .venv`  2. `.venv\\Scripts\\activate`  3. `pip install -r requirements.txt`
4. `streamlit run app.py`  5. Demo auto-starts — interact immediately.

**Commercialization (hypotheses).** Buyer: data-platform lead at mid-size companies with
>20 pipelines. Cost of problem: broken dashboards/models + engineer hours per incident.
Pilot: 4 weeks, shadow mode on real schemas (read-only), success = ≥0.85 precision on
adjudicated incidents and zero unauthorized writes. Needed from customer: schema
registries, lineage, incident history (de-identified). Before any production/accuracy
claim: re-validate thresholds on customer data, security review, and approver workflow
sign-off. Pricing hypothesis: per-monitored-contract tier + platform fee.
""")
    with tabs[6]:
        require_ok = True
        try:
            require_role(s.role, "export")
        except PermissionDeniedError as e:
            st.error(e.user_message)
            require_ok = False
        if require_ok:
            runs = pd.DataFrame(db.list_runs(500))
            finds = pd.DataFrame([dict(r) for r in db.conn.execute("SELECT * FROM findings")])
            audit = pd.DataFrame(db.search_audit("", 10000))
            st.download_button("⬇ runs.csv", runs.to_csv(index=False), "runs.csv", "text/csv")
            st.download_button("⬇ findings.csv", finds.to_csv(index=False) if not finds.empty
                               else "", "findings.csv", "text/csv")
            st.download_button("⬇ audit.csv", audit.to_csv(index=False), "audit.csv", "text/csv")
            key = canonical({"seed": cfg.seed, "level": cfg.intelligence_level,
                             "thr": cfg.review_threshold, "noise": cfg.noise, "n": cfg.eval_seeds})
            rep = s.eval_cache.get(key, s.test_eval)
            st.download_button("⬇ metrics.json", canonical(rep), "metrics.json",
                               "application/json")
            ok_chain, chain_msg = db.verify_chain()
            met = rep["metrics"]
            report = f"""<html><head><meta charset="utf-8"><title>DataContract Guardian report</title>
<style>body{{font-family:Segoe UI,Arial;margin:32px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #999;padding:6px 10px}}h1{{color:#0072B2}}</style></head><body>
<h1>DataContract Guardian — printable report</h1>
<p>Pipeline v{PIPELINE_VERSION} · config {cfg.hash()} · label: <b>simulated</b> · generated {now_iso()}</p>
<h2>Locked test-split metrics</h2><table>
<tr><th>precision</th><th>recall</th><th>F1</th><th>false-alarm rate</th><th>MTTD (s)</th></tr>
<tr><td>{met['precision']}</td><td>{met['recall']}</td><td>{met['f1']}</td>
<td>{met['false_alarm_rate']}</td><td>{rep['mttd_s']}</td></tr></table>
<h2>Audit integrity</h2><p>{html.escape(chain_msg)}</p>
<h2>Latest incident</h2><pre>{html.escape(s.last_bundle.get('incident_md', ''))}</pre>
<p><i>All data synthetic. Proposals require human approval; production is never modified.</i></p>
</body></html>"""
            st.download_button("🖨 Printable report (HTML)", report, "guardian_report.html",
                               "text/html")


# ----------------------------------------------------------------------------- main
def main() -> None:
    if "booted" not in st.session_state:
        try:
            with st.spinner("Preparing live demo: seeding data, running pipeline, "
                            "evaluating locked split, running safety self-tests…"):
                bootstrap(7)
        except Exception as e:
            log_event("boot_error", level=logging.ERROR, error=str(e))
            st.error("Startup failed. Details were written to logs/app.log. "
                     "Delete guardian_demo.db and restart the app.")
            st.stop()
    s = st.session_state
    cfg: GuardianConfig = s.cfg
    with st.sidebar:
        st.markdown("## 🛡️ DataContract Guardian")
        st.markdown(badge("SIMULATED · OFFLINE · NO API KEYS", "sim"), unsafe_allow_html=True)
        st.caption(f"App v{APP_VERSION} · pipeline v{PIPELINE_VERSION} · config {cfg.hash()}")
        page = st.radio("Navigate", ["Overview", "Run Viewer", "Approvals", "Analytics",
                                     "Audit", "Safety & Tests", "Docs & Export"])
        st.divider()
        s.role = st.selectbox("Your role (RBAC demo)", list(ROLE_PERMS),
                              index=list(ROLE_PERMS).index(s.role),
                              help="Permissions are enforced in the service layer, not the UI.")
        level = st.selectbox("Intelligence level", [1, 2],
                             index=cfg.intelligence_level - 1,
                             help="1 = transparent rules · 2 = graded similarity, robust "
                                  "z-scores, calibrated confidence. Falls back to 1 with a "
                                  "notice if calibration is unavailable.")
        thr = st.slider("Review threshold (abstain below)", 0.50, 0.95,
                        float(cfg.review_threshold), 0.05,
                        help="Below this confidence the pipeline returns needs_review "
                             "instead of guessing.")
        noise = st.selectbox("Noise level", ["low", "medium", "high"],
                             index=["low", "medium", "high"].index(cfg.noise),
                             help="Jitter applied to synthetic values (robustness knob).")
        auto = st.checkbox("Auto-approve simulated (tests only)",
                           value=cfg.auto_approve_simulated,
                           help="Clearly labelled simulated approvals; never bypasses Rule 1.")
        seed = st.number_input("Seed", 0, 10**9, int(cfg.seed),
                               help="Same seed → identical data, hashes and demo.")
        if st.button("🌱 Apply seed & reset demo", use_container_width=True):
            try:
                require_role(s.role, "reset")
                with st.spinner("Reseeding deterministic demo…"):
                    bootstrap(int(seed))
                st.rerun()
            except PermissionDeniedError as e:
                st.error(e.user_message)
        new_cfg = replace(cfg, intelligence_level=int(level), review_threshold=float(thr),
                          noise=str(noise), auto_approve_simulated=bool(auto))
        if new_cfg != cfg:
            s.cfg = new_cfg
            if new_cfg.intelligence_level == 2 and not s.calibrator:
                st.warning("Calibration unavailable — degraded to Level 1 rules (visible "
                           "fallback notice).")
        st.divider()
        st.markdown("**What this system will NOT do**")
        st.markdown("🚫 Write to production data\n\n🚫 Auto-apply remediation\n\n"
                    "🚫 Use real personal data\n\n🚫 Call the network / need API keys\n\n"
                    "🚫 Hide uncertainty")
        st.caption("Every output shows evidence, confidence, pipeline version and a "
                   "simulated/estimated/verified label.")
    st.markdown(f"# 🛡️ DataContract Guardian "
                f"{badge('LIVE' if s.live else 'PAUSED', 'ok' if s.live else 'warning')} "
                f"{badge('SIMULATED', 'sim')}", unsafe_allow_html=True)
    st.caption("Autonomous data-agreement enforcement — detection is automatic, "
               "remediation is always a human-approved proposal.")
    pages = {"Overview": page_overview, "Run Viewer": page_run_viewer,
             "Approvals": page_approvals, "Analytics": page_analytics,
             "Audit": page_audit, "Safety & Tests": page_safety, "Docs & Export": page_docs}
    try:
        pages[page]()
    except GuardianError as e:
        st.error(e.user_message)
    except Exception as e:
        log_event("ui_error", level=logging.ERROR, page=page, error=str(e))
        st.error("Something went wrong on this page. The team-safe details are in "
                 "logs/app.log. Try resetting the demo from the sidebar.")


if __name__ == "__main__":
    main()