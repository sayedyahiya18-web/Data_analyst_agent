"""Controlled execution of generated Python and SQL.

Python runs in a separate, single-use process (pre-spawned so library imports are already
done when a job arrives) with:
  * a wall-clock timeout and (on POSIX) an address-space limit; on Windows a Job Object
    memory limit is applied when available,
  * an import allow-list and AST checks rejecting dunder access, exec/eval/open, etc.,
  * no network: socket creation is disabled inside the child before user code runs,
  * a scratch working directory; the dataset is passed in as a Parquet file and is read-only
    from the code's point of view (it only sees a DataFrame `df`).
The child returns a JSON result (`result` variable) and captured stdout.

SQL runs against an in-memory, query-only SQLite copy of the DataFrame (table `data`),
with a time limit; only single SELECT/WITH statements are accepted.
"""
import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pandas as pd

from ..config import get_settings
from ..utils import df_records

settings = get_settings()

ALLOWED_IMPORTS = {"pandas", "numpy", "scipy", "statsmodels", "sklearn", "math", "statistics", "datetime",
                   "collections", "itertools", "re", "json", "plotly", "functools", "operator", "decimal"}
FORBIDDEN_NAMES = {"exec", "eval", "compile", "open", "__import__", "globals", "locals", "vars", "input",
                   "breakpoint", "help", "exit", "quit", "getattr", "setattr", "delattr", "memoryview"}
FORBIDDEN_ATTRS = {"to_csv", "to_parquet", "to_excel", "to_pickle", "to_sql", "to_json", "to_hdf", "to_feather",
                   "read_csv", "read_parquet", "read_excel", "read_pickle", "read_sql", "read_json", "read_html",
                   "system", "popen", "remove", "unlink", "rmtree", "write_image", "write_html", "savefig"}


class SandboxError(Exception):
    pass


def validate_python(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SandboxError(f"Syntax error on line {e.lineno}: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxError(f"Import of '{m}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise SandboxError(f"Use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS:
                raise SandboxError(f"Access to '.{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SandboxError("global/nonlocal statements are not allowed")


_RUNNER = r'''
import sys, json, io, contextlib, socket, builtins
_limit_mb = int(sys.argv[1])
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (_limit_mb * 1024 * 1024, _limit_mb * 1024 * 1024))
except Exception:
    pass
def _no_net(*a, **k):
    raise PermissionError("Network access is disabled in the sandbox")
socket.socket = _no_net
socket.create_connection = _no_net
socket.getaddrinfo = _no_net
# Warm-up: heavy imports happen before a job arrives, so execution latency is low.
import pandas as pd, numpy as np
try:
    import plotly.express, plotly.graph_objects, scipy.stats
except Exception:
    pass
_line = sys.stdin.readline()
if not _line.strip():
    sys.exit(0)
_job = json.loads(_line)
df = pd.read_parquet(_job["data"])
with open(_job["code"], encoding="utf-8") as _f:
    code = _f.read()
out = io.StringIO()
ns = {"df": df, "pd": pd, "np": np, "result": None, "figure": None}
status = {"ok": True}
try:
    with contextlib.redirect_stdout(out):
        exec(compile(code, "<analysis>", "exec"), ns)
except Exception as e:
    import traceback
    status = {"ok": False, "error": f"{type(e).__name__}: {e}",
              "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)[-3:])}

def _ser(v):
    if isinstance(v, pd.DataFrame):
        v = v.reset_index() if not isinstance(v.index, pd.RangeIndex) else v
        return {"kind": "table", "columns": [str(c) for c in v.columns],
                "rows": json.loads(v.head(500).to_json(orient="values", date_format="iso")), "total_rows": len(v)}
    if isinstance(v, pd.Series):
        return _ser(v.to_frame(name=v.name or "value"))
    if isinstance(v, (np.generic,)):
        return {"kind": "scalar", "value": v.item()}
    if isinstance(v, dict):
        return {"kind": "dict", "value": json.loads(json.dumps(v, default=str))}
    if isinstance(v, (list, tuple)):
        return {"kind": "list", "value": json.loads(json.dumps(list(v), default=str))}
    if v is None:
        return None
    return {"kind": "scalar", "value": v if isinstance(v, (int, float, str, bool)) else str(v)}

payload = {"status": status, "stdout": out.getvalue()[-20000:]}
if status["ok"]:
    try:
        payload["result"] = _ser(ns.get("result"))
        fig = ns.get("figure")
        if fig is not None:
            payload["figure"] = json.loads(fig.to_json()) if hasattr(fig, "to_json") else fig
    except Exception as e:
        payload["status"] = {"ok": False, "error": f"Could not serialise result: {e}"}
sys.stdout = sys.__stdout__
print("<<<SANDBOX_JSON>>>" + json.dumps(payload, default=str))
'''


def _windows_job_limit(proc: subprocess.Popen, memory_mb: int) -> None:
    """Apply a memory cap with a Windows Job Object (best effort)."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                          "OtherOperationCount", "ReadTransferCount",
                                                          "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x100 | 0x2000  # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
        info.ProcessMemoryLimit = memory_mb * 1024 * 1024
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        handle = k32.OpenProcess(0x1F0FFF, False, proc.pid)
        k32.AssignProcessToJobObject(job, handle)
        proc._job_handle = job  # keep alive for the lifetime of the process
    except Exception:  # noqa: BLE001
        pass


WARMUP_GRACE_S = 25  # extra allowance if the worker is still importing libraries
_warm: tuple[subprocess.Popen, float, Path] | None = None
_warm_lock = threading.Lock()


def _spawn() -> tuple[subprocess.Popen, float, Path]:
    """Start a one-shot worker that pre-imports libraries and waits for a single job on stdin."""
    work = Path(settings.data_dir) / "sandbox" / uuid.uuid4().hex
    work.mkdir(parents=True)
    runner_path = work / "runner.py"
    runner_path.write_text(_RUNNER, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONHASHSEED",
                                                                 "USERPROFILE", "HOME", "LANG"}}
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen([sys.executable, "-I", str(runner_path), str(settings.sandbox_memory_mb)], cwd=work,
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8")
    if os.name == "nt":
        _windows_job_limit(proc, settings.sandbox_memory_mb)
    return proc, time.time(), work


def _acquire() -> tuple[subprocess.Popen, float, Path]:
    global _warm
    with _warm_lock:
        w = _warm if _warm is not None and _warm[0].poll() is None else None
        _warm = _spawn()  # replenish for the next execution
    return w or _spawn()


def prewarm() -> None:
    global _warm
    with _warm_lock:
        if _warm is None or _warm[0].poll() is not None:
            _warm = _spawn()


def run_python(code: str, df: pd.DataFrame, timeout: int | None = None) -> dict:
    validate_python(code)
    timeout = timeout or settings.sandbox_timeout_s
    proc, born, work = _acquire()
    data_path, code_path = work / "data.parquet", work / "code.py"
    df.to_parquet(data_path, index=False)
    code_path.write_text(code, encoding="utf-8")
    grace = max(0.0, WARMUP_GRACE_S - (time.time() - born))
    t0 = time.time()
    try:
        stdout, stderr = proc.communicate(json.dumps({"data": str(data_path), "code": str(code_path)}) + "\n",
                                          timeout=timeout + grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        _cleanup(work)
        raise SandboxError(f"Execution exceeded the {timeout}s time limit")
    finally:
        elapsed = round(time.time() - t0, 3)
    _cleanup(work)
    marker = "<<<SANDBOX_JSON>>>"
    if marker not in stdout:
        err = (stderr or "").strip().splitlines()[-3:]
        raise SandboxError("Execution failed" + (": " + " ".join(err) if err else
                                                 " (process terminated — possibly the memory limit)"))
    payload = json.loads(stdout.split(marker, 1)[1])
    payload["elapsed_s"] = elapsed
    return payload


def _cleanup(path: Path):
    try:
        for p in path.iterdir():
            p.unlink(missing_ok=True)
        path.rmdir()
    except OSError:
        pass


_SQL_OK = re.compile(r"^\s*(select|with)\b", re.I | re.S)
_SQL_BAD = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex)\b", re.I)


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise SandboxError("Only a single SQL statement is allowed")
    if not _SQL_OK.match(s) or _SQL_BAD.search(s):
        raise SandboxError("Only read-only SELECT queries are allowed")
    return s


def run_sql(sql: str, df: pd.DataFrame, table: str = "data", limit: int = 5000, timeout: int | None = None) -> dict:
    s = validate_sql(sql)
    timeout = timeout or settings.sandbox_timeout_s
    conn = sqlite3.connect(":memory:")
    try:
        d = df.copy()
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                d[c] = d[c].dt.strftime("%Y-%m-%d %H:%M:%S")
            elif str(d[c].dtype) in ("boolean",):
                d[c] = d[c].astype("Int64")
        d.to_sql(table, conn, index=False)
        conn.execute("PRAGMA query_only = ON")
        deadline = time.time() + timeout
        conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
        t0 = time.time()
        try:
            res = pd.read_sql_query(s, conn)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "interrupted" in msg:
                raise SandboxError(f"Query exceeded the {timeout}s time limit") from e
            raise SandboxError(f"SQL error: {msg}") from e
        return {"status": {"ok": True}, "result": {"kind": "table", **df_records(res, limit)},
                "elapsed_s": round(time.time() - t0, 3), "stdout": ""}
    finally:
        conn.close()
