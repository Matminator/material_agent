"""EL9 dry run: exercise every load path invoke.py uses, READ-ONLY.

Run with cwd = project root, on the venv the DRIVER uses:
    cd .../material_agent
    ./venv_driver2/bin/python3 el9_migration/el9_dryrun.py

The interpreter you run it with IS the thing under test -- running it on one
venv proves nothing about another, and the verdict names whichever it was.

Mutates nothing: pickles are opened for reading, both SQLite databases are
opened through mode=ro URIs, and no init/reconcile function is called.

Two fidelity details, both learned the hard way:
  * sys.path[0] is the SCRIPT's directory, not the cwd, so the project root is
    inserted explicitly or `import src.*` fails.
  * the checkpoint serde is IMPORTED from src/utils.py, not copied. It used to
    be a copy, and step 7 passed for weeks while invoke.py's allowlist was
    broken, because the copy was the thing being tested. The rows are partly
    pickle-typed, so a default JsonPlusSerializer raises
    NotImplementedError("Unknown serialization type: pickle").
"""
import os
import pickle
import re
import sqlite3
import sys
import time
import traceback

# invoke.py runs with the project root as cwd and imports `src.*` from there.
sys.path.insert(0, os.getcwd())

def _live_run() -> str:
    """Basename of the live run dir, from config/default.yaml:WORKING_DIR.

    Resolved, never hardcoded: a constant is silently wrong the moment the live
    fork changes, and it would verify an idle fork while reporting success.
    vasp_backlog_cleanup.py:_live_fork and vasp_standby_sweep.py:_live_run
    resolve it the same way, for the same reason.
    """
    import re
    cfg = os.path.join("config", "default.yaml")
    with open(cfg) as fh:
        m = re.search(r"^\s*WORKING_DIR\s*:\s*['\"]?([^'\"\s]+)", fh.read(), re.M)
    if not m:
        raise SystemExit(f"could not read WORKING_DIR from {cfg}")
    return os.path.basename(m.group(1).rstrip("/"))


RUN = _live_run()
EXPLOG_PKL = os.path.join(RUN, "vasp_calcs", "explog.pkl")
CANVAS_PKL = os.path.join(RUN, "canvas.pickle")
CKPT_DB = os.path.join(RUN, "checkpoints.sqlite")
ART_DB = os.path.join(RUN, "artifacts.sqlite")

results = []


def step(name):
    def deco(fn):
        print(f"\n--- {name} ---", flush=True)
        t = time.time()
        try:
            msg = fn()
            print(f"  PASS  ({time.time()-t:.1f}s)  {msg}", flush=True)
            results.append((name, True, msg))
        except Exception as e:
            print(f"  FAIL  ({time.time()-t:.1f}s)  {type(e).__name__}: {e}",
                  flush=True)
            traceback.print_exc()
            results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return deco


_PLANNEXE = re.compile(rb"src\.planNexe2")


def _walk(obj, depth=0):
    """Every object in a restored tree, so a class is found wherever it sits."""
    if depth > 12:
        return
    yield obj
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v, depth + 1)


def _real_planNexe2_objects(obj):
    """Count restored objects that are genuinely our pydantic classes."""
    n = 0
    for node in _walk(obj):
        cls = type(node)
        if cls.__module__.endswith("planNexe2") and hasattr(cls, "model_fields"):
            n += 1
    return n


def build_serde():
    """The serde invoke.py actually uses -- imported, not copied.

    This was a copy, and it is why step 7 passed for weeks while invoke.py's
    allowlist was wrong: the copy was the thing being tested.
    """
    from src.utils import build_checkpoint_serde
    return build_checkpoint_serde()


print("python  :", sys.version.replace("\n", " "))
print("cwd     :", os.getcwd())
print("path[0] :", sys.path[0])


@step("1. interpreter + core libs")
def _():
    import numpy, pandas, h5py, yaml
    return (f"numpy {numpy.__version__}, pandas {pandas.__version__}, "
            f"h5py {h5py.__version__}, pyyaml {yaml.__version__}")


@step("2. invoke.py's own import chain (src.* + domain pkg)")
def _():
    from src.planNexe2 import create_planning_graph                   # noqa
    from src.utils import load_config, initialize_database            # noqa
    from src.myCANVAS import CANVAS                                   # noqa
    from src.history_log import write_history                         # noqa
    from src.explog_mode_guard import check_or_record_explog_mode     # noqa
    from src.explog_restore import restore_explog                     # noqa
    from src import var                                               # noqa
    from src.disposition_reconcile import reconcile_dispositions      # noqa
    from src.aq_gnome_candidate_sync import sync_reduced_formula      # noqa
    from gnome_dreams_oer_screening.explog.explog import EXPLOG       # noqa
    from langgraph.checkpoint.sqlite import SqliteSaver               # noqa
    return "all module-level imports of invoke.py resolved"


@step("3. config load")
def _():
    # invoke.py:518 -- load_config(path) takes an explicit path
    from src.utils import load_config
    from src import var
    load_config(os.path.join("./config", "default.yaml"))
    wd = var.OTHER_GLOBAL_VARIABLES.get("WORKING_DIR")
    n = len(var.OTHER_GLOBAL_VARIABLES)
    return f"config loaded, {n} globals set, WORKING_DIR={wd}"


@step("4. unpickle explog.pkl")
def _():
    with open(EXPLOG_PKL, "rb") as fh:
        obj = pickle.load(fh)
    extra = ""
    if isinstance(obj, dict):
        extra = f", top-level keys={len(obj)}: {sorted(map(str, obj))[:6]}"
    return f"type={type(obj).__name__}{extra}"


@step("5. unpickle canvas.pickle")
def _():
    with open(CANVAS_PKL, "rb") as fh:
        obj = pickle.load(fh)
    return (f"type={type(obj).__name__}, "
            f"keys={len(obj) if hasattr(obj,'__len__') else '?'}")


@step("6. artifacts.sqlite read (mode=ro)")
def _():
    con = sqlite3.connect(f"file:{ART_DB}?mode=ro", uri=True)
    try:
        tabs = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        c = con.execute(f'SELECT COUNT(*) FROM "{tabs[0]}"').fetchone()[0]
        return f"tables={len(tabs)}, {tabs[0]}={c} rows"
    finally:
        con.close()


@step("7. LangGraph checkpoint deserialize, invoke.py's serde (mode=ro)")
def _():
    from langgraph.checkpoint.sqlite import SqliteSaver
    serde = build_serde()
    con = sqlite3.connect(f"file:{CKPT_DB}?mode=ro", uri=True,
                          check_same_thread=False)
    try:
        saver = SqliteSaver(con, serde=serde)
        n = con.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        thread_id = con.execute(
            "SELECT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0]
        tup = saver.get_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}})
        if tup is None:
            return (f"{n} rows; serde built and loaded, but no head for "
                    f"ns='' on thread {thread_id!r}")
        ch = tup.checkpoint
        cv = ch.get("channel_values", {})
        keys = sorted(cv.keys())
        step_no = tup.metadata.get("step") if tup.metadata else None
        nxt = getattr(tup, "pending_writes", None)

        # "It loaded" is NOT the test, and nor is the HEAD's plan/past_steps:
        # those channels are PICKLE-typed here, and the allowlist only gates
        # msgpack, so they restore correctly even when it is broken.
        #
        # The rows that actually break are msgpack: myStep/myPastStep in
        # `writes` (replayed as pending writes on resume) and Act/wokerResponse
        # in the inner-agent namespaces (read on every supervisor/worker step).
        #
        # The invariant: a blob that CONTAINS a src.planNexe2 constructor must
        # restore at least one real src.planNexe2 object. A broken allowlist
        # returns plain dicts, so the count comes back zero.
        checked = []
        for table, blobcol in (("writes", "value"), ("checkpoints", "checkpoint")):
            scanned = restored = blank = 0
            for t, blob in con.execute(
                    f"SELECT type, {blobcol} FROM {table} "
                    f"WHERE type = 'msgpack' ORDER BY rowid DESC LIMIT 4000"):
                if not isinstance(blob, (bytes, bytearray)):
                    continue
                if not _PLANNEXE.search(blob):
                    continue
                got = _real_planNexe2_objects(serde.loads_typed((t, bytes(blob))))
                scanned += 1
                restored += got
                blank += (got == 0)
                if scanned >= 60:
                    break
            if scanned == 0:
                checked.append(f"{table}: no msgpack rows with our classes")
            elif blank:
                raise AssertionError(
                    f"{table}: {blank} of {scanned} msgpack rows hold a "
                    f"src.planNexe2 constructor but restored NO real object -- "
                    f"the checkpoint allowlist is not matching, and the driver "
                    f"will get plain dicts and die on the first attribute read")
            else:
                checked.append(f"{table}: {scanned} rows -> {restored} objects, 0 blank")

        return (f"{n} rows; HEAD DESERIALIZED ok, step={step_no}, "
                f"{len(keys)} channels {keys[:6]}, "
                f"pending_writes={0 if not nxt else len(nxt)}; "
                + "; ".join(checked))
    finally:
        con.close()


print("\n" + "=" * 62)
ok = sum(1 for _, p, _ in results if p)
for name, passed, _ in results:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")
print(f"\n{ok}/{len(results)} passed")
# The venv is read off the running interpreter, never hardcoded: the name was
# wrong the moment the driver moved to venv_driver2, and a verdict that names
# the wrong environment is worse than one that names none.
_VENV = os.path.basename(os.path.dirname(os.path.dirname(sys.executable)))
print("VERDICT:", f"SAFE to start on {_VENV} (run dir: {RUN})"
      if ok == len(results) else "DO NOT START -- see failures above")
sys.exit(0 if ok == len(results) else 1)
