import ast
import datetime
import inspect
import json
import re
import os
import shutil
import subprocess
import tempfile


class ClassifyError(RuntimeError):
    """The model returned no usable answer, and which way it failed."""


MODEL = "claude-opus-5"
CLAUDE_BIN = os.path.expanduser("~/.local/bin/claude")
CLAUDE_TIMEOUT_S = 1800
# A reading must not inherit the context of the Claude Code session that starts it.
_PARENT_ENV = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_CHILD_SESSION",
               "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_MESSAGING_SOCKET",
               "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_CODE_SESSION_ATTENDED",
               "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_CODE_EXECPATH")
# What a scenario says about its own labels.
ANSWER_KEY = ("file_classes", "promoted_class", "budget_bytes", "promoted_paths",
              "promoted_ranks", "budget_files", "budgets", "predicted_saving_ns")
# The harness around a workload: what is measured, in which arms, and how it is scored.
# The grid lists the waited-for class first.
HARNESS = ("GRID", "repeats", "cells", "ARMS", "PROFILE_ARMS", "PICKS", "ledger")
HARNESS_FUNCTIONS = ("plan", "allocation", "_profile_pick", "_cells", "release_ns", "ranks_near_max",
                     "spread_ratio", "typical_ns", "sidecars_on", "sidecar_split", "granted_pools")
TIMERS = {"NS", "now_ns", "monotonic_s", "monotonic", "perf_counter", "perf_counter_ns"}
# Calls that only compute or collect a value.
PURE = {"sum", "len", "max", "min", "round", "sorted", "list", "dict", "tuple", "float", "int", "abs",
        "median", "mean", "append", "extend", "update", "items", "values", "keys", "get", "setdefault",
        "nearest_rank", "range", "zip", "enumerate", "bool", "str", "next"}

# Their bodies are what separates a durable write from a buffered one, so they are sent too.
HELPERS = ("write_staged", "write_buffered", "read_staged", "write_paths")

SCHEMA = {
    "type": "object",
    "properties": {
        "classes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "regime": {"type": "string",
                               "enum": ["blocking", "hidden", "deadline"]},
                    "couples_all_ranks": {"type": "boolean"},
                    "has_deadline": {"type": "boolean"},
                    "accesses": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["name", "regime", "couples_all_ranks",
                             "has_deadline", "accesses", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["classes"],
    "additionalProperties": False,
}

SYSTEM = """You are reading the source of one HPC workload and classifying the \
file classes it uses, so that a storage advisor can decide which of them belongs \
on a scarce fast tier.

Answer four questions per class, from the control flow alone.

1. regime -- which of these the class is:
   * blocking: a rank stops and waits for this access before it can continue.
   * hidden: the access is overlapped with computation, so no rank waits on it.
   * deadline: the access must complete within a time window or the work is lost.
2. couples_all_ranks -- true if every rank in the job is blocked waiting while \
one access to one file completes, false if only the rank making the access is. \
Decide it from what the code makes the other ranks do while the access happens: \
if they are held at a synchronisation point until it completes, it blocks them \
all; if they are doing their own work, it blocks only the rank making it. Where \
one rank writes a file and a different rank later reads it, each access blocks \
only the rank making it -- the writer is not waiting on the reader's access, nor \
the reader on the writer's.
3. has_deadline -- whether there is a time window the access must fit inside.
4. accesses -- how many times a single rank accesses a single file of that \
class: the reads, for a class the workload reads; the writes, for a class it \
writes. Count repeats by the same rank. **Do not multiply by the number of ranks** \
-- how many ranks are involved is question 2, and counting them here would count \
them twice. Do not count files being created during set-up, and do not add a \
write and a read together for the same file.

Give a one-sentence reason per class citing the specific code that decides it."""

PROMPT = """Workload source (comments, docstrings, the class declarations and the \
measurement code have been removed):

```python
{source}
```
{helpers}
The job is launched with {launch}.

Classify these file classes: {names}."""


def _called(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def _calls(node):
    return {_called(n) for n in ast.walk(node) if isinstance(n, ast.Call)}


def _reads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _writes(stmt):
    targets = getattr(stmt, "targets", None) or [getattr(stmt, "target", None)]
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and _called(stmt.value) in PURE \
            and isinstance(stmt.value.func, ast.Attribute):
        targets = [stmt.value.func.value]
    out = set()
    for t in targets:
        while isinstance(t, (ast.Subscript, ast.Attribute)):
            t = t.value
        out |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} if t is not None else set()
    return out


def _bodies(node):
    return [b for b in (getattr(node, f, None) for f in ("body", "orelse", "finalbody")) if isinstance(b, list)]


def _statements(scope):
    # The simple statements of one function or of the module, not of what it defines.
    out, stack = [], [scope]
    while stack:
        node = stack.pop()
        for body in _bodies(node):
            for s in body:
                if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Return)):
                    out.append(s)
                elif not isinstance(s, (ast.FunctionDef, ast.ClassDef)):
                    stack.append(s)
    return out


def _root(target):
    while isinstance(target, (ast.Subscript, ast.Attribute)):
        target = target.value
    return target


def _modules(node):
    return {n.func.value.id for n in ast.walk(node) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)}


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _timed(stmts):
    timed = set()
    for _ in stmts:
        for s in stmts:
            for target, value in _pairs(s):
                if _calls(value) & TIMERS or _reads(value) & timed:
                    timed |= _names(target)
    return timed


def _pairs(s):
    # (target, value) pairs, element by element for `a, b = x, y`
    if isinstance(s, ast.Assign):
        t, v = s.targets[0], s.value
        if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts):
            return list(zip(t.elts, v.elts))
        return [(t, v)]
    if isinstance(s, (ast.AugAssign, ast.AnnAssign)) and s.value is not None:
        return [(s.target, s.value)]
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and _called(s.value) in PURE \
            and isinstance(s.value.func, ast.Attribute):
        return [(s.value.func, s.value)]
    return []


def _collector(s, free):
    # values.append(read(...)): the read is work, the list may only be a record
    call = s.value if isinstance(s, ast.Expr) else None
    if (isinstance(call, ast.Call) and _called(call) in PURE and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and len(call.args) == 1 and _calls(call.args[0]) - free):
        return call.func.value.id
    return None


def _loads(node, skip):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load) and id(n) not in skip}


def _strip(tree, removed):
    # Keep what does work and what that work needs; drop the timers, the times they collect
    # and the record returned at the end. The deadline workload keeps its window this way,
    # because the producer's time is handed to the consumer.
    free = PURE | TIMERS | set(removed) | {"gather", "all_gather_object"}
    before = None
    while before != ast.dump(tree):
        before = ast.dump(tree)
        scopes = [tree] + [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        every = [s for scope in scopes for s in _statements(scope)]
        # A function whose result some caller keeps must keep its return.
        bare = {id(s.value) for s in every if isinstance(s, ast.Expr)}
        valued = {_called(n) for n in ast.walk(tree) if isinstance(n, ast.Call) and id(n) not in bare}
        for scope in scopes:
            own = _statements(scope)
            timed = _timed(own)

            def optional(s):
                # [read(p) for p in paths] is run for its reads; any other bare value is not.
                if isinstance(s, ast.Expr) and not isinstance(s.value, ast.Call):
                    return not (isinstance(s.value, (ast.ListComp, ast.GeneratorExp)) and _calls(s) - free)
                if isinstance(s, ast.Return):
                    v = s.value
                    values = _reads(v) - _modules(v) if v is not None else set()
                    return isinstance(v, ast.Dict) or (bool(values) and values <= timed
                                                       and getattr(scope, "name", None) not in valued)
                return not _calls(s) - free

            maybe = [s for s in own if optional(s)]
            skip = {id(n) for s in maybe for n in ast.walk(s)}
            skip |= {id(_root(t)) for s in own for t, _v in _pairs(s) if _root(t) is not t}
            needed = _loads(scope, skip)
            kept, grew = set(), True
            while grew:
                grew = False
                for s in maybe:
                    if id(s) not in kept and _writes(s) & needed:
                        kept.add(id(s))
                        needed |= _reads(s)
                        grew = True
            drop = {id(s) for s in maybe if id(s) not in kept}
            unused = isinstance(scope, ast.FunctionDef) and scope.name not in valued
            scope.body = _rewrite(scope.body, drop, needed, free, unused) or [ast.Pass()]
    return tree


def _rewrite(body, drop, needed, free, unused):
    out = []
    for s in body:
        if id(s) in drop or isinstance(s, ast.Pass):
            continue
        name = _collector(s, free)
        if name and name not in needed:
            s = ast.Expr(s.value.args[0])
        pairs = _pairs(s) if isinstance(s, ast.Assign) and len(_pairs(s)) > 1 else []
        keep = [(t, v) for t, v in pairs if _names(t) & needed or _calls(v) - free]
        if len(keep) < len(pairs):
            if not keep:
                continue
            targets, values = zip(*keep)
            s = ast.Assign([targets[0] if len(keep) == 1 else ast.Tuple(list(targets), ast.Store())],
                           values[0] if len(keep) == 1 else ast.Tuple(list(values), ast.Load()), lineno=0)
        if isinstance(s, ast.Assign) and _calls(s.value) - free and not _writes(s) & needed:
            s = ast.Expr(s.value)
        if unused and isinstance(s, ast.Return) and isinstance(s.value, ast.Call):
            s = ast.Expr(s.value)
        if not isinstance(s, (ast.FunctionDef, ast.ClassDef)):
            for b in _bodies(s):
                b[:] = _rewrite(b, drop, needed, free, unused)
        if isinstance(s, ast.With) and not s.body:
            continue
        if isinstance(s, (ast.If, ast.For, ast.While)) and not s.body:
            head = s.iter if isinstance(s, ast.For) else s.test
            if not s.orelse and not _calls(head) - free:
                continue
            s.body = [ast.Pass()]
        out.append(s)
    return out


def redacted(source, hide=ANSWER_KEY):
    tree = ast.parse(source)

    def shown(node):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return node.name not in hide + HARNESS_FUNCTIONS
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "arm":
            return False
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return False
        if isinstance(node, ast.With):
            return not set(HARNESS) & set().union(*(_reads(i.context_expr) for i in node.items))
        return not (isinstance(node, ast.stmt) and not _bodies(node)
                    and set(HARNESS) & (_reads(node) | _writes(node)))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(_pairs(node)) > 1:
            pairs = [(t, v) for t, v in _pairs(node) if not _names(t) & set(HARNESS)]
            node.targets = [ast.Tuple([t for t, _v in pairs], ast.Store())]
            node.value = ast.Tuple([v for _t, v in pairs], ast.Load())
        for body in _bodies(node):
            body[:] = [n for n in body if shown(n)]
    return ast.unparse(_strip(tree, hide + HARNESS_FUNCTIONS))


def anonymised(source, names):
    mapping = {name: "class_%s" % chr(ord("a") + i)
               for i, name in enumerate(sorted(names))}
    # Any case, inside identifiers, and the singular: RESULT_BYTES names a class called results.
    stems = {}
    for real, token in mapping.items():
        for stem in _stems(real):
            stems[stem] = token
    pattern = re.compile("|".join(re.escape(stem) for stem in
                                  sorted(stems, key=len, reverse=True)),
                         re.IGNORECASE)

    def swap(match):
        return _cased(stems[match.group(0).lower()], match.group(0))

    return pattern.sub(swap, source), mapping


def _stems(name):
    forms = {name.lower()}
    if name.lower().endswith("s"):
        forms.add(name.lower()[:-1])
    return forms


def _cased(token, sample):
    if sample.isupper():
        return token.upper()
    if sample[:1].isupper():
        return token.capitalize()
    return token


def helper_source():
    from wait import probe
    return redacted("\n\n".join(inspect.getsource(getattr(probe, name))
                                for name in HELPERS), hide=())


def _revision():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


HELPERS_TEXT = """
Helpers the workload calls, same treatment:

```python
{}
```
"""


def request(source, names, launch, anonymise=False):
    body, mapping = anonymised(source, names) if anonymise else (source, None)
    asked = [mapping[n] for n in names] if mapping else list(names)
    helpers = HELPERS_TEXT.format(helper_source()) if "probe." in source else ""
    sent = PROMPT.format(source=redacted(body), helpers=helpers, launch=launch,
                         names=", ".join(asked))
    return sent, mapping


def claude_code_command(model=MODEL):
    return [CLAUDE_BIN, "-p",
            "--system-prompt", SYSTEM,
            "--json-schema", json.dumps(SCHEMA),
            "--tools", "",
            "--model", model,
            "--output-format", "json",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--disable-slash-commands"]


def _scratch_parent():
    # /tmp on the login node holds a stray .git, which Claude Code would report.
    return "/dev/shm" if os.path.isdir("/dev/shm") else None


def classify(source, names, launch, model=MODEL, anonymise=False, runner=None):
    sent, mapping = request(source, names, launch, anonymise)
    env = {k: v for k, v in os.environ.items() if k not in _PARENT_ENV}
    workdir = tempfile.mkdtemp(prefix="wait_reading_", dir=_scratch_parent())
    try:
        run = runner or subprocess.run
        proc = run(claude_code_command(model), input=sent, capture_output=True,
                   text=True, cwd=workdir, env=env, timeout=CLAUDE_TIMEOUT_S)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        raise ClassifyError("claude-code returned no JSON (exit %s): %s"
                            % (proc.returncode, (proc.stderr or proc.stdout)[-500:]))
    if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
        raise ClassifyError("claude-code: %s, terminal_reason=%s, result=%s"
                            % (out.get("subtype"), out.get("terminal_reason"),
                               str(out.get("result"))[:300]))
    got = out["structured_output"]["classes"]
    if mapping:
        back = {token: real for real, token in mapping.items()}
        for c in got:
            c["name"] = back.get(c["name"], c["name"])
    usage = out.get("usage") or {}
    models = out.get("modelUsage") or {}
    return {"model": model, "anonymised": bool(mapping), "backend": "claude-code",
            "response_model": ",".join(sorted(models)) or None,
            "stop_reason": out.get("stop_reason"),
            "terminal_reason": out.get("terminal_reason"),
            "num_turns": out.get("num_turns"),
            "answered_utc": datetime.datetime.now(datetime.timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": _revision(),
            "usage": {"input": usage.get("input_tokens", 0),
                      "cache_creation_input": usage.get("cache_creation_input_tokens", 0),
                      "cache_read_input": usage.get("cache_read_input_tokens", 0),
                      "output": usage.get("output_tokens", 0),
                      "thinking": (usage.get("output_tokens_details") or {})
                      .get("thinking_tokens", 0)},
            "model_usage": models,
            "cost_usd": out.get("total_cost_usd"),
            "duration_ms": out.get("duration_ms"),
            "claude_code_version": _claude_version(),
            "names_sent": list(names), "launch": launch,
            "classes": got}


def _claude_version():
    r = subprocess.run([CLAUDE_BIN, "--version"], capture_output=True, text=True)
    return r.stdout.strip() or None


def label(path, names, launch, model=MODEL, anonymise=False):
    with open(path) as fh:
        return classify(fh.read(), names, launch, model=model, anonymise=anonymise)
