import ast
import datetime
import inspect
import io
import json
import re
import os
import shutil
import subprocess
import tempfile
import tokenize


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
              "promoted_ranks", "budget_files")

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

PROMPT = """Workload source (comments, docstrings and the class declarations have \
been removed):

```python
{source}
```

Helpers the workload calls, same treatment:

```python
{helpers}
```

Classify these file classes: {names}."""


def _comment_free(source):
    blanked = source.splitlines()
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for kind, _text, (row, col), _end, _line in tokens:
            if kind == tokenize.COMMENT:
                blanked[row - 1] = blanked[row - 1][:col]
    except (tokenize.TokenError, IndentationError):
        pass
    return blanked


def redacted(source, hide=ANSWER_KEY):
    tree = ast.parse(source)
    cut = set()
    for node in ast.walk(tree):
        # An import can give back a class name the anonymisation hid (`import statistics`).
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            cut.update(range(node.lineno, node.end_lineno + 1))
        if isinstance(node, ast.FunctionDef) and node.name in hide:
            cut.update(range(node.lineno, node.end_lineno + 1))
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                cut.update(range(first.lineno, first.end_lineno + 1))
    lines = _comment_free(source)
    kept = [line.rstrip() for i, line in enumerate(lines, 1)
            if i not in cut and line.strip()]
    return "\n".join(kept)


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


def request(source, names, anonymise=False):
    body, mapping = anonymised(source, names) if anonymise else (source, None)
    asked = sorted(mapping.values()) if mapping else list(names)
    sent = PROMPT.format(source=redacted(body), helpers=helper_source(),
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


def classify(source, names, model=MODEL, anonymise=False, runner=None):
    sent, mapping = request(source, names, anonymise)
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
            "classes": got}


def _claude_version():
    r = subprocess.run([CLAUDE_BIN, "--version"], capture_output=True, text=True)
    return r.stdout.strip() or None


def label(path, names, model=MODEL, anonymise=False):
    with open(path) as fh:
        return classify(fh.read(), names, model=model, anonymise=anonymise)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--names", required=True,
                    help="comma-separated file class names")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out")
    ap.add_argument("--anonymise", action="store_true")
    args = ap.parse_args()
    got = label(args.source, [n.strip() for n in args.names.split(",")],
                model=args.model, anonymise=args.anonymise)
    text = json.dumps(got, indent=2, sort_keys=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
