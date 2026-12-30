"""The contract between a repository's `.select(...)` and the passes that read its rows.

Why this exists. Twice a column has been dropped from ONE select and shipped green: `album`,
while the artist-as-topic filter read `t["album"]`, and `artist_id`, while D4 required it.
Neither suite could see it, and the reason is structural rather than careless — **the in-memory
double IS the contract**, and a double is written from what the code READS, never from what
PostgREST actually RETURNS.

The failure signature is identical every time, and it is why no assertion caught either one:

    a pass reads a key the select never asked for -> gets None -> produces an EMPTY result
    -> empty reads as "nothing to do", which is indistinguishable from correct.

So this binds the two together mechanically: every double whose name matches a select-bearing
production method has its rows **projected through that method's select**, so the double can
only hand back columns PostgREST would actually return.

Projecting rather than merely comparing is the whole point. A comparison reports the drift; a
projection REPRODUCES it — the pass reads `t["artist_id"]`, gets None exactly as it would in
production, and the checks that depend on it go red on their own. It also removes the need for
one fixture per method: several doubles here return a single shared list, and each caller sees
the columns its own counterpart selects.

Four rules earned by review, each one a way this could have gone quietly wrong:

* **Only the arguments of the `.select(...)` call are read** — never the whole function body.
  Reading every string constant lets the DOCSTRING answer the question, and these docstrings
  discuss column names by name.
* **A method that TRANSFORMS its rows is detected and left alone.** `get_transcript_spans`
  selects `start_sec, end_sec, content` and returns `{start, end, text}`; projecting that
  yields `{}` for every span, `person_occurrences` then finds nothing, and the person gate
  reads that as "no evidence" and drops nobody — this module's own failure signature, produced
  by this module. A row sharing NO key with the select cannot be a raw PostgREST row (PostgREST
  returns exactly what was asked for), so that is the signal, and it is REPORTED rather than
  guessed at silently.
* **`.select()` with a non-literal argument registers with no columns and FAILS the report.**
  Refactoring to `.select(_TRACK_COLS)` would otherwise drop the method from the contract
  entirely: no binding, no projection, no line — the check going blind instead of red, which
  is the exact property it exists to eliminate.
* **The bypass is caught where it happens, not in the summary.** The regression that motivated
  this module was checks reaching their pass directly. `report()` cannot see that: once any
  method is exercised the run looks covered. So `is_projected()` exists for the fixture helper
  to assert on, and `report()` only catches the degenerate case where nothing flowed at all.

Usage, from a verify script:

    from _repo_contract import bind, report
    bind(FakeRepo, "worker/app/repositories/entities_repo.py", "EntitiesRepository")
    ...
    ok, detail = report()
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

# origin -> selected/seen/read/rows/called/bound/transformed/allow
_CONTRACTS: dict[str, dict] = {}
_WRAPPED: set[tuple[int, str]] = set()   # (id(class), method) already patched
_TREES: dict[str, ast.Module] = {}

ALL = "*"  # a select of "*" keeps every key


def parse_select(spec: str) -> set[str]:
    """The TOP-LEVEL keys PostgREST returns for a select string.

    Pure string -> set, which is why it is the part with a hypothesis property
    (`verify_text_properties.py`). The naive version — split on "," then take everything
    before "(" — is wrong on three forms that already exist in this repo:

      * `artists(id, name, mbid)` leaked `name` and `mbid` as TOP-LEVEL keys, so a double
        carrying a bare `name` passed although PostgREST returns it nested;
      * `images:provider_payload->images` yielded the whole expression, so the real key
        `images` was projected away and every consumer got nothing;
      * `artists!inner(status)` yielded `artists!inner`, matching no key at all.
    """
    out: set[str] = set()
    depth, start = 0, 0
    items: list[str] = []
    for i, ch in enumerate(spec):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            items.append(spec[start:i])
            start = i + 1
    items.append(spec[start:])

    for raw in items:
        item = raw.strip()
        if not item:
            continue
        head = item.split("(", 1)[0].strip()      # the embed's own name, never its columns
        if ":" in head:                            # `alias:target` -> the alias is the key
            out.add(head.split(":", 1)[0].strip())
            continue
        head = head.split("!", 1)[0].strip()       # `artists!inner` -> `artists`
        if "->" in head:                           # `payload->images` -> the last element
            head = head.replace("->>", "->").split("->")[-1].strip().strip('"')
        if head:
            out.add(head)
    return out


def _tree(rel_path: str) -> ast.Module:
    key = str(rel_path)
    if key not in _TREES:
        _TREES[key] = ast.parse((_ROOT / rel_path).read_text(encoding="utf-8"))
    return _TREES[key]


def _class_node(rel_path: str, class_name: str) -> ast.ClassDef:
    node = next((n for n in ast.walk(_tree(rel_path))
                 if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if node is None:
        raise LookupError(
            f"{class_name} not found in {rel_path} - the repository contract check is inert. "
            f"Did the class move or get renamed?")
    return node


def _columns_of(fn) -> set[str] | None:
    """Columns for one function node: a set, or None when it issues no `.select(...)`.

    An empty set means "it selects, but not from a literal" — the caller turns that into a
    failure rather than letting the method vanish from the contract.
    """
    found = False
    cols: set[str] = set()
    for call in ast.walk(fn):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "select"):
            continue
        found = True
        for a in call.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                cols |= parse_select(a.value)
    return cols if found else None


def select_columns(rel_path: str, class_name: str, method_name: str) -> set[str]:
    """The top-level keys one repository method asks PostgREST for (empty if it has none)."""
    fn = next((n for n in _class_node(rel_path, class_name).body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == method_name), None)
    return (_columns_of(fn) or set()) if fn is not None else set()


def _select_bearing(rel_path: str, class_name: str) -> dict[str, set[str]]:
    """Every method of the class that issues a `.select(...)`, with its columns.

    `async def` counts: `AsyncFunctionDef` is a sibling node, not a subclass, and this project's
    Python convention is async-first — an async repository would otherwise contribute nothing
    to the contract and say nothing about it either.
    """
    out = {}
    for fn in _class_node(rel_path, class_name).body:
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cols = _columns_of(fn)
            if cols is not None:
                out[fn.name] = cols
    return out


class _Row(dict):
    """A projected row that records which of its columns anything actually READ.

    Projection proves a column is delivered; it cannot say whether the column is protected.
    A read is recorded only when the key is PRESENT: `t.get("album")` on a row that has no
    album returned None, which is evidence the column is unprotected, not evidence it is used.
    Counting those reads is what let `album` — the column that started all of this — vanish
    from the unread list while only one fixture in the suite carried it.
    """

    __slots__ = ("_c",)

    def __init__(self, data, c):
        super().__init__(data)
        self._c = c

    def _saw(self, k):
        if super().__contains__(k):
            self._c["read"].add(k)

    def __getitem__(self, k):
        self._saw(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._saw(k)
        return super().get(k, default)


def _project(row: dict, c: dict) -> dict:
    keep = c["selected"] | c["allow"]
    if ALL in keep:
        c["rows"] += 1
        return _Row(row, c)
    if row and not (set(row) & keep):
        # No overlap at all: PostgREST returns exactly what was selected, so this method must
        # transform its rows before returning them. Projecting would empty every row silently.
        c["transformed"] = True
        return row
    c["seen"].update(k for k in row if k not in keep)
    c["rows"] += 1
    return _Row({k: v for k, v in row.items() if k in keep}, c)


def _wrap(rows, origin: str):
    """Project these rows through the production select, recording what it dropped."""
    c = _CONTRACTS[origin]
    c["called"] = True
    if isinstance(rows, dict):
        return _project(rows, c)
    if isinstance(rows, list):
        return [_project(r, c) if isinstance(r, dict) else r for r in rows]
    if isinstance(rows, tuple):
        return tuple(_project(r, c) if isinstance(r, dict) else r for r in rows)
    return rows


def is_projected(rows) -> bool:
    """Did these rows actually come back through a bound double?

    `report()` cannot answer this per call site: once ANY method is exercised, a run where one
    particular fixture quietly stopped flowing through the double still looks fully covered —
    and that is the precise regression this module was built after. So the helper that hands
    fixtures to a pass asserts its own contract with this, which turns the bypass from an
    invisible coverage loss into a failing check.
    """
    rows = rows if isinstance(rows, (list, tuple)) else [rows]
    return bool(rows) and all(isinstance(r, _Row) for r in rows if isinstance(r, dict))


def bind(double: type, rel_path: str, class_name: str, allow: dict | None = None) -> int:
    """Wire every method of `double` that mirrors a select-bearing production method.

    Idempotent: binding the same class twice neither stacks a second wrapper (which would count
    every row twice) nor resets what the first run accumulated.

    `allow` maps a method name to keys the double may legitimately carry that the select does
    not return. Keep it empty unless a real case turns up; each entry is a hole in the check.
    """
    bound = 0
    for name, cols in _select_bearing(rel_path, class_name).items():
        origin = f"{class_name}.{name}"
        _CONTRACTS.setdefault(origin, {
            "selected": cols, "seen": set(), "read": set(), "rows": 0,
            "called": False, "bound": False, "transformed": False,
            "allow": set((allow or {}).get(name, ())),
        })
        fn = getattr(double, name, None)
        if fn is None or not callable(fn):
            continue
        _CONTRACTS[origin]["bound"] = True
        bound += 1
        if (id(double), name) in _WRAPPED:
            continue
        _WRAPPED.add((id(double), name))

        def _make(inner, origin=origin):
            def wrapper(*a, **kw):
                return _wrap(inner(*a, **kw), origin)
            wrapper.__name__ = getattr(inner, "__name__", "wrapped")
            return wrapper

        setattr(double, name, _make(fn))
    return bound


def report() -> tuple[bool, str]:
    """(ok, detail) — fails when the MECHANISM is broken, and maps coverage otherwise.

    The verdict on any single column is delivered by the suite: a column missing from a select
    is projected out of the double's rows, so whichever checks depend on it go red by
    themselves. What belongs here is only what a green suite cannot say about itself.
    """
    if not _CONTRACTS:
        return False, "no contracts registered - bind() was never called"

    blind = sorted(o for o, c in _CONTRACTS.items() if c["bound"] and not c["selected"])
    if blind:
        return False, (f"selects nothing parseable, so the check is blind here: {blind} "
                       f"- a `.select(VARIABLE)` has to be spelled out for this to work")

    exercised = [o for o, c in _CONTRACTS.items() if c["called"]]
    if not exercised:
        return False, ("nothing was routed THROUGH the double - every fixture reached its pass "
                       "directly, which is the regression this check exists to catch")

    bound_n = sum(1 for c in _CONTRACTS.values() if c["bound"])
    idle = [o.split(".", 1)[1] for o, c in sorted(_CONTRACTS.items())
            if c["bound"] and not c["called"]]
    unbound = [o.split(".", 1)[1] for o, c in sorted(_CONTRACTS.items()) if not c["bound"]]
    shaped = [o.split(".", 1)[1] for o, c in sorted(_CONTRACTS.items()) if c["transformed"]]
    dropped = {o.split(".", 1)[1]: sorted(c["seen"])
               for o, c in sorted(_CONTRACTS.items()) if c["seen"]}
    # Only where rows were actually returned: a double that handed back [] read nothing, and
    # calling that "unread columns" would bury the real signal under empty defaults.
    unread = {o.split(".", 1)[1]: sorted(c["selected"] - c["read"])
              for o, c in sorted(_CONTRACTS.items())
              if c["rows"] and (c["selected"] - c["read"])}

    detail = f"{len(exercised)}/{bound_n} bound selects exercised"
    if unbound:
        detail += f"; not in the double ({len(unbound)}): {unbound}"
    if idle:
        detail += f"; bound but never called: {idle}"
    if shaped:
        detail += f"; TRANSFORMS its rows, not projected: {shaped}"
    if dropped:
        detail += f"; projected away {dropped}"
    if unread:
        detail += f"; delivered but no check reads: {unread}"
    return True, detail
