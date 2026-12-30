"""Offline unit verification of ADR-0018 — global Shazam token bucket + MBID enrichment
policy. No network, no stack: MusicBrainz and supabase are stubbed.

Checks:
  1. TokenBucket — burst passes instantly, sustained rate is enforced, concurrent
     acquirers share ONE budget (the cross-job property).
  2. enrich_recording_mbids — cache hit costs zero MB calls; 1:many picks the first
     and stores all candidates; not_found is cached; network errors are NOT cached;
     resolved MBID lands on every track sharing the ISRC.

Run:  PYTHONPATH="worker;." worker/venv/Scripts/python tooling/verify_music_canon_unit.py
"""
import asyncio
import os
import sys
import time
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)

from app.core.ratelimit import TokenBucket  # noqa: E402
from app.pipeline import mbid as M  # noqa: E402

failures: list[str] = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


# ---------------------------------------------------------------- fake supabase
class _Q:
    def __init__(self, store, table):
        self.store, self.table_name, self.f = store, table, {}
        self._update = None
        self._upsert = None

    def select(self, *_):
        return self

    def eq(self, k, v):
        self.f[k] = v
        return self

    def is_(self, k, v):
        self.f[k] = None
        return self

    def neq(self, k, v):
        self.f[("neq", k)] = v
        return self

    def limit(self, n):
        return self

    def update(self, patch):
        self._update = patch
        return self

    def upsert(self, row, **kw):
        self._upsert = row
        return self

    def execute(self):
        rows = self.store.setdefault(self.table_name, [])
        if self._upsert is not None:
            key = self._upsert["isrc"]
            rows[:] = [r for r in rows if r.get("isrc") != key]
            rows.append(dict(self._upsert))
            return SimpleNamespace(data=[self._upsert])
        if self._update is not None:
            hit = [r for r in rows if all(r.get(k) == v for k, v in self.f.items())]
            for r in hit:
                r.update(self._update)
            return SimpleNamespace(data=hit)
        out = []
        for r in rows:
            ok = True
            for k, v in self.f.items():
                if isinstance(k, tuple):  # ("neq", col) — our only neq is "isrc not null"
                    ok &= r.get(k[1]) is not None
                else:
                    ok &= r.get(k) == v
            if ok:
                out.append(dict(r))
        return SimpleNamespace(data=out)


class FakeClient:
    def __init__(self, store): self.store = store
    def table(self, name): return _Q(self.store, name)


def settings():
    return SimpleNamespace(
        mbid_enrichment_enabled=True, musicbrainz_base_url="http://mb",
        musicbrainz_rate_s=0.0, musicbrainz_timeout_s=5.0, musicbrainz_user_agent="t",
    )


async def main():
    print("1. TokenBucket")
    b = TokenBucket(rate=10.0, burst=3)
    t0 = time.monotonic()
    for _ in range(3):
        await b.acquire()
    burst_t = time.monotonic() - t0
    check("burst of 3 is instant", burst_t < 0.05, f"{burst_t:.3f}s")
    t1 = time.monotonic()
    await asyncio.gather(*(b.acquire() for _ in range(5)))  # 5 more @10/s ≈ >=0.4s
    sustained = time.monotonic() - t1
    check("sustained rate enforced across concurrent acquirers", sustained >= 0.35,
          f"{sustained:.3f}s for 5 tokens @10/s")

    print("2. MBID enrichment policy")
    calls = []

    def fake_lookup(isrc, s):
        calls.append(isrc)
        return {"ISRC1": ["mbid-a", "mbid-b"], "ISRC2": [], "ISRC3": ["mbid-c"]}.get(isrc, [])

    M._musicbrainz_lookup = fake_lookup
    store = {
        "tracks": [
            {"id": "t1", "recording_id": "r1", "isrc": "ISRC1", "mbid": None},
            {"id": "t2", "recording_id": "r1", "isrc": "isrc1", "mbid": None},  # same, lowercase
            {"id": "t3", "recording_id": "r1", "isrc": "ISRC2", "mbid": None},
            {"id": "t4", "recording_id": "r1", "isrc": None, "mbid": None},
        ],
        "isrc_mbid_cache": [{"isrc": "ISRC3", "mbid": "mbid-c", "status": "resolved"}],
    }
    client = FakeClient(store)
    counts = M.enrich_recording_mbids(client, "r1", settings())
    check("one MB call per distinct ISRC (case-folded)", calls == ["ISRC1", "ISRC2"],
          f"calls={calls}")
    check("1:many -> first MBID chosen", store["tracks"][0]["mbid"] == "mbid-a")
    check("same ISRC tracks all enriched", store["tracks"][1]["mbid"] == "mbid-a")
    check("candidates audited in cache",
          next(r for r in store["isrc_mbid_cache"] if r["isrc"] == "ISRC1")["candidates"]
          == ["mbid-a", "mbid-b"])
    check("not_found cached", any(r["isrc"] == "ISRC2" and r["status"] == "not_found"
                                  for r in store["isrc_mbid_cache"]))
    check("counts", counts["mbid_resolved"] == 2 and counts["mbid_not_found"] == 1)

    calls.clear()
    counts2 = M.enrich_recording_mbids(client, "r1", settings())
    check("second pass: zero MB calls (tracks enriched or cached)", calls == [],
          f"calls={calls}, counts={counts2}")

    def err_lookup(isrc, s):
        calls.append(isrc)
        raise RuntimeError("MB down")

    M._musicbrainz_lookup = err_lookup
    store["tracks"].append({"id": "t5", "recording_id": "r1", "isrc": "ISRC9", "mbid": None})
    c3 = M.enrich_recording_mbids(client, "r1", settings())
    check("error counted, NOT cached", c3["mbid_errors"] == 1
          and not any(r["isrc"] == "ISRC9" for r in store["isrc_mbid_cache"]))

    # --- RC-3: _same_act, the guard that decides whether MB's act is OUR act ------
    # Every case is a row this pass met on the two hand-split shows. The permissive guard it
    # replaces (`announce._artist_ok`, written to VALIDATE a proposal a human reviews) turned
    # «Towa Tei & UA» into "TOWA TEI" on the first dry run and attached the solo artist's
    # mbid - a collaboration collapsed into one act, which ADR-0016 §5 forbids outright.
    from app.pipeline.mbid import _same_act

    for want, got, expect, why in (
        ("Martires Del Compas", "Mártires del Compás", True, "accents and case only"),
        ("Lena Franca", "Lena França", True, "a cedilla"),
        ("The Frank & Walters", "The Frank and Walters", True, "& is and"),
        ("The Ladytron", "Ladytron", False, "an article CHANGES the act - Les Paul / Paul"),
        ("Les Paul", "Paul", False, "the article rule accepted this; it is a different person"),
        ("El Guincho", "Guincho", False, "same trap in Spanish"),
        ("!!!", "+/-", False, "two real acts that BOTH fold to nothing"),
        ("Зоопарк", "Зоопарк", True, "Cyrillic must match itself"),
        ("Warm", "Warm", True, "identical"),
        ("Towa Tei & UA", "TOWA TEI", False, "a COLLABORATION collapsed into one act"),
        ("Zoopark", "Зоопарк", False, "a cross-script link is a moderator's call"),
        ("Appliance", "Appliances", False, "a different word"),
        ("Pierre Bastien", "Pierre Bastien Ensemble", False, "a different act"),
        ("", "Anything", False, "no name is not a match"),
    ):
        check(f"_same_act {want!r} vs {got!r} -> {expect} ({why})",
              _same_act(want, got) is expect)

    print()
    if failures:
        print(f"FAILED: {failures}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
