"""Offline unit verification of the M2 entity layer — runs the real
`app.pipeline.entities` + the runner's resolution algorithm against STUBS
(no Ollama, no stack, no DB needed).

Checks:
  1. JSON-mode parsing — valid items kept, junk dropped, roles coerced.
  2. normalize_key / slugify — case, ё->е, punctuation, accents, whitespace.
  3. merge_candidates — cross-chunk dedup, modal role, shortest topic, caps.
  4. resolution — slug hit / trigram hit / create paths; people propose-only;
     music matched against tracks; clear-pass idempotency (confirmed survives).

Run:  PYTHONPATH="worker;." worker/venv/Scripts/python tooling/verify_entities_unit.py
"""
import asyncio
import os
import sys
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tooling"))

from _repo_contract import bind as _contract_bind  # noqa: E402
from _repo_contract import is_projected as _is_projected  # noqa: E402
from _repo_contract import report as _contract_report  # noqa: E402
from app.pipeline import entities as E  # noqa: E402
from app.pipeline.runner import PipelineRunner  # noqa: E402

from shared.contracts.extraction import EntityCandidates, PersonCandidate  # noqa: E402

failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def settings(**over):
    base = dict(
        entity_max_people=10, entity_max_topics=10, entity_max_music=20,
        entity_topic_sim_threshold=0.45, entity_person_sim_threshold=0.55,
        entity_artist_sim_threshold=0.6,
    )
    base.update(over)
    return SimpleNamespace(**base)


class StubLLM:
    """Returns canned JSON per call (cycled)."""

    def __init__(self, answers: list[str]):
        self.answers = answers
        self.calls = 0

    async def generate(self, prompt, system=None, format=None, **_):
        assert format == "json", "extraction must request JSON mode"
        out = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return out

    async def available(self):
        return True


class FakeRepo:
    """In-memory stand-in for EntitiesRepository."""

    def __init__(self, hosts=None, topics=None, tracks=None, artists=None):
        self.hosts = hosts or []          # [{id,name,sim}] returned by trigram match
        self.topics = {t["slug"]: t for t in (topics or [])}
        self.tracks = tracks or []        # [{id?, artist, title, isrc, artist_id?}]
        self.artists = {a["slug"]: a for a in (artists or [])}
        self.topic_links: dict[tuple, dict] = {}
        self.people: dict[tuple, dict] = {}
        self.mentions: dict[tuple, dict] = {}
        self._next = 0

    def clear_llm_links(self, rid):
        self.topic_links = {
            k: v for k, v in self.topic_links.items()
            if not (v["source"] == "llm" and v["status"] != "confirmed")
        }
        self.people = {
            k: v for k, v in self.people.items()
            if not (v["source"] == "llm" and v["status"] != "confirmed")
        }
        # ADR-0036 §2: only PROPOSED ner mentions are cleared (rejected/confirmed survive).
        self.mentions = {
            k: v for k, v in self.mentions.items()
            if not (v["source"] == "ner" and v["status"] == "proposed")
        }

    def find_topic_by_slug(self, slug):
        return self.topics.get(slug)

    def match_topics(self, name, limit=5):
        out = []
        for t in self.topics.values():
            if t.get("trgm_sim_for") == E.normalize_key(name):
                out.append({**t, "sim": t.get("sim", 0.9)})
        return sorted(out, key=lambda x: -x["sim"])[:limit]

    def create_topic(self, name, slug):
        self._next += 1
        row = {"id": f"topic-{self._next}", "name": name, "slug": slug, "status": "active"}
        self.topics[slug] = row
        return row

    def link_topic(self, rid, topic_id, surface_forms, confidence=None):
        key = (rid, topic_id)
        if key not in self.topic_links:  # ignore_duplicates semantics
            self.topic_links[key] = {
                "source": "llm", "status": "confirmed", "surface_forms": surface_forms,
                "confidence": confidence,
            }

    def match_hosts_by_name(self, name, limit=5):
        key = E.normalize_key(name)
        return [h for h in self.hosts if h["key"] == key][:limit]

    def insert_person(self, rid, name, role, host_id, confidence=None, surface_forms=None,
                      is_musician=False):
        key = (rid, name)
        if key not in self.people:
            self.people[key] = {
                "source": "llm", "status": "proposed", "role": role, "host_id": host_id,
                "confidence": confidence, "surface_forms": surface_forms or [],
                "is_musician": is_musician,
            }

    def get_tracks(self, rid):
        return self.tracks

    # RC-4 person-gate context. Defaults are deliberately EMPTY so the existing checks
    # exercise the gate's no-evidence path: with no title, no spans and no transcript the
    # gate must keep everything it is given.
    def get_recording_title(self, rid):
        return getattr(self, "title", "")

    # D4: default to nothing to link, so the existing checks exercise the no-op path.
    def people_for_linking(self, rid):
        return getattr(self, "link_people", [])

    def set_person_artist(self, person_id, artist_id):
        self.linked = getattr(self, "linked", [])
        self.linked.append((person_id, artist_id))

    def get_transcript_spans(self, rid):
        return getattr(self, "segments", [])

    # --- artists (M3a) ---
    def tracks_missing_artist(self, rid):
        return [t for t in self.tracks
                if t.get("artist") and not t.get("artist_id") and t.get("id")]

    def find_artist_by_slug(self, slug):
        return self.artists.get(slug)

    def match_artists(self, name, limit=5):
        key = E.normalize_key(name)
        return [a for a in self.artists.values()
                if a.get("trgm_sim_for") == key][:limit]

    def create_artist(self, name, slug):
        self._next += 1
        row = {"id": f"artist-{self._next}", "name": name, "slug": slug, "status": "active"}
        self.artists[slug] = row
        return row

    def set_track_artist(self, track_id, artist_id):
        for t in self.tracks:
            if t.get("id") == track_id:
                t["artist_id"] = artist_id

    # --- artist mentions (ADR-0036 §2) ---
    def insert_artist_mention(self, rid, name, surface_forms, artist_id, confidence=None):
        key = (rid, name)
        if key not in self.mentions:  # ignore_duplicates semantics
            self.mentions[key] = {
                "source": "ner", "status": "proposed", "surface_forms": surface_forms,
                "artist_id": artist_id, "confidence": confidence,
            }


# Bind the double to the production selects. From here every FakeRepo method that mirrors a
# select-bearing `EntitiesRepository` method records the keys its rows carry, and the check at
# the end of `main` fails if any of them is a column PostgREST would never return.
_contract_bind(FakeRepo, "worker/app/repositories/entities_repo.py", "EntitiesRepository")


def via_repo(rows):
    """Hand a pass its rows the way production does — THROUGH the repository double.

    Building fixture dicts inline and passing them straight to a pure function is what let
    `get_tracks` ship without `artist_id`: the fixture carried the key, so every check was
    green while the live pass linked nobody. Routed through the double, `_repo_contract`
    projects the rows through the production select, so a column dropped from that select
    disappears here too and the behavioural checks fail on their own — the bug is REPRODUCED,
    not merely reported by a meta-check.
    """
    out = FakeRepo(tracks=rows).get_tracks("r1")
    # Assert the round trip actually happened. Without this, anyone who "simplifies" this
    # helper back to `return rows` silently un-projects every fixture below and the suite stays
    # green — which is exactly how the contract went unconsulted the first time.
    assert _is_projected(out), "via_repo did not project - the double is being bypassed"
    return out


async def main() -> None:
    s = settings()

    print("1. normalize_key / slugify")
    check("ё->е + casefold", E.normalize_key("Сёстры РОК-н-ролла!") == "сестры рок н ролла")
    check("slugify hyphenates", E.slugify("История  Радио") == "история-радио")
    check("punctuation stripped", E.normalize_key("a.c/d-c") == "a c d c")

    print("2. JSON parse (stub answers)")
    good = (
        '{"people": [{"name": "Сева Новгородцев", "role": "host"}, {"name": "", '
        '"role": "guest"}, {"name": "Иван", "role": "dj"}], "topics": ["рок", " ", 42], '
        '"music": [{"artist": "Kino", "title": "Gruppa krovi"}, {"artist": "X"}]}'
    )
    llm = StubLLM([good])
    E.get_llm = lambda: llm
    cand = await E.extract_entities(["часть один"], s)
    check("valid person kept, blank dropped", len(cand.people) == 2,
          f"people={[p.name for p in cand.people]}")
    check("unknown role coerced", cand.people[1].role == "mentioned")
    check("junk topics dropped", cand.topics == ["рок"])
    check("incomplete music dropped", len(cand.music) == 1)
    llm_bad = StubLLM(["not json at all"])
    E.get_llm = lambda: llm_bad
    empty = await E.extract_entities(["x"], s)
    check("non-JSON -> empty candidates", empty == EntityCandidates())

    print("2b. host self-ID gate (D2b)")

    def host_names(people):
        return [p.name for p in people if p.role == "host"]

    # a self-ID cue directly before the name -> host kept (Exotica + RU "у микрофона X")
    g = E.gate_host_self_id(
        [PersonCandidate(name="Андрей Борисов", role="host")],
        "в эфире «Экзотика». У микрофона, как всегда, Андрей Борисов. Сегодня в программе…",
    )
    check("self-introduced host kept (у микрофона X)", host_names(g) == ["Андрей Борисов"])
    g = E.gate_host_self_id(
        [PersonCandidate(name="John Peel", role="host")],
        "You're listening to John Peel on Radio 1.",
    )
    check("self-introduced host kept (EN cue)", host_names(g) == ["John Peel"])
    # no cue near the name -> the LLM mislabeled a mentioned artist; demote to `mentioned`
    g = E.gate_host_self_id(
        [PersonCandidate(name="Ian North", role="host")],
        "Lonnie and the Devotions, and many others. Ian North starts with a track from the LP.",
    )
    check("ungrounded host demoted to mentioned",
          host_names(g) == [] and any(p.name == "Ian North" and p.role == "mentioned" for p in g))
    # a cue AFTER the name is an attribution, not an introduction -> still demoted
    g = E.gate_host_self_id(
        [PersonCandidate(name="A. Moore", role="host")],
        "That's A. Moore, as in more or less. And this is the next one.",
    )
    check("cue after the name does not count", host_names(g) == [])
    # a cue too far before the name (> window) is a track intro, not a self-ID -> demoted
    far = "this is a track by " + ("la " * 30) + "Ian North"
    g = E.gate_host_self_id([PersonCandidate(name="Ian North", role="host")], far)
    check("distant cue does not count", host_names(g) == [])
    # non-host roles are never touched; no host present is a pure no-op
    g = E.gate_host_self_id(
        [PersonCandidate(name="Guest G", role="guest"),
         PersonCandidate(name="M", role="mentioned")],
        "no cues anywhere in this text",
    )
    check("non-host roles untouched", [p.role for p in g] == ["guest", "mentioned"])

    print("3. merge_candidates")
    a = E._parse_chunk('{"people": [{"name": "Сева Новгородцев", "role": "host"}], '
                       '"topics": ["история радио в России"], "music": []}')
    b = E._parse_chunk('{"people": [{"name": "СЕВА НОВГОРОДЦЕВ", "role": "guest"}, '
                       '{"name": "Сева Новгородцев", "role": "host"}], '
                       '"topics": ["История  радио в России!"], '
                       '"music": [{"artist": "Кино", "title": "Группа крови"}]}')
    merged = E.merge_candidates([a, b], s)
    check("people deduped across chunks", len(merged.people) == 1)
    check("modal role wins (2x host vs 1x guest)", merged.people[0].role == "host")
    check("topics deduped by normalized key", len(merged.topics) == 1)
    check("caps applied", len(E.merge_candidates(
        [E._parse_chunk('{"people": [], "topics": ' +
                        str([f"тема {i}" for i in range(30)]).replace("'", '"') +
                        ', "music": []}')], s).topics) == 10)
    # artist/album/song/person names must NOT leak into topics (the "artist-as-topic" filter)
    poll = E._parse_chunk(
        '{"people": [{"name": "Андрей Борисов", "role": "host"}], '
        '"topics": ["kula shaker", "андрей борисов", "natural magick", "психоделический рок"], '
        '"music": [{"artist": "Kula Shaker", "title": "Natural Magick"}]}'
    )
    filtered = E.merge_candidates([poll], s)
    fkeys = [E.normalize_key(t) for t in filtered.topics]
    check("topic == music artist dropped", "kula shaker" not in fkeys)
    check("topic == music title dropped", "natural magick" not in fkeys)
    check("topic == person name dropped", all("борисов" not in k for k in fkeys))
    check("real topic survives the filter",
          any(E.normalize_key(t) == "психоделическии рок" for t in filtered.topics),
          f"topics={filtered.topics}")
    # descriptor-wrapped names ('американская группа The Good Life', 'песня Empty Bed') dropped too
    poll2 = E._parse_chunk(
        '{"people": [], "topics": ["американская группа The Good Life", "песня Empty Bed", '
        '"французская музыка"], "music": [{"artist": "The Good Life", "title": "Empty Bed"}]}'
    )
    f2 = [E.normalize_key(t) for t in E.merge_candidates([poll2], s).topics]
    check("descriptor + artist name dropped", all("good life" not in k for k in f2))
    check("descriptor + song name dropped", all("empty bed" not in k for k in f2))
    poll2_topics = E.merge_candidates([poll2], s).topics
    check("genre theme survives descriptors",
          any(E.normalize_key(t) == "французская музыка" for t in poll2_topics),
          f"topics={f2}")
    # topic_is_name catches album names via the tracklist (resolver path)
    check("album name flagged via tracklist",
          E.topic_is_name("альбом Блэкаут", ["The Good Life", "Empty Bed", "Блэкаут"]))
    check("work descriptor flagged with NO names",
          E.topic_is_name("альбом 'Тринити Неон'", []) and E.topic_is_name("песня Аэроплан", []))
    check("performer-role word flagged with NO names",
          E.topic_is_name("французская группа Мэллоу", [])
          and E.topic_is_name("певица Рокет Равере", []))
    check("plain genre not flagged",
          not E.topic_is_name("французская музыка", ["The Good Life"])
          and not E.topic_is_name("музыка из Мали", []))

    print("4. resolution (FakeRepo)")
    repo = FakeRepo(
        hosts=[{"id": "host-1", "name": "Сева Новгородцев",
                "key": E.normalize_key("Сева Новгородцев"), "sim": 0.95}],
        topics=[{"id": "topic-0", "name": "рок-музыка", "slug": "рок-музыка",
                 "status": "active", "trgm_sim_for": E.normalize_key("рок музыка"),
                 "sim": 0.8}],
        tracks=[{"artist": "Кино", "title": "Группа Крови", "isrc": "RUA1"}],
    )
    cand = EntityCandidates.model_validate({
        "people": [{"name": "Сева Новгородцев", "role": "host"},
                   {"name": "Неизвестный Гость", "role": "guest"}],
        "topics": ["рок-музыка", "рок музыка", "новая тема"],
        "music": [{"artist": "КИНО", "title": "группа крови"},
                  {"artist": "ABBA", "title": "SOS"}],
    })
    counts = PipelineRunner._resolve_entities_sync(repo, "rec-1", cand, s)
    check("slug + trigram link to ONE existing topic",
          len([k for k in repo.topic_links if k[1] == "topic-0"]) == 1)
    check("unknown topic created", counts["topics_created"] == 1
          and any(t["name"] == "новая тема" for t in repo.topics.values()))
    check("people proposed only", counts["people_proposed"] == 2
          and all(p["status"] == "proposed" for p in repo.people.values()))
    check("known host proposed via trigram",
          repo.people[("rec-1", "Сева Новгородцев")]["host_id"] == "host-1")
    check("unknown person -> no host_id",
          repo.people[("rec-1", "Неизвестный Гость")]["host_id"] is None)
    check("music matched case/ё-insensitively", counts["music_matched"] == 1)
    # ADR-0033: the trigram match confidence is persisted (editor-only observability), and the
    # surface form is kept for the inline proper-noun anchor.
    check("host-match confidence persisted on the proposed person",
          repo.people[("rec-1", "Сева Новгородцев")]["confidence"] is not None
          and repo.people[("rec-1", "Сева Новгородцев")]["surface_forms"] == ["Сева Новгородцев"])
    check("exact-slug topic gets confidence=1.0",
          any(v.get("confidence") == 1.0 for v in repo.topic_links.values()))

    print("4b. artists canon (M3a)")
    repo.tracks = [
        {"id": "tr1", "artist": "Кино", "title": "Группа Крови", "artist_id": None},
        {"id": "tr2", "artist": "КИНО!", "title": "Перемен", "artist_id": None},
        {"id": "tr3", "artist": "KMFDM", "title": "Megalomaniac", "artist_id": None},
        {"id": "tr4", "artist": None, "title": "x", "artist_id": None},
    ]
    counts_a = PipelineRunner._resolve_entities_sync(repo, "rec-1", cand, s)
    check("same-slug artists collapse to one entity",
          repo.tracks[0]["artist_id"] == repo.tracks[1]["artist_id"]
          and repo.tracks[0]["artist_id"] is not None)
    check("distinct artist gets its own entity",
          repo.tracks[2]["artist_id"] not in (None, repo.tracks[0]["artist_id"]))
    check("artist counts", counts_a["artists_created"] == 2
          and counts_a["artists_linked"] == 3,
          f"created={counts_a['artists_created']} linked={counts_a['artists_linked']}")
    check("null-artist track untouched", repo.tracks[3]["artist_id"] is None)
    counts_a2 = PipelineRunner._resolve_entities_sync(repo, "rec-1", cand, s)
    check("artists pass idempotent (all linked, nothing recreated)",
          counts_a2["artists_created"] == 0 and counts_a2["artists_linked"] == 0)

    print("4c. artist mentions (ADR-0036 §2)")
    repo.artists["black-flag"] = {"id": "artist-bf", "name": "Black Flag",
                                  "slug": "black-flag", "status": "active"}
    repo.artists["ramones"] = {"id": "artist-r", "name": "Ramones", "slug": "ramones",
                               "status": "active", "sim": 0.72,
                               "trgm_sim_for": E.normalize_key("The Ramones")}
    repo.artists["devo"] = {"id": "artist-d", "name": "Devo", "slug": "devo",
                            "status": "merged"}
    cand_m = cand.model_copy(update={"artist_mentions": [
        {"name": "Black Flag", "surface_forms": ["Black Flag", "Black Flag's"]},
        {"name": "The Ramones", "surface_forms": ["The Ramones"]},
        {"name": "Squatweiler", "surface_forms": ["Squatweiler"]},
        {"name": "Devo", "surface_forms": ["Devo"]},
        {"name": "Кино", "surface_forms": ["Кино"]},  # already a tracklist artist
    ]})
    cand_m = EntityCandidates.model_validate(cand_m.model_dump())
    counts_m = PipelineRunner._resolve_entities_sync(repo, "rec-1", cand_m, s)
    check("tracklist-artist mention skipped, rest proposed",
          counts_m["artist_mentions_proposed"] == 4
          and ("rec-1", "Кино") not in repo.mentions,
          f"proposed={counts_m['artist_mentions_proposed']}")
    check("slug hit links canon with confidence 1.0",
          repo.mentions[("rec-1", "Black Flag")]["artist_id"] == "artist-bf"
          and repo.mentions[("rec-1", "Black Flag")]["confidence"] == 1.0)
    # E1: the row is keyed by the CANON name once linked ("Ramones"), not by what the ASR
    # heard ("The Ramones") — a mention that carries an artist_id and its mbid must not be
    # published under a different label. The spoken form stays in surface_forms.
    _ram = repo.mentions[("rec-1", "Ramones")]
    check("trigram hit links canon with its sim",
          _ram["artist_id"] == "artist-r" and _ram["confidence"] == 0.72)
    check("E1 linked mention is stored under the canon name",
          ("rec-1", "The Ramones") not in repo.mentions)
    check("E1 the spoken form survives as a surface form",
          "The Ramones" in (_ram.get("surface_forms") or []),
          str(_ram.get("surface_forms")))
    check("unmatched mention stays UNLINKED (speech never creates canon)",
          repo.mentions[("rec-1", "Squatweiler")]["artist_id"] is None
          and not any(a.get("name") == "Squatweiler" for a in repo.artists.values()))
    check("merged canon row is not linked",
          repo.mentions[("rec-1", "Devo")]["artist_id"] is None)
    # A moderator-rejected mention survives the clear-pass AND blocks re-proposal.
    repo.mentions[("rec-1", "Squatweiler")]["status"] = "rejected"
    PipelineRunner._resolve_entities_sync(repo, "rec-1", cand_m, s)
    check("rejected mention survives re-run and blocks re-insert",
          repo.mentions[("rec-1", "Squatweiler")]["status"] == "rejected")

    print("5. idempotency (clear-pass)")
    repo.people[("rec-1", "Сева Новгородцев")]["status"] = "confirmed"  # moderator acted
    counts2 = PipelineRunner._resolve_entities_sync(repo, "rec-1", cand, s)
    check("re-run doesn't duplicate links",
          len(repo.topic_links) == len([k for k in repo.topic_links])
          and counts2["topics_linked"] == counts["topics_linked"])
    check("confirmed person survives the re-run",
          repo.people[("rec-1", "Сева Новгородцев")]["status"] == "confirmed")

    print()

    # --- E1: a linked mention is stored under the CANON name -----------------------------
    # REC-0f9d2aa6 published «The Frank and Walter» linked to *The Frank & Walters*
    # (trigram 0.696) and «D-Line» linked to *Deee-Lite* carrying its real MusicBrainz id.
    # The linker was right and the public label was wrong, with an mbid behind it making the
    # wrong label look authoritative.
    from app.pipeline.entities import mention_display

    name, forms = mention_display(
        "The Frank and Walter", ["The Frank and Walter"], "The Frank & Walters")
    check("E1 linked mention takes the canon name", name == "The Frank & Walters", name)
    check("E1 the spoken form is never lost", "The Frank and Walter" in forms, str(forms))

    name2, forms2 = mention_display("Малако", None, None)
    check("E1 an UNLINKED mention keeps the spoken name", name2 == "Малако", name2)
    check("E1 unlinked still anchors on what was said", forms2 == ["Малако"], str(forms2))

    name3, forms3 = mention_display("Малако", ["Малако"], "   ")
    check("E1 a blank canon name does not blank the mention", name3 == "Малако", name3)

    name4, forms4 = mention_display("Moloko", ["Малако", "Moloko"], "Moloko")
    check("E1 surface forms are not duplicated", forms4.count("Moloko") == 1, str(forms4))
    check("E1 every spoken variant is kept for the anchor", "Малако" in forms4, str(forms4))
    # --- RC-4: the person gate (D1/D2/D3) ---------------------------------------
    # Every case below is a row that WAS in `recording_people` on one of the two
    # hand-split shows, or a row that must never leave it. Measured, not invented.
    from app.pipeline.entities import gate_people, person_occurrences

    def cand(name, forms=None):
        return SimpleNamespace(name=name, surface_forms=forms or [name])

    TITLE = "ФМ Достоевский — Эфир от 12 07 2000 года"
    titles = ["Woman", "Nganga kisi (feat. Makina Loca)", "Emily",
              "Reaper (Don't Fear This Child)"]
    keep_me = [
        cand("А.К. Троицкий"),      # the host
        cand("Дима Бриль"),               # a real guest
        cand("Пьер Бастиен"), # a musician
        cand("Raisin"),   # Roisin Murphy, mis-transcribed - a PERSON, not junk
    ]
    drop_me = [
        cand("Достоевский"),          # D1 show name
        cand("Ф.М. Достоевский"),  # D1 with initials
        cand("Woman"),                                    # D2 exact title
        cand("Эмили"),      # D2 title across scripts (Emily)
        cand("Нганга киси"),  # D2 title inside a feat.
        cand("Макина Лока"),    # D2 the feat. half
        cand("Ларек Ларек"),    # D3 echo
    ]
    kept, dropped = gate_people(keep_me + drop_me, show_name=TITLE, titles=titles)
    kept_names = {p.name for p in kept}
    for p in keep_me:
        check(f"gate KEEPS {p.name}", p.name in kept_names, str(sorted(kept_names)))
    reasons = {p.name: r for p, r in dropped}
    for p in drop_me:
        check(f"gate drops {p.name}", p.name in reasons, str(sorted(kept_names)))
    check("D1 is dropped as the show name",
          reasons.get("Достоевский") == "show_name",
          str(reasons))
    check("a feat. artist is recognised as part of the title",
          reasons.get("Макина Лока") == "track_title",
          str(reasons))

    # An ARTIST is not in the title pool: a musician named in speech is a real person and
    # belongs in the artist-mention path, never in the bin.
    kept2, _ = gate_people([cand("Ricardo Lemvo")], show_name=TITLE,
                           titles=titles + ["Ricardo Lemvo & Makina Loca"])
    check("an artist string alone never drops a person",
          [p.name for p in kept2] == ["Ricardo Lemvo"], str(kept2))

    # `lowercase`: written in lower case EVERYWHERE it is said. One capital anywhere keeps it.
    segs = [
        {"start": 879.9, "end": 882.3,
         "text": "Эта песня называется Woman, женщина"},
        {"start": 27.4, "end": 39.9,
         "text": "Ну а теперь ТОВТ живет у себя в Японии"},
    ]
    zh = cand("Женщина")
    tovt = cand("Товт")
    occ = person_occurrences([zh, tovt], segs)
    kept3, dropped3 = gate_people([zh, tovt], occurrences=occ)
    r3 = {p.name: r for p, r in dropped3}
    check("a word only ever written lower-case is not a person",
          r3.get(zh.name) == "lowercase", str(r3))
    check("an ALL-CAPS mid-sentence name survives",
          [p.name for p in kept3] == [tovt.name], str(kept3))

    # `sung`: only when EVERY occurrence sits deep inside a song. The margin exists because
    # the host talks over intros and outros (defect C1) and those words are his.
    inside = [{"start": 600.0, "end": 604.0, "text": "Ashi Kif"}]
    edge = [{"start": 492.0, "end": 496.0, "text": "Ashi Kif"}]
    ak = cand("Ashi Kif")
    _, d_in = gate_people([ak], music_spans=[(488.0, 671.0)],
                          occurrences=person_occurrences([ak], inside))
    k_edge, _ = gate_people([ak], music_spans=[(488.0, 671.0)],
                            occurrences=person_occurrences([ak], edge))
    check("a name heard deep inside a song is the singer's, not a person",
          [r for _, r in d_in] == ["sung"], str(d_in))
    check("a name at a song's edge is the host talking over it",
          [p.name for p in k_edge] == [ak.name], str(k_edge))

    # EVERY occurrence, not any: a name said once inside a song and once in the talk is a
    # name the host used. Mutation testing found the first draft green against `any`.
    both = inside + [{"start": 700.0, "end": 704.0, "text": "Ashi Kif"}]
    k_both, d_both = gate_people([ak], music_spans=[(488.0, 671.0)],
                                 occurrences=person_occurrences([ak], both))
    check("one mention outside the songs is enough to keep a name",
          [p.name for p in k_both] == [ak.name], str(d_both))

    # No evidence is never a reason: a candidate the transcript does not contain is kept.
    k_none, _ = gate_people([cand("Lee Hazlewood")], music_spans=[(0.0, 3000.0)],
                            occurrences=person_occurrences([cand("Lee Hazlewood")], []))
    check("silence about a candidate is not evidence against it",
          [p.name for p in k_none] == ["Lee Hazlewood"], str(k_none))

    # --- F4: the canon gate, and the counter-example that constrains it ----------
    # Real rows from N176. The false pair each ABUTS a better-corroborated neighbour; the
    # real single-window track is bounded by a DJ break and abuts nothing. "Drop
    # single-window runs" would delete the third one and is the rule that cost four real
    # tracks on N175.
    from app.pipeline.entities import contested_identities

    n176 = via_repo([
        {"id": "jah", "artist": "Jah levi & The Higher Reasoning",
         "start_sec": 460.7, "end_sec": 508.7, "match_windows": 1},
        {"id": "girl", "artist": "Girlfrendo",
         "start_sec": 508.7, "end_sec": 582.3, "match_windows": 2},
        {"id": "appl", "artist": "Appliance",
         "start_sec": 1362.7, "end_sec": 1470.7, "match_windows": 4},
        {"id": "fabr", "artist": "Fabrizio Pendesini",
         "start_sec": 1470.7, "end_sec": 1547.8, "match_windows": 1},
        {"id": "wide", "artist": "Widespread Panic",
         "start_sec": 1857.0, "end_sec": 1959.7, "match_windows": 3},
        {"id": "imp", "artist": "Impostor Orchestra",
         "start_sec": 2007.9, "end_sec": 2033.5, "match_windows": 1},
        {"id": "brok", "artist": "Broken Dog",
         "start_sec": 2049.9, "end_sec": 2231.1, "match_windows": 5},
    ])
    bad = contested_identities(n176)
    check("F4 the false track abutting a better-backed one is contested",
          "jah" in bad, str(sorted(bad)))
    check("F4 the second false track is contested too", "fabr" in bad, str(sorted(bad)))
    check("F4 a REAL single-window track bounded by talk is NOT contested",
          "imp" not in bad, str(sorted(bad)))
    check("F4 well-backed neighbours are never contested",
          not ({"girl", "appl", "wide", "brok"} & bad), str(sorted(bad)))

    # On EQUAL evidence the shorter span loses — that is the shape of the defect (a song's
    # opening seconds fingerprint as another record, so the phantom holds a fragment). This
    # is the real N176 pair: both single-window, Girlfrendo 74 s against Jah levi 48 s.
    tie = [dict(t) for t in n176[:2]]
    tie[1]["match_windows"] = 1
    tied = contested_identities(tie)
    check("F4 on equal evidence the fragment loses to the song", tied == {"jah"}, str(tied))

    # Equal on BOTH counts: no arbitrary winner, nothing contested. Rejecting both would
    # delete a real act as readily as a false one.
    even = [dict(t) for t in n176[:2]]
    even[1]["match_windows"] = 1
    even[1]["end_sec"] = even[1]["start_sec"] + (
        float(even[0]["end_sec"]) - float(even[0]["start_sec"]))
    check("F4 a genuine tie contests nothing",
          not contested_identities(even), str(contested_identities(even)))

    # A gap as small as a second is still a gap: only spans that SHARE a boundary compete.
    apart = [dict(t) for t in n176[:2]]
    apart[1]["start_sec"] = 510.0
    check("F4 a real gap between two songs is not a contest",
          not contested_identities(apart), str(contested_identities(apart)))

    # NULL means UNKNOWN, never weak — rows written before the column existed are inert.
    old_rows = [{**t, "match_windows": None} for t in n176]
    check("F4 pre-column rows are never rejected on unknown evidence",
          not contested_identities(old_rows), str(contested_identities(old_rows)))
    half = [dict(t) for t in n176[:2]]
    half[0]["match_windows"] = None
    check("F4 an unknown never loses a comparison",
          not contested_identities(half), str(contested_identities(half)))

    # Same act on both sides of an energy split is not a contest — that is F2, a merge.
    same = [dict(t) for t in n176[:2]]
    same[0]["artist"] = "Girlfrendo"
    check("F4 one song split in two does not contest itself",
          not contested_identities(same), str(contested_identities(same)))

    # --- regressions from the 2026-09-08 code review ----------------------------
    # A show can be NAMED AFTER its host. "The John Peel Show" would otherwise gate John
    # Peel out of his own archive: his name is fully covered by the title's tokens.
    peel = cand("John Peel")
    dropped_peel = gate_people([peel], show_name="The John Peel Show")[1]
    check("a show named after someone still gates the plain name",
          [r for _, r in dropped_peel] == ["show_name"], str(dropped_peel))
    kept_peel, _ = gate_people([peel], show_name="The John Peel Show",
                               host_names=["John Peel"])
    check("...but never when that someone is the known host",
          [p.name for p in kept_peel] == ["John Peel"], str(kept_peel))
    peel_role = SimpleNamespace(name="John Peel", surface_forms=["John Peel"], role="host")
    kept_role, _ = gate_people([peel_role], show_name="The John Peel Show")
    check("...or when the extractor called them the host",
          [p.name for p in kept_role] == ["John Peel"], str(kept_role))

    # A SELF-TITLED album puts the act's own name into `tracks.album`, and the title pool is
    # built from titles AND albums. Without subtracting the artists, the gate bins the
    # musician it explicitly promises to keep.
    pb = cand("Pierre Bastien")
    self_titled = gate_people([pb], titles=["Pierre Bastien", "Mecanoid"],
                              artists=["Pierre Bastien"])
    check("a self-titled album does not bin its artist",
          [p.name for p in self_titled[0]] == ["Pierre Bastien"], str(self_titled[1]))
    check("...while a real title still gates",
          [r for _, r in gate_people([cand("Mecanoid")], titles=["Mecanoid"],
                                     artists=["Pierre Bastien"])[1]] == ["track_title"],
          "a title with no artist collision must still be caught")

    # `person_occurrences` must be word-BOUNDED: a short candidate otherwise collects hits
    # from unrelated words and is then judged on evidence that never mentioned it.
    # THROUGH the double: `get_transcript_spans` selects `start_sec, end_sec, content` and
    # returns `{start, end, text}` — it transforms. Projecting a transformed row against the
    # raw column names empties it, `person_occurrences` then finds nothing, and the person gate
    # reads that as "no evidence" and drops nobody: this check exists so that stays impossible.
    span_repo = FakeRepo()
    span_repo.segments = [{"start": 0, "end": 3, "text": "Анна и Ким"}]
    occ_via_repo = person_occurrences([cand("Анна")],
                                      span_repo.get_transcript_spans("rec-1"))
    check("transcript spans survive the double - a transformed row is not projected away",
          [o["cap"] for o in occ_via_repo.get("анна", [])] == [True], str(occ_via_repo))

    short = cand("Ан")
    occ_short = person_occurrences(
        [short], [{"start": 0, "end": 3,
                   "text": "Анна и Ким"}])
    check("a short name does not match inside a longer word",
          occ_short["ан"] == [], str(occ_short))

    # `contested_identities` must look past the immediate index neighbour, and must not
    # treat a NESTED span as abutting.
    far = via_repo([
        {"id": "a", "artist": "A", "start_sec": 0.0, "end_sec": 100.0, "match_windows": 1},
        {"id": "b", "artist": "B", "start_sec": 10.0, "end_sec": 20.0, "match_windows": 9},
        {"id": "c", "artist": "C", "start_sec": 99.9, "end_sec": 300.0, "match_windows": 5},
    ])
    far_bad = contested_identities(far)
    check("a contest is found past an overlapping row", "a" in far_bad, str(sorted(far_bad)))
    check("a NESTED span does not contest its container",
          "b" not in far_bad and "c" not in far_bad, str(sorted(far_bad)))

    # A sliver nested at the container's EDGE is the case a min(|a|,|b|) gap test called
    # abutting. Only a span that starts where another ends is a contest.
    nested = via_repo([
        {"id": "big", "artist": "A", "start_sec": 0.0, "end_sec": 100.0, "match_windows": 1},
        {"id": "tiny", "artist": "B", "start_sec": 0.2, "end_sec": 0.4, "match_windows": 5},
    ])
    check("a sliver inside another track's edge is not an abutting neighbour",
          not contested_identities(nested), str(contested_identities(nested)))

    # --- E3 + A1: one person, one row -------------------------------------------
    # Every name below is a row that WAS stored on one of the two hand-split shows.
    from app.pipeline.entities import canonicalize_people, normalize_key

    def pc(name):
        return PersonCandidate(name=name)

    IREN = "Ирен Ловач"
    IREN_E = "Ирэн Ловач"
    IREN_RUNON = IREN + "-венгерка"
    AGA = "Ага Троицкой"
    AK = "А.К. Троицкий"
    HOST = "А.К.Троицкий"
    RIC = "Рикардо"
    RIC_FULL = RIC + " Лембо"
    LEMBO = "Лэмбо"
    BRIL = "Дима Бриль"

    rows = [pc(n) for n in (IREN, IREN_E, IREN_RUNON, AGA, AK, BRIL, RIC, RIC_FULL, LEMBO)]
    occ = {normalize_key(IREN): [1, 2], normalize_key(IREN_E): [1],
           normalize_key(IREN_RUNON): [1], normalize_key(RIC_FULL): [1, 2],
           normalize_key(RIC): [1], normalize_key(LEMBO): [1]}
    # The tracklist is the authority that separates a run-on from a truncation.
    AUTH = ["Irén Lovász & Teagrass", "Ricardo Lemvo"]
    kept, folded = canonicalize_people(
        rows, host_of={AGA: HOST, AK: HOST}, occurrences=occ, authority=AUTH)
    names = [p.name for p in kept]
    reasons = {a: r for a, _b, r in folded}

    check("E3 three spellings of one person become one row",
          sum(1 for n in names if "Ловач" in n) == 1, str(names))
    check("E3 the form the host SAID MORE is the one kept", IREN in names, str(names))
    check("E3 a run-on folds in as a variant", reasons.get(IREN_RUNON) == "variant",
          str(reasons))
    check("A1 the hosts canon, not a string match, folds «Aga» into the host",
          reasons.get(AGA) == "host", str(reasons))
    check("A1 the host ends up as ONE row",
          sum(1 for n in names if "Троиц" in n) == 1, str(names))
    host_row = next(p for p in kept if "Троиц" in p.name)
    check("A1 every spoken spelling survives as a surface form",
          AGA in host_row.surface_forms and AK in host_row.surface_forms,
          str(host_row.surface_forms))
    check("E3 a truncated first name folds into the full one",
          RIC not in names and RIC_FULL in names, str(names))

    # The SAME relation, the opposite direction, and counts point the wrong way: the host
    # drops the surname once the act is introduced, so «Рикардо» is said MORE than «Рикардо
    # Лембо». Measured live on N176, where the count rule handed the archive the bare first
    # name. Only the tracklist separates a truncation from a run-on.
    occ2 = {normalize_key(RIC): [1, 2, 3], normalize_key(RIC_FULL): [1]}
    kept4, _ = canonicalize_people([pc(RIC), pc(RIC_FULL)], occurrences=occ2, authority=AUTH)
    check("E3 the tracklist beats the counts on a truncation",
          [p.name for p in kept4] == [RIC_FULL], str([p.name for p in kept4]))

    # With nothing vouching for either form, neither is chosen.
    kept5, folded5 = canonicalize_people([pc(RIC), pc(RIC_FULL)], occurrences=occ2)
    check("E3 an unvouched prefix pair is left for a moderator",
          len(kept5) == 2 and not folded5, str([p.name for p in kept5]))
    check("E3 a BARE SURNAME is left alone - folding on any shared token merges two people",
          LEMBO in names, str(names))
    check("E3 an unrelated person is untouched", BRIL in names, str(names))

    # Two DIFFERENT people who share a surname. Neither is a prefix of the other, so the
    # prefix rule leaves them alone — and a rule that folded on any shared token would
    # merge them, which is the thing ADR-0016 §5 forbids outright.
    PIERRE = "Пьер Бастиен"
    MARIE = "Мари Бастиен"
    kept3, folded3 = canonicalize_people([pc(PIERRE), pc(MARIE)])
    check("E3 two people sharing a surname are NOT one person",
          len(kept3) == 2 and not folded3, str([p.name for p in kept3]))

    # No occurrence data is not a licence to guess which spelling wins.
    kept2, folded2 = canonicalize_people([pc(IREN), pc(IREN_E)], occurrences={})
    check("E3 with no counts the pass still yields ONE row, deterministically",
          len(kept2) == 1 and len(folded2) == 1, str([p.name for p in kept2]))

    # --- the artist-as-topic filter, through the RUNNER and the real select ------
    # `runner._resolve_entities_sync` builds its title pool from `t["album"]`, and the comment
    # there says the pool exists to catch "album names of unrecognized tracks the extractor
    # never saw as music". That claim had never been executed: `album` was missing from the
    # select for a long time and every check stayed green, because no fixture gave a track an
    # album whose absence changed an assertion. This is that fixture. With `album` dropped
    # from `get_tracks`, the projection removes it here too and the topic gets created.
    #
    # The surface must be a BARE album title. The first draft used «альбом Блэкаут» and passed
    # against a select with no `album` at all — «альбом» is a work-descriptor word that
    # `topic_is_name` flags on its own, so the tracklist was never consulted and the check
    # proved nothing. Verify RED before trusting green.
    album_repo = FakeRepo(
        tracks=[{"id": "t-alb", "artist": "Nightmares on Wax", "title": "Aftermath",
                 "album": "Блэкаут", "start_sec": 10.0, "end_sec": 200.0,
                 "match_windows": 3}],
    )
    PipelineRunner._resolve_entities_sync(
        album_repo, "rec-alb",
        EntityCandidates.model_validate({"people": [], "topics": ["Блэкаут"],
                                         "music": []}), s)
    check("an ALBUM name from the tracklist never becomes a topic",
          not any(t["name"] == "Блэкаут" for t in album_repo.topics.values()),
          str([t["name"] for t in album_repo.topics.values()]))

    # --- D4: a person who IS one of this recording's acts ------------------------
    # Every row is a live case. The moderator gate on `recording_people.artist_id` was right
    # when we could not tell whether the act was real; it is not now — the track identity is
    # corroborated (F4), the canon row carries an MB-verified mbid, and the link publishes
    # NOTHING (`PersonMention` does not carry it; the anchors that do are editor-only).
    from app.pipeline.entities import link_people_to_tracks

    ACTIVE = {"status": "active"}
    TRACKS = [
        {"id": "t1", "artist": "Pierre Bastien", "artist_id": "a-pb", "artists": ACTIVE,
         "start_sec": 100.0, "end_sec": 300.0, "match_windows": 3},
        {"id": "t2", "artist": "Towa Tei & UA", "artist_id": "a-tt", "artists": ACTIVE,
         "start_sec": 400.0, "end_sec": 600.0, "match_windows": 3},
        {"id": "t3", "artist": "Wafir", "artist_id": None, "artists": None,
         "start_sec": 700.0, "end_sec": 900.0, "match_windows": 2},
    ]
    def person(name, aid=None):
        return {"id": f"p-{name}", "name": name, "artist_id": aid}

    PB = "Пьер Бастиен"
    TT = "Тобо Тэй"
    WA = "Вафир"

    got = {p["name"]: who for p, _a, who in link_people_to_tracks([person(PB)], via_repo(TRACKS))}
    check("D4 a person who is this show's act links to its canon row",
          got.get(PB) == "Pierre Bastien", str(got))

    check("D4 a COLLABORATION credit is refused - the person is not the duo",
          not link_people_to_tracks([person(TT)], via_repo(TRACKS)), "Towa Tei & UA")

    check("D4 a track with no canon row links nobody - this never creates canon",
          not link_people_to_tracks([person(WA)], via_repo(TRACKS)), "Wafir has artist_id None")

    check("D4 a moderator's existing link is never overwritten",
          not link_people_to_tracks([person(PB, "a-someone-else")], via_repo(TRACKS)),
          "already linked")

    check("D4 a CONTESTED track does not give a phantom a biographer",
          not link_people_to_tracks([person(PB)], via_repo(TRACKS), contested=["t1"]),
          "t1 contested")

    rejected = via_repo([dict(TRACKS[0], artists={"status": "rejected"})])
    check("D4 a REJECTED canon row does not collect people",
          not link_people_to_tracks([person(PB)], rejected), "artists.status=rejected")

    # A track that does not carry the embed at all is refused, not waved through: a guard
    # whose evidence is optional passes whenever the evidence goes missing.
    no_embed = via_repo([{k: v for k, v in TRACKS[0].items() if k != "artists"}])
    check("D4 a track with no canon status at all is refused, not assumed active",
          not link_people_to_tracks([person(PB)], no_embed), "no artists embed")

    homonyms = via_repo(TRACKS + [{"id": "t4", "artist": "Pierre Bastien", "artist_id": "a-other",
                          "artists": ACTIVE,
                          "start_sec": 1000.0, "end_sec": 1100.0, "match_windows": 2}])
    check("D4 two canon rows matching one name is a homonym - nobody is linked",
          not link_people_to_tracks([person(PB)], homonyms), "two artist_ids")

    # --- the doubles and the real selects must agree ----------------------------
    # Generalised from a single hand-written check on `get_tracks`. Every FakeRepo method
    # that mirrors a select-bearing production method is bound in `_repo_contract`, so any
    # key a fixture carries must be a column PostgREST would actually return — and a new
    # fixture key is covered the moment it is written, with no annotation to remember. The
    # ad-hoc version this replaces matched "dicts containing start_sec", which covered one
    # method and would have missed the next one.
    _ok, _detail = _contract_report()
    check("repository contract: the doubles project through the production select",
          _ok, _detail)

    # --- how many acts a credit names, the rule THREE passes share -------------
    # `_ACT_SPLIT` had no word boundary, so the "and" inside «B-and- of Horses» matched and
    # `_acts` returned 2 — inflating the count that D4, SPEC-0002 and SPEC-0005 all compare,
    # always toward refusing a legitimate act. The boundary is LEADING only: a trailing one
    # breaks «feat.», where "." and " " are both non-word.
    from app.pipeline.entities import _acts

    for _name, _n in (("Band of Horses", 1), ("Sandwith", 1), ("Andrea", 1),
                      ("Towa Tei", 1), ("Le Soldat Inconnu", 1),
                      ("Towa Tei & UA", 2), ("Това Тэй и Юа", 2),
                      ("Simon and Garfunkel", 2), ("Towa Tei feat. UA", 2), ("X ft. Y", 2)):
        check(f"_acts({_name!r}) == {_n}", _acts(_name) == _n, str(_acts(_name)))

    # --- SPEC-0002: what MusicBrainz is allowed to rename a person mention to ----
    # The network call and the writes live in the runner; this is the whole decision.
    from app.pipeline.entities import accept_person_mb

    check("MB: an unambiguous answer becomes the stored spelling",
          accept_person_mb("Элвис Пресли", "Elvis Presley", set()) == "Elvis Presley")

    # ADR-0016 §5, the same collapse D4 refuses: a person is not the duo he recorded with.
    check("MB: a COLLABORATION credit is refused",
          accept_person_mb("Тобо Тэй", "Towa Tei & UA", set()) is None)
    check("MB: a collaboration the HOST already named in full is not a collapse",
          accept_person_mb("Това Тэй и Юа", "Towa Tei & UA", set()) == "Towa Tei & UA")

    # `recording_people` carries unique (recording_id, name): renaming onto a name already on
    # this recording raises 23505 and fails the job. Two rows resolving to one artist is a
    # duplicate-person question (E3's), not something to answer by renaming one onto the other.
    check("MB: a name already used on this recording is refused",
          accept_person_mb("Элвис", "Elvis Presley", {"Elvis Presley"}) is None)
    check("MB: the collision test ignores case",
          accept_person_mb("Элвис", "Elvis Presley", {"elvis presley"}) is None)

    check("MB: an answer identical to what is stored changes nothing",
          accept_person_mb("Elvis Presley", "Elvis Presley", set()) is None)
    check("MB: an empty answer changes nothing",
          accept_person_mb("Элвис Пресли", "  ", set()) is None)

    # --- SPEC-0002 unblocked: the query MusicBrainz is actually sent ---------------
    # The measured reason the spec was blocked was not the decision above — it was the
    # QUESTION. `resolve_artist_mbid` sends the stored name as a quoted Lucene phrase, and a
    # Cyrillic phrase matches nothing in a Latin-indexed MusicBrainz: 0 of 26 mentions linked.
    # `resolve_person_mbid` transliterates first and drops the quotes, because the
    # transliteration is LOSSY («Пьер» -> `per`) and a quoted phrase search for a lossy string
    # finds nothing either — measured, both forms, in `tooling/probe_person_mbid.py`.
    #
    # So these checks assert the SHAPE of the outgoing query, not just the returned value. A
    # version that re-quoted the phrase would still pass every value check below while linking
    # nothing on the real archive, which is exactly the failure this spec already shipped once.
    import app.pipeline.announce as _announce
    import app.pipeline.namefix as M
    from app.pipeline.mbid import PERSON_GROUND_FLOOR, resolve_person_mbid
    from app.pipeline.namefix import similarity

    _sent: list[dict] = []

    def _stub(rows):
        def _fake(path, params, s):
            _sent.append({"path": path, **params})
            return {"artists": rows}
        return _fake

    _real_mb_get = _announce._mb_get
    try:
        # The real MB answer for `per bastien`, trimmed: the right artist and the trap.
        _announce._mb_get = _stub([
            {"id": "mb-pierre", "name": "Pierre Bastien"},
            {"id": "mb-bastien", "name": "Bastien"},
        ])
        _sent.clear()
        _got = resolve_person_mbid("Пьер Бастиен", SimpleNamespace())
        check("MB person: the lossy transliteration still resolves the right artist",
              _got == ("mb-pierre", "Pierre Bastien"), str(_got))
        check("MB person: the query is the TRANSLITERATION, not the Cyrillic name",
              _sent and _sent[0]["query"] == "per bastien", str(_sent))
        check("MB person: the query is UNQUOTED - a quoted lossy phrase matches nothing",
              _sent and '"' not in _sent[0]["query"] and ":" not in _sent[0]["query"],
              str(_sent))
        # 'Bastien' scores 0.80 against what the host said; the floor is 0.82. The
        # transliteration only has to reach the neighbourhood - grounding picks the answer.
        check("MB person: the near-miss in the same answer is below the floor",
              similarity("Пьер Бастиен", "Bastien") < PERSON_GROUND_FLOOR
              <= similarity("Пьер Бастиен", "Pierre Bastien"))

        # MB holds five distinct David Lynches. Minting one at random would put a stranger's
        # portrait on a public page (`images.py`), which is why `resolve_artist_mbid` refuses
        # ambiguity and why this must too.
        _announce._mb_get = _stub([
            {"id": "mb-l1", "name": "David Lynch"},
            {"id": "mb-l2", "name": "David Lynch"},
        ])
        check("MB person: a homonym SET mints nothing",
              resolve_person_mbid("Дэвид Линч", SimpleNamespace()) is None)

        _announce._mb_get = _stub([{"id": "mb-x", "name": "DJ Krush"}])
        check("MB person: an answer that is not what was said is refused",
              resolve_person_mbid("Алла Пугачёва", SimpleNamespace()) is None)

        _announce._mb_get = _stub([])
        check("MB person: no rows is no link",
              resolve_person_mbid("Котровицкий", SimpleNamespace()) is None)

        # `_mb_get` swallows HTTP failures and returns {} - indistinguishable here from "no
        # such artist". That is fine for LINKING (both mean "do not link") and fatal for
        # MEASURING, which is why the probe issues its own request and counts errors apart.
        _announce._mb_get = lambda path, params, s: {}
        check("MB person: a swallowed HTTP failure links nothing",
              resolve_person_mbid("Пьер Бастиен", SimpleNamespace()) is None)

        _sent.clear()
        _announce._mb_get = _stub([{"id": "mb-y", "name": "Anybody"}])
        check("MB person: an empty name asks MusicBrainz nothing",
              resolve_person_mbid("   ", SimpleNamespace()) is None and not _sent)

        # /code-review, 2026-09-11: the stub recorded `path` and `limit` and NOTHING asserted
        # either, so two mutations survived all eight checks — `artist` -> `recording` (queries
        # the wrong MB entity type, links nothing) and `limit: 8` -> `limit: 1`, which is the
        # worse one: with a single row `len(grounded)` is at most 1 by construction, so the
        # homonym branch can never fire and "a homonym SET mints nothing" passes vacuously.
        _sent.clear()
        _announce._mb_get = _stub([{"id": "mb-pierre", "name": "Pierre Bastien"}])
        resolve_person_mbid("Пьер Бастиен", SimpleNamespace())
        check("MB person: it asks the ARTIST endpoint",
              _sent and _sent[0]["path"] == "artist", str(_sent))
        check("MB person: it asks for enough rows for a homonym set to BE one",
              _sent and _sent[0]["limit"] >= 2, str(_sent))

        # A hit sitting exactly ON the floor must be accepted: `>=` -> `>` survived too, because
        # the Bastien case measures 0.947 and never exercised the boundary.
        _announce._mb_get = _stub([{"id": "mb-edge", "name": "EDGE"}])
        _orig_sim = M.similarity
        try:
            M.similarity = lambda a, b: PERSON_GROUND_FLOOR  # exactly on the floor
            check("MB person: a hit exactly ON the floor is grounded, not dropped",
                  resolve_person_mbid("Что угодно", SimpleNamespace()) == ("mb-edge", "EDGE"))
        finally:
            M.similarity = _orig_sim

        # An unquoted query has the whole Lucene metacharacter set live. `_lucene` is for the
        # QUOTED form and does not solve this; an unescaped `/` or `:` makes MB answer 400,
        # `_mb_get` swallows it, and the person is scored unresolvable forever.
        _sent.clear()
        _announce._mb_get = _stub([])
        resolve_person_mbid("АС/ДС: ретроспектива", SimpleNamespace())
        check("MB person: Lucene metacharacters never reach the query",
              _sent and not set(_sent[0]["query"]) & set(r'+-&|!(){}[]^"~*?:\/'), str(_sent))
        _sent.clear()
        check("MB person: a name that is ALL metacharacters asks nothing",
              resolve_person_mbid("!!!", SimpleNamespace()) is None and not _sent)
    finally:
        _announce._mb_get = _real_mb_get

    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
