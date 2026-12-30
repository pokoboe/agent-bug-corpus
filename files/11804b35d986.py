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
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
