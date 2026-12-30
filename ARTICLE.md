# The bug that wrote its own evidence

*Claude wrote the code in this story, ran the experiments and drafted this article from the project's history. The
project is mine, and so is the responsibility for what it says.*

Our coding agent shipped a fix that had a written spec, two rounds of code review, a full set of passing tests and a
mutation run behind it. It repaired nothing. Part of its logic rested on three database rows that were taken as
proof, and those rows had been mislabelled by the very bug it was meant to fix.

I later had the code reviewed again, blind. Four fresh instances of Claude read the function and none reported a
problem. Four others were also given the data it runs on, and all four found the defect. This is one bug in one
project, so it's a case study and not a failure rate.

## The bug and the rule

I maintain an archive of radio shows. In many of them the host talks live and tells things from their own experience
that you won't find published anywhere else; Henry Rollins's *Harmony in My Head* is one example. A pipeline
transcribes each recording, works out which songs were played, and builds a page you can read.

I plan the work: specs, logs, checkpoints. All the code is Claude's. I accept the results by eye and by ear.

When the host starts talking right after a song, the speech recogniser sometimes gives the first word of the
sentence a time that is too early. The word lands inside the song and the rest of the sentence comes after it. On
one page the host introduces "Just You and Me Dancing": "Just" ends one paragraph, then comes the song, then a
paragraph starting "You and Me Dancing".

Claude's first rule was to join the two halves when the word sits inside a song and its sentence continues after it.
The reviewer, also Claude, objected that a word inside a song may be a lyric, and that putting a lyric in the host's
mouth is worse than leaving a word misplaced. So Claude measured every candidate it could find in the archive:

| rows | Claude's verdict | word starts, relative to the song |
|---|---|---|
| 5 | misplaced words | 0.15 to 0.36 s before |
| 3 | lyrics | 7.6, 83.8 and 138.7 s after |

The two groups don't overlap, so position went into the rule. This is the version that shipped, simplified (the
[full code](experiment/main-case/target.py) and [the later fix](diffs/8f12af1.diff) are here):

```python
join = (
    share_inside(head, song) >= 0.5     # the word is mostly inside the song
    and rest.start >= song.end          # the sentence resumes after it
    and head.start < song.start         # the word is not a lyric
)
```

Every condition had its own test, and breaking any one of them turned a test red. The tests were built from the rows
in the table.

I look at the results in a web interface, and a torn phrase is easy to see there. After the release "Just You and Me
Dancing" was still torn. That show had five words to repair, and the rule had repaired none. Four of them failed the
second condition. The detected end of a song tends to be a tenth of a second late, so by that clock the host was
already talking before the song was over. Nothing in the tests could show that. There had been a hint before
release, when a check on this same show matched 0 rows out of 6. The spec recorded the zero along with a reason for
it, and the rule shipped anyway.

## The three lyrics

The third condition was wrong for a different reason. These are the three "lyrics", next to the line that follows
each song (translated from Russian, as the recogniser wrote them, with one band name corrected):

| inside the song | after the song |
|---|---|
| "She's from Switzerland," | "which, as we all know, hasn't fought anyone for 400 years." |
| "A quartet" | "from Gothenburg, Girlfriendo." |
| "Afro" | "-Cuban group with American citizenship…" |

That's the host talking, all three times. Claude had called them lyrics because each row was labelled `sung_lyrics`.
The pipeline applies that label to words it finds inside a song, and these were inside a song because of the bug.
The label then went into a code comment as "three real lyric rows", and the rule refused to repair them.

The clue was at the top of the spec. The example that started the work was a word of the host's, stuck inside a Deep
Purple song and labelled `sung_lyrics`.

Claude checked the three lines against the recording with software. Transcribed again, each word comes right after
the song, joined to the rest of its sentence, in a voice that matches the host's. Where the pipeline had put it,
there is only music.

The corrected rule ignores position. A misplaced word is alone in its song, while transcribed vocals come as a crowd
of rows. It repairs all five words on the show with "Just", and all nine on the show with the "lyrics".

That rule was fitted to two shows as well, so Claude ran it on the nine shows in the archive that had played no part
in it. It made 33 repairs, and judging by the text, every one completes a sentence of the host's. It left seven of
the host's sentences broken, because something else had been transcribed in the same song; five of the seven are in
one show. A song with a single sung word right before the host speaks could still fool it. That didn't come up.

## Why review didn't help

For the blind test, each instance got the function as it stood before the correction, and no project history. It was
told that the tests passed and that there might or might not be defects. The [exact prompts](experiment/main-case)
are in this repository. One of the four that saw only code wrote that it "matched its documented rules". Another
tried 100,000 random inputs and confirmed that no word was ever lost. Both statements are true. The comment was
wrong, and nothing in the code says so.

The other four also got the stored transcripts (third-party broadcasts, so not published here), without the labels,
and were told to run the function and read what came out. Three of them looked up the rows cited in the comment and
recognised the host. One concluded that "the refusal rests on misread data". They had both the data and an
instruction to read it, so I can't say which mattered more.

This was not the only bug to get past green tests. Claude replayed 77 fixes from the project's history, and in 36 of
them the old code passes the old tests and still gives a wrong result. A fix counted if its new tests fail on the
old code because of a wrong result, and not because of, say, a missing function. [All 36 can be
replayed](README.md), and the other 41 are listed [with the reason](corpus.json) they were left out. This isn't an
error rate: 22 of the 41 are bugs the replay couldn't prove, and bugs nobody noticed aren't counted at all. Code
review had found 15 of the 36, running on real recordings 12, I had found 7, and Claude had found 2 while rereading
its own work. Review found the most.

Explanations need checking too. On one show the pipeline recognised 0 of 13 songs, and Claude's explanation was that
the recordings were rare and badly compressed. I looked them up by hand, directly in the recognition service, and
found 11.

## Then a review introduced one

While preparing the pipeline for other people to use, Claude noticed that one run of a show was missing 35 words of
the host. A stray word heard in the middle of a song had been attached to the host's next paragraph, along with its
"sung" flag, and the page hides sung lyrics.

The code had not always done that. A code review had noticed that one-word fragments lost their flags when they were
attached. It made the flags carry over, and added a test (shortened and translated):

```python
out = _fold_fragments([
    {"text": "KDLE", "ident": True},                    # one-word station ident
    {"text": "good evening, this is the programme"},    # the host
])
assert len(out) == 1 and out[0].get("ident") is True
```

The test wants the host's greeting marked as a station ident. That is the bug, and the test passed for almost four
months. Two other shows in the archive were missing 226 and 71 words of the host. With the function as it was before
that review, both passages are there.

## What I take from it

1. When an agent shows you evidence, ask what produced it. A label written by the system under test doesn't count.
2. Give the reviewer raw inputs along with the code, and tell it to read the output.
3. Test a rule on examples it wasn't fitted to, and don't accept an explanation for a zero until you've looked at the cases.
4. Have a person read and listen to the result outside your own tools. I added this to our QA rules. I do it myself, at the joins between songs and text.

## Limits and related work

The blind test covers a single bug, chosen because a first look at the code had missed it, and every reviewer was
pointed at the right function. The same family of models wrote the bugs, designed the test, scored it and decided
which of the 36 count. Nobody has checked that independently. If you want to check one thing, check that list.

The bug itself comes from audio: timestamps that are slightly off, songs next to speech, noisy recognition. A system
with strict schemas and a reliable source of truth would fail in other ways. What could carry over is the pattern,
where a system's own output comes back to it as evidence.

Testing has an old name for this, the oracle problem: how do you know what the right answer is? [Konstantinou et
al.](https://arxiv.org/abs/2607.05139) measured one form of it: when a model writes tests after faulty code, their
fault detection effectiveness is 14%, against 25% when the tests are generated independently. The general argument
about AI review has also been made before: [Zietsman](https://arxiv.org/abs/2603.25773) writes that "if the
specification is wrong, the pipeline confirms the wrong thing". [Wahi](https://arxiv.org/abs/2609.02246) describes a
close relative of this case, an import bug that flipped labels, after which an optimiser deleted correct rules to
match them.
