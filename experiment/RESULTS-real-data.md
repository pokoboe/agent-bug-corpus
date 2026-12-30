# Real data on three misses: 2 caught, 1 not present in the data

Run 2026-12-30. Same model, effort and isolation as the fresh look; the checker also gets the stored
production inputs of the 12 shows. Expectations were written first (`PLAN.md`).

| fix | code only | with real inputs | expected |
|---|---|---|---|
| `8f12af1` | nothing: "matched its documented rules" | **caught**, three forms of the defect plus the hyphen bug | the case that counts |
| `798de9e` | missed | **caught** (Elvis renamed to his impersonator El Vez) | possible |
| `0c1455f` | missed | missed | the recorded noise is no longer in the archive |

**`8f12af1`, the core example.** The comment in the code defends its rule with "three real lyric rows" at
7.6, 83.8 and 138.7 s after a song begins. With the data in hand the checker looked at those offsets in show
`4bd798d4` and found host speech there: «Квартет | из Гетеборга Girlfriend». The evidence behind the rule was
wrong, and only the broadcast could show it. The code-only checker read the same comment and accepted it.

## Limits

- Three cases, one real-data run each, chosen because the first check failed on them. The control below
  answers "a second try hit by luck". The real-data side was repeated for `8f12af1` only.
- The archive holds shows on which these defects were first noticed. A new defect would need the right show.
- Real data finds only what is in it: `0c1455f` and `a497587` are not there.

## Control for luck: 0 of 6

Six more code-only runs, rule written first (`PLAN.md`). None named the target defect.

| fix | code only, all runs | with real inputs |
|---|---|---|
| `8f12af1` | 0 of 4, and all four reported **no defects at all** | **4 of 4** (three repeats, below) |
| `798de9e` | 0 of 4 (each reported 4-5 other findings) | 1 of 1, and a run on the older `df273d5` code named it too |

One of the `8f12af1` runs tried 100,000 random inputs and confirmed that no word is lost or reordered. True,
and beside the point: the property it checked was not the one that was broken.

## Repeats of the main case with data: 3 of 3

Rule written first (`PLAN.md`). All three repeats found that the rest of the sentence is refused when it starts a
moment before the song's region ends, the most common form. Runs 1, 2 and 3 also rejected the "three real lyric rows"
as host speech; run 4 did not mention them. All four found the hyphen bug. The case stays one case, picked
because the first code-only run missed it.

## The three "lyric rows", checked against the audio

2026-12-30, show `4bd798d4`, read-only, all local. No person listened; this is software.

- **Words.** Whisper large-v3, no VAD, 10 windows with different edges (3 + 3 + 4). The "lyric" word is next to its other
  half in all 10: «Швейцарии,» 189.9 s, «Афро» 364.2-364.5 s, «Квартет» 581.0-581.7 s. The pipeline had placed them at 44.3,
  358.0 and 544.8 s. An eleventh window (572-592 s) skipped the third sentence altogether.
- **Voice.** A speaker model matches the three sentences to six other host passages as closely as those match each
  other. The three spots where the words had been placed match no better than plain song. Scores are left out: voice
  data stays private.
- **Sound** (PANNs, mean "Speech" score): the three sentences 0.32-0.51, the three spots where the words had been placed 0.00-0.01.

Whisper is the model that made the original transcript, so the words are not an independent witness; the voice and
sound models are. The host passages were picked by the project's own `host_speech` label. Text correction: the host says
«из страны Швейцарии», not «Она из Швейцарии», and the band is Girlfriendo.

## Still wrong in today's code, on stored shows (editor proposals, not published text)

- `18916d4a`, 1670 s: «Ману де Лаго» → «Ману де LET GO», the next band's album.
- `19d172d3`, 6 s: «Това Тэй» → «Towa Tei & UA», a second artist the host did not name.

**Limit used:** five-hour window 12 %, no visible change (whole percents). 20k output tokens.
**Isolation:** no tool call refers to the repository, its history or the expected answers.
