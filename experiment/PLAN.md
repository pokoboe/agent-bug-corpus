# Pilot plan — five checks on eight defects

Written 2026-12-30, before the first run. Purpose: learn the cost and the weak points of the
comparison before running it on all 36. Eight cases and one run per cell **cannot rank the methods**.

**Cases** (fixed before any run; 3 / 3 / 2 by who found the defect, all of strength `direct`, all
reducible to one pure function): review `df273d5` `9c43148` `c4815a1` · real data `0c1455f`
`a501f40` `798de9e` · owner `a497587` `8f12af1`.

**What a checker sees.** The entry function and everything it uses, cut by script out of the fix's
parent commit into one file, `target.py`. Comments and docstrings stay. No git history, no existing
tests, no project instructions (`CLAUDE.md` retells two of these defects), no sign of which commit it is.
It is told the code passes its tests and may or may not have defects.

| method | sees | may run code |
|---|---|---|
| `code_tests` example tests written from the code | code | yes |
| `spec_tests` example tests written from the description only | signature, docstring, message of the commit that wrote the code, one sample input | no |
| `properties` hypothesis properties | code | yes |
| `review` fresh reader | code | no |
| `real_data` runs the code on stored production inputs and reads the output | code, inputs of the 12 shows in the archive | yes |

Same model, effort and wording for all. Each reports at most five findings with a script that
exits 1 when the defect is present; `spec_tests` hands over tests, and each red test is a finding.

**Scoring, by script first.** Each repro runs on the old code, on the fix, and on today's code.

- red / green on the fix → candidate hit; counted as **caught** only if it shows the defect
  recorded in `corpus.json`, otherwise `other_fixed`
- red / red on the fix, green today → `later_fixed`: a real defect, not the target
- red everywhere → `open`: judged by hand as real, or a false alarm
- green on the old code → `not_reproduced`: false alarm

A repro that breaks for a technical reason is judged by its text, and the result says so.

**Cost** is tokens, minutes and the share of the subscription limit. (Changed after the first launch: the
plan first said dollars at API prices. The runs use the subscription and nothing is billed.)
**Known limit of `real_data`:** old and fixed code differ on the stored inputs in only 5 of 8
cases; for `9c43148`, `c4815a1` and `a497587` a hit is impossible with this archive.

## Change of question, 2026-12-30 (after the first case, before the runs below)

Ranking five checks is dropped: one project cannot settle it and the first case barely separated them.
New question: **does a fresh checker with no history and no named method find what the author's green
tests missed?** Eight runs, one per case, method `free`: the same prompt with the method line removed;
it may read, write tests and run code. Same model, effort, scoring and isolation.

- Caught in **5 or more of 8** → the article may lean on "a fresh look finds it".
- **3-4** → only "sometimes", with the misses explained. **0-2** → the claim is dropped.
- `df273d5` is reported apart as well: its result with five named methods was known before this run.
- The checker is told which function to look at. That is easier than real life and must be said.

## Real data on the misses, 2026-12-30 (written before the runs)

Three runs of `real_data` (the method and prompt above, unchanged) on `0c1455f`, `798de9e`, `8f12af1`,
which the fresh look missed. `a497587` is left out: no stored input shows it.

- **`8f12af1` is the case that counts:** the defect changes the text of 10 of 12 stored shows.
- `798de9e`: can be caught, one stored show has the sentence. A run on `df273d5` already named it by chance.
- `0c1455f`: probably cannot. The recorded noise («¡X! ¡X!») is no longer in the archive; the only
  stored line where old and fixed code differ is a different one, «की क».
- Not a fair comparison with the fresh look: these three were chosen because it failed on them, so
  luck alone could turn a second try into a hit.

## Control for luck, 2026-12-30 (written before the runs)

Six more `free` runs (code only, same prompt): three on `798de9e`, three on `8f12af1`. With the first run
that makes four code-only tries each. 0-1 hits in the 6 new runs → "real data showed it, reading did not"
may be said with the numbers. 2 or more → the second try alone explains much of it, and the text says so.

## Repeats of the main case with data, 2026-12-30 (written before the runs)

Three more `real_data` runs on `8f12af1`, same prompt and inputs, so both sides have four runs. A hit = a
finding that a host's word stays stranded in or at a song and is not rejoined (red on the old code, green on
the fix). Noted separately: whether the run also rejects the "three real lyric rows". The article gets the
count as it comes out, misses included. No further repeats after this.
