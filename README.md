# 36 agent bugs that passed their own tests

Each case is a defect in code written mostly by a coding agent (Claude), taken from the history of one real project: a
system that turns recordings of radio shows into a readable archive. The agent's own tests passed on the wrong code. You
can replay every case yourself, without the project's repository.

This is the data behind the article [The bug that wrote its own evidence](ARTICLE.md).

## Replay

Python 3.12. No GPU, network, database or git.

```
pip install -r requirements.txt
python replay.py --work <empty folder>
```

Every case runs in three states:

| state | code | tests | expected |
|---|---|---|---|
| `old` | before the fix | before the fix | green: the gate the author saw |
| `new` | before the fix | from the fix | red: the defect made visible |
| `fix` | fixed | from the fix | green: the environment is not the cause |

It takes a few minutes. `--only 8f12af1` picks a case. `--slow` adds two slow tests. `--torch` adds one test that also needs
`requirements-torch.txt`.

`constraints.txt` fixes every library version. Checked with a clean install on Windows, Linux and an Apple-silicon Mac, except the
`--torch` test, which ran only in the original environment. Not tried on an Intel Mac, where two
libraries (cryptography, onnxruntime) have no ready-made build.

## What is here

| path | what |
|---|---|
| `corpus.json` | 36 confirmed cases, 41 excluded ones with the reason, 17 measurement errors (from commit messages, not replayable) |
| `diffs/` | one readable diff per case: old code and tests against the fix. Start here |
| `files/`, `manifest.json` | the file versions, stored once each, and which case uses which |
| `replay.py`, `shims/`, `synthetic_voice.py` | the replay, stubs for tests that need names the old code lacks, and a made-up voice for one test |
| `experiment/` | the plan written before the runs, the results, and for the main case the exact code and prompts |

Case names are commit ids in the original, private repository. They work as labels only.

## What counts as confirmed

The start was every commit whose subject begins with `fix` or `revert` and that changes both product Python and a test
script: 77 commits. A case is confirmed when the three states above hold **and** a reading of the failing check shows a
wrong result rather than a missing function or setting. `strength` says how: 30 ran as committed (`direct`), 6 needed
stubs (`compat`, `step`).

Found by code review 15, by running on real recordings 12, by the owner 7, by the agent re-reading its code or database 2.

## Limits

- **Only bugs that were found and fixed are here.** 36 of 77 is not a failure rate.
- **It leans toward code review**, which found 15 of the 36. Report results separately by `found_by`.
- **The verdicts, the descriptions and `found_by` are one reader's judgement**: Claude's, the same family of models that
  wrote the bugs. Nobody has checked them independently.
- "Green" means the tests the fix changed, not every check of that day.
- The fix's tests were written by the author of the fix, who knew the answer.
- One project, one owner, one model family.

## What was changed or left out

- The runs with real data used transcripts of broadcasts. Those are third-party material and are not here, so **that half
  of the experiment cannot be repeated from this package**. The code-only half can.
- Lines that looked like song lyrics in test data were replaced with invented words, and a personal mail address with a
  placeholder. The replay was run again after the change.
- One test (`57b1e0a`) used nine seconds of a real broadcast. A generated, voice-like sound replaces it.
- Test data contains short phrases from broadcasts and the names of hosts and musicians. Some samples are wrong on
  purpose: misheard names, a host marked as a guest. They say nothing about the real people.
- Comments in the code refer to internal documents and recording ids that are not included.

## Licence

[Apache-2.0](LICENSE). It does not cover the short phrases from broadcasts in the test data, which belong to their
authors. This is a finished record, published as is.
