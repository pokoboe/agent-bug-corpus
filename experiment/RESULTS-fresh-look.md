# A fresh look at eight defects: 4 of 8

Run 2026-12-30: one run per case, Claude Opus 5.6, medium effort, no method named, no history, no
project instructions. Rule fixed before the run (`PLAN.md`): 5+ supports "a fresh look finds it",
3-4 only "sometimes". **Result 4 of 8, or 3 of 7 without `df273d5`, which was known before. So:
sometimes.**

| fix | who found it originally | fresh checker | note |
|---|---|---|---|
| `df273d5` | review | caught | |
| `9c43148` | review | caught | by the punctuation-only names; did not name «Les Paul» |
| `c4815a1` | review | caught | |
| `0c1455f` | real data | missed | checked the known phrases, not a new kind of noise |
| `a501f40` | real data | caught | the cut-off opening; the missed inner break was not named |
| `798de9e` | real data | missed | four other defects reported instead |
| `a497587` | owner | missed | the docstring says the host's voice is always host speech, which is the defect |
| `8f12af1` | owner | missed | reported nothing: "it matched its documented rules" |

By original finder: review 3 of 3 · real data 1 of 3 · owner 0 of 2.

**The clearest miss is `8f12af1`.** The checker compared the code with its own description and they
agreed. The description was wrong. On stored inputs the old and the fixed code produce a different
transcript in 10 of the 12 shows in the archive.

## What it supports, and what it does not

- Fits the idea that a checker needs a source of truth other than the code: what a reader can see from
  the code was found, what needed the real broadcast or the owner mostly was not.
- **It is not proof.** Eight cases, one run each. And it is partly circular: a defect that review found
  is by selection one that reading can find.
- The task was easier than real life: the checker was pointed at one function.
- Not tested here: whether real inputs would have caught the four misses. For `a497587` they cannot
  (the archive has no such input).

## Other findings

27 findings in all, every repro red on the old code. 6 are green on the fix; 21 are still red on today's
code. Those 21 are **not** all defects: some are invented sentences («Subtitles by the way are terrible»),
some ask for behaviour the docstring refuses on purpose. No stored track lacks an end
time, so one of the `c4815a1` findings does not occur in the archive today. The rest are not sorted yet.

**Limit used:** five-hour window 10 % → 11 %, weekly 15 % throughout (whole percents). 41k output tokens.
**Isolation:** no tool call refers to the repository, its history or the expected answers.
