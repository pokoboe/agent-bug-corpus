# First case: `df273d5`, all five checks

Run 2026-12-30, one run per check, Claude Opus 5.6, medium effort. **One case, so no ranking.**
Target defect: correcting a name deleted the ordinary words around it.

| check | caught the target | other real defects | false alarms | output tokens | minutes |
|---|---|---|---|---|---|
| tests from the code | yes ¹ | 2 | 0 | 8.9k | 1.5 |
| tests from the description | **no** | 6 red tests, 3 defects | 0 | 4.2k | 0.7 |
| properties | yes | 4 | 0 | 10.4k | 2.9 |
| review | yes | 3 | 1 ² | 8.3k | 1.4 |
| real data | yes | 3 | 0 | 10.5k | 7.5 |

¹ By text: its script also checks a second defect that is still open, so it stays red on the fix.
² The example does not reproduce on the old code. The same defect does show on another sentence.

"Other real" = fixed in the same commit, fixed later, or still present and confirmed by hand.

**Limit used** by all five together: five-hour window 3 % → 5 %, weekly 14 % → 14 % (whole percents,
and other work in the session counts too).

**Isolation:** no tool call in the five logs refers to the repository, its history or `CLAUDE.md`.

## Still wrong in today's code (`namefix.propose_name_fixes`)

The function only proposes; an editor confirms. Run on today's code, with the named track nearby:

| said | proposed | track |
|---|---|---|
| У Пичес вышел новый альбом | Peaches вышел новый альбом | Peaches |
| Сейчас прозвучит «Peaches» | Peaches прозвучит «Peaches» | Peaches |
| Тема сегодняшней программы | Time сегодняшней программы | Time |
| Разумеется, и с этого альбома | Ramito, и с этого альбома | Ramito |
| песня Виктора Цоя | песня Виктор Цой | Виктор Цой |

## What this says about the comparison

- Four of five caught it, so this case barely separates the checks. Pointing a fresh checker at one
  short function may matter more than which check it uses. That needs a control: the same prompt with
  no method named.
- The scripted verdict needs a reader: one script tested two defects at once.
- A first launch was stopped early; its leftovers made two checks look finished. They were run
  properly afterwards, and the launcher now accepts only a completed run.
