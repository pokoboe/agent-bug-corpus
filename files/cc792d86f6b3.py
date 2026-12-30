"""dedup_lookup — duplicate detection over existing recordings (dedup gate, step 2).

Pure decision stage. The RUNNER supplies candidate recordings (a Postgres
`fingerprints && F` array-overlap query lives in a repository, NOT here — stages never
touch the DB) via `StageInput.params['dedup_candidates']`; this stage compares the new
fingerprint (from the upstream `fingerprint` stage) against them and decides duplicate /
new. On a strong match the runner short-circuits the pipeline (skips ASR/separation/etc.)
and links the recording to its parent. See docs/PRD-v3.md §7.3.

Match rule:
  * EXACT  — identical global hash (`fingerprints[0]`).
  * NEAR   — window-hash overlap fraction >= `dedup_overlap_threshold`.
"""

from app.core.config import get_settings
from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName


def _overlap(new_windows: set[str], cand_windows: set[str]) -> float:
    if not new_windows or not cand_windows:
        return 0.0
    inter = len(new_windows & cand_windows)
    return inter / max(1, min(len(new_windows), len(cand_windows)))


class DedupLookupStage(Stage):
    name = StageName.DEDUP_LOOKUP

    async def run(self, stage_input: StageInput) -> StageOutput:
        s = get_settings()
        fp = stage_input.upstream.get(StageName.FINGERPRINT) or {}
        new_fps: list[str] = fp.get("fingerprints") or []
        candidates: list[dict] = stage_input.params.get("dedup_candidates") or []
        if not new_fps or not candidates:
            return StageOutput(
                data={"deduplicated": False, "matched_recording_id": None},
                metrics={"candidates": len(candidates)},
            )

        new_global = new_fps[0]
        new_windows = set(new_fps[1:])
        best_id, best_score, exact = None, 0.0, False
        for cand in candidates:
            cf = cand.get("fingerprints") or []
            if not cf:
                continue
            if cf[0] == new_global:  # identical content
                best_id, best_score, exact = cand.get("id"), 1.0, True
                break
            score = _overlap(new_windows, set(cf[1:]))
            if score > best_score:
                best_id, best_score = cand.get("id"), score

        is_dup = exact or best_score >= s.dedup_overlap_threshold
        return StageOutput(
            data={
                "deduplicated": is_dup,
                "matched_recording_id": best_id if is_dup else None,
                "match_score": round(best_score, 3),
                "exact": exact,
            },
            metrics={"candidates": len(candidates), "best_score": round(best_score, 3)},
        )
