import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import static_defines as sd

REVIEWER_COMMENT_IDS = ("R2-C1", "R2-C2", "R2-C3")
REVIEWER_OUTPUT_ROOT = Path(sd.REVIEWER_OUTPUTS)


def default_run_id(seed: int = 7) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_seed{seed}"


def reviewer_run_dir(run_id: str) -> Path:
    path = REVIEWER_OUTPUT_ROOT / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def reviewer_comment_dir(run_id: str, comment_id: str) -> Path:
    if comment_id not in REVIEWER_COMMENT_IDS:
        raise ValueError(f"Unknown comment_id {comment_id!r}. Expected one of {REVIEWER_COMMENT_IDS}")
    path = reviewer_run_dir(run_id) / comment_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def imputation_subdir(run_id: str, nan_value: int) -> Path:
    folder = "nan0" if nan_value == 0 else "nan-1"
    path = reviewer_comment_dir(run_id, "R2-C3") / folder
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def write_manifest(run_dir: Path, params: dict, artifact_index: Dict[str, List[str]]) -> Path:
    manifest = {
        "run_id": run_dir.name,
        "params": params,
        "comment_outputs": artifact_index,
    }
    manifest_path = run_dir / "RUN_MANIFEST.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest_path


class ReviewerOutputWriter:
    """Collects artifact paths per reviewer comment and writes RUN_MANIFEST.json."""

    def __init__(self, run_id: str, params: Optional[dict] = None):
        self.run_id = run_id
        self.run_dir = reviewer_run_dir(run_id)
        self.params = params or {}
        self.artifact_index: Dict[str, List[str]] = {cid: [] for cid in REVIEWER_COMMENT_IDS}

    def register(self, comment_id: str, relative_path: str):
        rel = relative_path.replace("\\", "/")
        if rel not in self.artifact_index[comment_id]:
            self.artifact_index[comment_id].append(rel)

    def path(self, comment_id: str, filename: str) -> Path:
        return reviewer_comment_dir(self.run_id, comment_id) / filename

    def finalize(self) -> Path:
        return write_manifest(self.run_dir, self.params, self.artifact_index)
