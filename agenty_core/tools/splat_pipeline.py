"""The background child of a ``train_splat`` from pictures: find the cameras (``splat_images``), then run Brush.

``python -m agenty_core.tools.splat_pipeline <job folder>`` - started by ``splat_train.start_training`` so posing
(minutes of CPU) and training (minutes of GPU) never run in the agent's or the host's process. It reads the job's
``job.json`` (``pictures``, ``brush_command``) and keeps ``stage.json`` up to date:

    {"stage": "posing" | "training" | "failed", "message": str, "updated": epoch, "training_at": epoch,
     "posed": {views, points, cameras, first_camera, frame, pictures} (after posing),
     "error": str, "error_kind": str (when failed)}

Brush's output goes to ``brush.log`` as for an Atlas world; the exit code is Brush's (3 when posing failed).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_stage(jd: Path, **kw) -> None:
    f = jd / "stage.json"
    try:
        old = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    old.update(kw, updated=time.time())
    tmp = f.with_name(f"stage.json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(old, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def read_stage(jd: Path) -> dict:
    try:
        out = json.loads((Path(jd) / "stage.json").read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    jd = Path(argv[0])
    job = json.loads((jd / "job.json").read_text(encoding="utf-8"))
    from agenty_core.tools import splat_images as si
    say = lambda m: (write_stage(jd, stage="posing", message=m), print(m, flush=True))   # noqa: E731
    try:
        posed = si.pose_pictures([Path(p) for p in job["pictures"]], jd / "colmap", jd / "dataset", say)
    except si.PosingError as exc:
        write_stage(jd, stage="failed", message=str(exc), error=str(exc), error_kind=exc.kind)
        return 3
    except Exception as exc:  # noqa: BLE001
        write_stage(jd, stage="failed", message=str(exc), error=f"{type(exc).__name__}: {exc}", error_kind="execution")
        return 3
    write_stage(jd, stage="training", message=f"Training on {posed['views']} pictures", posed=posed,
                training_at=time.time())
    args = list(job["brush_command"])
    split = posed["views"] + 2                     # hold out only the extra copy of the first picture
    args += ["--eval-split-every", str(split), "--eval-every", str(max(500, int(job["steps"]) // 10)),
             "--eval-save-to-disk"]
    with open(jd / "brush.log", "ab") as log:
        rc = subprocess.call(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=str(jd))
    if rc != 0:
        write_stage(jd, stage="failed", message=f"Brush stopped with code {rc}", error=f"Brush stopped with code {rc}",
                    error_kind="execution")
    return rc


if __name__ == "__main__":
    sys.exit(main())
