"""Train a Gaussian splat on a rented farm machine instead of this computer's GPU.

Run by the training's own child (:mod:`agenty_core.tools.splat_pipeline`) after the cameras are known: the
dataset folder goes to the machine's farm helper (``agentY deploy/farm-image``) as a tar, Brush trains there, the
log and the eval steps come back while it runs, and at the end the export and the last eval pictures are downloaded
into ``<job>/brush/`` exactly where a local Brush puts them, so ``splat_train.finish_training`` is the same for both.

The machine's address and token come in the environment (``AGENTY_FARM_URL``, ``AGENTY_FARM_TOKEN``), never in
``job.json``. ``splat_train.start_training`` reserves the machine in the farm (``gpu_pool.reserve_splat``) first.
"""
from __future__ import annotations

import os
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

POLL_SECONDS = 5.0
UPLOAD_TIMEOUT = 1800
# The only Brush flags the farm helper accepts; the local command's paths and binary are left behind.
FLAGS = ("--total-steps", "--max-splats", "--sh-degree", "--export-every", "--eval-split-every", "--eval-every")
SWITCHES = ("--eval-save-to-disk",)


class FarmError(Exception):
    pass


def remote_args(brush_command: list) -> list:
    """Brush's training flags from the local command line (binary, dataset and --export-path dropped)."""
    out, args, i = [], list(brush_command), 2
    while i < len(args):
        a = str(args[i])
        if a in SWITCHES:
            out.append(a)
        elif a in FLAGS and i + 1 < len(args):
            out += [a, str(args[i + 1])]
            i += 1
        elif a == "--export-path":
            i += 1
        i += 1
    return out


class Machine:
    def __init__(self, url: str, token: str = "", session=None):
        if not url:
            raise FarmError("no farm machine address was given to the training")
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        if session is None:
            import requests
            session = requests.Session()
        self.s = session

    def _check(self, r, what: str):
        if r.status_code >= 400:
            try:
                msg = r.json().get("error") or ""
            except Exception:  # noqa: BLE001
                msg = ""
            if not msg and r.status_code == 404:    # no such route: a machine from before splats
                msg = "the machine's image is too old for Gaussian splats; rent a new machine from the current image"
            msg = msg or r.text
            raise FarmError(f"farm machine: {what} failed ({r.status_code}): {str(msg)[:300]}")
        return r

    def get(self, path: str, what: str, **kw):
        h = {**self.headers, **kw.pop("headers", {})}
        return self._check(self.s.get(self.url + path, headers=h, timeout=kw.pop("timeout", 30), **kw), what)

    def post(self, path: str, what: str, **kw):
        h = {**self.headers, **kw.pop("headers", {})}
        return self._check(self.s.post(self.url + path, headers=h, timeout=kw.pop("timeout", 30), **kw), what)


def pack(folder: Path, dest: Path) -> int:
    """Tar ``folder``'s contents (no compression: the pictures are JPEG/PNG already)."""
    with tarfile.open(dest, "w") as tf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(folder)).replace(os.sep, "/"))
    return dest.stat().st_size


def _download(m: Machine, job: str, name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    r = m.get("/farm/splat/file", f"downloading {name}", params={"job": job, "name": name}, stream=True, timeout=600)
    with open(part, "wb") as fh:
        for chunk in r.iter_content(1 << 20):
            fh.write(chunk)
    os.replace(part, dest)


def train(jd: Path, job: dict, dataset: Path, brush_command: list, say: Callable[[str], None],
          machine: Optional[Machine] = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """Upload, train, follow, download. Returns 0 when ``brush/export_<steps>.ply`` is in place."""
    m = machine or Machine(os.environ.get("AGENTY_FARM_URL", ""), os.environ.get("AGENTY_FARM_TOKEN", ""))
    name = job["name"]
    where = job.get("farm", {}).get("name") or "the farm machine"
    with tempfile.TemporaryDirectory(prefix="splat_farm_") as tmp:
        tar = Path(tmp) / "dataset.tar"
        size = pack(dataset, tar)
        say(f"Sending {size / 1e6:.0f} MB of pictures to {where}")
        with open(tar, "rb") as fh:
            m.post("/farm/splat/upload", "upload", params={"job": name}, data=fh, timeout=UPLOAD_TIMEOUT,
                   headers={"Content-Type": "application/x-tar"})
    try:                                           # renders on the machine may hold its VRAM
        m.post("/free", "freeing VRAM", json={"unload_models": True, "free_memory": True})
    except Exception:  # noqa: BLE001
        pass
    m.post("/farm/splat/start", "start", json={"job": name, "args": remote_args(brush_command)})
    say(f"Training on {where}")
    out = jd / "brush"
    out.mkdir(exist_ok=True)
    log_from, failures = 0, 0
    with open(jd / "brush.log", "ab") as log:
        while True:
            sleep(POLL_SECONDS)
            try:
                st = m.get("/farm/splat", "status", params={"job": name, "log_from": log_from}).json()
                failures = 0
            except Exception as exc:  # noqa: BLE001 - a dropped connection is not the end of the training
                failures += 1
                if failures >= 24:                 # two minutes without an answer
                    raise FarmError(f"{where} stopped answering: {exc}")
                continue
            if st.get("log"):
                log.write(st["log"].encode("utf-8", "replace"))
                log.flush()
            log_from = int(st.get("log_size") or log_from)
            for step in st.get("evals") or []:     # local folders count the steps for the progress bar
                (out / f"eval_{step}").mkdir(exist_ok=True)
            state = st.get("state")
            if state == "running":
                continue
            if state != "done":
                return int(st.get("rc") or 1) or 1
            break
    steps = int(job["steps"])
    files = m.get("/farm/splat/files", "listing results", params={"job": name}).json().get("files") or []
    evals = sorted({f.split("/", 1)[0] for f in files if f.startswith("eval_") and "/" in f},
                   key=lambda d: int(d.split("_", 1)[1]) if d.split("_", 1)[1].isdigit() else -1)
    say(f"Bringing the splat back from {where}")
    for f in files:
        if evals and f.startswith(evals[-1] + "/"):
            _download(m, name, f, out / f)
    _download(m, name, f"export_{steps}.ply", out / f"export_{steps}.ply")
    try:
        m.post("/farm/splat/clean", "cleaning up", json={"job": name})
    except Exception:  # noqa: BLE001
        pass
    return 0


def stop(url: str, token: str, job: str) -> None:
    Machine(url, token).post("/farm/splat/stop", "stop", json={"job": job})
