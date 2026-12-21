"""Client for the ComfyUI Image Viewer's Farm. Only ComfyUI runs a scheduler."""
from urllib.parse import urlsplit

import requests

from agenty_core.paths import project_root
from agenty_core.utils.comfyui_client import ComfyUIClient


class PoolError(Exception):
    def __init__(self, message, status=422):
        self.status = status
        super().__init__(message)


def _request(body=None, *, training=False):
    base = ComfyUIClient().base_url
    headers = {}
    if training:
        # Never forward a local agent session token to a remote ComfyUI.
        if urlsplit(base).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise PoolError("Farm training requires a local ComfyUI")
        try:
            headers["X-AgentY-Token"] = (project_root() / ".agenty_token").read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise PoolError("Farm training needs the local agent session") from exc
    try:
        response = requests.request("GET" if body is None else "POST", base + "/imageviewer/farm",
                                    json=body, headers=headers, allow_redirects=False, timeout=120)
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise PoolError("Cannot reach the Image Viewer Farm in ComfyUI", 502) from exc
    if not isinstance(data, dict) or not response.ok or not data.pop("ok", False):
        message = data.get("error") if isinstance(data, dict) else None
        raise PoolError(message or "Invalid ComfyUI Farm response", response.status_code if not response.ok else 502)
    return data


def state():
    return _request()


def action(body):
    return _request(body)


def reserve_splat(job, job_dir, machine_id=""):
    return _request({"action": "reserve_splat", "job": job, "job_dir": str(job_dir), "machine": machine_id},
                    training=True)


def release_splat(machine_id, job=""):
    _request({"action": "release_splat", "job": job, "machine": machine_id}, training=True)


def splat_machine(machine_id):
    return _request({"action": "splat_machine", "machine": machine_id}, training=True)
