"""Offline Atlas splat conversion and legacy world support."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from agenty_core.tools import splat_formats as sf
from agenty_core.tools import worldlabs_atlas as wl
from agenty_core.tools.tests.test_splat_formats import synthetic

BASE = "https://api.worldlabs.ai/marble/v1"


def png(color=(90, 120, 60)):
    b = io.BytesIO()
    Image.new("RGB", (64, 36), color).save(b, "PNG")
    return b.getvalue()


class Resp:
    def __init__(self, status=200, body=None, content=b"", headers=None):
        self.status_code, self._b, self.content, self.headers = status, body if body is not None else {}, content, headers or {}
        self.text = json.dumps(self._b)

    def json(self):
        return self._b


def spz_bytes(k=3):
    d = tempfile.mkdtemp()
    props, a = synthetic(n=30, k=k)
    sf.write_spz(Path(d) / "t.spz", props, a)
    return (Path(d) / "t.spz").read_bytes()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = self.tmp.name
        p = mock.patch.dict(os.environ, {"WLT_API_KEY": "wl_atlas_test", "WLT_API_BASE_URL": ""})
        p.start()
        self.addCleanup(p.stop)
        self.calls = []
        self.puts = []
        self.spz = spz_bytes()

    def stub(self, routes, downloads=None):
        """routes: {(METHOD, path): body | list of bodies | callable(json) -> body | Resp}; Marble paths are
        relative to its base, Atlas ones are prefixed ATLAS."""
        def request(method, url, headers=None, json=None, params=None, data=None, timeout=None, **kw):
            self.calls.append({"method": method, "url": url, "json": json, "headers": headers})
            if url.startswith("https://up/"):
                self.puts.append((method, url, headers, data))
                return Resp(200)
            if url.startswith(BASE):
                path = url[len(BASE):]
            elif "atlas-beta" in url:
                path = "ATLAS" + url.split("/api/v2", 1)[-1]
            else:
                path = url
            for (mm, p), fn in routes.items():
                if mm == method and path == p:
                    out = (fn.pop(0) if len(fn) > 1 else fn[0]) if isinstance(fn, list) else fn
                    out = out(json) if callable(out) else out
                    return out if isinstance(out, Resp) else Resp(200, out)
            return Resp(404, {"detail": f"no route {method} {path}"})

        def get(url, **kw):
            self.calls.append({"method": "GET*", "url": url})
            data = (downloads or {}).get(url)
            if data is None:
                data = self.spz if url.endswith(".spz") else b"glTF" if url.endswith(".glb") else png()
            return Resp(200, content=data)

        return mock.patch.object(wl.requests, "request", side_effect=request), mock.patch.object(wl.requests, "get", side_effect=get)

class SplatToMeshTests(Base):
    def atlas_routes(self):
        return {("POST", "ATLAS/assets"): {"id": "asset_s"},
                ("POST", "ATLAS/assets/asset_s:createUploadUrl"): {"uploadUrl": "https://up/s", "method": "PUT", "headers": {}},
                ("POST", "ATLAS/assets/asset_s:completeUpload"): {"id": "asset_s"},
                ("POST", "ATLAS/tasks:splats2Mesh"): {"id": "op_m", "done": True, "metadata": {"task": "splats2Mesh"},
                                                      "response": {"mesh": {"assetId": "am", "url": "https://dl/m.glb"}}}}

    def run_mesh(self, extra=None, **kw):
        a, b = self.stub({**self.atlas_routes(), **(extra or {})}, {"https://dl/m.glb": b"glTF"})
        with a, b:
            return json.loads(wl.atlas_splat_to_mesh(output_dir=self.out, **kw))

    def marble_world(self):
        wd = Path(self.out) / "scene"
        wd.mkdir()
        (wd / "world.json").write_text(json.dumps({"name": "scene", "provider": "worldlabs-marble", "world_id": "w_1",
                                                   "status": "ready", "files": {}}))
        return wd

    def test_marble_world_by_name(self):
        wd = self.marble_world()
        (wd / "splat_full_res.spz").write_bytes(self.spz)
        out = self.run_mesh(splat_path="scene")
        self.assertEqual(out["status"], "ok", out)
        self.assertEqual(Path(out["glb"]), wd / "mesh.glb")
        self.assertEqual(self.puts[0][3], self.spz)                                   # the world's own SPZ went up
        self.assertEqual(json.loads((wd / "world.json").read_text())["files"]["mesh"], "mesh.glb")

    def test_missing_legacy_spz_does_not_fetch(self):
        self.marble_world()
        self.assertEqual(self.run_mesh(splat_path="scene")["error_kind"], "args")
        self.assertFalse(self.calls)

    def test_ply_is_converted_to_spz_first(self):
        ply = Path(self.out) / "trained.ply"
        props, a = synthetic(n=12, k=3)
        sf.write_ply(ply, props, a)
        out = self.run_mesh(splat_path=str(ply))
        self.assertEqual(out["status"], "ok", out)
        sent = self.puts[0][3]
        self.assertEqual(sent[:2], b"\x1f\x8b")                                          # gzip: an SPZ
        f = Path(self.out) / "x.spz"
        f.write_bytes(sent)
        self.assertEqual(sf.spz_header(f)["count"], 12)

    def test_spz_path_and_bad_input(self):
        f = Path(self.out) / "own.spz"
        f.write_bytes(self.spz)
        self.assertEqual(self.run_mesh(splat_path=str(f))["status"], "ok")
        self.assertEqual(self.puts[0][3], self.spz)
        t = Path(self.out) / "x.obj"
        t.write_bytes(b"o")
        self.assertEqual(self.run_mesh(splat_path=str(t))["error_kind"], "args")
        self.assertEqual(self.run_mesh(splat_path="nothing_here")["error_kind"], "args")

    def test_atlas_fetch_finds_a_marble_mesh_job(self):
        wd = Path(self.out) / "scene"
        (wd / "pending").mkdir(parents=True)
        (wd / "pending" / "op_zz.json").write_text("{}")
        found, _ = wl._find_pending("op_zz", self.out)
        self.assertEqual(found, wd)


if __name__ == "__main__":
    unittest.main()
