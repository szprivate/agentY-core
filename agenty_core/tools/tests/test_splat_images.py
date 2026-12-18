"""splat_images + the picture pipeline offline: picture sets (Dataset / folder), the COLMAP -> Y-up frame, and a
train_splat job from a Dataset with a fake pipeline child (no pycolmap, no Brush)."""

import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from agenty_core.tools import splat_images as si
from agenty_core.tools import splat_pipeline as sp
from agenty_core.tools import splat_train as st


def write_dataset(root: Path, name: str, n: int, crop_originals: bool = True) -> Path:
    ds = root / "agent" / "lora_datasets" / name
    (ds / "items").mkdir(parents=True)
    (root / "orig").mkdir(exist_ok=True)
    items = []
    for i in range(n):
        Image.new("RGB", (16, 12), (i * 9 % 255, 10, 10)).save(ds / "items" / f"i{i:03d}.png")
        orig = root / "orig" / f"o{i:03d}.jpg"
        Image.new("RGB", (32, 24)).save(orig)
        items.append({"id": f"i{i:03d}", "file": f"items/i{i:03d}.png", "kind": "image", "included": i != 1,
                      "original": str(orig) if crop_originals else ""})
    items.append({"id": "v", "file": "items/v.mp4", "kind": "video", "included": True})
    (ds / "manifest.json").write_text(json.dumps({"version": 1, "name": name, "kind": "scene", "items": items}))
    return ds


def look_at(c, target, up=(0, 1, 0)):
    """COLMAP-style camera-to-world (x right, y down, z forward) at ``c`` looking at ``target``."""
    c, target = np.asarray(c, float), np.asarray(target, float)
    z = target - c
    z /= np.linalg.norm(z)
    x = np.cross(z, -np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, c
    return m


class PictureSetTests(unittest.TestCase):
    def test_a_dataset_gives_its_included_originals(self):
        with tempfile.TemporaryDirectory() as d:
            ds = write_dataset(Path(d), "room", 5)
            pics = si.dataset_pictures(ds)
            self.assertEqual(len(pics), 4)                          # one left out, the film skipped
            self.assertTrue(all(p.parent.name == "orig" for p in pics))
            kind, folder, again = si.find_picture_set("room", output_dir=d)
            self.assertEqual((kind, folder), ("dataset", ds))
            self.assertEqual(again, pics)
            self.assertEqual(si.find_picture_set(str(ds / "manifest.json"))[1], ds)

    def test_items_when_the_originals_are_gone(self):
        with tempfile.TemporaryDirectory() as d:
            ds = write_dataset(Path(d), "room", 3, crop_originals=False)
            self.assertTrue(all(p.parent.name == "items" for p in si.dataset_pictures(ds)))

    def test_a_folder_of_pictures(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("b.JPG", "a.png", "notes.txt"):
                (Path(d) / n).write_bytes(b"x")
            kind, folder, pics = si.find_picture_set(d)
            self.assertEqual(kind, "pictures")
            self.assertEqual([p.name for p in pics], ["a.png", "b.JPG"])
            self.assertIsNone(si.find_picture_set(str(Path(d) / "nope")))


class FrameTests(unittest.TestCase):
    def test_up_rotation(self):
        for u in ([0, 1, 0], [0, -1, 0], [1, 0, 0], [0.3, -0.2, 0.9]):
            R = si.up_rotation([u])
            np.testing.assert_allclose(R @ (np.array(u) / np.linalg.norm(u)), [0, 1, 0], atol=1e-9)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(R), 1.0)

    def test_a_tilted_orbit_comes_out_upright_centred_and_scaled(self):
        # a ring of cameras round a point cloud, in a world turned upside down and tilted (as COLMAP's may be)
        rng = np.random.default_rng(0)
        P = rng.normal(scale=0.5, size=(400, 3))
        cams = [look_at([3 * math.cos(a), 1.0, 3 * math.sin(a)], [0, 0, 0]) for a in np.linspace(0, 2 * math.pi, 12, False)]
        tilt = np.array([[1, 0, 0], [0, math.cos(2.5), -math.sin(2.5)], [0, math.sin(2.5), math.cos(2.5)]])
        T = np.eye(4)
        T[:3, :3] = 7.0 * tilt
        T[:3, 3] = [10, -4, 2]
        worlds = []
        for m in cams:
            w = T @ m
            w[:3, :3] /= 7.0
            worlds.append(w)
        Pw = (7.0 * P @ tilt.T) + T[:3, 3]
        gls, Pn, frame = si.normalise(worlds, Pw)
        ups = np.array([g[:3, 1] for g in gls])
        np.testing.assert_allclose(ups.mean(0) / np.linalg.norm(ups.mean(0)), [0, 1, 0], atol=1e-6)
        centres = np.array([g[:3, 3] for g in gls])
        np.testing.assert_allclose(centres.mean(0), 0, atol=1e-6)
        self.assertTrue(np.allclose(centres[:, 1], centres[0, 1], atol=1e-6))   # the ring is level again
        for g in gls:                                                  # OpenGL: looking down -z, at the cloud
            fwd = -g[:3, 2]
            to_cloud = Pn.mean(0) - g[:3, 3]
            self.assertGreater(fwd @ to_cloud / np.linalg.norm(to_cloud), 0.95)
        d = np.median([np.median((Pn - g[:3, 3]) @ -g[:3, 2]) for g in gls])
        self.assertAlmostEqual(d, si.TARGET_DEPTH, delta=0.3)
        for g in gls:
            np.testing.assert_allclose(g[:3, :3] @ g[:3, :3].T, np.eye(3), atol=1e-9)


class FitPictureTests(unittest.TestCase):
    def test_big_pictures_are_scaled_with_their_lens(self):
        with tempfile.TemporaryDirectory() as d:
            big, small = Path(d) / "big.jpg", Path(d) / "small.png"
            Image.new("RGB", (4000, 3000)).save(big)
            Image.new("RGB", (800, 600)).save(small)
            f, size = si._fit_picture(big, Path(d) / "a.jpg", 1600)
            self.assertEqual((round(f, 3), size), (0.4, (1600, 1200)))
            with Image.open(Path(d) / "a.jpg") as im:
                self.assertEqual(im.size, (1600, 1200))
            self.assertEqual(si._fit_picture(small, Path(d) / "b.png", 1600), (1.0, (800, 600)))
            self.assertEqual(si._fit_picture(big, Path(d) / "c.jpg", 0)[0], 1.0)


class PipelineJobTests(unittest.TestCase):
    def test_too_few_pictures(self):
        with tempfile.TemporaryDirectory() as d:
            write_dataset(Path(d), "few", 4)
            with mock.patch.object(st, "brush_exe", return_value=Path(d) / "b.exe"), \
                    mock.patch.dict(sys.modules, {"pycolmap": types.ModuleType("pycolmap")}):
                out = json.loads(st._train("few", "", 1000, 100, 3, 0, False, False, d))
            self.assertEqual(out["error_kind"], "args")

    def test_a_dataset_trains_through_the_pipeline_child(self):
        with tempfile.TemporaryDirectory() as d:
            write_dataset(Path(d), "hall", 12)
            started = {}

            class Child:
                """The pipeline child: 'poses' (writes stage.json as the real one does) and leaves a result."""
                def __init__(self, args, **kw):
                    started["args"], started["env"] = args, kw.get("env")
                    jd = Path(args[-1])
                    job = json.loads((jd / "job.json").read_text())
                    started["job"] = job
                    brush = job["brush_command"]
                    export = Path(brush[brush.index("--export-path") + 1])
                    steps = int(brush[brush.index("--total-steps") + 1])
                    (export / f"eval_{steps}").mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (8, 8)).save(export / f"eval_{steps}" / "000_eval.png")
                    props = (["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
                             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
                    a = np.zeros((6, len(props)), "float32")
                    a[:, props.index("opacity")] = 3.0
                    a[:, [props.index(f"scale_{i}") for i in range(3)]] = math.log(0.05)
                    a[:, props.index("z")] = -3.0
                    a[0, props.index("z")] = 1.95                       # a floater right in front of the camera
                    a[0, props.index("scale_0")] = math.log(0.5)
                    st.write_ply(export / f"export_{steps}.ply", props, a)
                    cam = np.eye(4)
                    cam[2, 3] = 2.0
                    sp.write_stage(jd, stage="training", message="Training on 11 pictures", training_at=0,
                                   posed={"views": 11, "points": 50, "cameras": [[0, 0, 2.0]],
                                          "first_camera": cam.tolist()})
                    self.pid = 777

                def poll(self):
                    return 0
            client = mock.Mock()
            client.post.return_value = {"key": "t"}
            with mock.patch.object(st, "brush_exe", return_value=Path(d) / "brush_app"), \
                    mock.patch.dict(sys.modules, {"pycolmap": types.ModuleType("pycolmap")}), \
                    mock.patch.object(st.subprocess, "Popen", Child), \
                    mock.patch("agenty_core.utils.comfyui_client.get_client", return_value=client), \
                    mock.patch.object(st, "_publish"):
                out = json.loads(st._train("hall", "hall", 1000, 100000, 3, 5, False, True, d))
            self.assertEqual(out["status"], "ok", out)
            args = started["args"]
            self.assertEqual(args[1:3], ["-m", "agenty_core.tools.splat_pipeline"])
            self.assertIn(str(Path(st.__file__).resolve().parents[2]), started["env"]["PYTHONPATH"])
            self.assertEqual(len(started["job"]["pictures"]), 11)
            self.assertEqual(started["job"]["source_kind"], "pictures")
            self.assertNotIn("--eval-split-every", started["job"]["brush_command"])   # the child adds it after posing
            self.assertEqual(out["splats"], 5)                         # the floater near the posed camera is gone
            job = json.loads((Path(out["folder"]) / "job.json").read_text())
            self.assertEqual(job["views"], 11)
            self.assertEqual(job["first_camera"][2][3], 2.0)

    def test_a_posing_failure_is_reported_in_words(self):
        with tempfile.TemporaryDirectory() as d:
            write_dataset(Path(d), "bad", 10)

            class Child:
                def __init__(self, args, **kw):
                    sp.write_stage(Path(args[-1]), stage="failed", error="COLMAP could not place the cameras",
                                   error_kind="execution")
                    self.pid = 5

                def poll(self):
                    return 3
            with mock.patch.object(st, "brush_exe", return_value=Path(d) / "b"), \
                    mock.patch.dict(sys.modules, {"pycolmap": types.ModuleType("pycolmap")}), \
                    mock.patch.object(st.subprocess, "Popen", Child):
                out = json.loads(st._train("bad", "bad", 1000, 100, 3, 2, False, False, d))
            self.assertIn("COLMAP could not place", out["error"])

    def test_running_reports_the_stage(self):
        with tempfile.TemporaryDirectory() as d:
            write_dataset(Path(d), "slow", 10)

            class Child:
                def __init__(self, args, **kw):
                    sp.write_stage(Path(args[-1]), stage="posing", message="Matching the pictures")
                    self.pid = 6

                def poll(self):
                    return None
            with mock.patch.object(st, "brush_exe", return_value=Path(d) / "b"), \
                    mock.patch.dict(sys.modules, {"pycolmap": types.ModuleType("pycolmap")}), \
                    mock.patch.object(st.subprocess, "Popen", Child):
                out = json.loads(st._train("slow", "slow", 1000, 100, 3, 0, False, False, d))
            self.assertEqual((out["status"], out["stage"], out["message"]), ("running", "posing", "Matching the pictures"))

    def test_stop(self):
        with tempfile.TemporaryDirectory() as d:
            write_dataset(Path(d), "long", 10)

            class Child:
                def __init__(self, args, **kw):
                    self.pid, self.code, self.killed = 8, None, False

                def poll(self):
                    return self.code

                def kill(self):
                    self.code, self.killed = -9, True
            with mock.patch.object(st, "brush_exe", return_value=Path(d) / "b"), \
                    mock.patch.dict(sys.modules, {"pycolmap": types.ModuleType("pycolmap"), "psutil": None}), \
                    mock.patch.object(st.subprocess, "Popen", Child):
                st._train("long", "long", 1000, 100, 3, 0, False, False, d)
                out = st.stop_training("long", d)
                self.assertTrue(out["stopped"])
                self.assertTrue(st._PROCS["long"].killed)
                again = json.loads(st.splat_training_status("long", output_dir=d))
            self.assertEqual(again["error_kind"], "stopped")


if __name__ == "__main__":
    unittest.main()
