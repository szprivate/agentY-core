"""Gaussian splat training on a farm machine: the client (splat_farm) and the pool's reservation (gpu_pool)."""
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from agenty_core.tools import splat_farm as sf
from agenty_core.utils import gpu_pool as gp


class Resp:
    def __init__(self, status=200, body=None, raw=b""):
        self.status_code, self._body, self._raw = status, body, raw
        self.text = json.dumps(body) if body is not None else raw.decode("utf-8", "replace")

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body

    def iter_content(self, n):
        yield self._raw


class FakeMachine:
    """Stands in for the farm helper: two polls running, then done with an export and two eval folders."""

    def __init__(self, steps=500, finish="done"):
        self.calls, self.polls, self.steps, self.finish = [], 0, steps, finish
        self.uploaded = None
        self.headers_seen = []

    def post(self, url, headers=None, timeout=None, **kw):
        path = url.split("8199", 1)[1]
        self.calls.append(("POST", path, kw.get("json")))
        self.headers_seen.append(headers)
        if path == "/farm/splat/upload":
            self.uploaded = tarfile.open(fileobj=io.BytesIO(kw["data"].read())).getnames()
        return Resp(body={"ok": True})

    def get(self, url, headers=None, timeout=None, params=None, **kw):
        path = url.split("8199", 1)[1]
        self.calls.append(("GET", path, params))
        if path == "/farm/splat":
            self.polls += 1
            if self.polls < 3:
                return Resp(body={"state": "running", "log": f"line {self.polls}\n", "log_size": self.polls * 7,
                                  "evals": [250] if self.polls == 2 else [], "exports": []})
            return Resp(body={"state": self.finish, "rc": 0 if self.finish == "done" else 101, "log": "end\n",
                              "log_size": 30, "evals": [250, 500], "exports": [self.steps]})
        if path == "/farm/splat/files":
            return Resp(body={"files": ["eval_250/000_eval.png", "eval_500/000_eval.png", f"export_{self.steps}.ply"]})
        if path == "/farm/splat/file":
            return Resp(raw=f"bytes of {params['name']}".encode())
        return Resp(404, raw=b"404: Not Found")


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jd = Path(self.tmp.name) / "hall"
        ds = self.jd / "dataset"
        (ds / "images").mkdir(parents=True)
        (ds / "images" / "0001.jpg").write_bytes(b"jpg")
        (ds / "transforms.json").write_text("{}")
        self.job = {"name": "hall", "steps": 500, "farm": {"name": "vast-1"}}
        self.cmd = ["/x/brush_app", str(ds), "--total-steps", "500", "--max-splats", "1000", "--sh-degree", "0",
                    "--export-every", "500", "--export-path", str(self.jd / "brush"),
                    "--eval-split-every", "3", "--eval-every", "500", "--eval-save-to-disk"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_remote_args_drop_the_binary_and_paths(self):
        self.assertEqual(sf.remote_args(self.cmd),
                         ["--total-steps", "500", "--max-splats", "1000", "--sh-degree", "0", "--export-every", "500",
                          "--eval-split-every", "3", "--eval-every", "500", "--eval-save-to-disk"])

    def test_train_uploads_follows_and_brings_the_splat_back(self):
        fake = FakeMachine()
        m = sf.Machine("http://box:8199", "tok", session=fake)
        said = []
        rc = sf.train(self.jd, self.job, self.jd / "dataset", self.cmd, said.append, machine=m, sleep=lambda s: None)
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(fake.uploaded), ["images/0001.jpg", "transforms.json"])
        start = [c for c in fake.calls if c[1] == "/farm/splat/start"][0][2]
        self.assertEqual(start["job"], "hall")
        self.assertNotIn("--export-path", start["args"])
        self.assertTrue(all(h.get("Authorization") == "Bearer tok" for h in fake.headers_seen))
        self.assertEqual((self.jd / "brush" / "export_500.ply").read_bytes(), b"bytes of export_500.ply")
        self.assertTrue((self.jd / "brush" / "eval_500" / "000_eval.png").exists())
        self.assertFalse((self.jd / "brush" / "eval_250" / "000_eval.png").exists())   # only the last eval
        self.assertIn("line 1\nline 2\nend\n", (self.jd / "brush.log").read_text())
        self.assertIn(("POST", "/farm/splat/clean", {"job": "hall"}), fake.calls)
        self.assertTrue(any("Training on vast-1" in s for s in said))

    def test_a_failed_training_returns_its_code(self):
        m = sf.Machine("http://box:8199", "", session=FakeMachine(finish="failed"))
        rc = sf.train(self.jd, self.job, self.jd / "dataset", self.cmd, lambda s: None, machine=m, sleep=lambda s: None)
        self.assertEqual(rc, 101)
        self.assertFalse((self.jd / "brush" / "export_500.ply").exists())

    def test_an_old_machine_image_is_named(self):
        class Old(FakeMachine):
            def post(self, url, **kw):
                return Resp(404, raw=b"404: Not Found")
        m = sf.Machine("http://box:8199", "", session=Old())
        with self.assertRaises(sf.FarmError) as cm:
            sf.train(self.jd, self.job, self.jd / "dataset", self.cmd, lambda s: None, machine=m, sleep=lambda s: None)
        self.assertIn("too old", str(cm.exception))


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        gp._state = None
        gp.set_state_path(Path(self.tmp.name) / "pool.json")
        gp.set_transport(lambda method, url, **kw: gp._Resp(200, b'{"queue_running": [], "queue_pending": []}'))

    def tearDown(self):
        gp.set_transport(None)
        gp.set_state_path(None)
        gp._state = None
        self.tmp.cleanup()

    def test_reserve_takes_a_free_machine_and_keeps_renders_off_it(self):
        with self.assertRaises(gp.PoolError) as cm:
            gp.reserve_splat("hall", self.tmp.name)
        self.assertIn("Rent one in the Farm space", str(cm.exception))
        a = gp._new_machine("url", "a", url="http://a", token="ta", state="ready", usd_per_hour=0.6)
        b = gp._new_machine("url", "b", url="http://b", token="tb", state="ready", usd_per_hour=0.4)
        got = gp.reserve_splat("hall", self.tmp.name)
        self.assertEqual((got["id"], got["token"]), (b["id"], "tb"))       # the cheaper one
        job = {"machines": [], "id": "j"}
        task = {"tried": []}
        self.assertEqual(gp._pick_machine(job, task)["id"], a["id"])
        self.assertEqual(gp._public_machine(b)["splat"]["job"], "hall")
        self.assertNotIn("token", gp._public_machine(b))
        gp.release_splat(b["id"], "hall")
        self.assertIsNone(gp._load()["machines"][b["id"]]["splat"])

    def test_tick_lets_go_of_a_training_that_ended(self):
        m = gp._new_machine("url", "a", url="http://a", state="ready")
        jd = Path(self.tmp.name) / "hall"
        jd.mkdir()
        (jd / "job.json").write_text(json.dumps({"status": "running"}))
        gp.reserve_splat("hall", str(jd))
        m["splat"]["since"] -= 120
        gp._check_splat(m)
        self.assertTrue(m["splat"])                                         # still training
        (jd / "job.json").write_text(json.dumps({"status": "done"}))
        gp._check_splat(m)
        self.assertIsNone(m["splat"])


if __name__ == "__main__":
    unittest.main()
