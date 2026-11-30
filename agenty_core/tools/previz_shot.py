"""Animate a camera through a 3D scene in the ComfyUI Image Viewer and render the move.

The step after "picture -> 3D scene" (a bEpic world, or a mesh from MoGe /
TripoSplat / SHARP): author a keyframed camera, have the viewer play it and write
the clip. That clip is a camera-accurate layout of the shot, which a video model
with a control input (Wan Fun Control, LTX IC-LoRA) turns into the finished shot.

The scene is plain JSON in the viewer's previz format (see the viewer's
``imageViewer_scene3d.js``): items with ``tracks`` of ``{f, v, ease}`` keys, rotations
in degrees, XYZ order, a camera looking down -Z. One call to the viewer's
``POST /imageviewer/previz_shot`` (through ComfyUI's HTTP API) opens it and renders; the
page does the drawing, so the browser with the viewer has to be open.

Camera moves are written relative to where the picture's own camera stood (the
world's ``refcam``, or the origin looking down -Z for a bare mesh): ``forward`` is
metres along the horizontal view direction, ``up`` metres of height, ``right``
sideways, ``yaw`` / ``pitch`` / ``roll`` degrees turned.

Frames. Two coordinate systems exist and the move says which one it speaks:

* the PICTURE frame - the source picture's camera is the origin, looking down -Z, Y up (an Atlas
  ``world.glb``, a MoGe / SHARP mesh: the mesh IS in this frame);
* the WORLD frame - the scene's own absolute coordinates. A trained Gaussian splat lives in the Atlas
  world's frame, where the first picture's camera stands at e.g. y = 1.01 (not at the origin).

``forward`` / ``right`` / ``up`` / ``yaw`` / ``pitch`` / ``roll`` are ALWAYS relative to the picture camera.
Absolute ``position`` / ``look_at`` (and an orbit centre given as a point) are read in ``frame``
("picture" or "world"); for a mesh both are the same, for a splat they differ by the picture camera's
pose, which is read from the splat's training job (or the Atlas world's first view).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Optional

from agenty_core._compat import tool

logger = logging.getLogger("agenty_core.previz_shot")

CAMERA_ID = "shotcam"
_EASES = ("linear", "smooth", "hold")

# -- small vector / matrix helpers (3x3 row-major lists) ----------------------


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    n = math.sqrt(sum(x * x for x in a)) or 1.0
    return [x / n for x in a]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def _ry(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def euler_to_matrix(rot):
    """three.js Euler 'XYZ' (degrees) -> rotation matrix: R = Rx * Ry * Rz."""
    return _mul(_mul(_rx(rot[0]), _ry(rot[1])), _rz(rot[2]))


def _unwrap(a, ref):
    while a - ref > 180:
        a -= 360
    while a - ref < -180:
        a += 360
    return a


def matrix_to_euler(m, near=None):
    """Inverse of euler_to_matrix, degrees.

    With `near` (the previous key) this is an Euler filter: every rotation has two XYZ solutions,
    (x, y, z) and (x + 180, 180 - y, z + 180). Each is unwrapped toward `near` and the one closest
    to it wins, so consecutive keys never flip to the other solution - interpolating across such a
    flip swings the camera through a roll/tilt the real move never makes.
    """
    y = math.asin(max(-1.0, min(1.0, m[0][2])))
    if abs(m[0][2]) < 0.9999999:
        x = math.atan2(-m[1][2], m[2][2])
        z = math.atan2(-m[0][1], m[0][0])
    else:
        x = math.atan2(m[2][1], m[1][1])
        z = 0.0
    out = [math.degrees(x), math.degrees(y), math.degrees(z)]
    if near is None:
        return out
    alt = [out[0] + 180.0, 180.0 - out[1], out[2] + 180.0]
    best = None
    for cand in (out, alt):
        c = [_unwrap(cand[i], near[i]) for i in range(3)]
        d = sum((c[i] - near[i]) ** 2 for i in range(3))
        if best is None or d < best[0]:
            best = (d, c)
    return best[1]


def look_at_matrix(position, target, up=(0.0, 1.0, 0.0)):
    """A camera at `position` looking at `target` (camera looks down its own -Z)."""
    back = _norm(_sub(position, target))
    right = _norm(_cross(list(up), back))
    true_up = _cross(back, right)
    return [[right[0], true_up[0], back[0]], [right[1], true_up[1], back[1]], [right[2], true_up[2], back[2]]]


def _col(m, j):
    return [m[0][j], m[1][j], m[2][j]]


def _r(v, n=4):
    return [round(float(x), n) for x in v]


# -- the camera path ----------------------------------------------------------


_REL_FIELDS = ("forward", "right", "up", "yaw", "pitch", "roll")
FRAMES = ("picture", "world")


def pose_from_matrix(R, t, fov=None, source="") -> dict:
    """A picture-camera pose {R, t, position, rotation, fov, source} from a camera-to-world matrix."""
    return {"R": [list(map(float, r)) for r in R], "t": [float(x) for x in t], "position": _r(t, 4),
            "rotation": _r(matrix_to_euler([list(map(float, r)) for r in R]), 3),
            "fov": float(fov) if fov else None, "source": source}


def resolve_frame_moves(moves, frame: str, picture_pose):
    """`moves` with absolute position / look_at converted from `frame` into scene coordinates.

    With a picture pose that is not the origin (a splat in the Atlas world's frame) the frame must be named:
    the same numbers are two different places in the two frames, and guessing is how a camera ends up under
    the floor. Without one (a mesh in the picture frame) both frames are the same and `frame` is optional."""
    from agenty_core.tools.camera_check import apply_frame
    if frame not in ("",) + FRAMES:
        raise ValueError(f"frame must be 'picture' or 'world', not {frame!r}")
    out, needs = [], False
    for mv in moves:
        mv = dict(mv)
        if mv.get("position") is not None:
            needs = True
            for k in ("position", "look_at"):
                if mv.get(k) is not None:
                    mv[k] = apply_frame(mv[k], picture_pose, frame)
        out.append(mv)
    if needs and picture_pose and not frame:
        raise ValueError(
            "this scene is a splat in the world's own frame, where the picture camera stands at "
            f"{picture_pose['position']} (not at the origin): say what your absolute position / look_at keys "
            "mean - frame='world' (the splat's own coordinates, as the viewer shows them) or "
            "frame='picture' (metres from the picture camera: origin = where it stood, -Z = where it looked).")
    return out


def camera_pose_keys(base_pos, base_rot, moves, fps, base_fov=None):
    """[(frame, position, rotation_deg, fov|None)] for `moves`, relative to the base pose.

    Each move: ``t`` (seconds) and any of ``forward``/``right``/``up`` (metres),
    ``yaw``/``pitch``/``roll`` (degrees), ``fov`` (vertical degrees), or an absolute
    ``position`` [x, y, z] with ``look_at`` [x, y, z] instead of the relative fields.
    """
    r0 = euler_to_matrix(base_rot)
    fwd_cam = [-x for x in _col(r0, 2)]                      # where the camera looks
    flat = [fwd_cam[0], 0.0, fwd_cam[2]]
    if abs(flat[0]) + abs(flat[2]) < 1e-6:                   # looking straight down/up: use its up vector
        flat = [_col(r0, 1)[0], 0.0, _col(r0, 1)[2]]
    flat = _norm(flat)
    side = _norm(_cross(flat, [0.0, 1.0, 0.0]))              # horizontal right
    keys, prev = [], None
    for mv in moves:
        f = int(round(float(mv.get("t", 0.0)) * fps))
        if mv.get("position") is not None:
            pos = [float(x) for x in mv["position"]]
            if mv.get("look_at") is not None:
                rm = look_at_matrix(pos, [float(x) for x in mv["look_at"]])
            else:
                rm = r0
        else:
            fw, rt, up = float(mv.get("forward", 0)), float(mv.get("right", 0)), float(mv.get("up", 0))
            pos = [base_pos[i] + flat[i] * fw + side[i] * rt + (up if i == 1 else 0.0) for i in range(3)]
            rm = _mul(_mul(_mul(_ry(float(mv.get("yaw", 0))), r0), _rx(float(mv.get("pitch", 0)))),
                      _rz(float(mv.get("roll", 0))))
        rot = matrix_to_euler(rm, prev)
        prev = rot
        keys.append((f, pos, rot, float(mv["fov"]) if mv.get("fov") is not None else base_fov))
    return keys


def camera_item(keys, fov, resolution, ease="linear"):
    """The scene's camera item: first key as its static pose, the keys as tracks."""
    ease = ease if ease in _EASES else "linear"
    _f0, p0, r0, _ = keys[0]
    tracks = {"position": [{"f": f, "v": _r(p), "ease": ease} for f, p, _rot, _fv in keys],
              "rotation": [{"f": f, "v": _r(r, 3), "ease": ease} for f, _p, r, _fv in keys]}
    fovs = [(f, v) for f, _p, _rot, v in keys if v is not None]
    if len({round(v, 4) for _f, v in fovs}) > 1:
        tracks["fov"] = [{"f": f, "v": round(v, 3), "ease": ease} for f, v in fovs]
    return {"id": CAMERA_ID, "kind": "camera", "name": "Shot camera", "position": _r(p0),
            "rotation": _r(r0, 3), "scale": [1, 1, 1], "fov": round(float(keys[0][3] or fov), 3),
            "resolution": [int(resolution[0]), int(resolution[1])], "pivot": [0, 0, 0], "visible": True,
            "tracks": tracks, "parent": None}


def model_item(path, name="Scene model", position=None, rotation=None, scale=1.0):
    ext = os.path.splitext(path)[1][1:].lower()
    s = [float(scale)] * 3 if not isinstance(scale, (list, tuple)) else [float(x) for x in scale]
    return {"id": "scene", "kind": "model", "name": name,
            "src": {"kind": "model", "format": ext, "path": path, "name": os.path.basename(path), "external": True},
            "position": _r(position or [0, 0, 0]), "rotation": _r(rotation or [0, 0, 0], 3), "scale": s,
            "pivot": [0, 0, 0], "visible": True, "tracks": {}, "parent": None}


# Pieces of a world that are not the picture's own place: dropped from a control render.
_WORLD_DROP = {"terrain", "scatter", "light"}


def scene_from_world(world: dict, keep_all: bool = False) -> tuple[dict, dict]:
    """(scene, refcam) from a world's scene JSON. Unless `keep_all`, the terrain, scatter and
    lamps go, and the picture's depth view goes too when a scene model stands in for it."""
    scene = json.loads(json.dumps(world))
    items = scene.get("items") or []
    ref = next((i for i in items if i.get("id") == "refcam"), None) or {}
    if not keep_all:
        has_model = any(i.get("id") == "scene" for i in items)
        scene["items"] = [i for i in items if i.get("kind") not in _WORLD_DROP
                          and not (has_model and i.get("kind") == "depthmesh")]
    scene.pop("walk", None)
    return scene, ref


# -- fitting the ground a single-picture model stands on ----------------------


def glb_vertices(path: str):
    """All POSITION vertices of a .glb as an (N, 3) float array (numpy only), or None."""
    import struct
    import numpy as np
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
        if blob[:4] != b"glTF":
            return None
        jlen = struct.unpack_from("<I", blob, 12)[0]
        js = json.loads(blob[20:20 + jlen])
        binary = blob[20 + jlen + 8:]
        out = []
        for mesh in js.get("meshes", []):
            for prim in mesh.get("primitives", []):
                acc = js["accessors"][prim["attributes"]["POSITION"]]
                view = js["bufferViews"][acc["bufferView"]]
                stride = view.get("byteStride") or 12
                off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                raw = np.frombuffer(binary, dtype=np.uint8, count=acc["count"] * stride, offset=off)
                out.append(raw.reshape(acc["count"], stride)[:, :12].copy().view("<f4").reshape(-1, 3))
        return np.concatenate(out).astype("float64") if out else None
    except Exception:  # noqa: BLE001
        logger.exception("could not read %s", path)
        return None


def fit_ground_plane(points, near=2.0, far=45.0, below_deg=1.5, tol=0.12, iters=400, seed=1):
    """RANSAC plane through the ground of a camera-space point cloud (camera at the origin looking
    down -Z, +Y up): the points below the horizon, `near`..`far` metres away. Returns (normal, c)
    with normal pointing up and the plane n.p + c = 0, plus the inlier share; None if it fails."""
    import numpy as np
    pts = np.asarray(points, dtype="float64")
    pts = pts[np.isfinite(pts).all(axis=1)]
    dist = np.linalg.norm(pts, axis=1)
    elev = np.degrees(np.arcsin(np.clip(pts[:, 1] / np.maximum(dist, 1e-9), -1, 1)))
    sel = pts[(dist >= near) & (dist <= far) & (elev < -below_deg)]
    if len(sel) < 200:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = sel[rng.choice(len(sel), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        if n[1] < 0:
            n = -n
        if n[1] < 0.85:                                        # a ground, not a wall
            continue
        cnt = int((np.abs(sel @ n - a @ n) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, -float(a @ n)), cnt
    if best is None:
        return None
    n, c0 = best
    for _ in range(3):                                         # least squares on the inliers
        inl = sel[np.abs(sel @ n + c0) < tol]
        if len(inl) < 50:
            break
        ctr = inl.mean(axis=0)
        n = np.linalg.eigh(np.cov((inl - ctr).T))[1][:, 0]            # smallest-variance direction
        if n[1] < 0:
            n = -n
        c0 = -float(ctr @ n)
    return n, c0, best_n / len(sel)


def level_rotation(normal):
    """Euler XYZ degrees of the smallest rotation taking `normal` to +Y."""
    import numpy as np
    n = np.asarray(normal, dtype="float64")
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(n, y)
    sn, cs = float(np.linalg.norm(axis)), float(n @ y)
    if sn < 1e-9:
        return [0.0, 0.0, 0.0]
    axis = axis / sn
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + sn * k + (1 - cs) * (k @ k)
    return matrix_to_euler(rot.tolist())


def mean_colour(image_path: str, band=(0.62, 1.0)) -> str:
    """The median colour of a horizontal band of a picture (the ground), as #rrggbb."""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(image_path).convert("RGB")
        w, h = im.size
        arr = np.asarray(im.crop((0, int(h * band[0]), w, int(h * band[1]))))
        r, g, b = (int(x) for x in np.median(arr.reshape(-1, 3), axis=0))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:  # noqa: BLE001
        return "#4a5564"


def level_world_ground(scene: dict, ref: dict, ground_color: str = "", below: float = 0.03):
    """Make the sand of a camera-frame scene model flat. Fits a plane to the model's ground, turns the
    model and the picture's camera together by the tilt (the first frame still matches the picture),
    and returns (ref_pose, ground_item, info) - or None when there is nothing to fit."""
    import numpy as np
    sm = next((i for i in scene["items"] if i.get("id") == "scene"), None)
    path = ((sm or {}).get("src") or {}).get("path")
    if not path or ((sm or {}).get("scene_model") or {}).get("frame") not in ("camera_gl", "camera_cv"):
        return None
    pts = glb_vertices(path)
    if pts is None:
        return None
    if sm["scene_model"].get("frame") == "camera_cv":          # x right, y down, z forward -> y up, -z forward
        pts = pts * np.array([1.0, -1.0, -1.0])
    fit = fit_ground_plane(pts)
    if fit is None:
        return None
    n, c0, share = fit
    rot = level_rotation(n)
    pos = [float(x) for x in sm.get("position", [0, 0, 0])]
    gy = pos[1] - c0 - below
    if not ground_color:
        ref_src = ((ref or {}).get("reference") or {}).get("src")
        ground_color = "#4a5564"
        if isinstance(ref_src, dict) and ref_src.get("path"):
            ground_color = mean_colour(ref_src["path"])
    sm["rotation"] = _r(rot, 3)
    info = {"normal": [round(float(x), 4) for x in n], "tilt_deg": round(float(np.degrees(np.arccos(n[1]))), 2),
            "ground_y": round(gy, 3), "camera_height_m": round(-c0, 2), "inlier_share": round(share, 3),
            "colour": ground_color}
    return rot, ground_item(gy, ground_color), info


def ground_item(y: float, color: str = "#4a5564", size: float = 4000.0) -> dict:
    """A big flat plane at height `y`: the ground a single-picture model does not hold
    (it only has what the picture shows, so a camera moving forward soon films nothing below)."""
    return {"id": "ground", "kind": "primitive", "name": "Ground", "primitive": {"type": "plane"},
            "color": color, "position": [0, round(float(y), 4), 0], "rotation": [0, 0, 0], "scale": [size, 1, size],
            "pivot": [0, 0, 0], "visible": True, "tracks": {}, "parent": None}


PIVOT_ID = "orbitpivot"


def _eased(u: float, ease: str) -> float:
    """Where a key's ease puts the value at fraction *u* of the way: the viewer's "smooth" is the
    cubic with flat tangents at both keys (smoothstep), "linear" a straight line, "hold" a step."""
    u = max(0.0, min(1.0, u))
    if ease == "smooth":
        return u * u * (3.0 - 2.0 * u)
    if ease == "hold":
        return 0.0 if u < 1.0 else 1.0
    return u


def orbit_items(orbit: dict, base_pos, base_rot, fps: float, fov: float, resolution, ease: str = "linear"):
    """A camera rig that circles a subject: (pivot_group, camera, length, summary).

    The way an operator builds it: a pivot (group) stands on the subject and only turns about the
    vertical axis, ``degrees`` over the move; the camera is its child, on the pivot's +Z axis, moving
    straight back (``distance``) and up (``height``) while it tilts down to keep the subject in frame.
    Every track is a single angle or a straight line, so nothing can roll or wobble the way three
    interpolated Euler angles do on a 180-degree turn.

    orbit: {"center": [x, y, z] in scene coordinates, or {"forward", "right", "up"} metres from the
    picture's camera; "degrees": 180 (positive turns left, seen from above); "seconds": 5;
    "distance": [start, end] metres from the centre; "height": [start, end] metres above the centre;
    "start_yaw": degrees, default = the side facing the picture's camera; "look_at_height": metres
    above the centre the camera aims at (default 0, the centre itself); "keys": optional speed
    curve - [{"t": seconds, "degrees": angle turned so far, "ease": "smooth"|"linear"|"hold"}, ...]
    starting at t 0 / degrees 0 - for whip turns, holds and slow drifts (a turntable rhythm); it
    replaces "degrees"/"seconds", and distance/height still run start -> end over the whole move}.
    """
    center = orbit.get("center") or {}
    if isinstance(center, dict):
        cpos = camera_pose_keys(base_pos, base_rot, [{"t": 0, **center}], fps)[0][1]
    else:
        cpos = [float(x) for x in center]
        if len(cpos) != 3:
            raise ValueError("orbit center is [x, y, z] or {forward, right, up}")
    keys = orbit.get("keys") or []
    if keys:
        keys = sorted(({"t": float(k.get("t", 0)), "degrees": float(k.get("degrees", 0)),
                        "ease": k.get("ease") or ease} for k in keys), key=lambda k: k["t"])
        if keys[0]["t"] > 0:
            keys.insert(0, {"t": 0.0, "degrees": 0.0, "ease": keys[0]["ease"]})
        if len(keys) < 2 or keys[-1]["t"] <= 0:
            raise ValueError("orbit keys need at least two keys and a last t > 0")
        deg, seconds = keys[-1]["degrees"], keys[-1]["t"]
    else:
        deg = float(orbit.get("degrees", 180.0))
        seconds = float(orbit.get("seconds", 5.0))
    if seconds <= 0:
        raise ValueError("orbit seconds must be > 0")
    d0, d1 = (float(x) for x in (orbit.get("distance") or [2.0, 2.0]))
    h0, h1 = (float(x) for x in (orbit.get("height") or [0.0, 0.0]))
    aim = float(orbit.get("look_at_height", 0.0))
    if min(d0, d1) <= 0:
        raise ValueError("orbit distance must be > 0")
    if orbit.get("start_yaw") is not None:
        yaw0 = float(orbit["start_yaw"])
    else:
        dx, dz = base_pos[0] - cpos[0], base_pos[2] - cpos[2]
        if abs(dx) + abs(dz) < 1e-6:                        # centred on the picture's camera: face where it looks
            back = _col(euler_to_matrix(base_rot), 2)
            dx, dz = back[0], back[2]
        yaw0 = math.degrees(math.atan2(dx, dz))             # Ry(yaw) turns local +Z towards (dx, dz)
    ease = ease if ease in _EASES else "linear"
    last = int(round(seconds * fps))
    pivot = {"id": PIVOT_ID, "kind": "group", "name": "Orbit pivot", "position": _r(cpos),
             "rotation": [0.0, round(yaw0, 3), 0.0], "scale": [1, 1, 1], "pivot": [0, 0, 0], "visible": True,
             "parent": None,
             "tracks": {"rotation": [{"f": 0, "v": [0.0, round(yaw0, 3), 0.0], "ease": ease},
                                     {"f": last, "v": [0.0, round(yaw0 + deg, 3), 0.0], "ease": ease}]}}
    if keys:
        # Only the pivot's Y angle is keyed (one channel), so a whip is a pure turn. A key's "ease"
        # says how the turn arrives at it; the viewer reads the ease off the key a segment LEAVES,
        # so each track key carries the next key's ease.
        for a, b in zip(keys, keys[1:]):
            if abs(b["degrees"] - a["degrees"]) >= 180:
                raise ValueError("orbit keys: each step must turn less than 180 degrees (the viewer "
                                 "takes the short way round) - add a key in between")
        pivot["tracks"]["rotation"] = [
            {"f": int(round(k["t"] * fps)), "v": [0.0, round(yaw0 + k["degrees"], 3), 0.0],
             "ease": (nxt["ease"] if nxt["ease"] in _EASES else ease)}
            for k, nxt in zip(keys, keys[1:] + keys[-1:])]
    # The camera's own keys: dense (every 3 frames) so the tilt follows the true look-at angle; each
    # sample already carries the move's ease, so the keys between them are linear.
    step = 3
    frames = sorted(set(list(range(0, last, step)) + [last]))
    pos_keys, rot_keys = [], []
    for f in frames:
        u = (f / last if last else 1.0) if keys else _eased(f / last if last else 1.0, ease)
        d, h = d0 + (d1 - d0) * u, h0 + (h1 - h0) * u
        pitch = -math.degrees(math.atan2(h - aim, d))
        pos_keys.append({"f": f, "v": _r([0.0, h, d]), "ease": "linear"})
        rot_keys.append({"f": f, "v": [round(pitch, 3), 0.0, 0.0], "ease": "linear"})
    cam = {"id": CAMERA_ID, "kind": "camera", "name": "Shot camera", "position": pos_keys[0]["v"],
           "rotation": rot_keys[0]["v"], "scale": [1, 1, 1], "fov": round(float(fov), 3),
           "resolution": [int(resolution[0]), int(resolution[1])], "pivot": [0, 0, 0], "visible": True,
           "tracks": {"position": pos_keys, "rotation": rot_keys}, "parent": PIVOT_ID}
    # Where the camera really goes, in scene coordinates: its own keys are local to the turning pivot
    # (they stay on the pivot's axis), so check the path here, not in the scene file's camera track.
    def angle_at(frac: float):
        if not keys:
            return deg * _eased(frac, ease)
        t = frac * seconds
        for a, b in zip(keys, keys[1:]):
            if t <= b["t"]:
                span = b["t"] - a["t"]
                u = _eased((t - a["t"]) / span if span > 0 else 1.0, b["ease"])
                return a["degrees"] + (b["degrees"] - a["degrees"]) * u
        return keys[-1]["degrees"]

    def world_at(frac: float):
        u = frac if keys else _eased(frac, ease)
        yaw = math.radians(yaw0 + angle_at(frac))
        d, h = d0 + (d1 - d0) * u, h0 + (h1 - h0) * u
        return _r([cpos[0] + math.sin(yaw) * d, cpos[1] + h, cpos[2] + math.cos(yaw) * d], 3)
    summary = {"orbit": {"center": _r(cpos, 3), "start_yaw": round(yaw0, 2), "degrees": deg,
                         "distance": [d0, d1], "height": [h0, h1], "seconds": seconds, "ease": ease,
                         **({"keys": keys} if keys else {}),
                         "camera_world_path": {"start": world_at(0.0), "middle": world_at(0.5), "end": world_at(1.0)},
                         "note": "The camera's own track is local to the pivot, which turns by `degrees`; "
                                 "camera_world_path is where it really is (start, half-way, end)."}}
    return pivot, cam, last + 1, summary


def build_scene(*, world: Optional[dict] = None, model: str = "", moves: list, seconds: float, fps: float,
                fov: Optional[float], resolution, ease: str, keep_world: bool = False,
                model_scale=1.0, model_position=None, model_rotation=None, render: Optional[dict] = None,
                ground=True, ground_color: str = "", orbit: Optional[dict] = None,
                picture_pose: Optional[dict] = None, frame: str = "", splat: bool = False):
    """The previz scene for a camera move. Returns (scene, summary)."""
    ground_info = None
    if world is not None:
        scene, ref = scene_from_world(world, keep_world)
        base_pos = [float(x) for x in ref.get("position", [0, 0, 0])]
        base_rot = [float(x) for x in ref.get("rotation", [0, 0, 0])]
        base_fov = float(fov if fov else ref.get("fov", 50.0))
        if ground and not keep_world:
            leveled = None
            try:
                leveled = level_world_ground(scene, ref, ground_color)
            except Exception:  # noqa: BLE001
                logger.exception("could not fit the ground")
            if leveled:
                base_rot, plane, ground_info = leveled
                for it in scene["items"]:
                    if it.get("id") == "refcam":
                        it["rotation"] = _r(base_rot, 3)
                scene["items"].append(plane)
            else:
                sm = next((i for i in scene["items"] if i.get("id") == "scene"), None)
                gy = ((sm or {}).get("scene_model") or {}).get("ground_y")
                if gy is not None:
                    scene["items"].append(ground_item(gy, ground_color or "#4a5564"))
    elif model:
        scene = {"version": 1, "items": [model_item(model, "Scene model", model_position, model_rotation, model_scale)]}
        base_pos, base_rot, base_fov = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], float(fov or 50.0)
        if picture_pose:                                       # a splat: the picture camera stands somewhere in its frame
            base_pos, base_rot = list(picture_pose["t"]), list(picture_pose["rotation"])
            base_fov = float(fov or picture_pose.get("fov") or 50.0)
            ground = False
        if ground:                                             # a camera-frame mesh (MoGe, SHARP, Atlas): level its ground
            scene["items"][0]["scene_model"] = {"frame": "camera_gl"}
            leveled = None
            try:
                leveled = level_world_ground(scene, {}, ground_color)
            except Exception:  # noqa: BLE001
                logger.exception("could not fit the ground")
            if leveled:
                base_rot, plane, ground_info = leveled
                scene["items"].append(plane)
            else:
                scene["items"][0].pop("scene_model", None)
    else:
        raise ValueError("give a world (name) or a model (path to a mesh)")
    if splat and not picture_pose:
        relative = [m for m in (moves or []) if m.get("position") is None]
        center = (orbit or {}).get("center")
        if relative or (orbit and isinstance(center, dict)):
            raise ValueError(
                "this is a Gaussian splat and I cannot tell where the picture camera stood in it (no job.json "
                "with the training camera next to the .ply). Pass atlas_world='<the Atlas world it was trained "
                "from>' so forward / right / up / yaw moves start at the picture camera, or give every move an "
                "absolute position + look_at with frame='world'.")
    moves = resolve_frame_moves(moves or [], frame, picture_pose)
    if orbit and not isinstance(orbit.get("center"), dict) and orbit.get("center") is not None:
        from agenty_core.tools.camera_check import apply_frame
        if picture_pose and not frame:
            raise ValueError("orbit centre given as a point in a splat: say frame='world' or frame='picture'")
        orbit = {**orbit, "center": apply_frame(orbit["center"], picture_pose, frame)}
    picture_info = {"position": _r(base_pos, 4), "rotation": _r(base_rot, 3), "fov": round(float(base_fov), 3),
                    "source": (picture_pose or {}).get("source") or ("the scene's reference camera" if world is not None
                                                                     else "the origin, looking down -Z")}
    if orbit:
        pivot, cam, length, osum = orbit_items(orbit, base_pos, base_rot, fps, base_fov, resolution, ease)
        scene["items"] = [i for i in scene["items"] if i.get("id") not in (CAMERA_ID, PIVOT_ID)] + [pivot, cam]
        scene.update({"fps": float(fps), "length": length, "lengthSet": True, "activeCamera": CAMERA_ID})
        if render:
            scene["render"] = render
        return scene, {"frames": length, "fps": fps, "ground": ground_info, "picture_camera": picture_info, **osum}
    if not moves:
        raise ValueError("no camera moves given")
    moves = sorted(moves, key=lambda m: float(m.get("t", 0)))
    keys = camera_pose_keys(base_pos, base_rot, moves, fps, base_fov)
    if len(keys) < 2 or keys[-1][0] <= keys[0][0]:
        raise ValueError("the camera needs at least two moves at different times")
    shift = keys[0][0]
    keys = [(f - shift, p, r, v) for f, p, r, v in keys]
    cam = camera_item(keys, base_fov, resolution, ease)
    scene["items"] = [i for i in scene["items"] if i.get("id") != CAMERA_ID] + [cam]
    length = keys[-1][0] + 1
    scene.update({"fps": float(fps), "length": length, "lengthSet": True, "activeCamera": CAMERA_ID})
    if render:
        scene["render"] = render
    return scene, {"frames": length, "fps": fps, "ground": ground_info, "picture_camera": picture_info,
                   "keys": [{"frame": f, "position": _r(p, 3), "rotation": _r(r, 2),
                             "forward": _r([-x for x in _col(euler_to_matrix(r), 2)], 3)} for f, p, r, _v in keys]}


# -- the tool -----------------------------------------------------------------


def _client():
    from agenty_core.utils.comfyui_client import get_client
    return get_client()


def _error(msg: str) -> str:
    return json.dumps({"status": "error", "error": msg})


def _resolve_model(path: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    try:
        from agenty_core.utils.comfyui_client import comfyui_output_dir
        out = comfyui_output_dir()
        if out and os.path.exists(os.path.join(str(out), path)):
            return os.path.join(str(out), path)
    except Exception:  # noqa: BLE001
        pass
    return os.path.abspath(path)


def _splat_picture_pose(model_path: str, atlas_world: str = "") -> Optional[dict]:
    """Where the source picture's camera stands in a splat's frame: from the Atlas world named by
    `atlas_world` (its first posed view), else from the job.json Brush training left beside the .ply."""
    from agenty_core.tools.camera_check import read_first_camera
    if atlas_world:
        from agenty_core.tools import worldlabs_atlas as wl
        wd = wl._world_dir(atlas_world)
        base = wl._first_posed(wl._load_world(wd))
        K = base["K"]
        fov = math.degrees(2.0 * math.atan((K["height"] / 2.0) / K["fy"]))
        return pose_from_matrix(base["R"], base["t"], fov, f"Atlas world '{atlas_world}' (first picture camera)")
    job = read_first_camera(model_path)
    if job:
        return pose_from_matrix(job["R"], job["t"], job.get("fov"), job["source"])
    return None


def _camera_samples(summary: dict):
    """[(frame, position, rotation)] for the sanity check, from the resolved keys (or the orbit's path)."""
    if summary.get("keys"):
        return [(k["frame"], k["position"], k["rotation"]) for k in summary["keys"]]
    orb = (summary.get("orbit") or {})
    path, centre = orb.get("camera_world_path"), orb.get("center")
    if not path or not centre:
        return []
    out = []
    for i, name in enumerate(("start", "middle", "end")):
        pos = path[name]
        out.append((i, pos, matrix_to_euler(look_at_matrix(pos, centre))))
    return out


def sanity_check(scene: dict, summary: dict, resolution, ground_y=None, picture_pose=None, frame: str = "",
                 moves=None) -> dict:
    """Test the camera path against the scene's own geometry. Returns {"skipped": why} when the scene has no
    readable geometry, else {"bounds", "problems", "warnings", "samples", "hint"}."""
    from agenty_core.tools import camera_check as cc
    got = cc.scene_points(scene)
    if not got:
        return {"skipped": "no readable geometry (a .glb or a 3DGS .ply) in the scene to test against"}
    pts, total, kind = got
    bounds = cc.scene_bounds(pts, kind, total, ground_y)
    keys = _camera_samples(summary)
    if not keys:
        return {"skipped": "no camera keys", "bounds": bounds}
    fov = float((summary.get("picture_camera") or {}).get("fov") or 50.0)
    aspect = float(resolution[0]) / max(1.0, float(resolution[1]))
    rep = cc.check_path(cc.path_samples(keys), pts, bounds, fov, aspect, strict=(kind == "splat"))
    out = {"bounds": bounds, "problems": rep["problems"], "warnings": rep["warnings"], "samples": rep["measured"]}
    if rep["problems"]:
        out["hint"] = _frame_hint(pts, bounds, keys, fov, aspect, picture_pose, frame, moves or [], kind == "splat")
    return out


def _frame_hint(pts, bounds, keys, fov, aspect, picture_pose, frame, moves, strict) -> str:
    """Say what the picture-camera relation is, and whether the other frame would have put the camera inside."""
    from agenty_core.tools import camera_check as cc
    pc = picture_pose["position"] if picture_pose else None
    hint = ("forward / right / up / yaw / pitch / roll moves start at the PICTURE camera"
            + (f" (it stands at {pc} in this scene)" if pc else "")
            + "; absolute position / look_at keys are read in `frame`.")
    abs_moves = [m for m in moves if m.get("position") is not None]
    if picture_pose and abs_moves and frame in FRAMES:
        other = "world" if frame == "picture" else "picture"
        if frame == "world":      # as given they were scene coordinates; read as picture-frame they would move by the pose
            alt = [(f, cc.apply_frame(pos, picture_pose, "picture"), rot) for f, pos, rot in keys]
        else:                     # were converted from picture metres; read as raw scene coordinates they are the numbers given
            alt = [(f, cc.invert_frame(pos, picture_pose), rot) for f, pos, rot in keys]
        rep2 = cc.check_path(cc.path_samples(alt), pts, bounds, fov, aspect, strict=strict)
        if not rep2["problems"]:
            hint += (f" The keys as you typed them would be INSIDE the scene under frame='{other}' (you passed "
                     f"frame='{frame}'): the frame is probably the wrong one.")
    return hint


def _expects_motion(moves, orbit) -> bool:
    if orbit:
        return True
    keyset = {json.dumps({k: v for k, v in m.items() if k != "t"}, sort_keys=True) for m in (moves or [])}
    return len(keyset) > 1


def _render_path(path) -> Optional[str]:
    if not path:
        return None
    if os.path.isfile(str(path)):
        return str(path)
    try:
        from agenty_core.utils.comfyui_client import comfyui_output_dir
        out = comfyui_output_dir()
        if out and os.path.isfile(os.path.join(str(out), str(path))):
            return os.path.join(str(out), str(path))
    except Exception:  # noqa: BLE001
        pass
    return None


def _measure_render(path, expect_motion: bool = True) -> dict:
    """The rendered clip's measured facts + warnings where they contradict the move or show garbage."""
    p = _render_path(path)
    if not p:
        return {}
    try:
        from agenty_core.utils import video_facts
        m = video_facts.measure_video(p)
    except Exception:  # noqa: BLE001
        return {}
    if not m or m.get("error"):
        return {"measured_error": (m or {}).get("error")}
    warn = []
    e = m["empty_fraction"]
    if e["void_frames"]:
        warn.append(f"{len(e['void_frames'])} frame(s) are a void (>= 85% flat colour, first at frame {e['void_frames'][0]}): "
                    "the camera left the scene or looks at nothing")
    elif e["mostly_empty_frames"]:
        warn.append(f"{len(e['mostly_empty_frames'])} frame(s) are mostly empty (>= 60% flat colour)")
    if m["brightness"]["black_frames"]:
        warn.append(f"black frames: {m['brightness']['black_frames'][:6]}")
    cam = m.get("camera") or {}
    if expect_motion and cam.get("state") == "static":
        warn.append("the move has motion but the render is static - the camera did not move in the picture")
    if (m.get("motion") or {}).get("longest_frozen_run", 0) >= 3:
        warn.append("frozen frames: the render stalls")
    return {"measured": m, "measured_summary": video_facts.summary_text(m), "render_warnings": warn}


@tool
def render_camera_move(
    name: str,
    moves: Optional[list[dict]] = None,
    world: str = "",
    model: str = "",
    seconds: float = 0.0,
    fps: float = 24.0,
    fov: float = 0.0,
    width: int = 864,
    height: int = 480,
    ease: str = "linear",
    shading: str = "original",
    background: str = "viewer",
    color: str = "#7d8794",
    keep_world: bool = False,
    ground: bool = True,
    ground_color: str = "",
    model_scale: float = 1.0,
    render: bool = True,
    add_to_canvas: bool = True,
    timeout_seconds: float = 900.0,
    orbit: Optional[dict] = None,
    frame: str = "",
    atlas_world: str = "",
    check: bool = True,
) -> str:
    """Fly a camera through a 3D scene in the ComfyUI Image Viewer and render the move to a clip.

    Use it after a picture became a 3D scene (a bEpic world made with world_create and
    world_scene_model, or a mesh file). The clip is a camera-accurate layout of the new
    shot: feed it to a video model with a control input (Wan Fun Control, an LTX IC-LoRA)
    to make a finished shot with that camera move. The viewer (with the browser open)
    does the drawing; the scene opens in a "Previz: <name>" tab, so the user sees the 3D
    scene, the camera path and the render.

    Args:
        name: Name of the shot (a-z, 0-9, _ -); the clip is output/previz/<name>.mp4.
        moves: Camera keyframes relative to where the picture's own camera stood.
            Each: {"t": seconds, "forward": m, "right": m, "up": m, "yaw": deg, "pitch": deg,
            "roll": deg, "fov": deg}. Omitted fields are 0. forward is metres along the
            horizontal view direction. Needs at least two, e.g. a low push-in with a slight
            rise: [{"t":0}, {"t":5, "forward":40, "up":1.5}]. For absolute control use
            {"t", "position":[x,y,z], "look_at":[x,y,z]}, read in `frame` (below).
        world: A bEpic world's name; its scene model (or depth view) is the set. The terrain,
            scatter and lamps are left out unless keep_world.
        model: Instead of a world: absolute path of a mesh (.glb/.ply/.obj), built in the
            picture's camera (MoGe, SHARP) so the camera starts at the origin looking -Z. Or a trained
            Gaussian splat (.ply from train_splat): it lives in the Atlas world's absolute frame, with the
            picture's camera standing somewhere in it (e.g. y = 1.01) - see `frame` and `atlas_world`.
        seconds: Informational; the length comes from the last move's "t".
        fps: Frame rate of the render (24 matches most clips).
        fov: Vertical field of view in degrees; 0 = the picture's own (the world's reference camera).
        width: Render width in px (video encoders want even numbers).
        height: Render height in px.
        ease: "linear" (constant speed, default), "smooth" (eases in and out) or "hold".
        shading: "original" (Standard) | "original_wire" (Standard + Wireframe) | "clay" (grey layout look) | "clay_wire" | "wireframe".
        background: "viewer" | "color" (then `color`, e.g. the sky's colour).
        color: Background colour for background="color".
        keep_world: Keep a world's terrain / scatter / lamps in the render.
        ground: With a world's scene model built in the picture's camera (MoGe, SHARP): fit a plane to
            its ground, turn the model and camera so that plane is level, and stand a flat ground plane
            there (coloured like the picture's ground). Geometry below it - mirrored reflections read as
            depth under wet sand - is hidden by the plane; a single picture holds no ground ahead of the camera.
        ground_color: Colour of that plane; empty = the picture's own ground colour.
        model_scale: Scale of a bare mesh (metres per model unit).
        render: False opens the scene and the camera in the viewer without rendering.
        add_to_canvas: A finished render also lands on the ComfyUI canvas as a loader node.
        timeout_seconds: How long to wait for the render.
        frame: How absolute `position` / `look_at` keys (and an orbit centre given as a point) are read.
            "picture": metres from the picture camera - it is the origin, looking down -Z, Y up.
            "world": the scene's own absolute coordinates (for a splat the Atlas world's frame the viewer
            shows, where the picture camera stands at e.g. [0, 1.01, 0]). For a mesh both are the same.
            forward / right / up / yaw / pitch / roll moves are ALWAYS relative to the picture camera, in
            either. For a splat with absolute keys you must say which; it is refused otherwise, because the
            same numbers are two different places (that is how a camera ends up under the floor).
        atlas_world: For a splat: the Atlas world it was trained from, so the picture camera's pose is read
            from that world (by default from the job.json next to the .ply).
        check: Test the camera path against the scene's geometry before rendering (inside the scene, above
            the floor, not buried in a wall, sees a meaningful part of it). A path that fails is refused
            with the measured numbers instead of rendering garbage; check=False renders it anyway.
        orbit: Instead of moves, circle a subject the way an operator rigs it - for "circle around him",
            "orbit 180 degrees while pulling back". A pivot stands on the subject and turns about the
            vertical axis; the camera is its child and moves straight back / up while it keeps the
            subject in frame, so the arc is perfectly smooth and the horizon level (keyframed moves
            through a big turn wobble and roll). {"center": [x, y, z] (scene coordinates) or
            {"forward", "right", "up"} metres from the picture's camera, "degrees": 180 (positive
            turns left, seen from above), "seconds": 5, "distance": [0.8, 7] (metres from the centre,
            start -> end), "height": [0, 1.4] (metres above the centre), "look_at_height": 0 (where
            on the subject it aims, above the centre), "start_yaw": degrees (default: the side
            facing the picture's camera)}. Put the centre at the subject's eye / chest height.
            `ease` applies to the whole move ("linear" = constant speed). For a product turntable or
            whip turns with holds, add "keys": [{"t": 0, "degrees": 0}, {"t": 1.3, "degrees": 15},
            {"t": 1.65, "degrees": 105, "ease": "smooth"}, ...] (angle turned so far at each time);
            the rig turns only about Y, so a fast whip stays a clean spin. Never build a turntable
            from absolute position/look_at moves: those cut across the circle and jump.

    Returns:
        JSON: status, path (the rendered clip), frames, fps, scene_file, `keys` (the camera path as
        resolved ABSOLUTE scene coordinates: position, rotation, forward), `picture_camera` (where the
        source picture's camera stands in the scene), `frame`, `scene_bounds` (the geometry's box, floor
        and top, in the same coordinates) and `check` (what the sanity test found) - read them to see where
        the camera really goes. After a render, `measured` holds numbers computed from the clip's pixels
        (camera moving or static and which way, empty / black / frozen / soft frames); they beat any
        description of the clip. Errors: `camera_outside_scene` carries the numbers and a hint.

        Worked example, a fly-through of a splat of a room (picture camera at y = 1.01): relative, so it
        cannot leave the room by mistake -
        moves=[{"t":0}, {"t":4.5, "forward":2.0, "right":0.4, "up":-0.3}]
        or absolute, in the splat's own coordinates -
        frame="world", moves=[{"t":0,"position":[-0.1,0.71,-0.4],"look_at":[-0.2,0.71,-2.4]},
        {"t":4.5,"position":[0.45,0.79,-2.3],"look_at":[1.2,0.79,-4.15]}].
    """
    t0 = time.time()
    try:
        world_scene = None
        if world:
            world_scene = _client().get("/bepic_worlds/world", params={"name": world})
            if not isinstance(world_scene, dict) or "items" not in world_scene:
                return _error(f"no world '{world}'")
        render_cfg = {"format": "mp4", "quality": "high", "shading": shading, "background": background,
                      "color": color, "aa": 2, "fps": fps}
        model_path = _resolve_model(model)
        picture_pose, splat = None, False
        if model_path and not world_scene:
            from agenty_core.tools.camera_check import is_splat_path
            splat = os.path.isfile(model_path) and is_splat_path(model_path)
            if splat:
                picture_pose = _splat_picture_pose(model_path, atlas_world)
        scene, summary = build_scene(world=world_scene, model=model_path, moves=moves or [],
                                     seconds=seconds, fps=fps, fov=fov or None, resolution=(width, height),
                                     ease=ease, keep_world=keep_world, model_scale=model_scale,
                                     render=render_cfg, ground=ground, ground_color=ground_color,
                                     orbit=orbit, picture_pose=picture_pose, frame=frame, splat=splat)
        summary["frame"] = (frame or "picture") if (picture_pose or frame) else "same for this scene (picture frame = scene frame)"
        if check:
            try:
                gy = (summary.get("ground") or {}).get("ground_y")
                sane = sanity_check(scene, summary, (width, height), gy, picture_pose, frame, moves or [])
            except Exception as exc:  # noqa: BLE001
                logger.exception("camera sanity check failed")
                sane = {"skipped": f"the check itself failed: {exc}"}
            if sane.get("bounds"):
                summary["scene_bounds"] = sane["bounds"]
            summary["check"] = ({"passed": not sane.get("problems"), "warnings": sane.get("warnings", []),
                                 "samples": sane.get("samples", [])[:5]} if "problems" in sane else sane)
            if sane.get("problems"):
                return json.dumps({
                    "status": "error", "error_kind": "camera_outside_scene",
                    "error": "NOT rendered - the camera path does not fit the scene: " + "; ".join(sane["problems"][:3]),
                    "hint": sane.get("hint", ""), "problems": sane["problems"], "warnings": sane.get("warnings", []),
                    "scene_bounds": sane.get("bounds"), "picture_camera": summary.get("picture_camera"),
                    "frame": summary["frame"], "keys": summary.get("keys") or summary.get("orbit"),
                    "measured": sane.get("samples", [])[:6],
                    "override": "check=False renders it anyway"})
        body = {"scene": scene, "name": name, "focus": True, "add_node": bool(add_to_canvas)}
        if render:
            body["render"] = {**render_cfg, "camera": CAMERA_ID, "useCameraRes": True}
        try:
            job = _client().post("/imageviewer/previz_shot", json_data=body)
        except Exception as exc:  # noqa: BLE001
            if "404" in str(exc):
                return _error("the ComfyUI Image Viewer is not installed in ComfyUI, or is too old for previz shots "
                              "(update ComfyUI-ImageViewer and restart ComfyUI)")
            return _error(f"could not reach the viewer through ComfyUI: {exc}")
        if not isinstance(job, dict) or "id" not in job:
            return _error(f"unexpected answer from the viewer: {job!r}")
        out = {"status": "ok", "scene_file": job.get("scene_file"), "tab": job.get("key"), **summary}
        if not render:
            return json.dumps({**out, "rendered": False})
        deadline = t0 + float(timeout_seconds)
        state = {}
        while time.time() < deadline:
            time.sleep(2.0)
            try:
                state = _client().get("/imageviewer/previz_shot", params={"id": job["id"]})
            except Exception as exc:  # noqa: BLE001
                logger.warning("previz shot poll failed: %s", exc)
                continue
            if state.get("state") in ("done", "error"):
                break
        if state.get("state") == "done":
            res = {**out, "rendered": True, "path": state.get("path"), "where": state.get("where"),
                   "message": state.get("message"), "seconds_taken": round(time.time() - t0, 1)}
            res.update(_measure_render(state.get("path"), expect_motion=_expects_motion(moves, orbit)))
            return json.dumps(res)
        if state.get("state") == "error":
            return _error(state.get("message") or "the viewer could not render the shot")
        return _error("timed out waiting for the viewer to render (is the ComfyUI Image Viewer open in a browser "
                      f"tab? last state: {state.get('state') or 'unknown'}, "
                      f"{state.get('done', 0)} frames done)")
    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("render_camera_move failed")
        return _error(str(exc))
