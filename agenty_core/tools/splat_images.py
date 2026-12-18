"""Pictures without cameras -> a posed Nerfstudio dataset for ``train_splat``, with COLMAP (pycolmap, BSD-3).

A Dataset of the ComfyUI Image Viewer (``agent/lora_datasets/<name>/``, the same folders LoRA training uses) or a
plain folder of pictures is a picture set: photos walked round a place or an object, or frames of a film. A
Gaussian splat needs each picture's camera, so they are found here first (structure from motion):

1. the pictures are copied into ``<job>/colmap/images`` (a Dataset item's uncropped ``original`` when there is
   one: cropping and resizing each picture differently would give every one its own lens),
2. SIFT features, matching (every pair for up to ``EXHAUSTIVE_MAX`` pictures, else neighbours in name order with
   loop detection off - so a long set should be in shooting order, as film frames are), incremental mapping,
3. the biggest model is undistorted (pinhole pictures, as Brush wants them) and written as a Nerfstudio dataset
   in the same frame ``export_atlas_dataset`` uses: right-handed, Y up, cameras looking down -Z, centred on the
   cameras, scaled so the median distance from a camera to what it sees is ``TARGET_DEPTH`` (COLMAP's own scale
   is arbitrary; this one suits the floater cleanup's thresholds). "Up" is the mean of the cameras' up vectors,
   which is right for hand-held or tripod pictures and for most drone orbits.

It runs inside the background child of ``splat_pipeline`` (minutes on CPU for 50-200 pictures), never in the
agent's or the host's process. pycolmap's wheels have no CUDA: SIFT runs on the CPU.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

PICTURE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
EXHAUSTIVE_MAX = 200           # every pair up to this many pictures; sequential matching above
MIN_PICTURES = 8               # fewer cannot make a splat worth the wait
MAX_IMAGE_SIZE = 1600          # SIFT on at most this long a side (COLMAP's default is 3200; this halves the time)
TARGET_DEPTH = 4.0             # median camera-to-point distance after normalising
TRAIN_MAX_SIDE = 1600          # pictures Brush trains on are at most this long a side (phone photos are 12-48 MP:
                               # at full size they cost GPU memory and time, most of all on a 16 GB laptop)


class PosingError(Exception):
    def __init__(self, message: str, kind: str = "execution"):
        super().__init__(message)
        self.kind = kind


# -- the picture set ---------------------------------------------------------------


def is_picture(p: Path) -> bool:
    return p.suffix.lower() in PICTURE_EXTS


def dataset_pictures(ds: Path) -> list[Path]:
    """The included pictures of a Dataset folder (manifest.json): the uncropped original when it still exists."""
    m = json.loads((Path(ds) / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for it in m.get("items") or []:
        if not isinstance(it, dict) or not it.get("included", True) or it.get("kind", "image") != "image":
            continue
        orig = Path(str(it.get("original") or "")) if it.get("original") else None
        if orig is not None and orig.is_file() and is_picture(orig):
            out.append(orig)
            continue
        f = Path(ds) / str(it.get("file") or "")
        if it.get("file") and f.is_file() and is_picture(f):
            out.append(f)
    return out


def folder_pictures(folder: Path) -> list[Path]:
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and is_picture(p)), key=lambda p: p.name.lower())


def find_picture_set(ref: str, output_dir: str = "") -> Optional[tuple[str, Path, list[Path]]]:
    """('dataset' | 'pictures', folder, pictures) when ``ref`` names a Dataset or a folder of pictures, else None."""
    from agenty_core.tools.lora_training import formats as F
    s = str(ref or "").strip().strip('"')
    if not s:
        return None
    p = Path(s).expanduser()
    if p.name == "manifest.json":
        p = p.parent
    if p.is_dir() and (p / "manifest.json").exists():
        return "dataset", p, dataset_pictures(p)
    if not p.is_absolute() and os.sep not in s and "/" not in s:
        try:
            ds = F.resolve_dataset(s, output_dir)
            return "dataset", ds, dataset_pictures(ds)
        except (FileNotFoundError, OSError, ValueError):
            pass
    if p.is_dir():
        pics = folder_pictures(p)
        if pics:
            return "pictures", p, pics
    return None


# -- structure from motion ---------------------------------------------------------


def _import_pycolmap():
    try:
        import pycolmap  # noqa: F401
        return pycolmap
    except ImportError as exc:
        raise PosingError("pycolmap is not installed, so the pictures' cameras cannot be found. Install it into "
                          "agentY's Python: pip install \"pycolmap>=4.0\" (or update agentY)", "dependency") from exc


def _call(obj):
    return obj() if callable(obj) else obj


def copy_pictures(pictures: list[Path], images: Path) -> list[str]:
    """Copy into one folder with unique, ordered names (COLMAP keys pictures by name)."""
    images.mkdir(parents=True, exist_ok=True)
    names = []
    for i, src in enumerate(pictures):
        stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in src.stem)[:40] or "pic"
        name = f"{i:04d}_{stem}{src.suffix.lower()}"
        shutil.copyfile(src, images / name)
        names.append(name)
    return names


def run_colmap(work: Path, n: int, say: Callable[[str], None] = lambda _m: None):
    """Features, matching, mapping on ``work/images``. Returns the biggest reconstruction, undistorted."""
    pc = _import_pycolmap()
    db = work / "database.db"
    if db.exists():
        db.unlink()
    say(f"Finding features in {n} pictures")
    ext = pc.FeatureExtractionOptions()
    ext.max_image_size = MAX_IMAGE_SIZE
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    # AUTO: pictures of one size (and one EXIF focal length) share a lens, which COLMAP then estimates better.
    pc.extract_features(db, work / "images", camera_mode=pc.CameraMode.AUTO, reader_options=reader,
                        extraction_options=ext)
    say("Matching the pictures" + (" (every pair)" if n <= EXHAUSTIVE_MAX else " (neighbours, in name order)"))
    if n <= EXHAUSTIVE_MAX:
        pc.match_exhaustive(db)
    else:
        pair = pc.SequentialPairingOptions()
        pair.overlap = 20
        pair.loop_detection = False
        pc.match_sequential(db, pairing_options=pair)
    say("Placing the cameras")
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    opts = pc.IncrementalPipelineOptions()
    opts.multiple_models = True
    models = pc.incremental_mapping(db, work / "images", sparse, options=opts)
    if not models:
        raise PosingError("COLMAP could not place the cameras: the pictures do not overlap enough. Take them closer "
                          "together (each should share most of what it sees with the next), with texture in view, "
                          "and avoid moving things in the scene.")
    best_id = max(models, key=lambda k: models[k].num_reg_images())
    best = models[best_id]
    say(f"Placed {best.num_reg_images()} of {n} cameras; undistorting")
    und = work / "undistorted"
    shutil.rmtree(und, ignore_errors=True)
    pc.undistort_images(und, sparse / str(best_id), work / "images")
    rec = pc.Reconstruction(und / "sparse")
    return rec, und


def _cam_to_world(image):
    """4x4 camera-to-world in COLMAP's camera axes (x right, y down, z forward)."""
    import numpy as np
    m = np.asarray(_call(_call(image.cam_from_world).matrix), dtype="float64")   # 3x4 world -> camera
    R, t = m[:, :3], m[:, 3]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w


def up_rotation(ups) -> "object":
    """Rotation that turns the mean of ``ups`` to +Y (Rodrigues; 180 degrees about X when it points down)."""
    import numpy as np
    u = np.asarray(ups, dtype="float64").mean(0)
    nrm = np.linalg.norm(u)
    if nrm < 1e-9:
        return np.eye(3)
    u = u / nrm
    y = np.array([0.0, 1.0, 0.0])
    v = np.cross(u, y)
    c = float(u @ y)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def normalise(c2ws, points):
    """COLMAP camera-to-worlds + points -> (OpenGL camera-to-worlds, points) in a Y-up, centred, scaled frame."""
    import numpy as np
    c2ws = [np.asarray(m, dtype="float64") for m in c2ws]
    P = np.asarray(points, dtype="float64").reshape(-1, 3)
    flip = np.diag([1.0, -1.0, -1.0])                       # COLMAP camera axes -> OpenGL (y up, looking down -z)
    gl = []
    for m in c2ws:
        g = m.copy()
        g[:3, :3] = m[:3, :3] @ flip
        gl.append(g)
    R = up_rotation([g[:3, 1] for g in gl])                 # the cameras' mean up -> +Y
    centre = np.mean([g[:3, 3] for g in gl], 0)
    dists = []
    for m in c2ws:
        if len(P):
            fwd = m[:3, 2]
            d = (P - m[:3, 3]) @ fwd
            d = d[d > 0]
            if len(d):
                dists.append(float(np.median(d)))
    med = float(np.median(dists)) if dists else 1.0
    s = TARGET_DEPTH / med if med > 1e-9 else 1.0
    out = []
    for g in gl:
        h = np.eye(4)
        h[:3, :3] = R @ g[:3, :3]
        h[:3, 3] = s * (R @ (g[:3, 3] - centre))
        out.append(h)
    Pn = (s * ((P - centre) @ R.T)) if len(P) else P
    return out, Pn, {"scale": s, "centre": centre.tolist(), "up": R.tolist()}


def write_points_ply(path: Path, P, C) -> None:
    import numpy as np
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    if len(P):
        rec["x"], rec["y"], rec["z"] = np.asarray(P, dtype="<f4").T
        rec["r"], rec["g"], rec["b"] = np.asarray(C, dtype="u1").reshape(-1, 3).T
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(rec.tobytes())


def _fit_picture(src: Path, dst: Path, max_side: int):
    """Copy ``src`` to ``dst``, scaled down to ``max_side`` on its long side (0 = as it is). Returns the factor."""
    from PIL import Image
    with Image.open(src) as im:
        w, h = im.size
        f = min(1.0, float(max_side) / max(w, h)) if max_side else 1.0
        if f >= 0.999:
            shutil.copyfile(src, dst)
            return 1.0, (w, h)
        size = (max(1, round(w * f)), max(1, round(h * f)))
        small = im.convert("RGB").resize(size, Image.LANCZOS)
        small.save(dst, quality=95) if dst.suffix.lower() in (".jpg", ".jpeg") else small.save(dst)
        return size[0] / w, size


def write_dataset(rec, und: Path, out: Path, eval_view: bool = True, max_side: int = TRAIN_MAX_SIDE) -> dict:
    """The undistorted reconstruction as a Nerfstudio dataset (like ``export_atlas_dataset``'s); pictures longer
    than ``max_side`` are scaled down, their lens with them."""
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    imgs = sorted(rec.images.values(), key=lambda im: im.name)
    imgs = [im for im in imgs if _call(getattr(im, "has_pose", True)) is not False]
    pts = list(rec.points3D.values())
    P = np.array([p.xyz for p in pts], dtype="float64").reshape(-1, 3)
    C = np.array([p.color for p in pts], dtype="u1").reshape(-1, 3)
    gls, Pn, frame = normalise([_cam_to_world(im) for im in imgs], P)
    entries, cams = [], []
    for im, g in zip(imgs, gls):
        cam = rec.cameras[im.camera_id]
        K = np.asarray(cam.calibration_matrix(), dtype="float64")
        name = f"images/{Path(im.name).name}"
        f, (w, h) = _fit_picture(und / "images" / im.name, out / name, max_side)
        entries.append({"file_path": name, "transform_matrix": g.tolist(), "fl_x": float(K[0, 0]) * f,
                        "fl_y": float(K[1, 1]) * f, "cx": float(K[0, 2]) * f, "cy": float(K[1, 2]) * f,
                        "w": int(w), "h": int(h)})
        cams.append(g[:3, 3].tolist())
    if not entries:
        raise PosingError("COLMAP placed no cameras")
    if eval_view:                              # Brush holds out frame 0: a copy, so every real picture trains
        first = entries[0]
        ext = Path(first["file_path"]).suffix
        shutil.copyfile(out / first["file_path"], out / "images" / f"000_eval{ext}")
        entries.insert(0, {**first, "file_path": f"images/000_eval{ext}"})
    write_points_ply(out / "points.ply", Pn, C)
    (out / "transforms.json").write_text(json.dumps({"camera_model": "OPENCV", "ply_file_path": "points.ply",
                                                     "frames": entries}, indent=1), encoding="utf-8")
    return {"views": len(imgs), "points": int(len(Pn)), "cameras": cams, "first_camera": entries[0]["transform_matrix"],
            "frame": frame, "eval_view": bool(eval_view)}


def pose_pictures(pictures: list[Path], work: Path, dataset_out: Path,
                  say: Callable[[str], None] = lambda _m: None) -> dict:
    """The whole posing: copy, COLMAP, undistort, Nerfstudio dataset. Returns counts and cameras."""
    if len(pictures) < MIN_PICTURES:
        raise PosingError(f"{len(pictures)} picture(s): a splat needs at least {MIN_PICTURES}, better 40-200 taken "
                          "all round the subject", "args")
    work.mkdir(parents=True, exist_ok=True)
    say(f"Copying {len(pictures)} pictures")
    shutil.rmtree(work / "images", ignore_errors=True)
    copy_pictures(pictures, work / "images")
    rec, und = run_colmap(work, len(pictures), say)
    info = write_dataset(rec, und, dataset_out)
    info["pictures"] = len(pictures)
    if info["views"] < max(MIN_PICTURES, len(pictures) // 3):
        raise PosingError(f"COLMAP placed only {info['views']} of {len(pictures)} pictures; the rest do not overlap "
                          "enough with them. Add pictures in between, or remove the ones that are far off.")
    return info
