"""Local splat inputs for Atlas, including previously downloaded Marble worlds."""
import os
from pathlib import Path
from typing import Optional

from agenty_core.paths import project_root
from agenty_core.tools import worldlabs_atlas as wl
from agenty_core.tools.worldlabs_atlas import AtlasError

_SPZ_RES = ("full_res", "500k", "100k")


def _root_dir(output_dir: str = "") -> Path:
    if str(output_dir or "").strip():
        d = Path(os.path.expanduser(str(output_dir).strip().strip('"')))
    else:
        base = None
        try:
            from agenty_core.utils.comfyui_client import comfyui_output_dir
            base = comfyui_output_dir()
        except Exception:  # noqa: BLE001
            base = None
        d = (Path(base) if base else project_root() / "output") / "3d_scenes" / "marble"
    return d


def _world_dir(name: str, output_dir: str = "") -> Path:
    return _root_dir(output_dir) / wl._slug(name)


def _spz_name(res: str) -> str:
    return f"splat_{res}.spz"


def find_world(ref: str, output_dir: str = "") -> Optional[Path]:
    """The Marble world folder named by `ref` (a bare name), or None."""
    ref = str(ref or "").strip().strip('"')
    if not ref or any(c in ref for c in "/\\") or Path(ref).suffix:
        return None
    wd = _world_dir(ref, output_dir)
    return wd if (wd / "world.json").exists() else None


def splat_for_mesh(splat_path: str, name: str, output_dir: str = "") -> tuple[Path, Path, str, str]:
    """-> (spz file to upload, folder for the result, file stem, what it was) for atlas_splat_to_mesh:
    a Marble world name, a .spz, or a .ply (converted to SPZ)."""
    wd = find_world(splat_path, output_dir)
    if wd is not None:
        for res in _SPZ_RES:
            path = wd / _spz_name(res)
            if path.is_file():
                return path, wd, "mesh", f"marble:{wd.name}"
        raise AtlasError("No saved SPZ in this legacy world. Supply a local SPZ or PLY.", "args")
    p = Path(os.path.expanduser(str(splat_path).strip().strip('"')))
    if not p.is_file():
        raise AtlasError(f"splat file not found (and no Marble world with that name): {splat_path}", "args")
    ext = p.suffix.lower()
    awd = wl._world_dir(name or p.stem, output_dir)
    if ext == ".spz":
        return p, awd, wl._slug(name or p.stem) or "mesh", str(p)
    if ext == ".ply":
        from agenty_core.tools import splat_formats as sf
        awd.mkdir(parents=True, exist_ok=True)
        out = awd / f"{wl._slug(p.stem) or 'splat'}.spz"
        try:
            sf.ply_to_spz(p, out)
        except sf.SplatFormatError as exc:
            raise AtlasError(f"cannot turn {p.name} into an SPZ: {exc}", "args") from exc
        return out, awd, wl._slug(name or p.stem) or "mesh", f"{p} (converted to SPZ)"
    raise AtlasError("splats2Mesh takes a .spz (a .ply is converted) or the name of a Marble world", "args")
