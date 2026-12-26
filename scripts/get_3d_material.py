"""Download what scripts/draw_3d_boards.py needs: room light, table and floor surfaces and one
chess set, all from https://polyhaven.com (CC0). About 60 MB.

    python scripts/get_3d_material.py
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config

WANTED = {"floor", "wood", "fabric", "tiles", "carpet", "table", "marble", "concrete"}
UNWANTED = {"roof", "roofing", "bark", "outdoor-wall"}


def get(url: str) -> bytes:
    asked = urllib.request.Request(url, headers={"User-Agent": "chess-training-pictures/1.0"})
    return urllib.request.urlopen(asked, timeout=60).read()


def ask(path: str) -> dict:
    return json.loads(get("https://api.polyhaven.com/" + path))


def save(path: Path, url: str) -> None:
    if config.BLENDER_DIR.resolve() not in path.resolve().parents or not url.startswith("https://"):
        raise ValueError(f"strange file or address: {path} {url}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url))


def main() -> int:
    out = config.BLENDER_DIR
    random.seed(3)
    lights, surfaces = ask("assets?t=hdris&c=indoor"), ask("assets?t=textures")
    words = {name: set(a["categories"]) | set(a["tags"]) for name, a in surfaces.items()}
    fitting = sorted(name for name, w in words.items() if w & WANTED and not w & UNWANTED)
    for name in random.sample(sorted(lights), 24):
        save(out / "light" / f"{name}.hdr", ask("files/" + name)["hdri"]["1k"]["hdr"]["url"])
    for name in random.sample(fitting, 70):
        files = ask("files/" + name)
        colour = files.get("Diffuse") or files.get("diffuse")
        if colour and "jpg" in colour["1k"]:
            save(out / "surface" / f"{name}.jpg", colour["1k"]["jpg"]["url"])
    chess = ask("files/chess_set")["gltf"]["1k"]["gltf"]
    folder = out / "chess_set"
    save(folder / "chess_set.gltf", chess["url"])
    for name, part in chess["include"].items():
        save(folder / name, part["url"])
    print(f"everything is in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
