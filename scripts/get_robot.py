"""Download the Franka Panda model from MuJoCo Menagerie into robot/.   uv run python scripts/get_robot.py

About 34 MB, from one fixed version, so everybody gets exactly the same arm. Every file is checked against
the fingerprint git recorded for it. The model is by Google DeepMind and Franka, under Apache 2.0.
"""

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "fb36886b30"
FOLDER = "franka_emika_panda"
TREE = f"https://api.github.com/repos/google-deepmind/mujoco_menagerie/git/trees/{VERSION}?recursive=1"
RAW = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{VERSION}/"
ROBOT = Path(__file__).resolve().parent.parent / "robot" / FOLDER
WANTED = ("panda.xml", "LICENSE", "README.md", "assets/")


def fingerprint(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch(item: dict) -> int:
    target = ROBOT / item["path"].removeprefix(FOLDER + "/")
    if target.exists() and fingerprint(target.read_bytes()) == item["sha"]:
        return 0
    with urllib.request.urlopen(RAW + item["path"], timeout=60) as answer:
        data = answer.read()
    if fingerprint(data) != item["sha"]:
        raise ValueError(f"{item['path']} arrived damaged")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return len(data)


def main() -> int:
    with urllib.request.urlopen(TREE, timeout=60) as answer:
        tree = json.load(answer)["tree"]
    prefixes = tuple(f"{FOLDER}/{name}" for name in WANTED)
    items = [item for item in tree if item["type"] == "blob" and item["path"].startswith(prefixes)]
    with ThreadPoolExecutor(8) as pool:
        sizes = list(pool.map(fetch, items))
    print(f"{len(items)} files in {ROBOT}, {sum(sizes) / 1e6:.0f} MB downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
