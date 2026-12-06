"""Configuration and artifact I/O helpers."""

import hashlib
import json


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_output(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


