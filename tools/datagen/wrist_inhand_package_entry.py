"""Single-entrypoint wrapper for packaging the wrist in-hand dataset.

`modal run tools/datagen/wrist_inhand_package_entry.py` avoids Modal re-importing the multi-entrypoint capture module.
"""
from __future__ import annotations

import json

from tools.datagen.wrist_inhand_modal import app, package_dataset


@app.local_entrypoint()
def main(message: str = "wrist in-hand bolt pose labels v1") -> None:
    print(json.dumps(package_dataset.remote(message), indent=1), flush=True)
