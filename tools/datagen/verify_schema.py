"""Compare LeRobot metadata with the organisers' pinned training schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

REFERENCE = "https://huggingface.co/datasets/w3joe/reality-check-dataset/raw/v3.0/meta/info.json"
FEATURE_FIELDS = ("dtype", "shape", "names")
VIDEO_FIELDS = ("video.height", "video.width", "video.codec", "video.pix_fmt", "video.fps",
                "video.channels", "has_audio")


def load_info(location: str) -> dict:
    if location.startswith("https://"):
        with urlopen(location, timeout=30) as response:
            return json.load(response)
    return json.loads(Path(location).read_text())


def training_schema(info: dict) -> dict:
    features = {}
    for name, feature in info["features"].items():
        fields = {key: feature[key] for key in FEATURE_FIELDS}
        if feature["dtype"] == "video":
            fields["info"] = {key: feature["info"][key] for key in VIDEO_FIELDS}
        features[name] = fields
    return {**{key: info[key] for key in ("codebase_version", "fps", "robot_type")}, "features": features}


def verify(actual: dict, expected: dict) -> str:
    ours, reference = training_schema(actual), training_schema(expected)
    actual_features, expected_features = ours.pop("features"), reference.pop("features")
    differences = [f"{key}: {ours[key]!r} != {reference[key]!r}" for key in ours if ours[key] != reference[key]]
    for key in sorted(actual_features.keys() | expected_features.keys()):
        if actual_features.get(key) != expected_features.get(key):
            differences.append(f"{key}: {actual_features.get(key)!r} != {expected_features.get(key)!r}")
    if differences:
        raise ValueError("LeRobot training schema mismatch:\n" + "\n".join(differences))
    return f"Compatible: {len(actual_features)} features, {ours['fps']} Hz, LeRobot {ours['codebase_version']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("info", help="local meta/info.json path or its HTTPS URL")
    parser.add_argument("--reference", default=REFERENCE)
    args = parser.parse_args()
    print(verify(load_info(args.info), load_info(args.reference)))


if __name__ == "__main__":
    main()
