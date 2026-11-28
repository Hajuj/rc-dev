"""Perception training with automatic HF publishing. Scaffold: training loop TODO(Ricktho, B16).

    python tools/train/train_perception.py --dataset <HF_ORG>/datagen-v1 --epochs 20 --push-every 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.hf_push import push  # noqa: E402


def save_checkpoint(out_dir: Path, epoch: int, metrics: dict) -> None:
    """TODO(Ricktho): write perception/model.safetensors (safetensors.torch.save_file) beside this config."""
    sub = out_dir / "perception"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "config.json").write_text(json.dumps({"epoch": epoch, "metrics": metrics}, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the perception net and publish it to HF.")
    parser.add_argument("--dataset", required=True, help="HF dataset repo with datagen labels")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "perception")
    parser.add_argument("--repo-name", default="perception")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--push-every", type=int, default=5, help="push a checkpoint every N epochs (0: end only)")
    parser.add_argument("--no-board", action="store_true")
    args = parser.parse_args(argv)

    metrics: dict = {}
    for epoch in range(1, args.epochs + 1):
        # TODO(Ricktho, B16): one training epoch; fill `metrics` from validation.
        save_checkpoint(args.out, epoch, metrics)
        if args.push_every and epoch % args.push_every == 0 and epoch != args.epochs:
            push("model", args.out, args.repo_name, message=f"epoch {epoch}", board=not args.no_board)
    push("model", args.out, args.repo_name, message=f"final epoch {args.epochs}",
         what=f"perception final {metrics}", board=not args.no_board)
    return 0


if __name__ == "__main__":
    sys.exit(main())
