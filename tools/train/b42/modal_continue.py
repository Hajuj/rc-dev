"""Warm restart B42 from the committed validation-best adapter in a separate run."""
from __future__ import annotations

import json
import re
from tempfile import TemporaryDirectory

try:
    import modal
except ImportError as exc:
    raise SystemExit("This dev tool needs the Modal client: pip install modal") from exc

from tools.train.b42.modal_full import GPU_COUNT
from tools.train.b42.modal_probe import DATASET, judged, weights_volume
from tools.train.b42.modal_train import BASE, RUNS, _run_dir, runs_volume

APP = "rc-b42-cosmos3-continue"
MAX_SECONDS = 2 * 3600
app = modal.App(APP)


@app.function(image=judged, volumes={str(RUNS): runs_volume, "/weights": weights_volume.read_only()},
              block_network=True, gpu=f"H100:{GPU_COUNT}", timeout=MAX_SECONDS, cpu=32, memory=98304,
              max_containers=1)
def fit(source_run: str, output_run: str, epochs: int, budget_s: int = MAX_SECONDS) -> dict:
    import torch.multiprocessing as mp

    from tools.train.b42.cosmos3_full import train_rank

    if not 600 < budget_s <= MAX_SECONDS or epochs < 1 or source_run == output_run:
        raise ValueError("Warm restart requires a distinct run and a positive capped training budget")
    runs_volume.reload()
    source, output = _run_dir(source_run), _run_dir(output_run)
    marker = json.loads((source / "checkpoints" / "latest-good.json").read_text())
    step = marker["step"]
    name = marker["checkpoint"]
    if not re.fullmatch(r"step-\d{4,8}", name) or int(name.removeprefix("step-")) != step:
        raise ValueError("Invalid best checkpoint marker")
    checkpoint = source / "checkpoints" / name
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("Committed adapter is missing")
    output.mkdir(exist_ok=False)
    print(f"B42_WARM_START {source_run}/{name} -> {output_run}; budget {budget_s}s", flush=True)
    latest = output / "checkpoints" / "latest.json"
    last_commit = None
    with TemporaryDirectory() as rendezvous:
        uri = (Path(rendezvous) / "ddp").as_uri()
        group = mp.spawn(train_rank, args=(GPU_COUNT, uri, DATASET, output, BASE, epochs, budget_s - 600,
                                          source, checkpoint, step), nprocs=GPU_COUNT, join=False)
        while not group.join(timeout=10):
            if latest.is_file() and (contents := latest.read_bytes()) != last_commit:
                runs_volume.commit()
                last_commit = contents
    runs_volume.commit()
    best = latest.with_name("latest-good.json")
    return {"start": marker, "last": json.loads(latest.read_text()),
            "best": json.loads(best.read_text()) if best.is_file() else None}
