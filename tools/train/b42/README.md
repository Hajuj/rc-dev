# B42 Cosmos3-Edge candidate

The published snapshot uses `base/` and `adapter/`; set `RC_WEIGHTS_DIR` to
the snapshot root. To test it in v13 without changing the default policy, make
an eval-only branch from the B42 code and set only that branch's
`manifest.json` entry point to `policy.learned.cosmos3_policy:Cosmos3Policy`.
Run `python3 scripts/selftest.py --weights <snapshot>` on that branch.
Once the checkpoint revision passes the offline probe, register the pushed
eval branch and its exact model revision:

```sh
python -m tools.eval.arena register --name cosmos3-b42 --owner Devin \
  --branch <eval-branch> --sha <eval-commit> \
  --weights-repo JobSeekers/rc-cosmos3-b42 --revision <verified-hf-sha> \
  --entrypoint policy.learned.cosmos3_policy:Cosmos3Policy
```

`--entrypoint` records the selection; it does not override the manifest.
From the ARENA checkout with the v13 opt-in, run
`python -m tools.eval.arena eval cosmos3-b42 --image v13-learned --gpus 4`
on `hajuj` within the dedicated ARENA allowance. The opt-in uses the judged
v13 dependencies and one policy per GPU. Compare with `pr32-on-main` on the
same suite.
