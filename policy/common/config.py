"""Team-wide constants. The single place for the HF org and the action-boundary numbers.

Stdlib only: imported by the runtime policy and by every dev tool.
"""
from __future__ import annotations

# Hugging Face namespace that owns every team model and dataset repo (backlog B02).
# "mhagog" is a user account, not an org: only tokens of that account can write to it.
HF_ORG: str = "mhagog"
# The model repo we submit (repo root = /weights).
SUBMISSION_MODEL_REPO: str = "rc-policy-weights"
HF_ORG_PLACEHOLDER: str = "CHANGE-ME"

# Commanded joint target at step 0 (pack docs/api.md; engine/rc_engine/embodiment.py HOME_Q).
HOME_Q: tuple[float, ...] = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)

CONTROL_HZ: int = 20
MAX_STEPS: int = 1200
ACT_BUDGET_S: float = 90.0
MAX_CHUNK: int = 16

MAX_JOINT_STEP_RAD: float = 0.05
JOINT_LIMIT_RAD: float = 6.28319
ELBOW_LIMIT_RAD: float = 2.792526803190927
ELBOW_INDEX: int = 2
MAX_TCP_SPEED_MPS: float = 1.5

# Tabletop height in the UR base_link frame (metres).
TABLE_Z_M: float = -0.187

# Hugging Face model snapshot cap at judging (100 GiB).
MAX_SNAPSHOT_BYTES: int = 100 * 1024**3
