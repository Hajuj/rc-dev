"""Start the SDK server with an offset in the pinned policy's table calibration."""
from __future__ import annotations

import sys


def main(argv: list[str]) -> None:
    from policy.common import config
    from rc_sdk.server import main as serve

    table_mm, *server_args = argv
    config.TABLE_Z_M += float(table_mm) / 1000
    serve(server_args)


if __name__ == "__main__":
    main(sys.argv[1:])
