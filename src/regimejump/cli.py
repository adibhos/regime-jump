"""``regimejump``: the core command line (data pipeline, backtest, risk) with the jump-regime strategy."""

from __future__ import annotations

import sys

from quantcore import cli as core_cli

from .config import JumpConfig
from .strategy import JumpRegimeStrategy


def main(argv: list[str] | None = None) -> int:
    return core_cli.main(argv, prog="regimejump", factory=JumpRegimeStrategy, config_cls=JumpConfig,
                         label="Jump-model regime timing")


if __name__ == "__main__":
    sys.exit(main())
