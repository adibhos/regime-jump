"""Chart for the HMM comparison (reads docs/results/hmm/ and docs/results/v2/)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HMM, V2 = Path("docs/results/hmm"), Path("docs/results/v2")


def main() -> int:
    series = {"Gaussian HMM (v2 protocol)": (HMM / "daily_SPY_hmm.csv", "#d4a017"),
              "Jump model v2 (CV λ)": (V2 / "daily_SPY_v2.csv", "#1f4e79"),
              "Buy and hold": (V2 / "daily_SPY_hold.csv", "#999999")}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for label, (path, colour) in series.items():
        eq = pd.read_csv(path, index_col=0, parse_dates=True)["equity"]
        ax.plot(eq.index, eq / eq.iloc[0], color=colour, lw=1.2, label=label)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log)")
    ax.set_title("SPY 2000–2026: HMM and jump model in the same protocol (T-bill cash, after costs)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(HMM / "hmm_vs_jump.png", dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
