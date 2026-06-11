"""
Generate three figures from data/dao_quarterly_metrics.csv:

  (a) outputs/quarterly_gini_by_dao.png
      Per-DAO quarterly mean Gini coefficient over time, one line per DAO.

  (b) outputs/quarterly_top10_by_dao.png
      Per-DAO quarterly mean top-10 voting-power share over time.

  (c) outputs/gini_vs_top10_scatter.png
      Scatter of per-DAO overall mean Gini vs mean top-10 share, each
      point labelled by DAO. Shows that the two metrics can dissociate.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

QUARTERLY_PATH = os.path.join(DATA_DIR, "dao_quarterly_metrics.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "dao_summary.csv")

DAO_COLORS = {
    "Aave":     "#B6509E",
    "Arbitrum": "#28A0F0",
    "ENS":      "#5298FF",
    "Gitcoin":  "#02E2AC",
    "Lido":     "#F69988",
    "Optimism": "#FF0420",
    "Uniswap":  "#FF007A",
}


def _quarter_sort_key(q: str) -> tuple[int, int]:
    """Sort '2023Q1' style strings chronologically."""
    year, qnum = q.split("Q")
    return (int(year), int(qnum))


def _add_quarter_axis(ax, quarters: list[str]) -> None:
    """X-axis ticks are quarter strings; thin to roughly 10 labels."""
    ax.set_xticks(range(len(quarters)))
    step = max(1, len(quarters) // 10)
    show = set(range(0, len(quarters), step))
    labels = [q if i in show else "" for i, q in enumerate(quarters)]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)


def plot_quarterly_metric(
    df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    out_path: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    """One line per DAO across the full ordered set of observed quarters."""
    quarters = sorted(df["quarter"].unique(), key=_quarter_sort_key)
    q_index = {q: i for i, q in enumerate(quarters)}

    fig, ax = plt.subplots(figsize=(12, 6))
    for dao in sorted(df["dao"].unique()):
        sub = df[df["dao"] == dao].sort_values("quarter", key=lambda s: s.map(_quarter_sort_key))
        xs = [q_index[q] for q in sub["quarter"]]
        ys = sub[metric].values
        ax.plot(
            xs, ys,
            marker="o", markersize=4, linewidth=1.6,
            color=DAO_COLORS.get(dao, "#666666"),
            label=dao,
        )

    _add_quarter_axis(ax, quarters)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Quarter")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_scatter_dissociation(summary: pd.DataFrame, out_path: str) -> None:
    """One point per DAO at (mean_gini, mean_top10), labelled."""
    per_dao = summary.groupby("dao").agg(
        mean_gini=("gini_coefficient", "mean"),
        mean_top10=("top10_share", "mean"),
        n=("proposal_id", "count"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(9, 7))
    for _, row in per_dao.iterrows():
        color = DAO_COLORS.get(row["dao"], "#666666")
        ax.scatter(
            row["mean_gini"], row["mean_top10"],
            s=140, color=color, edgecolor="black", linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            f"{row['dao']} (n={int(row['n'])})",
            (row["mean_gini"], row["mean_top10"]),
            xytext=(7, 5), textcoords="offset points",
            fontsize=10, fontweight="bold",
        )

    ax.set_xlabel("Mean Gini coefficient", fontsize=11)
    ax.set_ylabel("Mean top-10 voting-power share", fontsize=11)
    ax.set_title(
        "DAO governance concentration: Gini vs top-10 share\n"
        "(metrics measure different things — they can dissociate)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlim(0.75, 1.005)
    ax.set_ylim(0.6, 1.005)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    q = pd.read_csv(QUARTERLY_PATH)
    s = pd.read_csv(SUMMARY_PATH)
    print(f"  loaded {QUARTERLY_PATH}  ({len(q)} rows)")
    print(f"  loaded {SUMMARY_PATH}  ({len(s)} rows)")

    plot_quarterly_metric(
        q, "mean_gini",
        title="Per-DAO mean Gini coefficient by quarter",
        ylabel="Mean Gini (0 = equal, 1 = concentrated)",
        out_path=os.path.join(OUTPUT_DIR, "quarterly_gini_by_dao.png"),
        ylim=(0.5, 1.02),
    )
    plot_quarterly_metric(
        q, "mean_top10_share",
        title="Per-DAO mean top-10 voting-power share by quarter",
        ylabel="Mean top-10 share",
        out_path=os.path.join(OUTPUT_DIR, "quarterly_top10_by_dao.png"),
        ylim=(0.0, 1.02),
    )
    plot_scatter_dissociation(
        s,
        out_path=os.path.join(OUTPUT_DIR, "gini_vs_top10_scatter.png"),
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
