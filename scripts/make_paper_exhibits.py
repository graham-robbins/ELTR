"""
Build the paper's exhibits from the pipeline's exported tables.

Reads output/tables/ (written by `python ELTR.py --full-analysis`) and writes
to exhibits/:
    F01_lifecycle_spread_volume_volatility.png  (Figure 1)
    F02_state_distribution_over_lifecycle.png   (Figure 2)
    F03_regime_transition_matrix.png            (Figure 3)
    F04_regime_entropy_distribution.png         (Figure 4)
    T01_summary_statistics.tex                  (Table 1 body)

Usage, from the repository root (--tables and --out override the two
directories):
    python scripts/make_paper_exhibits.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

STATES = {
    "frozen": ("Frozen", "#8E9799"),
    "thin": ("Thin", "#D4B083"),
    "baseline": ("Baseline", "#77967A"),
    "active_info": ("Active Information", "#6F89A8"),
    "volatility_burst": ("Volatility Burst", "#B56D6B"),
    "resolution_drift": ("Resolution Drift", "#AFA8B5"),
}
CATEGORY_COLORS = {
    "Sports": "#8FA4BF",
    "Weather": "#A3BF8A",
    "Economics": "#BFA57D",
    "Politics": "#B5829B",
    "Culture": "#A68BC2",
}
DPI = 300


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


def figure_1(binned: pd.DataFrame, path: Path) -> None:
    """Plot Figure 1: cross-contract median spread and p75 volume and volatility by bin."""
    pooled = binned[binned["category"] == "All"].sort_values("lifecycle_ratio")
    # The last field is the symlog linear threshold: volume and σ̂ are zero in
    # many bins, which a log axis cannot show.
    panels = [
        ("spread_median", "Median spread (cents)", "(A) Bid-Ask Spread", "#2C3E50", None),
        ("volume_p75", "Volume, p75 (contracts)", "(B) Volume", "#27AE60", 1.0),
        (
            "rolling_volatility_p75",
            r"Volatility $\hat{\sigma}$, p75",
            "(C) Volatility",
            "#8B4513",
            1e-4,
        ),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    for ax, (col, ylabel, title, color, linthresh) in zip(axes, panels, strict=True):
        ax.plot(pooled["lifecycle_ratio"], pooled[col], color=color, linewidth=1.5)
        if linthresh is not None:
            ax.set_yscale("symlog", linthresh=linthresh)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.text(0.02, 0.92, title, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
        ax.set_xlim(0, 1)
        _despine(ax)
    axes[-1].set_xlabel(r"Lifecycle Position ($\ell$)", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def figure_2(state_counts: pd.DataFrame, path: Path) -> None:
    """Plot Figure 2: pooled share of observations in each state by lifecycle bin."""
    counts = state_counts.groupby("lifecycle_bin")[list(STATES)].sum()
    shares = counts.div(counts.sum(axis=1), axis=0)
    n_bins = len(shares)
    x = (shares.index.to_numpy() + 0.5) / n_bins

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.stackplot(
        x,
        [shares[s] for s in STATES],
        labels=[label for label, _ in STATES.values()],
        colors=[color for _, color in STATES.values()],
        edgecolor="white",
        linewidth=0.4,
    )
    # ℓ* = 0.9: Resolution Drift can occur only to the right (Eq. 13).
    ax.axvline(0.9, color="0.4", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "0.9", "1"])
    ax.set_xlabel(r"Lifecycle Position ($\ell$)", fontsize=13)
    ax.set_ylabel("Fraction of Observations", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=11, frameon=True)
    _despine(ax)
    _save(fig, path)


def figure_3(transitions: pd.DataFrame, path: Path) -> None:
    """Plot Figure 3: the row-normalized transition matrix pooled over contracts."""
    matrix = (
        transitions[transitions["category"] == "All"]
        .drop(columns="category")
        .set_index("from_state")
    )
    labels = [STATES[s][0] for s in matrix.index]
    values = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if values[i, j] > 0.5 else "black",
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Next State", fontsize=12)
    ax.set_ylabel("Current State", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Transition Probability")
    _save(fig, path)


def figure_4(contracts: pd.DataFrame, path: Path) -> None:
    """Plot Figure 4: distribution of normalized regime entropy, pooled and by category."""
    entropy = contracts["regime_entropy"].dropna()
    order = (
        contracts.groupby("category")["regime_entropy"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.5))

    bins = np.linspace(0, 1, 21)
    weights = np.full(len(entropy), 1 / len(entropy))
    ax_a.hist(entropy, bins=bins, weights=weights, color="#B0B0B0", edgecolor="white")
    grid = np.linspace(0, 1, 400)
    # Density times bin width puts the KDE on the histogram's per-bin scale.
    ax_a.plot(
        grid, gaussian_kde(entropy)(grid) * (bins[1] - bins[0]), color="#333333", linewidth=1.8
    )
    ax_a.set_xlim(0, 1)
    ax_a.set_xlabel("Normalized Regime Entropy", fontsize=12)
    ax_a.set_ylabel("Fraction of Contracts", fontsize=12)
    ax_a.text(0.03, 0.95, "(A)", transform=ax_a.transAxes, fontsize=13, fontweight="bold", va="top")
    _despine(ax_a)

    # Seeded so the jitter, and hence the committed PNG, is reproducible.
    rng = np.random.default_rng(0)
    data = [contracts.loc[contracts["category"] == c, "regime_entropy"].dropna() for c in order]
    parts = ax_b.violinplot(data, showextrema=False, widths=0.7)
    for body, category in zip(parts["bodies"], order, strict=True):
        body.set_facecolor(CATEGORY_COLORS.get(category, "#999999"))
        body.set_alpha(0.85)
    for i, (values, category) in enumerate(zip(data, order, strict=True), start=1):
        ax_b.hlines(values.median(), i - 0.15, i + 0.15, color="#111111", linewidth=2.5)
        ax_b.scatter(
            i + rng.uniform(-0.12, 0.12, len(values)),
            values,
            s=10,
            alpha=0.5,
            color=CATEGORY_COLORS.get(category, "#999999"),
        )
    ax_b.set_xticks(range(1, len(order) + 1))
    ax_b.set_xticklabels([f"{c}\nn={len(v)}" for c, v in zip(order, data, strict=True)])
    ax_b.set_ylim(0, 1)
    ax_b.set_xlabel("Contract Category", fontsize=12)
    ax_b.set_ylabel("Normalized Regime Entropy", fontsize=12)
    ax_b.text(0.03, 0.95, "(B)", transform=ax_b.transAxes, fontsize=13, fontweight="bold", va="top")
    _despine(ax_b)

    fig.tight_layout()
    _save(fig, path)


def table_1(categories: pd.DataFrame, path: Path) -> None:
    """Write the Table 1 tabular: contract-averaged statistics and median duration by category."""
    rows = categories.sort_values("n_contracts", ascending=False)
    lines = []
    for _, r in rows.iterrows():
        lines.append(
            f"{r['category']} & {r['n_contracts']:,.0f} & {r['total_observations']:,.0f} & "
            f"{r['avg_spread']:.2f} & {100 * r['avg_spread_pct']:.1f} & {r['avg_volume']:,.2f} & "
            f"{r['avg_volatility']:.5f} & {r['median_duration_hours']:,.1f} \\\\"
        )
    body = "\n".join(lines).replace(",", "{,}")
    path.write_text(
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        "Category & Contracts & Observations & Spread (¢) & Spread (\\%) & Volume & Volatility & Duration (hrs) \\\\\n"
        f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tables", type=Path, default=Path("output/tables"))
    parser.add_argument("--out", type=Path, default=Path("exhibits"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    figure_1(
        pd.read_csv(args.tables / "lifecycle_binned_metrics.csv"),
        args.out / "F01_lifecycle_spread_volume_volatility.png",
    )
    figure_2(
        pd.read_csv(args.tables / "lifecycle_state_counts.csv"),
        args.out / "F02_state_distribution_over_lifecycle.png",
    )
    figure_3(
        pd.read_csv(args.tables / "regime_transitions.csv"),
        args.out / "F03_regime_transition_matrix.png",
    )
    figure_4(
        pd.read_csv(args.tables / "contract_summary_extended.csv"),
        args.out / "F04_regime_entropy_distribution.png",
    )
    table_1(
        pd.read_csv(args.tables / "category_summary_extended.csv"),
        args.out / "T01_summary_statistics.tex",
    )


if __name__ == "__main__":
    main()
