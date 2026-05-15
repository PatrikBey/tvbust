"""
Analyze and visualize validation results.

Produces:
- Loss landscape heatmap (FC correlation over LRE × FFI)
- Parameter spread vs. output spread scatter
- SC shuffle comparison bar chart
- Degeneracy metrics report

Usage:
    python3 analyze_results.py --grid-sweep results/grid_sweep.csv \\
        --multi-init results/multi_init.csv \\
        --sc-shuffle results/sc_shuffle.csv \\
        --output-dir results/figures
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze_grid_sweep(csv_path: str, output_dir: str):
    """Analyze grid sweep results — loss landscape."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["FC_correlation"])

    if df.empty:
        print("  No valid grid sweep data.")
        return

    # Pivot to matrix
    lre_vals = sorted(df["LRE"].unique())
    ffi_vals = sorted(df["FFI"].unique())
    Z = df.pivot_table(index="FFI", columns="LRE", values="FC_correlation").values

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                   extent=[lre_vals[0], lre_vals[-1], ffi_vals[0], ffi_vals[-1]])
    ax.set_xlabel("LRE")
    ax.set_ylabel("FFI")
    ax.set_title("FC Correlation over (LRE, FFI) Space")
    plt.colorbar(im, ax=ax, label="r(FCsim, FCemp)")

    # Mark maximum
    max_idx = np.unravel_index(np.nanargmax(Z), Z.shape)
    max_lre = lre_vals[max_idx[1]]
    max_ffi = ffi_vals[max_idx[0]]
    max_val = Z[max_idx]
    ax.plot(max_lre, max_ffi, "r*", markersize=15, label=f"Max: r={max_val:.4f}")
    ax.legend()

    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "loss_landscape.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved loss_landscape.png")

    # Flatness metrics
    fc_vals = df["FC_correlation"].values
    plateau_frac = np.mean(fc_vals > np.max(fc_vals) * 0.95)
    cv = np.std(fc_vals) / np.abs(np.mean(fc_vals)) if np.mean(fc_vals) != 0 else 0

    print(f"  Grid sweep metrics:")
    print(f"    Max FC correlation:       {np.max(fc_vals):.4f}")
    print(f"    Min FC correlation:       {np.min(fc_vals):.4f}")
    print(f"    Range:                    {np.max(fc_vals) - np.min(fc_vals):.4f}")
    print(f"    Mean FC correlation:      {np.mean(fc_vals):.4f}")
    print(f"    Std FC correlation:       {np.std(fc_vals):.4f}")
    print(f"    CV (flatness):            {cv:.4f}")
    print(f"    Fraction within 95% max:  {plateau_frac:.3f}")

    if cv < 0.05:
        print(f"    INTERPRETATION: Very flat landscape — model is degenerate.")
    elif cv < 0.15:
        print(f"    INTERPRETATION: Moderately flat — partial degeneracy.")
    else:
        print(f"    INTERPRETATION: Structured landscape — parameters matter.")

    if plateau_frac > 0.5:
        print(f"    INTERPRETATION: >50% of parameter space achieves near-peak performance.")
        print(f"    Strong evidence of degeneracy.")

    return df


def analyze_multi_init(csv_path: str, output_dir: str):
    """Analyze multi-init results — convergence degeneracy."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["fc_correlation"])

    if df.empty:
        print("  No valid multi-init data.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Scatter: init spread vs output FC
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(df["lre_init_mean"], df["fc_correlation"], alpha=0.7, s=40)
    ax.set_xlabel("LRE init mean")
    ax.set_ylabel("Final FC correlation")
    ax.set_title("Init LRE mean vs. Final FC correlation")

    ax = axes[1]
    ax.scatter(df["ffi_init_mean"], df["fc_correlation"], alpha=0.7, s=40, color="orange")
    ax.set_xlabel("FFI init mean")
    ax.set_ylabel("Final FC correlation")
    ax.set_title("Init FFI mean vs. Final FC correlation")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "multi_init_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved multi_init_scatter.png")

    # Metrics
    fc_vals = df["fc_correlation"].values
    lre_spread = df["lre_init_std"].values
    ffi_spread = df["ffi_init_std"].values

    print(f"  Multi-init metrics ({len(df)} runs):")
    print(f"    FC corr range:  [{np.min(fc_vals):.4f}, {np.max(fc_vals):.4f}]")
    print(f"    FC corr mean:   {np.mean(fc_vals):.4f}")
    print(f"    FC corr std:    {np.std(fc_vals):.4f}")

    init_var = np.var(df["lre_init_mean"]) + np.var(df["ffi_init_mean"])
    output_var = np.var(fc_vals)
    if init_var > 0:
        ratio = output_var / init_var
        print(f"    output_var / init_var: {ratio:.6f}")
        if ratio < 0.01:
            print(f"    INTERPRETATION: Strong degeneracy — output varies far less than initial parameters.")
        elif ratio < 0.1:
            print(f"    INTERPRETATION: Moderate degeneracy.")
        else:
            print(f"    INTERPRETATION: Low degeneracy — initial parameters influence output.")

    return df


def analyze_sc_shuffle(csv_path: str, output_dir: str):
    """Analyze SC shuffle results."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["fc_correlation"])

    if df.empty:
        print("  No valid SC shuffle data.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Group and bar chart
    df["group"] = df["condition"].apply(
        lambda x: "real_SC_no_fitting" if "real_SC_no_fitting" in x
        else ("real_SC_with_fitting" if "real_SC_with_fitting" in x
              else ("shuffled_no_fitting" if "shuffled_SC_no_fitting" in x
                    else "shuffled_with_fitting"))
    )

    grouped = df.groupby("group")["fc_correlation"].agg(["mean", "std", "count"])

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Real SC\nno fitting", "Real SC\nwith fitting",
              "Shuffled SC\nno fitting", "Shuffled SC\nwith fitting"]
    # Map group names to labels
    group_map = {
        "real_SC_no_fitting": labels[0],
        "real_SC_with_fitting": labels[1],
        "shuffled_no_fitting": labels[2],
        "shuffled_with_fitting": labels[3],
    }
    display_labels = []
    means = []
    stds = []
    colors = []
    for g in ["real_SC_no_fitting", "real_SC_with_fitting", "shuffled_no_fitting", "shuffled_with_fitting"]:
        if g in grouped.index:
            display_labels.append(group_map[g])
            means.append(grouped.loc[g, "mean"])
            stds.append(grouped.loc[g, "std"])
            if "real" in g:
                colors.append("#2c7bb6")
            else:
                colors.append("#d7191c")

    x = np.arange(len(display_labels))
    ax.bar(x, means, yerr=stds, color=colors, capsize=5, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("FC correlation r(FCsim, FCemp)")
    ax.set_title("SC Shuffle Control: SC vs. Shuffled SC")
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "sc_shuffle_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved sc_shuffle_comparison.png")

    print(f"  SC Shuffle metrics:")
    for g in grouped.index:
        print(f"    {g}: mean r={grouped.loc[g, 'mean']:.4f} ± {grouped.loc[g, 'std']:.4f} (n={int(grouped.loc[g, 'count'])})")

    return df


def main():
    parser = argparse.ArgumentParser(description="Analyze validation results")
    parser.add_argument("--grid-sweep", default=None, help="CSV from grid_sweep.py")
    parser.add_argument("--multi-init", default=None, help="CSV from multi_init.py")
    parser.add_argument("--sc-shuffle", default=None, help="CSV from sc_shuffle.py")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("VALIDATION ANALYSIS REPORT")
    print("=" * 60)

    if args.grid_sweep and os.path.exists(args.grid_sweep):
        print("\n[1/3] Loss Landscape (Grid Sweep)")
        analyze_grid_sweep(args.grid_sweep, args.output_dir)
    else:
        print("\n[1/3] Grid sweep data not found — skipping.")

    if args.multi_init and os.path.exists(args.multi_init):
        print("\n[2/3] Convergence Degeneracy (Multi-Init)")
        analyze_multi_init(args.multi_init, args.output_dir)
    else:
        print("\n[2/3] Multi-init data not found — skipping.")

    if args.sc_shuffle and os.path.exists(args.sc_shuffle):
        print("\n[3/3] SC Dominance Test (Shuffle Control)")
        analyze_sc_shuffle(args.sc_shuffle, args.output_dir)
    else:
        print("\n[3/3] SC shuffle data not found — skipping.")

    print(f"\nFigures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
