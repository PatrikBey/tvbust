"""
SC shuffle control analysis.

Compares FC correlation achieved with the real SC vs. shuffled SC.
If shuffled SC achieves similarly high FC correlation, the SC is not
the driver — the model can fit to any connectivity pattern.

Usage:
    python3 sc_shuffle.py --tvbii-bin ./build/tvbii_large \\
        --param-file validation/config/param_set_10node.txt \\
        --input-dir input --subject-id synth01 \\
        --n-shuffles 10 --bold-cc-len 40 \\
        --output results/sc_shuffle.csv
"""

import argparse
import csv
import os
import subprocess
import tempfile
import shutil

import numpy as np

from generate_synthetic_data import (
    generate_synthetic_data,
    generate_shuffled_sc,
    generate_restart_files,
)


def run_standard(tvbii_bin, param_file, subject_id, input_dir,
                 work_dir, rand_seed, bold_cc_len, eta, is_restart=0,
                 timeout=300) -> float:
    """Run simulation with given eta and return final FC correlation."""
    # C code expects SC/FC files in ./input/ and restart files at ./
    input_subdir = os.path.join(work_dir, "input")
    os.makedirs(input_subdir, exist_ok=True)
    os.makedirs(os.path.join(work_dir, "output"), exist_ok=True)

    for fname in os.listdir(input_dir):
        if subject_id in fname:
            shutil.copy2(os.path.join(input_dir, fname),
                         os.path.join(input_subdir, fname))
        elif "out_recent" in fname:
            shutil.copy2(os.path.join(input_dir, fname),
                         os.path.join(work_dir, fname))

    cmd = [
        tvbii_bin,
        os.path.abspath(param_file),
        subject_id,
        str(rand_seed),
        str(bold_cc_len),
        f"{eta:.6f}",
    ]
    if is_restart:
        cmd.append("1")

    result = subprocess.run(
        cmd, cwd=work_dir, capture_output=True, text=True, timeout=timeout,
    )

    if result.returncode != 0:
        return float("nan")

    param_basename = os.path.basename(param_file)
    log_file = os.path.join(work_dir, "output", f"o0_{param_basename}.txt")
    if not os.path.exists(log_file):
        cand = [f for f in os.listdir(os.path.join(work_dir, "output"))
                if f.startswith("o0_")]
        log_file = os.path.join(work_dir, "output", cand[-1]) if cand else None

    last_fc_cc = float("nan")
    if log_file and os.path.exists(log_file):
        with open(log_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        last_fc_cc = float(parts[1])
                    except ValueError:
                        continue
    return last_fc_cc


def main():
    parser = argparse.ArgumentParser(
        description="SC shuffle control — is SC the driver of FC fit?"
    )
    parser.add_argument("--tvbii-bin", required=True)
    parser.add_argument("--param-file", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--subject-id", default="synth01")
    parser.add_argument("--n-shuffles", type=int, default=10)
    parser.add_argument("--bold-cc-len", type=int, default=40)
    parser.add_argument("--eta-online", type=float, default=0.001,
                        help="eta for online tuning (0 = no tuning)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    results = []

    # Condition 1: Standard (real SC, no fitting)
    print("=== Condition 1: Real SC, no online fitting (eta=0) ===")
    with tempfile.TemporaryDirectory(prefix="tvbust_shuffle_") as tmpdir:
        generate_restart_files(args.input_dir, args.subject_id, 1.0, 1.0, 1.0)
        fc_cc = run_standard(
            args.tvbii_bin, args.param_file, args.subject_id, args.input_dir,
            tmpdir, args.seed, args.bold_cc_len, 0.0, is_restart=1,
            timeout=args.timeout,
        )
        results.append({
            "condition": "real_SC_no_fitting",
            "seed": args.seed,
            "fc_correlation": fc_cc,
        })
        print(f"  FC r = {fc_cc:.5f}")

    # Condition 2: Real SC with online fitting
    print(f"=== Condition 2: Real SC, online fitting (eta={args.eta_online}) ===")
    with tempfile.TemporaryDirectory(prefix="tvbust_shuffle_") as tmpdir:
        fc_cc = run_standard(
            args.tvbii_bin, args.param_file, args.subject_id, args.input_dir,
            tmpdir, args.seed, args.bold_cc_len, args.eta_online,
            is_restart=0, timeout=args.timeout,
        )
        results.append({
            "condition": "real_SC_with_fitting",
            "seed": args.seed,
            "fc_correlation": fc_cc,
        })
        print(f"  FC r = {fc_cc:.5f}")

    # Condition 3: Shuffled SC, no fitting
    for shuf_idx in range(args.n_shuffles):
        print(f"=== Condition 3.{shuf_idx}: Shuffled SC (seed={shuf_idx}), no fitting ===")
        shuf_dir = os.path.join(args.input_dir, f"shuffled_{shuf_idx}")
        if not os.path.exists(shuf_dir):
            generate_shuffled_sc(args.input_dir, args.subject_id,
                                 shuffle_seed=shuf_idx)

        with tempfile.TemporaryDirectory(prefix="tvbust_shuffle_") as tmpdir:
            generate_restart_files(shuf_dir, args.subject_id, 1.0, 1.0, 1.0)
            fc_cc = run_standard(
                args.tvbii_bin, args.param_file, args.subject_id, shuf_dir,
                tmpdir, args.seed + shuf_idx + 1, args.bold_cc_len,
                0.0, is_restart=1, timeout=args.timeout,
            )
            results.append({
                "condition": f"shuffled_SC_no_fitting_{shuf_idx}",
                "seed": shuf_idx,
                "fc_correlation": fc_cc,
            })
            print(f"  FC r = {fc_cc:.5f}")

    # Condition 4: Shuffled SC, with online fitting
    for shuf_idx in range(args.n_shuffles):
        print(f"=== Condition 4.{shuf_idx}: Shuffled SC, online fitting ===")
        shuf_dir = os.path.join(args.input_dir, f"shuffled_{shuf_idx}")
        if not os.path.exists(shuf_dir):
            generate_shuffled_sc(args.input_dir, args.subject_id,
                                 shuffle_seed=shuf_idx)

        with tempfile.TemporaryDirectory(prefix="tvbust_shuffle_") as tmpdir:
            fc_cc = run_standard(
                args.tvbii_bin, args.param_file, args.subject_id, shuf_dir,
                tmpdir, args.seed + shuf_idx + 100, args.bold_cc_len,
                args.eta_online, is_restart=0, timeout=args.timeout,
            )
            results.append({
                "condition": f"shuffled_SC_with_fitting_{shuf_idx}",
                "seed": shuf_idx,
                "fc_correlation": fc_cc,
            })
            print(f"  FC r = {fc_cc:.5f}")

    # Write CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "seed", "fc_correlation"])
        writer.writeheader()
        writer.writerows(results)

    # Summary
    print(f"\n{'=' * 60}")
    print("SC SHUFFLE CONTROL — SUMMARY")
    print(f"{'=' * 60}")

    conditions = {}
    for r in results:
        cond = r["condition"].rsplit("_", 1)[0] if "_no_" in r["condition"] or "_with_" in r["condition"] else r["condition"]
        base = "_".join(r["condition"].split("_")[:3])
        conditions.setdefault(base, []).append(r["fc_correlation"])

    for base, fc_vals in conditions.items():
        fc_vals = [v for v in fc_vals if not np.isnan(v)]
        if fc_vals:
            print(f"  {base}: mean r={np.mean(fc_vals):.4f} ± {np.std(fc_vals):.4f}")

    # Key comparison
    real_no_fit = [r["fc_correlation"] for r in results if "real_SC_no_fitting" in r["condition"]]
    real_fit = [r["fc_correlation"] for r in results if "real_SC_with_fitting" in r["condition"]]
    shuf_no_fit = [r["fc_correlation"] for r in results if "shuffled_SC_no_fitting" in r["condition"] and not np.isnan(r["fc_correlation"])]
    shuf_fit = [r["fc_correlation"] for r in results if "shuffled_SC_with_fitting" in r["condition"] and not np.isnan(r["fc_correlation"])]

    print(f"\n  Real SC, no fitting:     {np.mean(real_no_fit):.4f}" if real_no_fit else "")
    print(f"  Real SC, with fitting:   {np.mean(real_fit):.4f}" if real_fit else "")
    print(f"  Shuffled SC, no fitting: {np.mean(shuf_no_fit):.4f} ± {np.std(shuf_no_fit):.4f}" if shuf_no_fit else "")
    print(f"  Shuffled SC, with fitting: {np.mean(shuf_fit):.4f} ± {np.std(shuf_fit):.4f}" if shuf_fit else "")

    if shuf_no_fit and real_no_fit:
        if np.mean(shuf_no_fit) >= np.mean(real_no_fit) * 0.9:
            print("\n  WARNING: Shuffled SC achieves nearly same FC as real SC.")
            print("  SC structure is NOT the main driver of FC correlation.")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
