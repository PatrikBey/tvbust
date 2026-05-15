"""
Multi-initialisation convergence analysis.

Runs the full online LRE/FFI fitting from many different random starting points.
Records the final (LRE, FFI) parameter vectors and FC correlation.
If many different parameter vectors converge to the same FC correlation,
the model is degenerate.

Usage:
    python3 multi_init.py --tvbii-bin ./build/tvbii_large \\
        --param-file validation/config/param_set_10node.txt \\
        --input-dir input --subject-id synth01 \\
        --n-init 20 --eta 0.001 --bold-cc-len 40 \\
        --output results/multi_init.csv
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import shutil
import re

import numpy as np

from generate_synthetic_data import generate_restart_files


def random_lre_ffi(n_conn_table: list, rng: np.random.RandomState, spread: float = 0.5):
    """
    Generate random LRE/FFI values centered on 1.0 with given spread.
    Returns (lre_vals, ffi_vals) as flat lists matching n_conn_table.
    """
    lre_vals = []
    ffi_vals = []
    for n in n_conn_table:
        for _ in range(n):
            lre_vals.append(1.0 + rng.uniform(-spread, spread))
            ffi_vals.append(1.0 + rng.uniform(-spread, spread))
    return lre_vals, ffi_vals


def read_sc_structure(input_dir: str, subject_id: str) -> list:
    """Read n_conn per node from SC file."""
    sc_file = os.path.join(input_dir, f"{subject_id}_SC_strengths.txt")
    n_conns = []
    with open(sc_file, "r") as f:
        n_nodes = int(f.readline().strip())
        for i in range(n_nodes):
            line = f.readline().strip()
            parts = line.split()
            n_conn = int(parts[1])
            n_conns.append(n_conn)
            f.readline()  # skip weights
    return n_conns


def write_custom_restart(dir_path: str, n_conn_table: list,
                         lre_vals: list, ffi_vals: list, ji_vals: list):
    """Write restart files from flat value lists."""
    with open(os.path.join(dir_path, "out_recent_LRE.txt"), "w") as f:
        idx = 0
        for n in n_conn_table:
            f.write(" ".join(f"{lre_vals[idx + j]:.5f}" for j in range(n)) + "\n")
            idx += n

    with open(os.path.join(dir_path, "out_recent_FFI.txt"), "w") as f:
        idx = 0
        for n in n_conn_table:
            f.write(" ".join(f"{ffi_vals[idx + j]:.5f}" for j in range(n)) + "\n")
            idx += n

    with open(os.path.join(dir_path, "out_recent_Ji.txt"), "w") as f:
        for v in ji_vals:
            f.write(f"{v:.5f}\n")


def run_and_parse(tvbii_bin, param_file, subject_id, input_dir,
                  work_dir, rand_seed, bold_cc_len, eta,
                  timeout=600) -> dict:
    """Run simulation and parse all outputs."""
    os.makedirs(os.path.join(work_dir, "output"), exist_ok=True)

    cmd = [
        tvbii_bin,
        os.path.abspath(param_file),
        subject_id,
        str(rand_seed),
        str(bold_cc_len),
        f"{eta:.6f}",
        "1",
    ]

    try:
        result = subprocess.run(
            cmd, cwd=work_dir, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "fc_correlation": float("nan"),
                "rmse": float("nan"), "mean_fr": float("nan")}

    if result.returncode != 0:
        return {"exit_code": result.returncode, "fc_correlation": float("nan"),
                "rmse": float("nan"), "mean_fr": float("nan")}

    # Parse log
    param_basename = os.path.basename(param_file)
    log_file = os.path.join(work_dir, "output", f"o0_{param_basename}.txt")
    if not os.path.exists(log_file):
        cand = [f for f in os.listdir(os.path.join(work_dir, "output"))
                if f.startswith("o0_")]
        log_file = os.path.join(work_dir, "output", cand[-1]) if cand else None

    last_fc_cc = float("nan")
    last_rmse = float("nan")
    last_mfr = float("nan")
    if log_file and os.path.exists(log_file):
        with open(log_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        last_fc_cc = float(parts[1])
                        last_rmse = float(parts[2])
                        last_mfr = float(parts[3])
                    except ValueError:
                        continue

    return {
        "exit_code": result.returncode,
        "fc_correlation": last_fc_cc,
        "rmse": last_rmse,
        "mean_fr": last_mfr,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Multi-init convergence degeneracy analysis"
    )
    parser.add_argument("--tvbii-bin", required=True)
    parser.add_argument("--param-file", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--subject-id", default="synth01")
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--eta", type=float, default=0.001)
    parser.add_argument("--bold-cc-len", type=int, default=40)
    parser.add_argument("--init-spread", type=float, default=0.5)
    parser.add_argument("--ji-val", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    n_conn_table = read_sc_structure(args.input_dir, args.subject_id)
    total_edges = sum(n_conn_table)
    n_nodes = len(n_conn_table)

    # Create a temp base directory for all runs
    base_dir = tempfile.mkdtemp(prefix="tvbust_multiinit_")

    results = []
    for init_idx in range(args.n_init):
        rng = np.random.RandomState(args.seed + init_idx * 1000)
        lre_vals, ffi_vals = random_lre_ffi(n_conn_table, rng, args.init_spread)
        ji_vals = [args.ji_val] * n_nodes

        run_dir = os.path.join(base_dir, f"run_{init_idx}")
        os.makedirs(os.path.join(run_dir, "input"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "output"), exist_ok=True)

        # Copy input files into run_dir/input/
        for fname in os.listdir(args.input_dir):
            if args.subject_id in fname:
                shutil.copy2(os.path.join(args.input_dir, fname),
                             os.path.join(run_dir, "input", fname))

        write_custom_restart(run_dir, n_conn_table, lre_vals, ffi_vals, ji_vals)

        print(f"[{init_idx + 1}/{args.n_init}] Random init #{init_idx} ...", end=" ")

        out = run_and_parse(
            tvbii_bin=args.tvbii_bin,
            param_file=args.param_file,
            subject_id=args.subject_id,
            input_dir=run_dir,
            work_dir=run_dir,
            rand_seed=args.seed + init_idx,
            bold_cc_len=args.bold_cc_len,
            eta=args.eta,
            timeout=args.timeout,
        )

        # Compute summary statistics of init values
        lre_mean = np.mean(lre_vals)
        lre_std = np.std(lre_vals)
        ffi_mean = np.mean(ffi_vals)
        ffi_std = np.std(ffi_vals)

        results.append({
            "init_idx": init_idx,
            "lre_init_mean": lre_mean,
            "lre_init_std": lre_std,
            "ffi_init_mean": ffi_mean,
            "ffi_init_std": ffi_std,
            "fc_correlation": out["fc_correlation"],
            "rmse": out["rmse"],
            "mean_fr": out["mean_fr"],
            "exit_code": out["exit_code"],
        })
        print(f"FC r={out['fc_correlation']:.5f}" if not np.isnan(out['fc_correlation']) else "FAILED")

    # Write CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "init_idx", "lre_init_mean", "lre_init_std",
            "ffi_init_mean", "ffi_init_std",
            "fc_correlation", "rmse", "mean_fr", "exit_code",
        ])
        writer.writeheader()
        writer.writerows(results)

    # Analysis
    valid = [r for r in results if not np.isnan(r["fc_correlation"])]
    if len(valid) > 1:
        fc_vals = [r["fc_correlation"] for r in valid]
        print(f"\nMulti-init analysis: {len(valid)}/{args.n_init} successful")
        print(f"  FC corr range:  [{min(fc_vals):.4f}, {max(fc_vals):.4f}]")
        print(f"  FC corr mean:   {np.mean(fc_vals):.4f}")
        print(f"  FC corr std:    {np.std(fc_vals):.4f}")

        # Degeneracy metric: output variance vs init variance
        lre_init_means = [r["lre_init_mean"] for r in valid]
        ffi_init_means = [r["ffi_init_mean"] for r in valid]
        init_var = np.var(lre_init_means) + np.var(ffi_init_means)
        output_var = np.var(fc_vals)
        if init_var > 0:
            ratio = output_var / init_var
            print(f"  output_var / init_var: {ratio:.6f}")
            if ratio < 0.01:
                print("  DEGENERACY: Output varies much less than initial parameters.")
                print("  Many different starting points converge to similar FC correlation.")
        print(f"\nResults saved to {args.output}")
    else:
        print(f"\nToo few successful runs ({len(valid)}). Check C binary.")
    # Cleanup
    shutil.rmtree(base_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
