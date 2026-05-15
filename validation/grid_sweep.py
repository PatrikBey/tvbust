"""
Grid sweep over (LRE, FFI) parameter space.

Disables online LRE/FFI adaptation (eta=0) and measures FC correlation
at each point on a 2D grid. Maps the loss landscape to detect:
- Sharp vs. flat optima
- Multiple peaks (multi-modality)
- Parameter identifiability

Usage:
    python3 grid_sweep.py --tvbii-bin ./build/tvbii_large \\
        --param-file validation/config/param_set_10node.txt \\
        --input-dir input --subject-id synth01 \\
        --lre-min 0.0 --lre-max 2.0 --lre-steps 15 \\
        --ffi-min 0.0 --ffi-max 2.0 --ffi-steps 15 \\
        --bold-cc-len 40 --output results/grid_sweep.csv
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import shutil

import numpy as np

from generate_synthetic_data import generate_restart_files


def run_simulation(
    tvbii_bin: str,
    param_file: str,
    subject_id: str,
    input_dir: str,
    lre_val: float,
    ffi_val: float,
    ji_val: float,
    rand_seed: int,
    bold_cc_len: int,
    work_dir: str,
    timeout: int = 300,
) -> float:
    """
    Run the C simulation with fixed LRE/FFI values (eta=0, restart mode).

    Returns the final FC correlation from the output log file.
    """
    # Create restart files in work_dir
    generate_restart_files(work_dir, subject_id, lre_val, ffi_val, ji_val)

    # C code expects files in ./input/ subdirectory
    input_subdir = os.path.join(work_dir, "input")
    os.makedirs(input_subdir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if subject_id in fname:
            shutil.copy2(os.path.join(input_dir, fname),
                         os.path.join(input_subdir, fname))

    # Create output dir
    os.makedirs(os.path.join(work_dir, "output"), exist_ok=True)

    # Build command
    eta = 0.0
    cmd = [
        tvbii_bin,
        os.path.abspath(param_file),
        subject_id,
        str(rand_seed),
        str(bold_cc_len),
        f"{eta:.6f}",
        "1",  # isRestart = 1 (load LRE/FFI from restart files)
    ]

    result = subprocess.run(
        cmd,
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        print(f"  FAILED (return code {result.returncode})")
        print(f"  stderr: {result.stderr[:500]}")
        return float("nan")

    # Parse output log file (WFout = o0_{paramfile}.txt)
    param_basename = os.path.basename(param_file)
    log_file = os.path.join(work_dir, "output", f"o0_{param_basename}.txt")
    if not os.path.exists(log_file):
        # Try alternative: the file may be appended with seed info
        candidates = [f for f in os.listdir(os.path.join(work_dir, "output"))
                      if f.startswith("o0_")]
        if candidates:
            log_file = os.path.join(work_dir, "output", candidates[-1])
        else:
            print(f"  No output log file found in output/")
            return float("nan")

    # Parse log file for FC correlation
    # Format: BOLD_len r(FCsim,FCemp) RMSE meanFR
    last_fc_cc = float("nan")
    try:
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
    except (FileNotFoundError, IOError):
        return float("nan")

    return last_fc_cc


def main():
    parser = argparse.ArgumentParser(
        description="Grid sweep over (LRE, FFI) parameter space"
    )
    parser.add_argument("--tvbii-bin", required=True)
    parser.add_argument("--param-file", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--subject-id", default="synth01")
    parser.add_argument("--lre-min", type=float, default=0.0)
    parser.add_argument("--lre-max", type=float, default=2.0)
    parser.add_argument("--lre-steps", type=int, default=15)
    parser.add_argument("--ffi-min", type=float, default=0.0)
    parser.add_argument("--ffi-max", type=float, default=2.0)
    parser.add_argument("--ffi-steps", type=int, default=15)
    parser.add_argument("--bold-cc-len", type=int, default=40)
    parser.add_argument("--ji-val", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    lre_vals = [
        args.lre_min + i * (args.lre_max - args.lre_min) / (args.lre_steps - 1)
        for i in range(args.lre_steps)
    ]
    ffi_vals = [
        args.ffi_min + i * (args.ffi_max - args.ffi_min) / (args.ffi_steps - 1)
        for i in range(args.ffi_steps)
    ]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    results = []
    total = len(lre_vals) * len(ffi_vals)
    count = 0

    for lre in lre_vals:
        for ffi in ffi_vals:
            count += 1
            print(f"[{count}/{total}] LRE={lre:.3f} FFI={ffi:.3f} ...", end=" ")

            with tempfile.TemporaryDirectory(prefix="tvbust_grid_") as tmpdir:
                fc_cc = run_simulation(
                    tvbii_bin=args.tvbii_bin,
                    param_file=args.param_file,
                    subject_id=args.subject_id,
                    input_dir=args.input_dir,
                    lre_val=lre,
                    ffi_val=ffi,
                    ji_val=args.ji_val,
                    rand_seed=args.seed,
                    bold_cc_len=args.bold_cc_len,
                    work_dir=tmpdir,
                    timeout=args.timeout,
                )

            results.append({
                "LRE": lre,
                "FFI": ffi,
                "FC_correlation": fc_cc,
            })
            print(f"FC r={fc_cc:.5f}" if not np.isnan(fc_cc) else "FAILED")

    # Write CSV
    import numpy as np
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["LRE", "FFI", "FC_correlation"])
        writer.writeheader()
        writer.writerows(results)

    # Summary statistics
    valid = [r for r in results if not np.isnan(r["FC_correlation"])]
    if valid:
        fc_vals = [r["FC_correlation"] for r in valid]
        print(f"\nGrid sweep complete: {len(valid)}/{total} successful runs")
        print(f"  FC corr range:  [{min(fc_vals):.4f}, {max(fc_vals):.4f}]")
        print(f"  FC corr mean:   {np.mean(fc_vals):.4f}")
        print(f"  FC corr std:    {np.std(fc_vals):.4f}")

        # Flatness metric: coefficient of variation
        if np.mean(fc_vals) != 0:
            cv = np.std(fc_vals) / np.abs(np.mean(fc_vals))
            print(f"  CV (flatness):  {cv:.4f}  (low = flat landscape = degenerate)")
            if cv < 0.05:
                print("  WARNING: Very flat landscape — model is highly degenerate")
        print(f"\nResults saved to {args.output}")
    else:
        print("\nAll runs failed. Check C binary and input files.")


if __name__ == "__main__":
    main()
