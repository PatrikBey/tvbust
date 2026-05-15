import numpy as np
import os


def generate_synthetic_data(
    output_dir: str,
    subject_id: str,
    n_nodes: int = 10,
    seed: int = 42,
    noise_level: float = 0.3,
    n_modules: int = 2,
    intra_weight: float = 1.0,
    inter_weight: float = 0.2,
    density: float = 0.4,
):
    """
    Generate synthetic SC, distances, and FC for validation testing.

    SC: modular structure with stronger intra-modular connections.
    FC: derived from SC with added noise — simulates empirical FC
    that is partially explained by SC, partially by noise.

    File format (matching Generate_BNM_input_LREFFI.m output):

    _SC_strengths.txt:
        N
        i  n_conn_i     (for each node i, 0-indexed)
        w0 w1 ...       (SC weights for incoming connections)

    _SC_distances.txt:
        N
        maxdist
        i  n_conn_i     (for each node i)
        d0 d1 ...       (distances)

    _SC_regionids.txt:
        N
        i  n_conn_i     (for each node i)
        id0 id1 ...     (source region ids, 0-indexed)

    _FC.txt:
        N
        i  n_conn_i     (for each node i)
        fc0 fc1 ...     (FC values at same positions as SC)

    _FCfull.txt:
        N lines of N floats each (full FC matrix)
    """
    rng = np.random.RandomState(seed)

    # Build modular SC
    module_size = n_nodes // n_modules
    nodes_per_module = [module_size] * n_modules
    remaining = n_nodes - module_size * n_modules
    for i in range(remaining):
        nodes_per_module[i] += 1

    module_assign = []
    for m_idx, m_size in enumerate(nodes_per_module):
        module_assign.extend([m_idx] * m_size)
    module_assign = np.array(module_assign)

    SC = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    # Generate edges: higher prob within module
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            same_mod = module_assign[i] == module_assign[j]
            p = 0.7 if same_mod else density
            if rng.uniform() < p:
                base_w = intra_weight if same_mod else inter_weight
                SC[i, j] = base_w * (0.5 + rng.uniform() * 0.5)

    # Make symmetric
    SC = np.maximum(SC, SC.T)

    # Normalize
    SC = SC / (np.max(SC) + 1e-10)

    # Distances: roughly inversely related to weight (closer = stronger)
    # Add noise so it's not perfectly deterministic
    SC_dist = np.zeros_like(SC)
    eps = 1e-10
    for i in range(n_nodes):
        for j in range(n_nodes):
            if SC[i, j] > 0:
                base_d = 1.0 / (SC[i, j] + eps) * 10.0
                SC_dist[i, j] = base_d * (0.8 + rng.uniform() * 0.4)
            else:
                SC_dist[i, j] = 0.0

    # Normalize distances to a reasonable range (5-50 mm)
    if np.max(SC_dist) > 0:
        SC_dist = SC_dist / np.max(SC_dist) * 45.0 + 5.0
        SC_dist[SC == 0] = 0.0

    # FC: derived from SC with some noise to simulate empirical data
    # FC = SC + noise, then normalize to [-1, 1]
    FC = SC.copy()
    noise = rng.normal(0, noise_level, size=SC.shape)
    FC = FC + noise
    FC = (FC + FC.T) / 2
    np.fill_diagonal(FC, 1.0)

    # Clip FC to [-1, 1]
    FC = np.clip(FC, -1.0, 1.0)

    # Ensure output dir
    os.makedirs(output_dir, exist_ok=True)

    # Write SC_strengths
    with open(os.path.join(output_dir, f"{subject_id}_SC_strengths.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        for i in range(n_nodes):
            src_indices = np.where(SC[i, :] > 0)[0]
            n_conn = len(src_indices)
            f.write(f"{i} {n_conn}\n")
            weights = SC[i, src_indices]
            f.write(" ".join(f"{w:.8f}" for w in weights) + "\n")

    # Write SC_distances
    with open(os.path.join(output_dir, f"{subject_id}_SC_distances.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        max_dist = np.max(SC_dist) if np.max(SC_dist) > 0 else 1.0
        f.write(f"{max_dist:.8f}\n")
        for i in range(n_nodes):
            src_indices = np.where(SC_dist[i, :] > 0)[0]
            n_conn = len(src_indices)
            f.write(f"{i} {n_conn}\n")
            dists = SC_dist[i, src_indices]
            f.write(" ".join(f"{d:.8f}" for d in dists) + "\n")

    # Write SC_regionids
    with open(os.path.join(output_dir, f"{subject_id}_SC_regionids.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        for i in range(n_nodes):
            src_indices = np.where(SC[i, :] > 0)[0]
            n_conn = len(src_indices)
            f.write(f"{i} {n_conn}\n")
            f.write(" ".join(str(idx) for idx in src_indices) + "\n")

    # Write FC (masked to SC edges)
    with open(os.path.join(output_dir, f"{subject_id}_FC.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        for i in range(n_nodes):
            src_indices = np.where(SC[i, :] > 0)[0]
            n_conn = len(src_indices)
            f.write(f"{i} {n_conn}\n")
            fc_vals = FC[i, src_indices]
            f.write(" ".join(f"{v:.8f}" for v in fc_vals) + "\n")

    # Write FCfull (N lines, N floats each)
    with open(os.path.join(output_dir, f"{subject_id}_FCfull.txt"), "w") as f:
        for i in range(n_nodes):
            f.write(" ".join(f"{FC[i, j]:.8f}" for j in range(n_nodes)) + "\n")

    print(f"Synthetic data generated at {output_dir}")
    print(f"  Nodes: {n_nodes}")
    print(f"  SC edges: {np.sum(SC > 0)}")
    print(f"  SC density: {np.sum(SC > 0) / (n_nodes * (n_nodes - 1)):.3f}")
    print(f"  FC noise level: {noise_level}")
    print(f"  FC correlation with SC: {np.corrcoef(SC.ravel(), FC.ravel())[0, 1]:.4f}")

    return SC, FC


def generate_restart_files(
    output_dir: str,
    subject_id: str,
    lre_val: float,
    ffi_val: float,
    ji_val: float,
):
    """
    Generate restart files for the C simulation.

    Format matches what importGlobalConnectivity reads (isRestart > 0)
    and what the code writes in the output loop.

    LRE/FFI restart files: one line per node, N_conn floats per line.
    Ji restart file: one float per line.
    """
    # Read SC structure to get n_conn per node
    sc_file = os.path.join(output_dir, f"{subject_id}_SC_strengths.txt")
    with open(sc_file, "r") as f:
        n_nodes = int(f.readline().strip())

        n_conns = []
        for i in range(n_nodes):
            line = f.readline().strip()
            parts = line.split()
            idx, n_conn = int(parts[0]), int(parts[1])
            assert idx == i
            n_conns.append(n_conn)
            f.readline()  # skip weights

    # Write LRE restart
    with open(os.path.join(output_dir, "out_recent_LRE.txt"), "w") as f:
        for i in range(n_nodes):
            f.write(" ".join(f"{lre_val:.5f}" for _ in range(n_conns[i])) + "\n")

    # Write FFI restart
    with open(os.path.join(output_dir, "out_recent_FFI.txt"), "w") as f:
        for i in range(n_nodes):
            f.write(" ".join(f"{ffi_val:.5f}" for _ in range(n_conns[i])) + "\n")

    # Write Ji restart
    with open(os.path.join(output_dir, "out_recent_Ji.txt"), "w") as f:
        for _ in range(n_nodes):
            f.write(f"{ji_val:.5f}\n")

    print(f"Restart files written to {output_dir} (LRE={lre_val}, FFI={ffi_val}, Ji={ji_val})")


def generate_shuffled_sc(
    output_dir: str,
    subject_id: str,
    shuffle_seed: int,
    n_nodes: int = 10,
):
    """
    Generate shuffled SC inputs by permuting SC edge weights
    while preserving the degree distribution and distances.
    """
    sc_file = os.path.join(output_dir, f"{subject_id}_SC_strengths.txt")
    dist_file = os.path.join(output_dir, f"{subject_id}_SC_distances.txt")

    with open(sc_file, "r") as f:
        n_nodes_f = int(f.readline().strip())
        assert n_nodes_f == n_nodes

        weights_per_node = []
        for i in range(n_nodes):
            line = f.readline().strip()
            _, n_conn = line.split()
            n_conn = int(n_conn)
            w_line = f.readline().strip()
            weights = np.array([float(x) for x in w_line.split()])
            weights_per_node.append(weights)

    # Read distances
    with open(dist_file, "r") as f:
        n_nodes_f2 = int(f.readline().strip())
        assert n_nodes_f2 == n_nodes
        maxdist = float(f.readline().strip())

        dists_per_node = []
        for i in range(n_nodes):
            line = f.readline().strip()
            _, n_conn = line.split()
            n_conn = int(n_conn)
            d_line = f.readline().strip()
            dists = np.array([float(x) for x in d_line.split()])
            dists_per_node.append(dists)

    # Collect all weights, shuffle globally
    rng = np.random.RandomState(shuffle_seed)
    all_weights = np.concatenate(weights_per_node)
    all_weights_shuffled = all_weights[rng.permutation(len(all_weights))]

    # Reassign shuffled weights preserving per-node count
    idx = 0
    shuffled_weights_per_node = []
    for w in weights_per_node:
        shuffled_weights_per_node.append(all_weights_shuffled[idx : idx + len(w)])
        idx += len(w)

    # Write shuffled SC strengths
    shuffled_dir = os.path.join(output_dir, f"shuffled_{shuffle_seed}")
    os.makedirs(shuffled_dir, exist_ok=True)

    with open(os.path.join(shuffled_dir, f"{subject_id}_SC_strengths.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        for i in range(n_nodes):
            f.write(f"{i} {len(shuffled_weights_per_node[i])}\n")
            f.write(" ".join(f"{w:.8f}" for w in shuffled_weights_per_node[i]) + "\n")

    # Copy distances unchanged
    with open(os.path.join(shuffled_dir, f"{subject_id}_SC_distances.txt"), "w") as f:
        f.write(f"{n_nodes}\n")
        f.write(f"{maxdist:.8f}\n")
        for i in range(n_nodes):
            f.write(f"{i} {len(dists_per_node[i])}\n")
            f.write(" ".join(f"{d:.8f}" for d in dists_per_node[i]) + "\n")

    # Copy region ids and FC unchanged (same topology)
    for suffix in ["_SC_regionids.txt", "_FC.txt", "_FCfull.txt"]:
        src = os.path.join(output_dir, f"{subject_id}{suffix}")
        dst = os.path.join(shuffled_dir, f"{subject_id}{suffix}")
        with open(src, "r") as sf:
            content = sf.read()
        with open(dst, "w") as df:
            df.write(content)

    print(f"Shuffled SC (seed={shuffle_seed}) written to {shuffled_dir}")
    return shuffled_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="input")
    parser.add_argument("--subject-id", default="synth01")
    parser.add_argument("--n-nodes", type=int, default=10)
    parser.add_argument("--noise-level", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_synthetic_data(
        output_dir=args.output_dir,
        subject_id=args.subject_id,
        n_nodes=args.n_nodes,
        noise_level=args.noise_level,
        seed=args.seed,
    )
