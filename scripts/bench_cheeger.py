"""
scripts/bench_cheeger.py

Solve a single Cheeger Cut instance using FVQE.
Compares with classical random baseline (--output verbose).

Usage:
    python scripts/bench_cheeger.py --n 10 --iters 100
    python scripts/bench_cheeger.py --file graphs/karate.txt --iters 100 --runner aer
    python scripts/bench_cheeger.py --file graphs/graph.txt --iters 50 --output verbose --save out/cheeger.csv
"""

import argparse
import os

from quantum_or_lib.algorithms import FVQE
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.experiments.runners import RUNNER_NAMES, make_runner
from quantum_or_problems.problems.cheeger.problem import CheegerProblem

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Cheeger Cut FVQE Solver")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--n", type=int, help="Generate a random graph with n vertices."
    )
    source.add_argument("--file", type=str, help="Path to a graph file (adjacency list format).")

    parser.add_argument("--runner", default="numpy", choices=RUNNER_NAMES)
    parser.add_argument(
        "--iters", type=int, default=100, help="FVQE iterations (default: 100)."
    )
    parser.add_argument(
        "--shots", type=int, default=100, help="Measurement shots (default: 100)."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for instance generation."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Feasibility threshold for Cheeger ratio (optional).",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=0,
        help="Maximum number of threads (aer only)",
    )
    parser.add_argument(
        "--max-memory",
        type=int,
        default=0,
        help="Maximum size of memory usage (aer only)",
    )

    parser.add_argument(
        "--output", default="compact", choices=["compact", "verbose", "debug"]
    )
    parser.add_argument("--save", metavar="CSV", help="Append the result as a row to this CSV.")
    return parser.parse_args()

# ---------------------------------------------------------------------------
# Helper: Generate random Erdős-Rényi graph
# ---------------------------------------------------------------------------

def generate_random_graph(n_vertices: int, edge_prob: float = 0.3, seed: int | None = None):
    """
    Generate a random Erdős-Rényi graph as adjacency list.

    Args:
        n_vertices: Number of vertices.
        edge_prob: Probability of edge between any two vertices.
        seed: Random seed for reproducibility.

    Returns:
        Adjacency list (1-indexed vertices, matching file format).
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    adjacency_list = [[] for _ in range(n_vertices)]

    for i in range(n_vertices):
        for j in range(i + 1, n_vertices):
            if rng.random() < edge_prob:
                # Store 1-indexed vertex numbers
                adjacency_list[i].append(j + 1)
                adjacency_list[j].append(i + 1)

    return adjacency_list

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    level = OutputLevel(args.output)

    if args.runner in ("aer", "aer_mps"):
        runner = make_runner(
            {
                "name": args.runner,
                "max_parallel_threads": args.max_threads,
                "max_memory_mb": args.max_memory,
            }
        )
    else:
        runner = make_runner(args.runner)

    # Problem
    if args.file:
        problem = CheegerProblem.from_file(args.file)
        print(f"Loaded : {args.file}")
    else:
        if args.n < 2:
            raise ValueError(f"At least 2 vertices required, got {args.n}")
        adjacency_list = generate_random_graph(args.n, edge_prob=0.3, seed=args.seed)
        problem = CheegerProblem(
            adjacency_list=adjacency_list,
            name=f"ER-{args.n}",
            instance_id=f"random_n{args.n}_seed{args.seed}",
        )
        print(f"Generated: ER graph with {args.n} vertices (p=0.3, seed={args.seed})")

    print(f"\nProblem  : {problem.name}")
    print(f"Vertices : {problem.n_vertices}")
    print(f"Qubits   : {problem.num_qubits} (binary n-1 encoding)")

    stats = problem.graph_statistics()
    print(f"Edges    : {stats['edges']}")
    print(f"Density  : {stats['density']:.3f}")
    print(f"Avg deg  : {stats['avg_degree']:.2f}")

    # Run FVQE
    algorithm = FVQE(problem=problem, runner=runner)

    # Circuit preview (debug output)
    if level == OutputLevel.DEBUG:
        print("\nCircuit preview:")
        print(algorithm.build_circuit(problem.get_initial_params(1), p=1))

    result = algorithm.run(
        p=1,
        max_eval=args.iters,
        num_shots=args.shots,
        output_level=level,
    )

    # Decode best solution
    S = problem.decode(result.final_best_bitstring)
    cost = problem.cost(S)

    # Feasibility check
    is_feasible = problem.is_feasible(result.final_best_bitstring, args.threshold)

    print("\n=== RESULTS ===")
    print(f"{'':25s}  {'Value'}")
    print(f"{'─' * 35}")
    print(f"{'Best bitstring':25s}  {result.final_best_bitstring:>10}")
    print(f"{'Partition S':25s}  {sorted(S)}")
    print(f"{'Partition size':25s}  {len(S)}")
    print(f"{'Cheeger ratio':25s}  {cost:>10.4f}")
    print(f"{'Cut edges':25s}  {problem.count_cut_edges(S):>10}")
    print(f"{'Feasible':25s}  {str(is_feasible):>10}")

    if args.threshold is not None:
        print(f"{'Threshold':25s}  {args.threshold:>10.4f}")
        status = "✓ Below threshold" if is_feasible else "✗ Above threshold"
        print(f"{'Status':25s}  {status}")

    print(f"\nBest solution : {problem.format_solution(S)}")

    # Compare with random baseline (simple heuristic)
    if level in (OutputLevel.VERBOSE, OutputLevel.DEBUG):
        import random

        print("\n=== RANDOM BASELINE ===")
        best_random_cost = float('inf')
        best_random_S = set()

        for _ in range(100):
            # Random partition (vertex 1 always in S)
            random_S = {1}
            for v in range(2, problem.n_vertices + 1):
                if random.random() < 0.5:
                    random_S.add(v)

            # Skip trivial partitions
            if len(random_S) == 0 or len(random_S) == problem.n_vertices:
                continue

            random_cost = problem.compute_cost(random_S)[0]
            if random_cost < best_random_cost:
                best_random_cost = random_cost
                best_random_S = random_S

        print(f"{'Random best ratio':25s}  {best_random_cost:>10.4f}")
        print(f"{'Improvement':25s}  {(1 - cost/best_random_cost)*100:>10.2f}%")

    # Export CSV
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        instance_info = args.file or f"ER-{args.n}-seed{args.seed}"
        result.to_csv(
            filepath=args.save,
            metadata={
                "instance_id": instance_info,
                "problem": "CheegerCut",
                "algo": algorithm.__class__.__name__,
                "vertices": problem.n_vertices,
                "qubits": problem.num_qubits,
                "cheeger_ratio": cost,
                "partition_size": len(S),
                "is_feasible": is_feasible,
            },
        )
        print(f"Results exported to {args.save}")


if __name__ == "__main__":
    main()
