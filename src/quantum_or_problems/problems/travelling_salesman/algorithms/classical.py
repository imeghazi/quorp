"""
quantum_or_problems/problems/travelling_salesman/algorithms/classical.py

Classical TSP baselines, runnable by the experiments framework like any
algorithm: built as cls(problem=..., runner=..., **init_kwargs) (the runner
is ignored), run(**run_kwargs, output_level=...) returns an
OptimizationResult. Randomness comes from the global np.random, which the
experiment seeds per (instance, run) (extra.run_seed), so runs are
reproducible and paired with the quantum algorithms on the same seed.

    TwoOptDescent  best-improvement 2-opt from a random tour; extra.move_costs
                   gives the cost after each move, so the cost after K moves
                   (e.g. as many as IterativeFVQE made) is read afterwards.
    GRASP          randomized greedy construction + 2-opt descent, restarted
                   until the known optimum is reached or a cost-evaluation
                   budget is used.
    PBIL           population-based incremental learning on the bits of the
                   problem's encoding (classical counterpart of FVQE with a
                   product-state ansatz); also usable as Iterative's inner
                   algorithm.

Cost evaluations are counted as in IterativeFVQE: one per sampled tour, one
per 2-opt pair (i, j) examined.
"""

import numpy as np
from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.algorithms.optimizers._base import PlateauDetector
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.algorithms.local_search.two_opt import (
    two_opt_descent,
)


def _tour_result(tour, cost, histories, extra) -> OptimizationResult:
    """OptimizationResult of a permutation-space algorithm (no bitstring)."""
    return OptimizationResult(
        final_best_bitstring="",
        final_best_cost=float(cost),
        final_counts={},
        histories=histories,
        final_params=None,
        extra={"tour": [int(c) for c in tour], **extra},
    )


class TwoOptDescent:
    """Best-improvement 2-opt descent from a uniformly random tour."""

    def __init__(self, problem, runner=None):
        self.problem = problem

    def run(self, max_moves: int | None = None, output_level=OutputLevel.COMPACT):
        """
        Args:
            max_moves: stop after this many moves (None: at the 2-opt local
                       optimum).

        Returns:
            OptimizationResult; histories.best_cost_history[k] and
            extra.move_costs[k] are the cost after k moves; extra:
            n_2opt_moves, n_2opt_pairs_tested, n_cost_evals_total,
            stop_reason ("local_optimum" or "max_moves"), tour.
        """
        d = self.problem.distance_matrix
        start = np.random.permutation(self.problem.n_cities)
        tour, costs, n_pairs = two_opt_descent(start, d, max_moves)
        n_moves = len(costs) - 1
        return _tour_result(
            tour,
            costs[-1],
            {"best_cost_history": costs, "energy_history": costs},
            {
                "move_costs": costs,
                "n_2opt_moves": n_moves,
                "n_2opt_pairs_tested": n_pairs,
                "n_cost_evals_total": n_pairs + 1,
                "stop_reason": "max_moves" if max_moves is not None and n_moves >= max_moves else "local_optimum",
            },
        )


class GRASP:
    """
    GRASP (Feo & Resende 1995): randomized nearest-neighbour construction
    with a restricted candidate list (RCL), then 2-opt descent; restarted
    until the evaluation budget is used. Keeps the best tour.
    """

    def __init__(self, problem, runner=None, alpha: float = 0.2):
        """
        Args:
            alpha: RCL threshold in [0, 1]: the next city is drawn uniformly
                   among those within dmin + alpha (dmax - dmin) of the
                   current one (0: greedy, 1: random).
        """
        if not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        self.problem = problem
        self.alpha = alpha

    def construct(self) -> list:
        """One randomized greedy tour."""
        d = self.problem.distance_matrix
        n = self.problem.n_cities
        tour = [int(np.random.randint(n))]
        left = set(range(n)) - set(tour)
        while left:
            cand = np.fromiter(left, dtype=int)
            dist = d[tour[-1], cand]
            lo, hi = dist.min(), dist.max()
            rcl = cand[dist <= lo + self.alpha * (hi - lo)]
            nxt = int(rcl[np.random.randint(len(rcl))])
            tour.append(nxt)
            left.remove(nxt)
        return tour

    def run(
        self,
        max_cost_evals: int = 10_000_000,
        max_restarts: int | None = None,
        stop_at_optimum: bool = True,
        output_level=OutputLevel.COMPACT,
    ):
        """
        Args:
            max_cost_evals: stop once this many cost evaluations are used
                            (checked between restarts).
            max_restarts:   optional cap on restarts.
            stop_at_optimum: stop as soon as the best tour reaches the
                            problem's known_optimum cost (stop_reason
                            "optimum"); no effect when the optimum is unknown.

        Returns:
            OptimizationResult with the best tour; histories.best_cost_history
            is the best cost after each restart; extra.restart_evals is the
            cumulative evaluations after each restart (best cost vs budget
            curve), extra.n_restarts, n_cost_evals_total, stop_reason.
        """
        d = self.problem.distance_matrix
        best_tour, best = None, np.inf
        history, evals_at, restart_costs = [], [], []
        evals = 0
        stop = "max_cost_evals"
        known = getattr(self.problem, "known_optimum", None) if stop_at_optimum else None
        target = None if known is None else known["cost"] + 1e-9 * max(1.0, abs(known["cost"]))
        while evals < max_cost_evals:
            if max_restarts is not None and len(history) >= max_restarts:
                stop = "max_restarts"
                break
            tour, costs, n_pairs = two_opt_descent(self.construct(), d)
            evals += 1 + n_pairs
            if costs[-1] < best:
                best, best_tour = costs[-1], tour
            restart_costs.append(costs[-1])
            history.append(best)
            evals_at.append(evals)
            if target is not None and best <= target:
                stop = "optimum"
                break
        return _tour_result(
            best_tour,
            best,
            {"best_cost_history": history, "energy_history": restart_costs},
            {
                "restart_evals": evals_at,
                "n_restarts": len(history),
                "n_cost_evals_total": evals,
                "stop_reason": stop,
            },
        )


class PBIL:
    """
    Population-Based Incremental Learning (Baluja 1994) on the bits of the
    problem's encoding: a probability vector p (one entry per qubit of the
    encoding, starting at 0.5 like the FVQE ansatz at theta = pi/2) is
    sampled num_shots times per iteration and moved towards the best sample
    (and away from the worst one on the bits where they differ), with a
    small random mutation of p.

    Same run() contract and extra as FVQE (stop_reason, n_samples,
    n_cost_evals), so it is also usable as the inner algorithm of
    Iterative (bitstrings are decoded with problem.decode, hence with the
    moves Iterative applies). final_best_* is the best sample ever drawn.
    """

    record_counts_history: bool = True

    def __init__(
        self,
        problem,
        runner=None,
        lr: float = 0.1,
        neg_lr: float = 0.075,
        mut_p: float = 0.02,
        mut_shift: float = 0.05,
    ):
        self.problem = problem
        self.lr, self.neg_lr, self.mut_p, self.mut_shift = lr, neg_lr, mut_p, mut_shift

    def _evaluate(self, prob, shots) -> EvalResult:
        bits = (np.random.random_sample((shots, len(prob))) < prob).astype(np.uint8)
        # Distinct samples in order of first appearance (the order of the
        # counts dict this built before), costed in one vectorized call.
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        keys = packed.view(f"V{packed.shape[1]}").ravel()
        _, first, occ = np.unique(keys, return_index=True, return_counts=True)
        order = np.argsort(first, kind="stable")
        rows = bits[first[order]]
        chars = np.ascontiguousarray(rows + ord("0"))
        bitstrings = [b.decode("ascii") for b in chars.view(f"S{rows.shape[1]}").ravel()]
        costs_from_bits = getattr(self.problem, "costs_from_bits", None)
        costs = np.asarray(
            costs_from_bits(rows) if costs_from_bits is not None else self.problem.costs(bitstrings),
            dtype=float,
        )
        counts = dict(zip(bitstrings, occ[order].tolist()))
        w = occ[order].astype(float)
        return EvalResult(
            cost=float((costs * w).sum() / w.sum()),
            best_cost=float(costs.min()),
            counts=counts,
            extra={"best": bitstrings[int(costs.argmin())], "worst": bitstrings[int(costs.argmax())]},
        )

    def run(
        self,
        max_eval: int = 100,
        num_shots: int = 200,
        p: int | None = None,
        tau: int | None = None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        plateau: str = "energy",
        output_level=OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Args:
            max_eval:  maximum iterations (one population each).
            num_shots: population size.
            p, tau:    ignored (accepted to share FVQE's run kwargs).
            tol, patience, min_iterations, plateau: FVQE's plateau check
                       (PlateauDetector) on the mean (energy) or best cost.

        Returns:
            OptimizationResult: best sample ever, final population counts,
            final probability vector as final_params, FVQE-like histories.
        """
        n = self.problem.num_qubits
        prob = np.full(n, 0.5)
        detector = PlateauDetector(tol, patience, min_iterations, plateau)
        hist = {"energy_history": [], "best_cost_history": [], "n_circuit_executions_history": []}
        if self.record_counts_history:
            hist["counts_history"] = []
        best_b, best_c = None, np.inf
        for _ in range(max_eval):
            r = self._evaluate(prob, num_shots)
            hist["energy_history"].append(r.cost)
            hist["best_cost_history"].append(r.best_cost)
            hist["n_circuit_executions_history"].append(1)
            if self.record_counts_history:
                hist["counts_history"].append(r.counts)
            if r.best_cost < best_c:
                best_c, best_b = r.best_cost, r.extra["best"]
            b = np.frombuffer(r.extra["best"].encode(), np.uint8) - 48
            w = np.frombuffer(r.extra["worst"].encode(), np.uint8) - 48
            prob = prob * (1 - self.lr) + self.lr * b
            diff = b != w
            prob[diff] = prob[diff] * (1 - self.neg_lr) + self.neg_lr * b[diff]
            mut = np.random.random_sample(n) < self.mut_p
            prob[mut] = prob[mut] * (1 - self.mut_shift) + self.mut_shift * (np.random.random_sample(mut.sum()) < 0.5)
            if detector.update(r):
                break
        final = self._evaluate(prob, num_shots)
        if final.best_cost < best_c:
            best_c, best_b = final.best_cost, final.extra["best"]
        n_iter = len(hist["energy_history"])
        n_samples = num_shots * (n_iter + 1)
        return OptimizationResult(
            final_best_bitstring=best_b,
            final_best_cost=float(self.problem.cost(self.problem.decode(best_b))),
            final_counts=final.counts,
            histories=hist,
            final_params=prob,
            extra={
                "stop_reason": "plateau" if n_iter < max_eval else "max_eval",
                "n_samples": n_samples,
                "n_cost_evals": n_samples,
            },
        )
