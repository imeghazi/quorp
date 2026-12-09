"""
quantum_or_problems/problems/travelling_salesman/algorithms/iterative.py

Iterative framework: alternate rounds of an inner sampling algorithm with a
recentering operation that changes how bitstrings are decoded.

    Iterative(problem, runner, inner="fvqe", recenter="two_opt_best")

- inner:    the algorithm run at each round (registry INNER): "fvqe" (FVQE,
            i.e. IterativeFVQE), "cvar_vqe" (CVaR-VQE, i.e. IVQE), "pbil".
            Its init kwargs are given flat to Iterative (e.g. alpha=0.1 for
            cvar_vqe, lr=0.1 for pbil), its run kwargs to run() (p,
            max_eval, num_shots, tau, tol, patience, min_iterations,
            plateau). It must return an OptimizationResult whose extra holds
            stop_reason and n_samples.
- recenter: the operation between two rounds (registry RECENTER). It turns
            the round's result into one positional permutation (a "move"),
            appended to the moves every later bitstring is decoded with:
            decode(b) = encoding.decode(b)[move_1][move_2]...
            "two_opt_best": best-improving 2-opt on the round's best tour
            (IterativeFVQE's "best_sol"); "two_opt_sample": best average
            2-opt gain over the round's final sample ("sample");
            "two_opt_random": a uniformly random 2-opt move, improving or
            not; "random_permutation": a uniformly random permutation of the
            positions, i.e. the next round restarts around a uniformly random
            tour (both drawn from np.random, seeded per run).

Add an inner algorithm: a class (problem, runner, optimizer=None, **kw) with
run(**kw) -> OptimizationResult, in INNER. Add a recentering: a function
(it, tour, result, ranked) -> (candidate moves, cost evaluations), the moves
being positional permutations in order of preference (empty: no move; one
is enough unless ranked, i.e. tabu), in RECENTER.

Loop detection (§ IFVQE loops between equivalent tours): every move is
designed for one tour, the round's best tour after the move (the "base
tour"). Its canonical hash (rotation and direction normalized) is recorded
per round (extra.round_base_tours); a base tour seen before is a revisit.
Opt-in at run(): tabu=True picks the first candidate move whose base tour is
new (stop "tabu_exhausted" if none), cycle_limit=C stops ("cycle") once a
base tour has been revisited C times.
"""

import hashlib
import time

import numpy as np
from quantum_or_lib.algorithms import CVaRVQE, FVQE, SampledVQE
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.algorithms.classical import PBIL
from quantum_or_problems.problems.travelling_salesman.algorithms.local_search.two_opt import (
    best_improving_2opt_move,
    best_improving_2opt_move_by_avg_gain,
    compute_2opt,
    random_2opt_move,
    reversal_move,
)

INNER = {"fvqe": FVQE, "vqe": SampledVQE, "cvar_vqe": CVaRVQE, "pbil": PBIL}


def _pair_of(move: np.ndarray) -> tuple[int, int]:
    """The 2-opt pair (i, j) of a reversal move (positions i+1..j reversed)."""
    changed = np.flatnonzero(move != np.arange(len(move)))
    return int(changed[0]) - 1, int(changed[-1])


def _ranked_pairs(tours: list[list], d: np.ndarray) -> list[tuple[int, int]]:
    """Improving 2-opt pairs by decreasing mean gain over `tours` (ties: (i, j) order)."""
    n = len(tours[0])
    gains = {}
    for i in range(n - 1):
        for j in range(i + 1, n):
            g = [compute_2opt(t, i, j, n, d) for t in tours]
            if g[0] is not None:
                gains[(i, j)] = sum(g) / len(tours)
    ranked = sorted(gains, key=lambda k: -gains[k])  # stable: (i, j) order on ties
    return [k for k in ranked if gains[k] > 0]


def _moves(n: int, pairs) -> list[np.ndarray]:
    """The reversal moves of 2-opt pairs (i, j)."""
    return [reversal_move(n, i, j) for i, j in pairs]


def _recenter_two_opt_best(it, tour, result, ranked: bool):
    if not ranked:
        move = best_improving_2opt_move(tour, it.problem.distance_matrix)
        return ([] if move is None else [move]), it.pairs_per_tour
    return _moves(len(tour), _ranked_pairs([tour], it.problem.distance_matrix)), it.pairs_per_tour


def _recenter_two_opt_sample(it, tour, result, ranked: bool):
    sample = [it.problem.decode(b) for b in result.final_counts]
    n_pairs = it.pairs_per_tour * len(sample)
    if not ranked:
        move = best_improving_2opt_move_by_avg_gain(sample, it.problem.distance_matrix)
        return ([] if move is None else [move]), n_pairs
    return _moves(len(tour), _ranked_pairs(sample, it.problem.distance_matrix)), n_pairs


def _recenter_two_opt_random(it, tour, result, ranked: bool):
    n = it.problem.n_cities
    first = random_2opt_move(n, np.random)
    if not ranked:
        return [first], 0
    rest = [(i, j) for i in range(n - 1) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
    rest.remove(_pair_of(first))
    order = np.random.permutation(len(rest))
    return [first] + _moves(n, [rest[k] for k in order]), 0


def _recenter_random_permutation(it, tour, result, ranked: bool):
    # A revisit has probability ~1/n!: one candidate, even with tabu.
    return [np.random.permutation(it.problem.n_cities)], 0


# name -> (it, tour, result, ranked) -> (candidate pairs, cost evaluations).
# ranked=False: only the first candidate is needed (no tabu).
RECENTER = {
    "two_opt_best": _recenter_two_opt_best,
    "two_opt_sample": _recenter_two_opt_sample,
    "two_opt_random": _recenter_two_opt_random,
    "random_permutation": _recenter_random_permutation,
}
# IterativeFVQE's round_improvement_base names.
RECENTER_ALIASES = {"best_sol": "two_opt_best", "sample": "two_opt_sample", "random": "two_opt_random"}


def canonical_tour_hash(tour) -> str:
    """Short hash of a tour, equal for all its rotations and both directions."""
    t = list(tour)
    k = t.index(min(t))
    t = t[k:] + t[:k]
    if len(t) > 2 and t[-1] < t[1]:
        t = [t[0]] + t[1:][::-1]
    return hashlib.sha1(",".join(map(str, t)).encode()).hexdigest()[:12]


class Iterative:
    """
    Rounds of an inner algorithm alternated with a recentering move.
    """

    def __init__(
        self,
        problem,
        runner,
        inner: str = "fvqe",
        recenter: str = "two_opt_best",
        optimizer=None,
        **inner_kwargs,
    ):
        """
        Args:
            problem:      TSPProblem (with its encoding).
            runner:       runner, passed to the inner algorithm.
            inner:        name in INNER.
            recenter:     name in RECENTER (or an IterativeFVQE alias).
            optimizer:    optimizer of the inner algorithm (None: its own).
            inner_kwargs: other init kwargs of the inner algorithm.

        Raises:
            ValueError: on an unknown inner or recenter name.
        """
        if inner not in INNER:
            raise ValueError(f"Unknown inner {inner!r}. Available: {list(INNER)}")
        recenter = RECENTER_ALIASES.get(recenter, recenter)
        if recenter not in RECENTER:
            raise ValueError(
                f"Unknown recenter {recenter!r}. Available: {list(RECENTER)} "
                f"(or {list(RECENTER_ALIASES)})"
            )
        self.problem = problem
        self.inner_name, self.recenter_name = inner, recenter
        kwargs = dict(inner_kwargs)
        if optimizer is not None:
            kwargs["optimizer"] = optimizer
        self.inner = INNER[inner](problem, runner, **kwargs)
        self._moves: list[np.ndarray] = []

    @property
    def record_counts_history(self) -> bool:
        """Forwarded to the inner algorithm (see VariationalAlgorithm)."""
        return self.inner.record_counts_history

    @record_counts_history.setter
    def record_counts_history(self, value: bool) -> None:
        self.inner.record_counts_history = value

    @property
    def pairs_per_tour(self) -> int:
        n = self.problem.n_cities
        return n * (n - 1) // 2

    def _set_moves(self, moves: list) -> None:
        """
        Set the moves decoding applies, and problem.tour_map, their
        composition (tour[m1][m2]... = tour[m1[m2[...]]]) used by the
        vectorized decoding (TSPProblem.costs_from_bits).
        """
        self._moves = list(moves)
        composed = np.arange(self.problem.n_cities)
        for move in self._moves:
            composed = composed[move]
        self.problem.tour_map = composed

    def _decode_with_moves(self, bitstring: str) -> list:
        tour = np.array(self.problem.encoding.decode(bitstring, self.problem.n_cities))
        for move in self._moves:
            tour = tour[move]
        return tour.tolist()

    def run(
        self,
        n_rounds: int,
        round_patience: int | None = None,
        max_total_iters: int | None = None,
        tabu: bool | None = None,
        cycle_limit: int | None = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        **inner_run_kwargs,
    ) -> OptimizationResult:
        """
        Run inner rounds, applying one recentering move between rounds.

        Args:
            n_rounds:         maximum number of rounds.
            round_patience:   opt-in. Stop once the overall best cost has not
                              improved for this many consecutive rounds.
            max_total_iters:  opt-in. Cap on inner iterations summed over all
                              rounds (inner_run_kwargs["max_eval"] is the
                              per-round cap); the last round gets what is left.
            tabu:             opt-in. Never recenter on a base tour already
                              used (see the module docstring).
            cycle_limit:      opt-in. Stop once a base tour has been revisited
                              this many times.
            output_level:     console verbosity, forwarded to the inner runs.
            inner_run_kwargs: forwarded to the inner algorithm's run() (p,
                              max_eval, num_shots, tau, tol, patience,
                              min_iterations, plateau, ...).

        Returns:
            The OptimizationResult of the best round, with merged histories
            and extra = {num_rounds_used, round_lengths, round_best_costs,
            round_stop_reasons, round_times, best_round, stop_reason, n_samples_total,
            n_2opt_pairs_tested, n_cost_evals_total, n_2opt_moves,
            best_sampled_cost, inner, recenter, round_cost_evals,
            round_base_tours, n_revisits, first_cycle_round}.
            stop_reason is "no_2opt", "round_patience", "max_total_iters",
            "max_rounds", "cycle" or "tabu_exhausted". round_cost_evals[k]
            is the cumulative cost evaluations at the end of round k (its
            search for the next move excluded); round_times[k] the wall
            time (s) of round k's inner run (round 0 includes one-off costs
            such as numba compilation; read by the cost pilots). After run(), decode() and
            problem.decode apply the moves active at the best round.
        """
        if n_rounds <= 0:
            raise ValueError(f"n_rounds must be positive, got {n_rounds}.")
        if round_patience is not None and round_patience <= 0:
            raise ValueError(f"round_patience must be positive, got {round_patience}.")
        if max_total_iters is not None and max_total_iters <= 0:
            raise ValueError(f"max_total_iters must be positive, got {max_total_iters}.")
        if cycle_limit is not None and cycle_limit <= 0:
            raise ValueError(f"cycle_limit must be positive, got {cycle_limit}.")
        if max_total_iters is not None and "max_eval" not in inner_run_kwargs:
            raise ValueError("max_total_iters needs max_eval (the per-round cap).")

        self._set_moves([])
        self.problem.decode = self._decode_with_moves
        recenter = RECENTER[self.recenter_name]

        merged_histories: dict[str, list] = {}
        round_lengths, round_best_costs, round_stop_reasons, round_times = [], [], [], []
        round_cost_evals, round_base_tours = [], []
        seen: dict[str, int] = {}
        n_revisits, first_cycle_round = 0, None
        n_samples_total = n_2opt_pairs = n_2opt_moves = 0
        best_result, best_round = None, None
        best_moves: list[np.ndarray] = []
        stop_reason = "max_rounds"

        for round_idx in range(n_rounds):
            kwargs = dict(inner_run_kwargs)
            if max_total_iters is not None:
                remaining = max_total_iters - sum(round_lengths)
                if remaining <= 0:
                    stop_reason = "max_total_iters"
                    break
                kwargs["max_eval"] = min(kwargs["max_eval"], remaining)

            start = time.perf_counter()
            result = self.inner.run(output_level=output_level, **kwargs)
            round_times.append(time.perf_counter() - start)

            for key, values in result.histories.items():
                merged_histories.setdefault(key, []).extend(values)
            round_lengths.append(len(result.histories.get("energy_history", [])))
            round_best_costs.append(result.final_best_cost)
            round_stop_reasons.append(result.extra.get("stop_reason"))
            n_samples_total += result.extra.get("n_samples", 0)
            round_cost_evals.append(n_samples_total + n_2opt_pairs)

            if best_result is None or result.final_best_cost < best_result.final_best_cost:
                best_result, best_round = result, round_idx
                best_moves = list(self._moves)  # the moves this round decoded with

            if round_patience is not None and round_idx - best_round >= round_patience:
                stop_reason = "round_patience"
                break
            if round_idx == n_rounds - 1:
                break  # no next round: skip the move search

            tour = self.problem.decode(result.final_best_bitstring)
            candidates, n_pairs = recenter(self, tour, result, bool(tabu))
            n_2opt_pairs += n_pairs
            if not candidates:
                stop_reason = "no_2opt"
                break
            chosen, base = None, None
            for move in candidates:
                h = canonical_tour_hash(np.asarray(tour)[move])
                if not tabu or h not in seen:
                    chosen, base = move, h
                    break
            if chosen is None:
                stop_reason = "tabu_exhausted"
                break

            round_base_tours.append(base)
            if base in seen:
                seen[base] += 1
                n_revisits += 1
                if first_cycle_round is None:
                    first_cycle_round = round_idx
            else:
                seen[base] = 0
            self._set_moves(self._moves + [chosen])
            n_2opt_moves += 1
            if cycle_limit is not None and seen[base] >= cycle_limit:
                stop_reason = "cycle"
                break

        self._set_moves(best_moves)

        best_result.histories = merged_histories
        best_result.extra = {
            "num_rounds_used": len(round_lengths),
            "round_lengths": round_lengths,
            "round_best_costs": round_best_costs,
            "round_stop_reasons": round_stop_reasons,
            "round_times": round_times,
            "best_round": best_round,
            "stop_reason": stop_reason,
            "n_samples_total": n_samples_total,
            "n_2opt_pairs_tested": n_2opt_pairs,
            "n_cost_evals_total": n_samples_total + n_2opt_pairs,
            "n_2opt_moves": n_2opt_moves,
            # Best tour cost seen in any sample of any round (the reported
            # final_best_cost is the best of the best round's final batch).
            "best_sampled_cost": float(
                min(
                    min(merged_histories.get("best_cost_history") or [np.inf]),
                    min(round_best_costs),
                )
            ),
            "inner": self.inner_name,
            "recenter": self.recenter_name,
            "round_cost_evals": round_cost_evals,
            "round_base_tours": round_base_tours,
            "n_revisits": n_revisits,
            "first_cycle_round": first_cycle_round,
        }
        return best_result

    def decode(self, bitstring: str) -> list:
        """Decode with the moves active at the best round (usable after run())."""
        return self._decode_with_moves(bitstring)
