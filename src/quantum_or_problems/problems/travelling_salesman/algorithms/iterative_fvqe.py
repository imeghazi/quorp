"""
quantum_or_problems/problems/travelling_salesman/algorithms/iterative_fvqe.py
"""

import numpy as np
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.algorithms.fvqe import FVQE
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.algorithms.local_search.two_opt import (
    best_improving_2opt_move,
    best_improving_2opt_move_by_avg_gain,
)


class IterativeFVQE:
    """
    Alternates FVQE rounds with a single best-improving 2-opt move.
    """

    def __init__(self, problem, runner, round_improvement_base, optimizer=None):
        self.problem = problem
        self.fvqe = FVQE(problem, runner, optimizer=optimizer)
        self._moves: list[np.ndarray] = []
        self.round_improvement_base = round_improvement_base

    @property
    def record_counts_history(self) -> bool:
        """Forwarded to the inner FVQE (see VariationalAlgorithm)."""
        return self.fvqe.record_counts_history

    @record_counts_history.setter
    def record_counts_history(self, value: bool) -> None:
        self.fvqe.record_counts_history = value

    def _decode_with_moves(self, bitstring: str) -> list:
        tour = np.array(self.problem.encoding.decode(bitstring, self.problem.n_cities))
        for move in self._moves:
            tour = tour[move]
        return tour.tolist()

    def run(
        self,
        n_rounds: int,
        p: int = 1,
        max_eval: int = 100,
        num_shots: int = 1024,
        tau: int | None = None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        plateau: str = "energy",
        round_patience: int | None = None,
        max_total_iters: int | None = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Run FVQE rounds, applying one improving 2-opt move between rounds.

        Args:
            n_rounds:        maximum number of rounds.
            p, num_shots, tau: forwarded to FVQE.run (tau None: the
                             problem's filter order).
            max_eval:        maximum FVQE iterations per round.
            tol, patience, min_iterations, plateau: per-round plateau check,
                             forwarded to FVQE.run.
            round_patience:  opt-in. Stop once the overall best cost has not
                             improved for this many consecutive rounds.
                             None (default) disables it.
            max_total_iters: opt-in. Cap on FVQE iterations summed over all
                             rounds; the last round gets what is left.
                             None (default) disables it.
            output_level:    console verbosity.

        Returns:
            The OptimizationResult of the best round, with merged histories
            and extra = {num_rounds_used, round_lengths, round_best_costs,
            round_stop_reasons, best_round, stop_reason, n_samples_total,
            n_2opt_pairs_tested, n_cost_evals_total, n_2opt_moves,
            best_sampled_cost}. n_samples_total counts every shot (each one
            cost evaluation); n_2opt_pairs_tested counts every (i, j) pair a
            2-opt search examined (one evaluation each); n_cost_evals_total is
            their sum. stop_reason is
            "no_2opt", "round_patience", "max_total_iters" or "max_rounds";
            round_stop_reasons holds each round's FVQE stop_reason
            ("plateau" or "max_eval"). After run(), decode() and
            problem.decode apply the 2-opt moves active at the best round.
        """
        if n_rounds <= 0:
            raise ValueError(f"n_rounds must be positive, got {n_rounds}.")
        if round_patience is not None and round_patience <= 0:
            raise ValueError(f"round_patience must be positive, got {round_patience}.")
        if max_total_iters is not None and max_total_iters <= 0:
            raise ValueError(f"max_total_iters must be positive, got {max_total_iters}.")

        self._moves = []
        self.problem.decode = self._decode_with_moves

        merged_histories: dict[str, list] = {}
        round_lengths = []
        round_best_costs = []
        round_stop_reasons = []
        n_samples_total = 0
        n_2opt_pairs = 0
        n_2opt_moves = 0
        n = self.problem.n_cities
        pairs_per_tour = n * (n - 1) // 2
        best_result = None
        best_round = None
        best_moves: list[np.ndarray] = []
        stop_reason = "max_rounds"

        for round_idx in range(n_rounds):
            round_max_eval = max_eval
            if max_total_iters is not None:
                remaining = max_total_iters - sum(round_lengths)
                if remaining <= 0:
                    stop_reason = "max_total_iters"
                    break
                round_max_eval = min(max_eval, remaining)

            result = self.fvqe.run(
                p=p,
                max_eval=round_max_eval,
                num_shots=num_shots,
                tau=tau,
                tol=tol,
                patience=patience,
                min_iterations=min_iterations,
                plateau=plateau,
                output_level=output_level,
            )

            for key, values in result.histories.items():
                merged_histories.setdefault(key, []).extend(values)

            round_lengths.append(len(result.histories.get("energy_history", [])))
            round_best_costs.append(result.final_best_cost)
            round_stop_reasons.append(result.extra.get("stop_reason"))
            n_samples_total += result.extra.get("n_samples", 0)

            if (
                best_result is None
                or result.final_best_cost < best_result.final_best_cost
            ):
                best_result = result
                best_round = round_idx
                # The moves this round's bitstrings were decoded with.
                best_moves = list(self._moves)

            if (
                round_patience is not None
                and round_idx - best_round >= round_patience
            ):
                stop_reason = "round_patience"
                break
            if round_idx == n_rounds - 1:
                break  # no next round: skip the 2-opt search

            if self.round_improvement_base == "best_sol":
                tour = self.problem.decode(result.final_best_bitstring)
                move = best_improving_2opt_move(tour, self.problem.distance_matrix)
                n_2opt_pairs += pairs_per_tour
            elif self.round_improvement_base == "sample":
                sample = [
                    self.problem.decode(list(result.final_counts.keys())[i])
                    for i in range(len(result.final_counts))
                ]
                move = best_improving_2opt_move_by_avg_gain(
                    sample,
                    self.problem.distance_matrix,
                )
                n_2opt_pairs += pairs_per_tour * len(sample)
            else:
                raise ValueError('Wrong options, try with "sample" or "best_sol"')
            if move is None:
                stop_reason = "no_2opt"
                break  # no improving 2-opt left, stop early
            self._moves.append(move)
            n_2opt_moves += 1

        # Decode the best round's bitstrings with the moves active at that round.
        self._moves = best_moves

        best_result.histories = merged_histories
        best_result.extra = {
            "num_rounds_used": len(round_lengths),
            "round_lengths": round_lengths,
            "round_best_costs": round_best_costs,
            "round_stop_reasons": round_stop_reasons,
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
        }

        return best_result

    def decode(self, bitstring: str) -> list:
        """
        Decodes a bitstring using the accumulated moves from the run.
        Usable after run() completes, since problem.decode is restored.
        """
        return self._decode_with_moves(bitstring)
