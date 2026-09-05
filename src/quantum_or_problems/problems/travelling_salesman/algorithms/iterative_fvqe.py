"""
quantum_or_problems/problems/travelling_salesman/algorithms/iterative_fvqe.py
"""

import numpy as np
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.algorithms.fvqe import FVQE
from quantum_or_lib.core.output import OutputLevel

from quantum_or_problems.problems.travelling_salesman.algorithms.local_search.two_opt import (
    best_improving_2opt_move,
)


class IterativeFVQE:
    """
    Alternates FVQE rounds with a single best-improving 2-opt move.

    Each round's 2-opt move is stored and applied on top of all previous
    moves when decoding, so the tour space explored by FVQE keeps shifting
    around the best solution found so far (accumulated / hill-climbing
    variant).
    """

    def __init__(self, problem, runner, optimizer=None):
        self.problem = problem
        self.fvqe = FVQE(problem, runner, optimizer=optimizer)
        self._moves: list[np.ndarray] = []

    def _decode_with_moves(self, bitstring: str) -> list:
        tour = np.array(self.problem.encoding.decode(bitstring, self.problem.n_cities))
        for move in self._moves:
            tour = tour[move]
        return tour.tolist()

    def decode(self, bitstring: str) -> list:
        """
        Decodes a bitstring using the accumulated moves from the run.
        Usable after run() completes, since problem.decode is restored.
        """
        return self._decode_with_moves(bitstring)

    def run(
        self,
        n_rounds: int,
        p: int = 1,
        max_eval: int = 100,
        num_shots: int = 1024,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        self._moves = []
        original_decode = self.problem.decode
        self.problem.decode = self._decode_with_moves

        best_result = None
        try:
            for round_idx in range(n_rounds):
                result = self.fvqe.run(
                    p=p,
                    max_eval=max_eval,
                    num_shots=num_shots,
                    tol=tol,
                    patience=patience,
                    min_iterations=min_iterations,
                    output_level=output_level,
                )

                if best_result is None or result.best_cost < best_result.best_cost:
                    best_result = result

                tour = self.problem.decode(result.best_bitstring)
                move = best_improving_2opt_move(tour, self.problem.distance_matrix)
                if move is None:
                    break  # no improving 2-opt left, stop early
                self._moves.append(move)
        finally:
            self.problem.decode = original_decode

        return best_result
