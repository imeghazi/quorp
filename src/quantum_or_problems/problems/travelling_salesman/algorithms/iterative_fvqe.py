"""
quantum_or_problems/problems/travelling_salesman/algorithms/iterative_fvqe.py

IterativeFVQE: FVQE rounds alternated with a single 2-opt move. Kept as its
own class (same name, constructor and run kwargs, hence the same experiment
labels and config_ids as before) on top of the generic Iterative framework
(see iterative.py), which it is with inner="fvqe".
"""

from quantum_or_problems.problems.travelling_salesman.algorithms.iterative import (
    Iterative,
)


class IterativeFVQE(Iterative):
    """
    Alternates FVQE rounds with a single 2-opt move.
    """

    def __init__(self, problem, runner, round_improvement_base, optimizer=None):
        """
        Args:
            problem:                TSPProblem.
            runner:                 runner executing the FVQE circuits.
            round_improvement_base: the move between rounds: "best_sol"
                                    (best-improving 2-opt on the round's best
                                    tour), "sample" (best average gain over
                                    the round's final sample) or "random" (a
                                    random 2-opt move), or any Iterative
                                    recenter name.
            optimizer:              FVQE optimizer (None: FVQE's default).
        """
        super().__init__(
            problem, runner, inner="fvqe", recenter=round_improvement_base, optimizer=optimizer
        )
        self.round_improvement_base = round_improvement_base

    @property
    def fvqe(self):
        """The inner FVQE instance."""
        return self.inner
