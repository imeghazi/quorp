"""
quantum_or_problems/problems/travelling_salesman/random_optima.py

Cache of the optima of the random instances (TSPProblem.load(size, seed)),
computed once by scripts/compute_random_optima.py and stored in
data/random_optima.json: {instance_id: {"tour": [...], "cost": ...,
"source": ...}}. TSPProblem.generate_instance uses an entry as the
instance's known optimum (after checking the tour's cost on the instance
regenerated from its seed), so experiments get c* for free (`optimum: null`)
instead of solving an ILP in every SLURM task.
"""

import json
import os
from functools import lru_cache

PATH = os.path.join(os.path.dirname(__file__), "data", "random_optima.json")


@lru_cache(maxsize=1)
def _table() -> dict:
    if not os.path.exists(PATH):
        return {}
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)


def random_optimum(instance_id: str) -> dict | None:
    """The cached optimum of a random instance ({tour, cost, source}), or None."""
    return _table().get(instance_id)


def save(table: dict) -> None:
    """Write the whole table (sorted by size then seed) and refresh the cache."""
    def key(item):
        n, s = item[0].removeprefix("random_n").split("_seed")
        return int(n), int(s)

    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(table.items(), key=key)), f, indent=1)
        f.write("\n")
    _table.cache_clear()
