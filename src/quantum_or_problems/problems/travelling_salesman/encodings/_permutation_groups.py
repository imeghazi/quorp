"""
tsp_problem/encodings/_permutation_groups.py

Permutation-group machinery shared by the group encodings:

    make_col_group(n)   the column group G <= Sym(n): hyperoctahedral group of
                        order 2^m m! on the first 2m points (m = n // 2),
                        the last point fixed when n is odd.
    coset_unrank(G, k)  canonical representative of the k-th coset of G in
                        Sym(n), computed level by level (polynomial in n, no
                        transversal enumerated or stored).

Permutations are lists in array form: p[i] is the image of i.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from quantum_or_problems._optional import require

if TYPE_CHECKING:
    from sympy.combinatorics import Permutation, PermutationGroup


def combinatorics():
    """sympy.combinatorics, loaded on first use (extra: tsp)."""
    return require("sympy.combinatorics", "tsp", feature="group encodings")


# ---------------------------------------------------------------------------
# Column group
# ---------------------------------------------------------------------------


def make_col_generators(n: int) -> list[Permutation]:
    """Symmetry generators of a column of size n, in natural order:
    p0 = (1 2), then 4-block reversals starting at odd 1-indexed starts."""
    Permutation = combinatorics().Permutation
    gens = []

    # p0 = (1 2)
    p = list(range(n))
    p[0], p[1] = 1, 0
    gens.append(Permutation(p))

    for start in range(1, n - 2, 2):
        q = list(range(n))
        lo = start - 1
        for k in range(4):
            q[lo + k] = lo + 3 - k
        gens.append(Permutation(q))

    return gens


def interleave_order(gens: list[Permutation]) -> list[Permutation]:
    """Reorder [p0, ..., pmax] as pmax, p0, pmax-1, p1, ..."""
    m = len(gens)
    ordered = []
    i, j = 0, m - 1
    take_max = True
    while len(ordered) < m:
        if take_max and j >= 0:
            ordered.append(gens[j])
            j -= 1
        elif i < m:
            ordered.append(gens[i])
            i += 1
        take_max = not take_max
    return ordered


def make_col_group(n: int) -> PermutationGroup:
    """Column group for size n, generators in the validated interleave order."""
    return combinatorics().PermutationGroup(interleave_order(make_col_generators(n)))


def group_chain(G: PermutationGroup) -> list[int]:
    """
    Division chain of |G| along its stabilizer chain, as used by
    ranking.generate_ranking_format: descending, ending at 1.

    G.coset_unrank(r) reads r in mixed radix over the basic orbits of G
    (level 0 least significant), so the chain is the cumulative product of
    the basic orbit sizes: for the column group, (n, n(n-2), ...) without
    the last term (|G|), then 1.
    """
    chain, acc = [], 1
    for orbit in G.basic_orbits[:-1]:
        acc *= len(orbit)
        chain.append(acc)
    return sorted(chain + [1], reverse=True)


def coset_chain(n: int, G: PermutationGroup) -> tuple[list[int], int]:
    """
    (division chain, index |Sym(n) : G|) of the coset coordinate of the
    column group, for ranking.generate_ranking_format_cosets.

    The index is the odd double factorial n!! (odd n) or (n-1)!! (even n),
    i.e. the radices 3, 5, ..., up to the largest odd number <= n.
    """
    n_cosets = math.factorial(n) // G.order()
    radices = list(range(3, n + 1, 2))  # 3, 5, ..., largest odd <= n
    if math.prod(radices) != n_cosets:
        raise ValueError(
            f"Coset chain {radices} does not match |Sym({n}) : G| = {n_cosets}."
        )
    chain, acc = [], 1
    for r in reversed(radices[1:]):  # (n-1), (n-1)(n-3), ... as in the paper
        acc *= r
        chain.append(acc)
    return sorted(chain + [1], reverse=True), n_cosets


# ---------------------------------------------------------------------------
# Canonical coset representatives
# ---------------------------------------------------------------------------


def coset_unrank(G: PermutationGroup, k: int, n: int | None = None) -> list[int]:
    """
    Canonical representative of the k-th coset {gamma o sigma : gamma in G}
    of G in Sym(n) (k ZERO-BASED), i.e. min{gamma o sigma : gamma in G} with
    permutations seen as functions.

    Level by level, the points not fixed yet are partitioned into orbits of
    the current stabilizer G_i; the orbit (branch) containing k is chosen,
    its minimum m is fixed (sigma[level] = m), and G descends to G_i,m.
    Branch sizes are |H_m| / |G_m| where H is the symmetric group on the
    unfixed points.

    Equivalent to the formulation with an explicit H = Sym(n) and
    transporters tau (sigma <- tau o sigma): H at every level is the
    symmetric group on the unfixed points, so its orbit is the unfixed set
    and |H_m| = (#unfixed - 1)!; the transporter only relabels x, on which
    the branches do not depend, and sigma[level] always ends up equal to m.
    Using these closed forms avoids building stabilizer chains of symmetric
    groups, and orbit-stabilizer (|G_m| = |G| / |orbit(m)|) gives the branch
    sizes without building the stabilizers of unselected branches (same
    output, verified against the explicit version).

    Args:
        G: subgroup of Sym(n).
        k: coset index in [0, |Sym(n) : G| - 1].
        n: degree (default: G.degree).

    Returns:
        The representative sigma in array form.

    Raises:
        ValueError: if k is out of range.
    """
    n = G.degree if n is None else n
    n_cosets = math.factorial(n) // G.order()
    if not 0 <= k < n_cosets:
        raise ValueError(f"Index must be in [0, {n_cosets - 1}]")

    k += 1  # the branch walk counts from 1
    g_order = G.order()
    unfixed = set(range(n))
    sigma = []
    for _ in range(n):
        h_stabilizer_order = math.factorial(len(unfixed) - 1)

        # Partition the unfixed points into G-orbits, labelled by their
        # minimum; |G_m| = |G| / |orbit| (orbit-stabilizer), so only the
        # selected branch's stabilizer is ever built.
        branches = []
        unseen = set(unfixed)
        while unseen:
            orbit = set(G.orbit(min(unseen)))
            g_m_order = g_order // len(orbit)
            branches.append((min(orbit), g_m_order, h_stabilizer_order // g_m_order))
            unseen -= orbit
        branches.sort(key=lambda branch: branch[0])

        for m, g_m_order, count in branches:
            if k > count:
                k -= count
            else:
                break
        else:
            raise RuntimeError("Invalid branch count")

        sigma.append(m)
        unfixed.discard(m)
        G, g_order = G.stabilizer(m), g_m_order

    return sigma
