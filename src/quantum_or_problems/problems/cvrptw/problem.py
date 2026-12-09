"""
quantum_or_problems/problems/cvrptw/problem.py

Capacitated Vehicle Routing Problem with Time Windows (CVRP-TW), encoded as a
quantum oracle for Grover search / Quantum Minimum Finding (Durr-Hoyer).

Instance
    Node 0 is the depot, nodes 1..n the customers. Every customer i has a
    demand d_i and a time window [a_i, b_i]; vehicles have a capacity Q and
    there are as many vehicles as needed, all leaving the depot at time 0.
    Travel times and costs are non-negative integer matrices of size n+1
    (cost defaults to the travel time). Arriving before a_i means waiting
    until a_i; arriving after b_i is infeasible. Service times are zero and
    the depot has no due date.

Encoding (decision qubits)
    The customers are visited in a sequence x_0, ..., x_{n-1}: register x_t
    (b = ceil(log2 n) qubits, LSB first) holds customer x_t + 1. Flag f_t
    (t >= 1, one qubit) means the vehicle goes back to the depot before
    visiting x_t, i.e. a new route starts at position t. Hence
        n*b + (n-1) decision qubits,
    e.g. "x = (1, 0, 2), f = (0, 1)" is the routes 0-2-1-0 and 0-3-0.

Oracle (flips the last qubit iff the state is a feasible solution of cost
strictly below the threshold)
    1. range       x_t < n                          (when 2^b > n)
    2. all-diff    x_t pairwise distinct
    3. capacity    C_t = d(x_t) + (f_t ? 0 : C_{t-1}),            C_t <= Q
    4. windows     R_t = f_t ? T(0, x_t) : A_{t-1} + T(x_{t-1}, x_t)
                   A_t = max(a(x_t), R_t),                        A_t <= b(x_t)
    5. cost        sum of the legs (with depot returns) < threshold
    Every value is computed into its own register by reversible arithmetic
    (table lookups, Cuccaro adders, comparators); the flags are ANDed into
    the output qubit, then the whole computation is undone (inverse
    circuit), so every work qubit is back to |0⟩.

    Register widths are chosen so that no addition overflows on a feasible
    path; on other paths a wrong intermediate value does not matter, the
    range / all-diff flags already reject them and the inverse restores
    every qubit anyway.

Multi-controlled X gates are left to the runners (no ancilla needed).
"""

import itertools
import math
import os

import numpy as np

from quantum_or_lib.arithmetic.adders import apply_add, apply_cadd
from quantum_or_lib.arithmetic.comparators import apply_leq
from quantum_or_lib.constraints.alldiff import apply_all_diff
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.ilp import ILPMixin
from quantum_or_lib.core.mixins.qmf import QMFMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.primitives.encodings import encode, mark_basis_state, unmark_basis_state

from quantum_or_problems._optional import require


def _bits(value: int) -> int:
    """Qubits needed to hold the non-negative integer value (at least 1)."""
    return max(1, int(value).bit_length())


class CVRPTWProblem(QuantumOptimizationProblem, QMFMixin, ILPMixin):
    """
    CVRP-TW instance with its Grover oracle.

    A solution (decode) is a tuple of routes, each a tuple of 1-indexed
    customers, e.g. ((2, 1), (3,)) for 0-2-1-0 and 0-3-0.
    """

    def __init__(
        self,
        travel_time,
        demands,
        time_windows,
        capacity: int,
        cost_matrix=None,
        coordinates=None,
        instance_id: str | None = None,
    ):
        """
        Args:
            travel_time:  (n+1)x(n+1) non-negative integer matrix, node 0 = depot.
            demands:      n non-negative integer demands (customers 1..n).
            time_windows: n pairs (a_i, b_i) of non-negative integers, a_i <= b_i.
            capacity:     vehicle capacity Q (non-negative integer).
            cost_matrix:  (n+1)x(n+1) non-negative integer matrix to minimise.
                          Default: travel_time.
            coordinates:  optional (n+1)x2 node positions, for draw_solution.
            instance_id:  identifier of the instance (default: random).

        Raises:
            ValueError: on inconsistent sizes, negative or non-integer values,
                        or a window with a_i > b_i.
        """
        travel_time = self._int_matrix(travel_time, "travel_time")
        n = travel_time.shape[0] - 1
        if n < 1:
            raise ValueError("At least one customer is needed.")
        cost_matrix = travel_time if cost_matrix is None else self._int_matrix(cost_matrix, "cost_matrix")
        if cost_matrix.shape != travel_time.shape:
            raise ValueError("cost_matrix and travel_time must have the same shape.")
        demands = [int(d) for d in demands]
        windows = [(int(a), int(b)) for a, b in time_windows]
        if len(demands) != n or len(windows) != n:
            raise ValueError(f"{n} customers: expected {n} demands and {n} time windows.")
        if min(demands) < 0 or capacity < 0:
            raise ValueError("Demands and capacity must be non-negative.")
        for a, b in windows:
            if not 0 <= a <= b:
                raise ValueError(f"Invalid time window ({a}, {b}).")

        super().__init__(name="CVRPTW", instance_id=instance_id)
        self.n_customers = n
        self.travel_time = travel_time
        self.cost_matrix = cost_matrix
        self.demands = demands
        self.time_windows = windows
        self.capacity = int(capacity)
        self.coordinates = None if coordinates is None else np.asarray(coordinates, dtype=float)

        # Register widths
        self._b = max(1, math.ceil(math.log2(n)))  # qubits per position
        self._w_load = _bits(max(sum(demands), self.capacity))
        t_max = int(travel_time.max())
        a_max = max(a for a, _ in windows)
        b_max = max(b for _, b in windows)
        # A_t <= a_max + (t+1) * t_max on a valid sequence
        self._w_time = _bits(max(a_max + n * t_max, b_max))
        c = cost_matrix
        leg_max = max(
            [int(c[i, j]) for i in range(1, n + 1) for j in range(1, n + 1)]
            + [int(c[i, 0] + c[0, j]) for i in range(1, n + 1) for j in range(1, n + 1)]
        )
        self.max_cost = int(c[0, 1:].max()) + (n - 1) * leg_max + int(c[1:, 0].max())
        self._w_cost = _bits(self.max_cost)
        self._layout = self._register_layout()

    @staticmethod
    def _int_matrix(m, name):
        m = np.asarray(m)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError(f"{name} must be a square matrix.")
        if not np.all(np.equal(np.mod(m, 1), 0)) or (m < 0).any():
            raise ValueError(f"{name} must hold non-negative integers.")
        return m.astype(int)

    # ------------------------------------------------------------------
    # Instances
    # ------------------------------------------------------------------

    @classmethod
    def random(
        cls,
        n_customers: int,
        seed: int = 0,
        max_coord: int = 4,
        demands=None,
        time_windows=None,
        capacity: int | None = None,
    ) -> "CVRPTWProblem":
        """
        Random instance: integer coordinates in [0, max_coord]^2 (depot first),
        travel time = cost = Euclidean distance rounded up.

        Unless given: demands in [1, 3], capacity = max(max demand, half the
        total demand), windows [a, a + slack] wide enough for a direct trip
        from the depot.

        Args:
            n_customers: number of customers.
            seed:        seed of numpy's generator.
            max_coord:   coordinates range.
            demands, time_windows, capacity: fixed values instead of random ones.
        """
        rng = np.random.default_rng(seed)
        coords = rng.integers(0, max_coord + 1, size=(n_customers + 1, 2))
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.ceil(np.sqrt((diff**2).sum(-1)) - 1e-9).astype(int)
        if demands is None:
            demands = rng.integers(1, 4, size=n_customers).tolist()
        if capacity is None:
            capacity = max(max(demands), math.ceil(sum(demands) / 2))
        if time_windows is None:
            horizon = int(dist.max()) * 2
            time_windows = []
            for i in range(1, n_customers + 1):
                a = int(rng.integers(0, horizon + 1))
                b = max(a, int(dist[0, i])) + int(rng.integers(0, horizon + 1))
                time_windows.append((a, b))
        return cls(
            travel_time=dist,
            demands=demands,
            time_windows=time_windows,
            capacity=capacity,
            coordinates=coords,
            instance_id=f"cvrptw{n_customers}_s{seed}",
        )

    # ------------------------------------------------------------------
    # Qubit layout
    # ------------------------------------------------------------------

    def _register_layout(self) -> dict:
        """Qubit indices of every register (decision qubits first, output last)."""
        n, b = self.n_customers, self._b
        wl, wt, wc = self._w_load, self._w_time, self._w_cost
        offset = 0

        def take(size):
            nonlocal offset
            reg = list(range(offset, offset + size))
            offset += size
            return reg

        reg = {}
        reg["x"] = [take(b) for _ in range(n)]
        reg["f"] = [None] + [take(1)[0] for _ in range(n - 1)]
        reg["valid"] = take(n) if 2**b > n else []
        n_pairs = n * (n - 1) // 2
        reg["neq"] = take(n_pairs)
        reg["alldiff"] = take(1)[0] if n > 1 else None
        reg["carry"] = take(1)
        reg["ovf"] = take(1)[0]
        reg["K"] = take(wl)  # capacity constant
        reg["C"] = [take(wl) for _ in range(n)]  # load after position t
        reg["cap"] = take(n)
        reg["E"] = take(wt)  # window bound scratch
        reg["R"] = [take(wt) for _ in range(n)]  # arrival before waiting
        reg["g"] = take(n)  # a(x_t) <= R_t
        reg["A"] = [take(wt) for _ in range(n)]  # service start
        reg["tw"] = take(n)
        reg["S"] = take(wc)  # total cost
        reg["leg"] = take(wc)
        reg["Kc"] = take(wc)  # threshold - 1
        reg["cost_ok"] = take(1)[0]
        reg["out"] = take(1)[0]  # phase qubit: must be the last one
        reg["total"] = offset
        return reg

    @property
    def num_decision_qubits(self) -> int:
        return self.n_customers * self._b + self.n_customers - 1

    @property
    def num_decision_variables(self) -> int:
        return self.n_customers

    @property
    def num_qubits(self) -> int:
        return self._layout["total"]

    def get_ancillas(self) -> list:
        # Hint only: runners apply MCX natively or find idle qubits themselves.
        return []

    # ------------------------------------------------------------------
    # Oracle
    # ------------------------------------------------------------------

    @staticmethod
    def _lookup(qc: QCircuit, table: dict, index_regs: list, out: list, ctrl=None):
        """
        out ^= table[index values] (table lookup), optionally controlled.

        Args:
            table:      {(i_0, i_1, ...): value} over the index registers.
            index_regs: one register (LSB first) per key component.
            out:        output register.
            ctrl:       optional control qubit (lookup only if |1⟩).
        """
        controls = [q for r in index_regs for q in r] + ([ctrl] if ctrl is not None else [])
        for key, value in table.items():
            if value == 0:
                continue
            if value >= 2 ** len(out):
                raise ValueError(f"Value {value} does not fit in {len(out)} qubits.")
            for k, r in zip(key, index_regs):
                mark_basis_state(qc, k, r)
            for bit in range(len(out)):
                if (value >> bit) & 1:
                    qc.mcx(controls, out[bit])
            for k, r in zip(key, index_regs):
                unmark_basis_state(qc, k, r)

    def _compute(self, threshold) -> tuple[QCircuit, list]:
        """
        Circuit computing every constraint flag, and the list of flag qubits.

        Args:
            threshold: cost bound (exclusive), or None for no cost constraint.
        """
        n = self.n_customers
        reg = self._layout
        x, f = reg["x"], reg["f"]
        carry, ovf = reg["carry"], reg["ovf"]
        tt, cm = self.travel_time, self.cost_matrix
        customers = range(n)
        lookup = self._lookup
        qc = QCircuit(self.num_qubits, name="CVRPTW-constraints")
        flags = []

        def not_f(t, body):
            """Run body controlled on f_t == 0."""
            qc.x(f[t])
            body()
            qc.x(f[t])

        # 1. Range: valid_t = (x_t < n)
        for t, q in enumerate(reg["valid"]):
            qc.x(q)
            for v in range(n, 2**self._b):
                mark_basis_state(qc, v, x[t])
                qc.mcx(x[t], q)
                unmark_basis_state(qc, v, x[t])
            flags.append(q)

        # 2. All different
        if n > 1:
            apply_all_diff(
                qc, [q for r in x for q in r], n, self._b, reg["neq"], None, reg["alldiff"]
            )
            flags.append(reg["alldiff"])

        # 3. Capacity: C_t = d(x_t) + (f_t ? 0 : C_{t-1}) <= Q
        demand = {(i,): self.demands[i] for i in customers}
        encode(qc, self.capacity, reg["K"])
        for t in range(n):
            lookup(qc, demand, [x[t]], reg["C"][t])
            if t > 0:
                not_f(t, lambda: apply_cadd(qc, f[t], carry, reg["C"][t - 1], reg["C"][t] + [ovf]))
            apply_leq(qc, carry, reg["C"][t], reg["K"], reg["cap"][t])
            flags.append(reg["cap"][t])

        # 4. Time windows
        from_depot = {(j,): int(tt[0, j + 1]) for j in customers}
        between = {(i, j): int(tt[i + 1, j + 1]) for i in customers for j in customers}
        opening = {(i,): self.time_windows[i][0] for i in customers}
        closing = {(i,): self.time_windows[i][1] for i in customers}
        E = reg["E"]
        for t in range(n):
            R, A, g = reg["R"][t], reg["A"][t], reg["g"][t]
            # R_t: arrival time at x_t
            if t == 0:
                lookup(qc, from_depot, [x[0]], R)
            else:
                lookup(qc, from_depot, [x[t]], R, ctrl=f[t])
                not_f(t, lambda: lookup(qc, between, [x[t - 1], x[t]], R, ctrl=f[t]))
                not_f(t, lambda: apply_cadd(qc, f[t], carry, reg["A"][t - 1], R + [ovf]))
            # A_t = max(a(x_t), R_t)
            lookup(qc, opening, [x[t]], E)
            apply_leq(qc, carry, E, R, g)
            for i in range(self._w_time):
                qc.ccx(g, R[i], A[i])
            qc.x(g)
            for i in range(self._w_time):
                qc.ccx(g, E[i], A[i])
            qc.x(g)
            lookup(qc, opening, [x[t]], E)
            # A_t <= b(x_t)
            lookup(qc, closing, [x[t]], E)
            apply_leq(qc, carry, A, E, reg["tw"][t])
            lookup(qc, closing, [x[t]], E)
            flags.append(reg["tw"][t])

        # 5. Cost < threshold
        if threshold is not None:
            S, leg = reg["S"], reg["leg"]

            def add_leg(load):
                load()
                apply_add(qc, carry, leg, S + [ovf])
                load()  # lookups are their own inverse

            add_leg(lambda: lookup(qc, {(j,): int(cm[0, j + 1]) for j in customers}, [x[0]], leg))
            direct = {(i, j): int(cm[i + 1, j + 1]) for i in customers for j in customers}
            via_depot = {
                (i, j): int(cm[i + 1, 0] + cm[0, j + 1]) for i in customers for j in customers
            }
            for t in range(1, n):

                def load(t=t):
                    lookup(qc, via_depot, [x[t - 1], x[t]], leg, ctrl=f[t])
                    not_f(t, lambda: lookup(qc, direct, [x[t - 1], x[t]], leg, ctrl=f[t]))

                add_leg(load)
            add_leg(lambda: lookup(qc, {(i,): int(cm[i + 1, 0]) for i in customers}, [x[n - 1]], leg))

            limit = math.ceil(threshold) - 1  # integer costs: cost < thr <=> cost <= limit
            if limit >= 0:
                encode(qc, min(limit, 2**self._w_cost - 1), reg["Kc"])
                apply_leq(qc, carry, S, reg["Kc"], reg["cost_ok"])
            flags.append(reg["cost_ok"])  # stays 0 if limit < 0: nothing is marked

        return qc, flags

    def get_grover_oracle(self, threshold=None) -> QCircuit:
        """
        Oracle flipping the last qubit iff the decision qubits encode a
        feasible solution of cost strictly below threshold.

        Args:
            threshold: exclusive cost bound; None marks every feasible solution.

        Returns:
            QCircuit on num_qubits qubits; every work qubit is restored to |0⟩.
        """
        compute, flags = self._compute(threshold)
        qubits = list(range(self.num_qubits))
        qc = QCircuit(self.num_qubits, name=f"OracleCVRPTW_t{threshold}")
        qc.append(compute, qubits)
        qc.mcx(flags, self._layout["out"])
        qc.append(compute.inverse(), qubits)
        return qc

    # ------------------------------------------------------------------
    # Classical side
    # ------------------------------------------------------------------

    def decode(self, bitstring: str) -> tuple:
        """
        Routes encoded by the decision bits (bitstring[q] = qubit q).

        Returns:
            Tuple of routes, each a tuple of 1-indexed customers. An index out
            of range decodes to a customer > n (rejected by is_feasible).
        """
        n, b = self.n_customers, self._b
        seq = [sum(int(bitstring[t * b + k]) << k for k in range(b)) + 1 for t in range(n)]
        new_route = [False] + [bitstring[n * b + t - 1] == "1" for t in range(1, n)]
        routes, current = [], []
        for customer, new in zip(seq, new_route):
            if new:
                routes.append(tuple(current))
                current = []
            current.append(customer)
        routes.append(tuple(current))
        return tuple(routes)

    def encode_solution(self, routes) -> str:
        """Bitstring of the decision qubits for a tuple of routes (inverse of decode)."""
        n, b = self.n_customers, self._b
        seq = [c for r in routes for c in r]
        flags = [i > 0 and k == 0 for i, r in enumerate(routes) for k in range(len(r))]
        bits = "".join("".join(str(((c - 1) >> k) & 1) for k in range(b)) for c in seq)
        return bits + "".join("1" if fl else "0" for fl in flags[1:])

    def _valid_routes(self, routes) -> bool:
        seq = [c for r in routes for c in r]
        return sorted(seq) == list(range(1, self.n_customers + 1)) and all(routes)

    def cost(self, solution) -> float:
        """Total cost of the routes (inf if they do not visit each customer once)."""
        if not self._valid_routes(solution):
            return float("inf")
        c = self.cost_matrix
        total = 0
        for route in solution:
            path = (0, *route, 0)
            total += sum(int(c[u, v]) for u, v in zip(path, path[1:]))
        return float(total)

    def route_violations(self, routes) -> list[str]:
        """Capacity and time-window violations of valid routes (empty if feasible)."""
        problems = []
        for route in routes:
            load = sum(self.demands[c - 1] for c in route)
            if load > self.capacity:
                problems.append(f"route {route}: load {load} > {self.capacity}")
            time, prev = 0, 0
            for c in route:
                a, b = self.time_windows[c - 1]
                time = max(a, time + int(self.travel_time[prev, c]))
                if time > b:
                    problems.append(f"customer {c}: arrival {time} > {b}")
                prev = c
        return problems

    def is_feasible(self, bitstring: str, threshold=None) -> bool:
        """Every customer once, capacity and windows respected, cost < threshold."""
        routes = self.decode(bitstring)
        if not self._valid_routes(routes) or self.route_violations(routes):
            return False
        return threshold is None or self.cost(routes) < threshold

    def format_solution(self, solution) -> str:
        if isinstance(solution, str):
            solution = self.decode(solution)
        text = " | ".join("-".join(map(str, (0, *r, 0))) for r in solution)
        return text if self._valid_routes(solution) and not self.route_violations(solution) else f"{text}  (infeasible)"

    def solve_exactly(self) -> dict:
        """
        Optimum by enumeration of every sequence and route split
        (n! * 2^(n-1) candidates: small instances only).

        Returns:
            {"solution": routes, "cost": cost, "bitstring": decision bits};
            solution None and cost inf if no solution is feasible.
        """
        n = self.n_customers
        best, best_cost = None, float("inf")
        for perm in itertools.permutations(range(1, n + 1)):
            for cuts in itertools.product((False, True), repeat=n - 1):
                routes, current = [], [perm[0]]
                for c, cut in zip(perm[1:], cuts):
                    if cut:
                        routes.append(tuple(current))
                        current = []
                    current.append(c)
                routes.append(tuple(current))
                routes = tuple(routes)
                if self.route_violations(routes):
                    continue
                cost = self.cost(routes)
                if cost < best_cost:
                    best, best_cost = routes, cost
        return {
            "solution": best,
            "cost": best_cost,
            "bitstring": None if best is None else self.encode_solution(best),
        }

    # ------------------------------------------------------------------
    # ILPMixin: an independent formulation, to cross-check solve_exactly
    # ------------------------------------------------------------------

    def get_ilp_model(self):
        """
        Two-index arc formulation (written from the instance, not from the
        qubit encoding nor route_violations):

            min  sum c_ij x_ij
            s.t. sum_i x_ij = 1, sum_j x_ij = 1      every customer j / i
                 sum_j x_0j = sum_i x_i0              (any number of vehicles)
                 p_j >= p_i + 1 - n (1 - x_ij)        MTZ order: no subtour
                 q_j >= q_i + d_j - Q (1 - x_ij),     d_j <= q_j <= Q   (load)
                 s_j >= s_i + T_ij - M_ij (1 - x_ij), a_j <= s_j <= b_j (time)
                 s_j >= T_0j x_0j                     (vehicles leave at 0)

        for customers i != j. s_j is the start of service; waiting is
        allowed, so a feasible s exists iff the earliest schedule
        max(a_j, arrival) meets every b_j, the rule of the oracle.
        """
        pyo = require("pyomo.environ", "ilp", feature="CVRPTWProblem.get_ilp_model")
        n, T, c = self.n_customers, self.travel_time, self.cost_matrix
        Q, d, tw = self.capacity, self.demands, self.time_windows
        nodes = range(n + 1)
        cust = range(1, n + 1)
        arcs = [(i, j) for i in nodes for j in nodes if i != j]
        pairs = [(i, j) for i in cust for j in cust if i != j]

        m = pyo.ConcreteModel("CVRPTW")
        m.x = pyo.Var(arcs, domain=pyo.Binary)
        m.p = pyo.Var(cust, bounds=(1, n))
        m.q = pyo.Var(cust, bounds=lambda _, i: (d[i - 1], Q))
        m.s = pyo.Var(cust, bounds=lambda _, i: tw[i - 1])
        m.objective = pyo.Objective(expr=sum(int(c[i, j]) * m.x[i, j] for i, j in arcs), sense=pyo.minimize)
        m.cons = pyo.ConstraintList()
        for j in cust:
            m.cons.add(sum(m.x[i, j] for i in nodes if i != j) == 1)
            m.cons.add(sum(m.x[j, k] for k in nodes if k != j) == 1)
            m.cons.add(m.s[j] >= int(T[0, j]) * m.x[0, j])
        m.cons.add(sum(m.x[0, j] for j in cust) == sum(m.x[i, 0] for i in cust))
        for i, j in pairs:
            m.cons.add(m.p[j] >= m.p[i] + 1 - n * (1 - m.x[i, j]))
            m.cons.add(m.q[j] >= m.q[i] + d[j - 1] - Q * (1 - m.x[i, j]))
            big_m = max(0, tw[i - 1][1] + int(T[i, j]) - tw[j - 1][0])
            m.cons.add(m.s[j] >= m.s[i] + int(T[i, j]) - big_m * (1 - m.x[i, j]))
        return m

    def decode_ilp_solution(self, variables: dict):
        """Arc values {"x_i_j": value} -> tuple of routes (None if no solution)."""
        n = self.n_customers
        succ = {}
        for i in range(n + 1):
            for j in range(n + 1):
                v = variables.get(f"x_{i}_{j}") if i != j else None
                if v is not None and round(v) == 1:
                    succ.setdefault(i, []).append(j)
        if not succ:
            return None
        routes = []
        for first in sorted(succ.get(0, [])):
            route, node = [], first
            while node != 0 and len(route) <= n:
                route.append(node)
                node = succ[node][0]
            routes.append(tuple(route))
        return tuple(routes)

    def solve_ilp(self, solver=None, output_level=None, **kwargs) -> dict:
        """
        ILPMixin.solve_ilp (default: HiGHS through Pyomo), returning also
        {"solution": routes, "cost": cost}: the routes' exact cost, inf if
        the instance is infeasible.
        """
        from quantum_or_lib.core.output import OutputLevel

        result = super().solve_ilp(solver=solver, output_level=output_level or OutputLevel.COMPACT, **kwargs)
        feasible = result["status"] == "Optimal"
        result["solution"] = result["decoded"] if feasible else None
        # exact (integer) cost of the routes, free of the solver's float noise
        result["cost"] = self.cost(result["solution"]) if feasible else float("inf")
        return result

    def draw_solution(self, solution, filepath: str = "./img/cvrptw_solution.png", optimal_solution=None):
        """Draw the routes (one colour per route); the optimum dashed if given."""
        plt = require("matplotlib.pyplot", "tsp", feature="CVRPTWProblem.draw_solution")
        if self.coordinates is None:
            raise ValueError("draw_solution needs node coordinates.")
        xy = self.coordinates
        fig, ax = plt.subplots(figsize=(5, 5))
        for routes, style in ((optimal_solution, "--"), (solution, "-")):
            if routes is None:
                continue
            for k, route in enumerate(routes):
                path = [0, *route, 0]
                ax.plot(xy[path, 0], xy[path, 1], style, color=f"C{k}", alpha=0.5 if style == "--" else 1)
        ax.scatter(xy[1:, 0], xy[1:, 1], s=200, c="lightgray", edgecolors="black", zorder=3)
        ax.scatter(xy[0, 0], xy[0, 1], s=250, marker="s", c="tab:red", zorder=3)
        for i, (px, py) in enumerate(xy):
            label = "D" if i == 0 else f"{i}\n{list(self.time_windows[i - 1])}"
            ax.annotate(label, (px, py), ha="center", va="center", fontsize=7, zorder=4)
        ax.set_title(f"CVRP-TW {self.format_solution(solution)}")
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        fig.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        print(f"Solution saved to {filepath}")
