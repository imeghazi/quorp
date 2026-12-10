# quantum-or-problems

[![License: CeCILL](https://img.shields.io/badge/License-CeCILL-blue.svg)](https://cecill.info/licences/Licence_CeCILL_V2.1-en.html)

A collection of classic Operations Research (OR) problems modeled and encoded for quantum optimization algorithms.

Note: This repository acts as the application and modeling layer. The entire execution engine — including quantum algorithms (QAOA, VQE, FVQE, Grover), primitives, circuit execution via Qiskit, and the Polars-based experiments infrastructure — is delegated to the core library, quantum-or-lib.

## Setup

Python 3.13 (uv downloads it if needed). The core library is expected as a sibling checkout (`../quantum-or-lib`, editable), see `[tool.uv.sources]` in `pyproject.toml`. TSPLIB files are read with [a maintained fork of tsplib95](https://github.com/imeghazi/tsplib95) (the upstream package caps networkx below 3), installed from git automatically.

```bash
uv sync --extra tsp --extra vqa --extra ilp --extra qiskit   # add the extras you need
```

The `fast` extra (`numba`) compiles the decoding of every encoding except one-hot, and the tour costs. All compiled code is in `problems/travelling_salesman/kernels/`, one module per encoding (`miller.py`, `lehmer.py`, `gray_trotter.py`, `random.py`, `truncated_group.py`, `group.py`) with the same entry point `decode(bits, n_cities, ...)`, plus `tour_costs.py` and shared building blocks (big integers as limbs, Fenwick trees, BLAKE2b, group ranking). Each kernel replays its encoding's `decode` on all the rows (checked against `decode` in `tests/test_batch_decode.py`). `TSPEncoding.decode_batch` is the one entry point: it checks the bits, then calls the encoding's `_decode_batch` (its kernel); without numba (`_numba.AVAILABLE`, the only numba import) it returns None and the rows are decoded one by one, for every encoding alike. FVQE and CVaR-VQE pass all the parameter-shift points of an iteration to `runner.execute_compiled` in one call (a list of parameter dicts), then cost the outcomes with `TSPProblem.costs_from_bits` on their bits (`Counts.bits`, decoded by `decode_batch`). Tour costs are summed by one compiled pass per tour (`kernels/tour_costs.py`, the same floats as the numpy path). On NumpyFastRunner, which samples such a list at once for product-state circuits, an FVQE iteration is 12-14x faster (m = 14-42), with identical runs (`tests/test_batch_decode.py`, golden tests). NumpyFastRunner samples with numpy's `Generator` over SFC64 by default; `NumpyFastRunner(legacy_sampling=True)` (spec: `runner: {name: numpy, legacy_sampling: true}`) keeps the former `np.random` draws and reproduces earlier runs exactly (`tests/data/e2e_golden.json.gz`; the default's references are in `e2e_golden_sfc64.json.gz`). Other runners run the points one by one and still get the faster decoding. Decoding per row at 42 cities, row by row → compiled: Miller 30 → 1.2 µs, Lehmer 10.5 → 2.3, Gray-Trotter 60 → 2.9, random 19 → 6.4 (BLAKE2b hashes, cycle-walking), truncated group 27 → 2.3, group 68 → 6.8. Details: the lib's guide *Runners: executing one point or several* (`quantum-or-lib/docs/guides/runners.md`, on its GitLab Pages).


## Architecture

```
quantum-or-problems/
├── experiments/                 # Experiment specs (YAML) — what to run, with which parameters
├── results/                     # Experiment outputs (git-ignored)
├── logs/                        # SLURM logs + frozen specs of submitted jobs (git-ignored)
├── .env.example                 # Template for private SLURM settings (copy to .env)
├── scripts/                     # Analysis and benchmark scripts
└── src/quantum_or_problems/
    ├── problems/                # Problem models (travelling_salesman, vertex_cover, cheeger)
    ├── experiments/             # Experiment builders + computations, registered by name
    ├── solvers/                 # One algorithm on one instance (`qor solve`)
    ├── cli/                     # `qor` command: solve / run / submit / merge / show / list
    └── analysis/                # Analysis code (influence, stats, plots helpers)
```

## Implemented Problems

- **TSP**: encodings `OneHot`, `OneHotFixed` (city 0 fixed, (n-1)² qubits), `Lehmer`, `Miller` (original implementation, not one-to-one; kept for existing results), `Miller96` (`miller96`: the 1996 construction corrected to be one-to-one), `Miller94` (`miller94`: 1994 Theorem 6a, one-to-one, every bit flip exchanges exactly two cities, ~½ n log₂ n qubits), `GrayTrotter`, `Group`, `TruncatedGroup`, `RandomTSP`; algorithms FVQE, CVaR-VQE, the Iterative framework (below; IterativeFVQE = FVQE + 2-opt rounds), QAOA (one-hot with X mixer, or constraint-preserving QAOA-XY), and the classical baselines TwoOptDescent, GRASP and PBIL. Random instances are generated from fixed seeds, so every algorithm/encoding is compared on the same instances.
- **Iterative framework** (`algorithms/iterative.py`): rounds of an *inner* algorithm (`fvqe`, `vqe`, `cvar_vqe`, `pbil`) alternated with a *recentering* move (`two_opt_best`, `two_opt_sample`, `two_opt_random`, `random_permutation`: restart around a uniformly random tour) composed into the decoding. IterativeFVQE is `Iterative(inner="fvqe")` (same labels and config_ids as before). Loop detection: every run records the hash of the tour each move was made for (`extra.round_base_tours`, `n_revisits`, `first_cycle_round`); opt-in `tabu: true` never recenters on a tour already used, `cycle_limit: C` stops once one is revisited C times.
- **Vertex Cover** (Quantum Minimum Finding): `qor solve vc`.
- **CVRP-TW** (capacitated vehicle routing with time windows, Quantum Minimum Finding): `qor solve cvrptw`. Customers in a sequence (ceil(log2 n) qubits each) plus one "back to the depot first" flag per position; the oracle checks range, all-different, capacity, time windows and cost < threshold with reversible arithmetic, then uncomputes (`problems/cvrptw/`). Runs on the numpy runner (its sparse statevector is auto-detected: 3 customers, 83 qubits, in about a second). Needs the lib's `cvrptw-grover` branch (abstract MCX, `QCircuit.inverse`, sparse statevector). **Cheeger cut**: `scripts/bench_cheeger.py`.

## Trying an algorithm on one instance

`qor solve <solver>` runs one algorithm on one instance and compares it with the optimum when there is one. Each solver has its own options (`qor solve <solver> --help`). Random instances are built from `--size`/`--seed` the same way as in experiments, so `--size 6 --seed 3` is the same instance everywhere.

```bash
qor solve tsp-fvqe  --size 6 --seed 3 --encoding miller --iters 200 --draw img/fvqe.png
qor solve tsp-vqe   --size 6 --encoding miller --optimizer cobyla       # plain sampled VQE (or parameter_shift --lr 0.1)
qor solve tsp-ifvqe --size 8 --encoding lehmer --rounds 5 --runner aer_mps
qor solve tsp-qaoa  --size 4 --p 2
qor solve tsp-fvqe  --file instances/laposte_pic.tsp --encoding truncated_group
qor solve tsp-fvqe  --file burma14.tsp --opt-file burma14.opt.tour --encoding miller   # known optimum, free
qor solve tsp-ifvqe --size 8 --optimum ilp                                            # compute the optimum
qor solve vc        --path 4 --runner numpy
```

Common options: `--size`/`--seed` or `--file` (+ `--opt-file`), `--runner`, `--output verbose`, `--optimum exact|ilp`, `--save results.csv` (appends a row), `--draw tour.png`. `qor list` lists the solvers.

**Optimum.** Nothing is computed by default: it can be extremely long. A TSPLIB optimal tour (`--opt-file x.opt.tour`, the `.opt.tour` files distributed with TSPLIB) gives it for free. `--optimum exact` (Held-Karp, small instances only) or `--optimum ilp` (ILP solver) computes it; with an opt file as well, a warning is printed if they disagree. Experiments take the same choice as params, see [Optimum](#optimum).

The code is in `src/quantum_or_problems/solvers/` (one module per solver: its options, then problem → runner → algorithm → run). To try something no solver offers (another ansatz, optimizer, initial parameters), copy a solver module. Add a solver: a module with `DESCRIPTION`, `add_args(parser)` and `run(args)`, listed in `SOLVERS` (`solvers/__init__.py`).

Influence of the encodings outside an experiment: `qor analyse influence --sizes 4 5 6 --encodings lehmer miller [--out influence.parquet]` (exact + estimated influence per instance, needs the `influence` extra; `qor analyse influence --help`).

Other scripts: `scripts/bench_cheeger.py`, `scripts/compute_random_optima.py`, `scripts/measure_decode_cost.py`, `scripts/estimate_campaign_cost.py`.

## Running experiments

An experiment is a YAML spec in `experiments/` that refers to a **builder**, a Python function registered in `src/quantum_or_problems/experiments/` (`qor list` lists them with their default params). The builder turns parameters into algorithm configs and instances. Everything runs through the `qor` CLI, locally or on SLURM, and every result ends up in one table for analysis.

```bash
qor list                                                          # solvers, builders (+ defaults), computations, runners
qor show   experiments/tsp_ifvqe_encodings.yaml --set size=8      # print the resolved experiments, run nothing
qor run    experiments/tsp_ifvqe_encodings.yaml --set size=6 instances=2 iters=20 rounds=2
qor submit experiments/tsp_ifvqe_encodings.yaml --dry-run         # print the sbatch scripts
qor submit experiments/tsp_ifvqe_encodings.yaml --set 'size=[22,24]'
qor merge  results/<run_tag>                                      # merge the shards of every experiment of a run
qor run    results/<run_tag>/<folder>/<folder>.yaml               # re-run a past experiment exactly
```

**One experiment = one instance size**, for random instances and instance files alike: one results folder (`..._size16`), one SLURM array, its instances inside (one array task per instance by default). Analysis does not depend on this layout: `load_results` reads any number of experiments and runs into one table (see [Analysing results](#analysing-results)).

### Random instances

```yaml
name: tsp_fvqe_encodings
builder: tsp_fvqe_encodings
runner: numpy                      # or {name: aer_mps, max_memory_mb: 4096}
grid:                              # cartesian product -> one experiment per point
  size: [8, 10, 12]
params:                            # passed to the builder
  instances: 30                    # instances seed, seed+1, ... (seed: 0 by default)
  runs: 1                          # runs per (algorithm, instance)
  iters: 1000
  encodings: [truncated_group, miller, lehmer]
overrides:                         # conditional params, by grid value
  - when: { size: [12] }
    set: { instances: 10 }
computations:                      # extra per-shard computations
  influence: { max_memory_mb: 1024 }
output: { dir: results, format: parquet, level: compact }
slurm: { time: "24:00:00", cpus: 1, mem: 16G, shards: instances }
```

The same `size` and `seed` give the same instance in every experiment, solver and notebook.

### TSPLIB instances (a folder, a subset, one file)

Give `file:` instead of `size`/`instances`. `qor` reads the number of cities in each file's header and makes **one experiment per size**, exactly like a `size` grid; the files of that size are its instances:

```yaml
name: tsplib_fvqe
builder: tsp_fvqe_encodings
params:
  file: instances/tsplib/          # every .tsp / .atsp / .json of the folder
  opt_file: auto                   # x.opt.tour next to x.tsp gives its known optimum (free)
  runs: 5
  iters: 1000
  encodings: [miller, lehmer]
overrides:
  - when: { size: [24] }           # sizes come from the files: overrides work the same
    set: { iters: 5000 }
slurm: { time: "24:00:00", mem: 16G, shards: instances }   # one task per file
```

```bash
qor show tsplib.yaml                                                   # which sizes / files
qor run  tsplib.yaml --set 'size=[16,24]'                              # only these sizes of the folder
qor run  tsplib.yaml --set 'file=[instances/tsplib/gr24.tsp,instances/tsplib/ulysses16.tsp]'   # a subset
qor run  tsplib.yaml --set 'file=instances/tsplib/gr*.tsp'            # a pattern
qor run  tsplib.yaml --set file=instances/tsplib/ulysses16.tsp opt_file=instances/tsplib/ulysses16.opt.tour
```

`file:` takes a file, a folder, a glob pattern or a list of those. Instance ids are the file names without extension (`ulysses16`). Asymmetric instances (`.atsp`) are supported.

### Optimum

The optimum is what `gap_pct`, success rates and thresholds are measured against. It is **never computed unless asked**, as it can be extremely long:

| Param | Optimum |
| :--- | :--- |
| (nothing) | none, except a known one (`opt_file`, the published TSPLIB optimum, or the random-optima cache) |
| `opt_file: auto` / a path | read from the TSPLIB `.opt.tour` file, free |
| TSPLIB file without a tour | the published optimum ([`tsplib_optima.py`](src/quantum_or_problems/problems/travelling_salesman/tsplib_optima.py), symmetric instances up to a280), free; also checked against the tour when there is one |
| `optimum: exact` | computed by the problem's exact algorithm (TSP: Held-Karp, small sizes only) |
| `optimum: ilp` | computed by the ILP solver |

```yaml
params:
  optimum: ilp
overrides:                         # or only where it is affordable
  - when: { size: [8, 10] }
    set: { optimum: exact }
```

or `--set optimum=ilp`. A problem without the method (e.g. `ilp` on Cheeger) raises `NotImplementedError` before any run. With both an opt file and `optimum`, the computed one is used and a warning is printed if they disagree.

### Parameters

`--set key=value` overrides any parameter. Precedence is builder defaults < params < grid < overrides < `--set`. A list given for a grid key (or `size` with files) narrows it, dotted keys address sections (`slurm.mem=32G`, `output.dir=/scratch/results`), and `runner=aer` switches the runner. `name_keys: [...]` chooses the params shown in folder names (default: the grid keys, and `size` for files).

Seeds: with `run_seed` (default 0), each run is seeded from (run_seed, instance, run index), whatever the algorithm, and the seed is stored in its `extra.run_seed`; runs are reproducible and paired methods share their random numbers. `run_seed: null` disables it. `tau` sets the FVQE filter order (default: the problem's, 1 for the TSP). Exact definitions of every hyperparameter: [NOTES_hyperparams.md](NOTES_hyperparams.md).

Stopping rules (`tsp_ifvqe_encodings`, also `qor solve tsp-ifvqe --plateau/--round-patience/--max-total-iters`):

| Param | Default | Effect |
|---|---|---|
| `iters` | | Max FVQE iterations **per round** (`max_eval`) |
| `rounds` | 5 | Max IterativeFVQE rounds |
| `tol`, `patience`, `min_iterations` | null, 10, 0 | Per-round plateau check (disabled while `tol` is null) |
| `plateau` | `energy` | `energy`: the mean sampled cost varies by less than `tol` (relative) over `patience` iterations. `best`: the best cost found has improved by at most `tol` (relative) over `patience` iterations, insensitive to shot noise |
| `round_patience` | null | Opt-in: stop after this many rounds without a better overall best |
| `max_total_iters` | null | Opt-in: cap on FVQE iterations summed over all rounds |

Each run's `extra` records why it stopped: `stop_reason` (FVQE: `plateau` / `max_eval`; IterativeFVQE: `no_2opt` / `round_patience` / `max_total_iters` / `max_rounds`), plus `round_stop_reasons`, `round_lengths`, `round_best_costs` and `best_round` for IterativeFVQE.

### SLURM

`qor submit` renders the sbatch script in Python and pipes it to `sbatch`, with one array job per experiment and one array task per shard (`slurm.shards`, by default one per instance). Private or site-specific options live in a git-ignored `.env`. Every `QOR_SLURM_<OPTION>` becomes `#SBATCH --<option>`:

```bash
cp .env.example .env   # then fill in partition, account, mail...
```

`slurm.shards: instance_runs` gives one task per (instance, run) instead, i.e. one seed of one instance with all its algorithms (`instances × runs` tasks): better for long runs. The optimum is then resolved by every task of an instance, so prefer a known one (opt file or published TSPLIB optimum) over `optimum: ilp`.

`slurm.shards: items` gives one task per (instance, algorithm, run), the shortest tasks (`instances × runs × algorithms`); runs stay paired since the run seed depends on (instance, run) only. `slurm.max_concurrent: N` caps the tasks of an array running at once (`--array=0-(n-1)%N`). `slurm.time` can be a table by size, `{max size: time}`: the smallest key ≥ the point's size gives its walltime.

```yaml
slurm:
  time: {12: "2:00:00", 22: "12:00:00", 30: "36:00:00"}   # 2 h up to 12 cities, ...
  shards: items
  max_concurrent: 200
```

**Random-instance optima.** `scripts/compute_random_optima.py --sizes 4 6 ... --instances 10` computes once (Held-Karp, ILP above 12 cities) the optimum of the random instances and stores it in `problems/travelling_salesman/data/random_optima.json` (commit it). `TSPProblem.load(size, seed)` then has a `known_optimum`, so experiments get c* with `optimum: null` instead of an ILP per task.

The resolved spec of each submitted experiment is frozen in `logs/<run_tag>/<experiment>/`, so later edits to the YAML do not affect queued jobs. Other `slurm:` keys: `command` (default `uv run qor`) and `setup` (shell lines run before it, e.g. `module load ...`).

### Outputs

Names are built from the experiment's parts, never written by hand. Each `qor run` / `qor submit` call gets one run tag (a timestamp, or `--tag`), shared by all its experiments and shards:

```
results/<run_tag>/
└── tsp_fvqe_encodings_FVQE_size8/           # <name>_<algorithm classes>_<name_keys values>
    ├── tsp_fvqe_encodings_FVQE_size8.yaml   # manifest: resolved spec, algorithms, versions, commits
    ├── runs-1_of_30.parquet ...             # one file per shard (runs-merged.parquet after qor merge)
    └── influence-1_of_30.parquet ...        # one file per computation and shard
```

- **Runs** (`runs-*.parquet`): one row per run, only what is specific to it: `algorithm` (label, e.g. `FVQE-lehmer`), `instance_id`, `run_index`, `problem_size`, `num_qubits`, `final_best_cost`, `final_best_bitstring`, `time_to_solution`, `num_circuit_executions`, `optimal_cost`, `final_params`, `final_counts`, `histories`, `extra`.
- **Manifest** (`<folder>.yaml`): everything shared, written once: the resolved spec (re-runnable with `qor run`), `algorithms` keyed by label (class, runner, tags such as the encoding, kwargs: shots, max_eval, p...), lib and package versions.

## Analysing results

`load_results` loads every run of one or many experiments into one table, whatever their number, sizes or instance source. Unmerged shards are read too (nothing is written), so results can be checked while jobs run:

```python
import polars as pl
from quantum_or_problems.analysis.utils import load_results

runs = load_results("results/20261205-180000")            # a run: all its experiments (sizes)
runs = load_results(["results/run_a", "results/run_b"])   # several runs
runs = load_results("results/*/tsplib_fvqe_*")            # a pattern
runs = load_results("results/<run_tag>", algorithm_params=True)   # + num_shots, max_eval, p... columns
```

One row per run with the run columns plus `run_tag`, `experiment`, the grid values (`size`), `algorithm_class`, `encoding`, `gap_pct` (null without an optimum) and the histories (`best_cost_history`, `energy_history`...) as columns. For example, the mean gap by size and encoding:

```python
import matplotlib.pyplot as plt

gap = (
    runs.group_by("problem_size", "encoding")
    .agg(pl.col("gap_pct").mean())
    .sort("problem_size")
)
for (encoding,), g in gap.group_by("encoding"):
    plt.plot(g["problem_size"], g["gap_pct"], marker="o", label=encoding)
plt.xlabel("cities"); plt.ylabel("mean gap to optimum (%)"); plt.legend()
```

Statistics per instance and per algorithm/size (success rate, iterations to threshold, stabilization...):

```python
from quantum_or_problems.analysis import stats

runs_m = stats.add_run_metrics(runs, threshold_ratio=1.05)              # per run
per_instance = stats.aggregate(runs_m)                                   # per (experiment, algorithm, instance)
per_algo = stats.summarize(per_instance, by=["algorithm", "problem_size"])
```

Computation outputs load the same way: `load_computation("results/<run_tag>", "influence")` (all experiments, merged or not). To rebuild the instances of a run (e.g. for distances), `instance_loader("results/<run_tag>")` returns `instance_id -> TSPProblem`, reloading files or regenerating random instances from their seed.

The notebooks all take a run folder (`EXP`) and compare sizes:

| Notebook | Content |
| :--- | :--- |
| `expe_analysis.ipynb` | which instances have an optimum; quality, speed and cost against size; convergence per size; per-instance detail |
| `influence.ipynb` | Fourier influence per encoding against size (exact where computed, estimated otherwise); per-qubit and spectral weights per size |
| `nh_analysis.ipynb` | locality of each encoding against size (cached in `<experiment>/locality.parquet`); paired comparisons per size; locality vs performance correlations |

### Benchmark campaign (`experiments/campaign/`)

Pilot specs measure costs with as few iterations as possible: an iteration does fixed work, so `pilot_iter.yaml` runs 3 rounds × 20 iterations of every encoding × inner × size (round 0, which includes numba compilation, is discarded through `extra.round_times`), `pilot_iter_tsplib.yaml` the same on dantzig42, `pilot_drift.yaml` 200 rounds × 20 iterations (Miller and random, m = 22, 30) to check that an iteration costs the same at round 200 as at round 1, `pilot_qaoa.yaml` 10 evaluations, `pilot_classical.yaml` the classical baselines. Then `scripts/estimate_campaign_cost.py --pilot results/<pilot tag> --specs experiments/campaign/*.yaml` bounds every task by rounds × iterations × s/iteration × drift and gives the CPU-hours and a suggested `slurm.time` table by size. Block specs: `block1_iterative.yaml` (IFVQE vs random recentering), `classical_random.yaml` (2-opt, GRASP, PBIL), `block2_vqe.yaml`, `block2_qaoa.yaml`, `block3_encodings.yaml`, `block3_ivqe.yaml`, `block3_loops.yaml`, `tsplib_final_ifvqe.yaml` and `tsplib_final_classical.yaml` (every TSPLIB instance below 42 cities, and dantzig42; same IFVQE config as results/20261206-031033, whose gr24/fri26/bayg29 runs are redone with the current code and sampler). Specs never share a config, so nothing runs twice.

Equal-budget comparisons pair runs on (instance, seed) and cut the anytime curves at the reference's budget:

```python
from quantum_or_problems.analysis.stats import cut_at_budget
runs = load_results(["results/<tag>"])
moves = cut_at_budget(runs, ref="Iterative-fvqe-two_opt_best-miller", by="moves")   # 2-opt after as many moves
evals = cut_at_budget(runs, ref="Iterative-fvqe-two_opt_best-miller", by="evals")   # GRASP/PBIL at equal evaluations
```

## Adding an experiment or a computation

```python
# src/quantum_or_problems/experiments/my_problem.py  (import it in experiments/__init__.py)
from quantum_or_problems.experiments.registry import register_builder, register_computation

@register_builder("my_experiment", defaults={"size": 6, "seed": 0, "instances": 1, "runs": 1, "optimum": None})
def build(p) -> dict:
    """One-line description shown by `qor list`."""
    return dict(
        algorithms=[...],                                    # AlgorithmConfig / sweep(...)
        problem_factory=lambda seed: MyProblem.generate_instance(p["size"], seed=seed),
        instance_params=[{"seed": p["seed"] + i} for i in range(p["instances"])],
        n_runs_per_instance=p["runs"],
        optimum=p.get("optimum"),  # ground truth: "exact", "ilp" or None (nothing computed)
    )

@register_computation("my_analysis")
def my_analysis(p: dict, **opts):
    """Return the callable the Experiment will run once per shard."""
    def compute(ctx):                    # ctx: quantum_or_lib.experiments.ComputationContext
        return [{"instance_id": i, "value": ...} for i, inst in ctx.instances.items()]
    return compute                       # DataFrame/list[dict] -> parquet, other -> json, None -> nothing
```

Then reference it from a YAML spec (`builder: my_experiment`, `computations: {my_analysis: {...}}`). To make one experiment per instance size from instance files, pass `split=` to `register_builder` (see `split_by_size` in `experiments/tsp.py`).

`p["key"]` is a required param: if it is missing or empty, `qor` stops with a message naming the builder and the param. `defaults` fill whatever the spec and `--set` leave out, and are recorded in the experiment's metadata.

## Adding a New Problem

To integrate a new OR problem into this repository, follow the strategy pattern established by the core library:

1. Create the module: add a subfolder `src/quantum_or_problems/problems/<problem_name>`.
2. Define the problem: a class inheriting from `QuantumOptimizationProblem` (plus the mixins of the algorithms it supports: `FVQEMixin`, `QAOAMixin`, `QMFMixin`, `ILPMixin`...).
3. Implement the interface. Generic code (solvers' report, experiments) relies only on it:
   - `decode(bitstring)` → solution, `cost(...)`, `is_feasible(bitstring, threshold)`, `format_solution(solution)`;
   - `solve_exactly()` → `{"solution": ..., "cost": ...}` (plus any extra keys);
   - `draw_solution(solution, filepath, optimal_solution=None)`.
4. Give the class its own constructors for instances (as `TSPProblem.load(size=, seed=, file=, encoding=)` or `VertexCoverProblem.path_graph(n)`), so that builders, solvers and notebooks build the same instances. If the problem has several encodings, register them by name like `TSPEncoding` (a `name` class attribute, `create(n)` if the constructor needs the size), so specs can refer to them as `encodings: [...]`.
5. Register an experiment builder in `src/quantum_or_problems/experiments/` and add a YAML spec in `experiments/` (see above).

```python
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem


class NewORProblem(QuantumOptimizationProblem, FVQEMixin):
    def __init__(self, data, encoding, instance_id=None):
        super().__init__(name="NewORProblem", instance_id=instance_id)
        self.data = data
        self.encoding = encoding

    @classmethod
    def load(cls, size=None, seed=0, file=None, encoding=None): ...

    def solve_exactly(self):
        return {"solution": ..., "cost": ...}

    # decode, cost, is_feasible, num_qubits, draw_solution, FVQEMixin methods...
```

## License

This project is licensed under CeCILL. This license is fully compatible with GNU GPL, but is adapted to French Law. For more details, see the LICENSE file.
