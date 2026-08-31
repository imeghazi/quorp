# quantum-or-problems
LOL
[![License: CeCILL](https://img.shields.io/badge/License-CeCILL-blue.svg)](https://cecill.info/licences/Licence_CeCILL_V2.1-en.html)

A collection of classic Operations Research (OR) problems modeled and encoded for quantum optimization algorithms.

Note: This repository acts as the application and modeling layer. The entire execution engine — including quantum algorithms (QAOA, VQE, FVQE, Grover), primitives, circuit execution via Qiskit, and the Polars-based benchmarking infrastructure — is delegated to the core library, quantum-or-lib.

## Architecture

```
quantum_or_problems/
├── scripts/ # Entry points for running comparative benchmarks and solving problems
│ ├── benchmark_tsp.py # Benchmark script for the TSP
│ └── solve_tsp.py # Solve script for the TSP
├── src/
│ └── quantum_or_problems/
│   └──tsp/ # Traveling Salesperson Problem module
│     ├── problem.py # TSPProblem inheriting from the core lib
│     └── encodings/ # Quantum register encodings (OneHot, Lehmer, Gray-Trotter)
│   └── ... # Other problems
└── requirements.txt # Project dependencies
```

## Implemented Problems

TSP (Traveling Salesperson Problem)

- Encodings available: OneHotEncoding, LehmerEncoding, LorenzoEncoding.
- Description: Generates distance matrices for given graph sizes using fixed seeds to ensure reproducibility. This guarantees a fair comparison across different algorithms and encodings, as they attempt to solve the exact same problem instance.

## Running Benchmarks

The benchmark scripts in the scripts/ directory utilize the Benchmark and BenchmarkStats classes from quantum-or-lib. They allow you to test multiple encodings or algorithms against the same set of imported or generated problem instances.

```bash

# Example: Run a comparative benchmark on 4 cities, using Lehmer and OneHot encodings, across 10 random graphs with 10 runs for each graph per algorithms

python scripts/benchmark_tsp.py \
 --size 4 \
 --instances 10 \
 --encodings Lehmer OneHot \
 --iters 100 \
 --runs 10 \
 --shots 1024 \
 --output-dir ./results
```

### Outputs:

The script processes results using Polars and generates unified output files in the specified directory:

- A raw data CSV containing per-iteration metrics (cost, energy history) for all algorithms and instances.
- A \_stats.csv file containing aggregated statistical summaries (average cost, success probabilities over a specified threshold, etc.).

## Adding a New Problem

To integrate a new OR problem into this repository, follow the strategy pattern established by the core library:

1. Create the module: Add a new subfolder in src/quantum_or_problems/<problem_name>.
2. Define the problem: Create a class that inherits from QuantumOptimizationProblem (and any relevant algorithm mixins) provided by quantum-or-lib.
3. Implement encodings: Define the state preparation, ansatz generation, and classical decoding logic specific to your problem's structure.
4. Create a runner: Add a benchmark\_<problem_name>.py script in the scripts/ directory to interface with the benchmarking framework.

```python

# Example problem definition

from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.core.mixins.vqe import VQEMixin
from quantum_or_lib.core.mixins.fvqe import FVQEMixin

class NewORProblem(QuantumOptimizationProblem, VQEMixin, FVQEMixin):
def **init**(self, data, encoding, backend="qiskit"):
super().**init**(name="NewORProblem", backend=backend)
self.data = data
self.encoding = encoding

    # Implement required abstract methods (cost, is_feasible, num_qubits, etc.)
    ...
```

## License

This project is licensed under CeCILL. This license is fully compatible with GNU GPL, but is adapted to French Law. For more details, see the LICENSE file.
