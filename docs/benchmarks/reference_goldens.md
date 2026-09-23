# Exact reference goldens — one recorded run

Recorded 2026-09-24 at commit 001ecf6 on DESKTOP-4URBEKB (WSL2, Python 3.12.3) with

    python scripts/reference_goldens.py

Each golden runs as a full job through the pipeline (in process, offline, a throwaway database),
seed 42 and default options, so the QUBO path is the annealer with its default reads. "QUBO path" is
`quality.solver_objective`, the solver's own best feasible answer before any swap-in; "QUBO gap %" is
`quality.solver_gap_vs_exact_pct`, how much worse it is than the exact reference. The references and
their optima are checked by `tests/test_reference_pipeline.py`; the QUBO-path figures are not pinned by
any test, because they move with the solver's settings (the penalty work will change them). Times
depend on the machine.

```
instance              reference        method      ref time      returned        source   certificate     QUBO path    QUBO gap %
tsp12 seed 42              2819     held_karp       12.2 ms          2819  classical_baseline       optimal          3823         35.62
tsp12 seed 43              3316     held_karp       12.3 ms          3316  classical_baseline       optimal          3792         14.35
tsp12 seed 44              3739     held_karp       12.3 ms          3739  classical_baseline       optimal          4572         22.28
tsp12 seed 45              1928     held_karp       12.0 ms          1928  classical_baseline       optimal          2008          4.15
tsp12 seed 46              3283     held_karp       61.3 ms          3283  classical_baseline       optimal          3933         19.80
knapsack24 seed 42          1033   knapsack_dp        0.7 ms          1033  exact_reference       optimal           952          7.84
knapsack24 seed 43          1100   knapsack_dp        0.5 ms          1100  exact_reference       optimal          1004          8.73
knapsack24 seed 44          1237   knapsack_dp        0.6 ms          1237  exact_reference       optimal          1123          9.22
knapsack24 seed 45           812   knapsack_dp        0.5 ms           812  exact_reference       optimal           734          9.61
knapsack24 seed 46           921   knapsack_dp        0.5 ms           921  exact_reference       optimal           871          5.43
```
