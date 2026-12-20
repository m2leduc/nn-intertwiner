# Takagi matrix contracts

Production physics code calls [`checked_takagi`](../src/intertwiner/rg_gauge_yukawa/takagi_contract.py) for NumPy and [`checked_neutrino_takagi`](../src/intertwiner/spin10_yukawa_observables/takagi_contract.py) for PyTorch. Both check inputs and results using jaxtyping and beartype, now runtime dependencies. The [original review imports](../tools/matrix_contracts.py) point to the same functions.

```python
from intertwiner.rg_gauge_yukawa import checked_takagi
from intertwiner.spin10_yukawa_observables import checked_neutrino_takagi
```

| Entry point | Input | Output |
| --- | --- | --- |
| `checked_takagi(matrix)` | NumPy `(n, n)`, float64 or complex128 | complex128 basis `(n, n)`, float64 masses `(n,)` |
| `checked_neutrino_takagi(matrix, ordering)` | PyTorch `(..., 3, 3)`, float64 or complex128, ordering `NO` or `IO` | complex128 basis `(..., 3, 3)`, float64 masses `(..., 3)` |

The [NumPy solver](../src/intertwiner/rg_gauge_yukawa/takagi.py) handles a changing number of active heavy neutrinos, including an empty square matrix. The [PyTorch neutrino solver](../src/intertwiner/spin10_yukawa_observables/takagi_torch.py) has three light generations. It preserves arbitrary leading batch axes and supports differentiation. Its core promotes inputs to complex128 before symmetrization. The production wrapper rejects lower precision at entry because widening a rounded input cannot recover lost information.

## Where checks run

- Flavor extraction checks that light neutrinos and charged leptons share the same batch and matrix shapes before forming the PMNS matrix. The differentiable path keeps its autograd connection. Exact evaluation checks each NumPy slice.
- RG matching checks the original Majorana matrices before a cast or symmetrization can conceal a bad input. The left-handed matrix has three generations. In the SM evolution the right-handed matrix matches the number of active neutrino Yukawa columns, including the empty sector. Stage 1 of the two-stage evolution starts with all three. The low-energy calculation checks the evolved Weinberg operator and active right-handed Majorana matrix before diagonalization (un-evolved left-handed mass addition is disallowed).
- Leptogenesis and the M1 texture inversion check the Majorana inputs they factorize. A cast performed by an upstream producer can still conceal earlier rounding.
- Normal Python execution with runtime checks enabled is required. Optimized Python (`-O`) disables beartype, and `JAXTYPING_DISABLE=1` bypasses the decorator. Both settings cause checked calls to raise `RuntimeError`. The checks inspect shapes and dtypes without copying CUDA matrices to the host.

Run the focused regressions from the checkout root.

```bash
.venv/bin/pytest -q tests/tools/test_matrix_contracts.py tests/tools/test_benchmark_matrix_contracts.py \
  tests/rg_cosmo/test_takagi.py tests/clifford_yukawa/test_takagi_torch.py tests/rg_cosmo/test_rg_flow_properties.py
```

## What the pilot caught

- A NumPy input of shape `(1, 2)` reached the one-dimensional shortcut and lost the second value. A `(3, 1)` input broadcast to a square matrix during symmetrization.
- A PyTorch `(1, 3)` input also broadcast. Inverted ordering on a `(4, 4)` input returned a rectangular basis, and an unknown ordering selected inverted ordering. The core now checks both dimensions and ordering before decomposition.
- The differentiable path failed on real or complex64 inputs during complex FP64 phase alignment. Empty batches reached a stack of zero arrays. The [tensor tests](../tests/clifford_yukawa/test_takagi_torch.py) cover both paths and check the derivative of the sum of squared masses against the derivative of the squared Frobenius norm.

The [NumPy tests](../tests/rg_cosmo/test_takagi.py) exercise the changing dimension. The [wrapper tests](../tests/tools/test_matrix_contracts.py) deliberately return inconsistent output sizes, batches and precision. Mypy checks ordinary array and tensor types. Runtime annotations bind the dimensions within a call, and both `checked_takagi` and `checked_neutrino_takagi` enforce complex symmetry (`max|M - M^T| <= sym_tol * max(max|M|, 1)`) before factorization (`checked_neutrino_takagi` checks unconditionally on CPU and accepts `check_symmetry_on_cuda=True` for opt-in CUDA verification without stalling GPU training/ranking loops with host syncs). Neither type checker establishes finiteness, unitarity, correct ordering or reconstruction.

## CPU cost per factorization

The wrappers were most expensive relative to a single small factorization. The direct path already includes the production shape guards. Each number is the median time per forward call in microseconds, including Python overhead. These are local measurements on CPU with one numerical thread, NumPy 2.5.5, PyTorch 2.16.0, jaxtyping 0.3.11 and beartype 0.23.1. They do not estimate GPU performance or end-to-end fitting cost.

| Case | Direct (µs) | Checked (µs) |
| --- | ---: | ---: |
| NumPy, 1 × 1 | 1.09 | 14.33 |
| NumPy, 3 × 3 | 42.90 | 66.99 |
| PyTorch, batch 1, evaluation | 108.69 | 150.49 |
| PyTorch, batch 16, evaluation | 772.78 | 841.78 |
| PyTorch, batch 16, with autograd | 223.88 | 265.26 |

The table records the pilot before rollout. In the current code both tensor variants below use the checked NumPy fallback during evaluation, so their difference isolates the outer tensor check. Use the paired fit benchmark below to compare both contracts together. The two paths alternate order across nine rounds after warm-up. The autograd timing includes graph construction and excludes the backward pass.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python - <<'PY'
import statistics
import timeit
from functools import partial

import numpy as np
import torch

from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_observables.takagi_torch import _takagi_neutrino_ordered
from tools.matrix_contracts import checked_neutrino_takagi, checked_takagi

def measure(label, raw, checked, calls):
    direct, wrapped = timeit.Timer(raw), timeit.Timer(checked)
    for timer in direct, wrapped:
        timer.timeit(number=10)
    observations = {direct: [], wrapped: []}
    for i in range(9):
        for timer in ((direct, wrapped) if i % 2 else (wrapped, direct)):
            observations[timer].append(timer.timeit(number=calls)*1e6/calls)
    a, b = (statistics.median(observations[t]) for t in (direct, wrapped))
    print(f"{label}: {a:.2f} -> {b:.2f} us, {100*(b/a-1):+.1f}%")

rng = np.random.default_rng(657)
z = rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3))
m = (z + z.T)/2
for n in [1,3]:
    x = m[:n,:n]
    measure(f"numpy {n}", partial(takagi_factorization,x),partial(checked_takagi,x),500)
for batch,grad in [(1, False), (16,False), (16,True)]:
    x = torch.from_numpy(m).repeat(batch,1,1).requires_grad_(grad)
    measure(f"torch {batch} grad={grad}", partial(_takagi_neutrino_ordered,x,"IO"),
            partial(checked_neutrino_takagi,x,"IO"), 100)
PY
```

## Measuring wrapper cost in a fit

The [paired benchmark](../tools/benchmark_matrix_contracts.py) times the [Yukawa optimizer](../src/intertwiner/spin10_yukawa_optimizer/optimizer.py) from initialization through result packaging. The checked arm uses both production wrappers. The direct arm temporarily substitutes the low-level solvers at the PyTorch observable and NumPy evaluation call sites. Both arms count calls and restore the original functions after each fit. Before timing, FP32 probes must fail both contracts. No database, trained weights or changes to the installed solver are needed.

Run from the checkout root with the GPU idle. Progress goes to stderr. The first command uses 64 Adam steps, 10 L-BFGS steps and one basin hop. The second uses the optimizer's longer default step counts with a different seed.

```bash
mkdir -p build
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m tools.benchmark_matrix_contracts --device cuda \
  --batch-size 512 --pairs 6 > build/contracts_gpu.json

OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m tools.benchmark_matrix_contracts --device cuda \
  --batch-size 512 --pairs 6 --adam-steps 600 --lbfgs-steps 80 \
  --basin-hops 3 --seed 658 > build/contracts_gpu_long.json
```

- **Device routing.** Stage 1 routes batches up to 256 to CPU. CUDA runs reject these sizes. Check `cuda_grad_batch_512` in each sample. It must equal the requested Adam steps. Ranking uses the exact NumPy solver for each matrix. L-BFGS and basin hopping run on CPU. The benchmark fixes `top_k_polish=1` to keep the patched calls in one process.
- **Timing.** Both arms use the same seed and call counters. Each model discards a warm-up pair, then alternates which arm runs first. The benchmark synchronizes CUDA before and after each fit. Wall time includes Python, backward passes, transfers and CPU work. Setup of the shared basis and extractor is excluded.
- **Parity.** Each pair must have identical call counts and viability, finite χ² and loss, and matching objectives within relative tolerance `1e-9` or absolute tolerance `1e-10`. A mismatch stops the run. These checks cannot establish equality of every matrix or derivative.
- **Interpretation.** Read `median_overhead_pct` for each texture. It is the median of `100 * (checked_ms / direct_ms - 1)` over pairs. Check the individual pairs for timing noise and order effects. Repeat near a decision threshold. Use `--ordering IO` to probe inverted ordering. These Type-I fits omit parallel polish, RG evolution and leptogenesis. Measure those workloads separately before extrapolating the results.

### CPU reference

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m tools.benchmark_matrix_contracts --device cpu \
  --batch-size 64 --adam-steps 32 --pairs 8 > build/contracts_cpu_657.json
```

Local seed 657, normal ordering, one polished candidate, 10 L-BFGS steps and one basin hop. The optimizer sets its own CPU thread count during Stage 1. Times are medians over eight measured pairs per texture.

| Texture | Direct (ms) | Checked (ms) | Median paired overhead | Pair range |
| --- | ---: | ---: | ---: | ---: |
| M1 | 330.26 | 337.84 | +2.45% | +0.14% to +3.91% |
| M3 | 369.60 | 381.44 | +2.90% | −3.56% to +4.14% |

Each fit made 32 batched and 41 single-candidate gradient calls. Four evaluation calls triggered 67 individual NumPy factorizations. These counts illustrate how the high relative cost of a single small factorization translates into a smaller percentage of total fit time.

### CUDA reference and rollout decision

The first CUDA command above ran on an RTX 5070 Ti with PyTorch 2.16.0+cu132 and CUDA 13.2. Each fit recorded 64 gradient calls on CUDA at batch size 512 and 515 NumPy factorizations. All 12 normal-ordering pairs matched exactly on χ², loss, viability and call counts.

| Texture | Direct (ms) | Checked (ms) | Median paired overhead | Pair range |
| --- | ---: | ---: | ---: | ---: |
| M1 | 9,235.00 | 9,265.96 | +0.46% | −0.24% to +0.69% |
| M3 | 9,333.53 | 9,360.58 | +0.22% | −0.39% to +0.46% |

Both textures fell below the proposed 5% median overhead budget on CPU and CUDA. The workloads differ in batch size and step counts, so these figures cannot establish a GPU speedup. A separate inverted-ordering smoke test matched on all four pairs with seed 658, eight Adam steps, two L-BFGS steps and no basin hops.

The rollout enforces FP64 at physics boundaries and preserves the [low-level tensor solver’s promotion behavior](../tests/clifford_yukawa/test_takagi_torch.py). Applications that need to accept lower precision must handle that decision explicitly before entering the checked physics path. The benchmark measures fit time and does not quantify the overhead of an entire RG or leptogenesis run.
