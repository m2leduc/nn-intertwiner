# Takagi matrix contract pilot

Use the [checked entry points](../tools/matrix_contracts.py) when reviewing new matrix producers or diagnosing precision loss. Install them from the repository root. Only these entry points load jaxtyping and beartype. Installing the extra leaves ordinary solver calls unchanged.

```bash
uv pip install -e '.[matrix-checks]'
.venv/bin/pytest -q tests/tools/test_matrix_contracts.py
```

| Entry point | Input | Output |
| --- | --- | --- |
| `checked_takagi(matrix)` | NumPy `(n, n)`, float64 or complex128 | complex128 basis `(n, n)`, float64 masses `(n,)` |
| `checked_neutrino_takagi(matrix, ordering)` | PyTorch `(..., 3, 3)`, float64 or complex128, ordering `NO` or `IO` | complex128 basis `(..., 3, 3)`, float64 masses `(..., 3)` |

The [NumPy solver](../src/intertwiner/rg_gauge_yukawa/takagi.py) handles a changing number of active heavy neutrinos, including an empty square matrix. The [PyTorch neutrino solver](../src/intertwiner/spin10_yukawa_observables/takagi_torch.py) has three light generations. It preserves arbitrary leading batch axes and supports differentiation. Its core promotes inputs to complex128 before symmetrization. The optional wrapper rejects lower precision at entry because widening a rounded input cannot recover lost information.

## What the pilot caught

- A NumPy input of shape `(1, 2)` reached the one-dimensional shortcut and lost the second value. A `(3, 1)` input broadcast to a square matrix during symmetrization.
- A PyTorch `(1, 3)` input also broadcast. Inverted ordering on a `(4, 4)` input returned a rectangular basis, and an unknown ordering selected inverted ordering. The core now checks both dimensions and ordering before decomposition.
- The differentiable path failed on real or complex64 inputs during complex FP64 phase alignment. Empty batches reached a stack of zero arrays. The [tensor tests](../tests/clifford_yukawa/test_takagi_torch.py) cover both paths and check the derivative of the sum of squared masses against the derivative of the squared Frobenius norm.

The [NumPy tests](../tests/rg_cosmo/test_takagi.py) exercise the changing dimension. The [optional wrapper tests](../tests/tools/test_matrix_contracts.py) deliberately return inconsistent output sizes, batches and precision. Mypy checks ordinary array and tensor types. Runtime annotations bind the dimensions within a call. Neither type checker establishes complex symmetry, finiteness, unitarity, correct ordering or reconstruction. Both solvers symmetrize inputs, so a reconstruction check against the symmetrized result can conceal a caller's asymmetric matrix.

## CPU measurements and decision

Keep the wrappers opt-in. They were most expensive relative to a single small factorization. The direct path already includes the production shape guards. Each number is the median time per forward call in microseconds, including Python overhead. These are local measurements on CPU with one numerical thread, NumPy 2.5.5, PyTorch 2.16.0, jaxtyping 0.3.11 and beartype 0.23.1. They do not estimate GPU performance or end-to-end fitting cost.

| Case | Direct (µs) | Checked (µs) |
| --- | ---: | ---: |
| NumPy, 1 × 1 | 1.09 | 14.33 |
| NumPy, 3 × 3 | 42.90 | 66.99 |
| PyTorch, batch 1, evaluation | 108.69 | 150.49 |
| PyTorch, batch 16, evaluation | 772.78 | 841.78 |
| PyTorch, batch 16, with autograd | 223.88 | 265.26 |

Reproduce with the optional packages installed. The two paths alternate order across nine rounds after warm-up. The autograd timing includes graph construction and excludes the backward pass.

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

The [paired benchmark](../tools/benchmark_matrix_contracts.py) times the [Yukawa optimizer](../src/intertwiner/spin10_yukawa_optimizer/optimizer.py) from initialization through result packaging. Its direct arm uses the existing production guards. The checked arm adds both wrappers at the PyTorch observable and NumPy evaluation call sites. Before timing, FP32 probes must fail both contracts. No database, trained weights or changes to the installed solver are needed.

Run from the checkout root with the matrix extra installed and the GPU idle. Progress goes to stderr. The first command uses 64 Adam steps, 10 L-BFGS steps and one basin hop. The second uses the optimizer's longer default step counts with a different seed.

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
- **Interpretation.** Read `median_overhead_pct` for each texture. It is the median of `100 * (checked_ms / direct_ms - 1)` over pairs. Check the individual pairs for timing noise and order effects. Repeat near a decision threshold. Use `--ordering IO` to probe inverted ordering. These Type-I fits omit parallel polish, RG evolution and leptogenesis. A universal rollout also requires checking that every caller can meet the stricter precision contract.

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
