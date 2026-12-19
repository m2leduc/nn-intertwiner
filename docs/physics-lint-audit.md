# Physics lint exception audit

The December 2026 audit of `3d2f758` found 13 raw occurrences and 13 distinct [exception keys](../tools/physics_lint/allowlist.py). Each key matched exactly one operation. The evidence supports keeping all 13 for the current call paths. The two real Lie algebra nullspaces depend on input conventions that the public API does not enforce. The Cartan inverse remains a candidate for replacement with a batched solve.

## Reproduce the inventory

Run from the repository root. The raw CLI exits 1 when it reports violations. The following comparison checks multiplicity, including repeated calls on the same line. Inspect the actual expressions, producers and consumers even when counts match.

```sh
.venv/bin/python - <<'PY'
from collections import Counter
from pathlib import Path
from tools.physics_lint import ALLOWLIST, scan_repository

raw = scan_repository(Path.cwd(), allowlist=()).violations
keys = Counter(e.key for e in ALLOWLIST)
actual = Counter((f.rule_id, f.path, f.scope, f.detail) for f in raw)
for f in raw:
    print(f.rule_id, f.path, f.line, f.scope, f.detail)
assert all(count == 1 for count in keys.values())
assert actual == keys, (actual - keys, keys - actual)
assert scan_repository(Path.cwd()).ok
PY
```

## Evidence by operation

Line numbers refer to the audited revision. The scope and operand in the allow-list identify the operation across line shifts.

| Rule and operation | Reason for retention | What would invalidate the reason |
| --- | --- | --- |
| PL001 [decomposition.py](../src/intertwiner/clifford_spinor_bridge/decomposition.py#L277) `Vt_c` | Center detection reshapes real structure constants supplied by [embedding analysis](../src/intertwiner/clifford_spinor_bridge/embedding_analysis.py) or [Higgs breaking](../src/intertwiner/clifford_yukawa_higgs/higgs_breaking.py). | A direct caller passing complex structure constants. The array annotation does not constrain dtype. |
| PL001 [witten.py](../src/intertwiner/clifford_spinor_bridge/witten.py#L64) `Vt_a` | The Cartan candidate is the kernel of a real adjoint combination. The coefficients and the derived and quotient bases are real on those same paths. | A complex change of algebra basis. A complex spinor representation alone does not change the structure constants. |
| PL001 [higgs_breaking.py](../src/intertwiner/clifford_yukawa_higgs/higgs_breaking.py#L140) `Vt` | Both real and imaginary parts of the complex stabilizer constraints are stacked into a real system with 45 columns. | Passing complex constraints directly to the SVD. The number of rows depends on the constraints. |
| PL002 [decomposition.py](../src/intertwiner/clifford_spinor_bridge/decomposition.py#L331) `evecs[:, grp]` | Left singular vectors span a grouped eigenspace, including for complex eigenvectors. Completeness and invariance are checked independently. | Using the basis as a kernel, a diagonalizing congruence or proof that a defective span is complete. |
| PL002 [witten.py](../src/intertwiner/clifford_spinor_bridge/witten.py#L152) `M_comp` | The real and imaginary parts of root vectors and coroots supply columns spanning a real ideal. | Confusing the column span with the coordinates of relations between columns. |
| PL002 [witten.py](../src/intertwiner/clifford_spinor_bridge/witten.py#L292) `M_br` | The derived algebra is the image of the bracket map after the reshape and transpose. | Changing which axis represents bracket outputs. |
| PL002 [witten.py](../src/intertwiner/clifford_spinor_bridge/witten.py#L304) `K_der` | The symmetrized real Killing matrix has identical left and right kernels. The code uses both its range and its nullspace. | Losing real symmetry or treating numerical rank as exact for an ill-conditioned algebra. |
| PL002 [observables.py](../src/intertwiner/rg_gauge_yukawa/observables.py#L45) `M` | Only the three Dirac masses enter this helper. The light Majorana mass goes through Takagi before PMNS construction. | Sending a Majorana mass through the helper and consuming the uncorrected vectors. |
| PL002 [takagi.py](../src/intertwiner/rg_gauge_yukawa/takagi.py#L89) `M_sym` | SVD initializes the basis. The implementation resolves degenerate blocks, fixes half-phases and checks reconstruction. | Returning the seed or skipping the block and phase corrections. |
| PL002 [cosmo.py](../src/intertwiner/spin10_leptogenesis_cosmo/cosmo.py#L90) `boundary.Y_e` | The charged-lepton Dirac rotation sets the flavor basis for the effective Majorana mass. Only neutrino singular values are used there. | Reusing uncorrected neutrino singular vectors to infer Majorana phases. |
| PL002 [cp_asymmetry.py](../src/intertwiner/spin10_leptogenesis_cosmo/cp_asymmetry.py#L97) `Y_e.astype(np.complex128)` | The left rotation acts on charged leptons. A separate Takagi factor acts on heavy neutrinos. | Substituting an ordinary right-handed SVD rotation for the Takagi factor. |
| PL002 [takagi_torch.py](../src/intertwiner/spin10_yukawa_observables/takagi_torch.py#L18) `M` | [Callers](../src/intertwiner/spin10_yukawa_observables/observables.py) use Dirac rotations, heavy singular values or a seed followed by phase alignment and refinement. | A new caller consuming the raw basis for a Majorana congruence. Review callers even if the matched line is unchanged. |
| PL003 [witten.py](../src/intertwiner/clifford_spinor_bridge/witten.py#L102) `K_h` | The symmetrized Cartan form must pass the singular-value test at line 76. Both the root Gram matrix and coroots reuse its inverse. | Removing the conditioning check or changing the matrix between the check and use. A solve against all root columns could share the work without forming the inverse. |

## Independent checks and residual risk

- For the row matrix `[1, i]`, multiplying by the uncorrected right singular tail gave residual norm 1.4142. Conjugating the tail gave zero. For `[1, 1]` both residuals were below `2e-16`. The real-input assumption matters. A follow-up could explicitly reject non-real structure constants at the public decomposition boundary after checking external callers.
- For two copies of the three-dimensional algebra with cyclic brackets, 16 orthogonal changes of basis from NumPy seed 781 recovered two three-dimensional ideals. The largest entry of `K_h @ inv(K_h) - I` in these probes was below `1e-15`. Orthogonal rotations do not probe arbitrary conditioning. The [bridge tests](../tests/clifford_yukawa/test_clifford_bridge.py) additionally cover shears, radical separation, defective spans and Cartan failure.
- The [Higgs tests](../tests/clifford_yukawa/test_clifford_higgs_and_generator.py), [flavor and Takagi properties](../tests/rg_cosmo/test_rg_flow_properties.py), [Torch degeneracy tests](../tests/clifford_yukawa/test_spin10_yukawa.py) and [CP conjugation controls](../tests/clifford_yukawa/test_leptogenesis_sign_conventions.py) exercise the consuming mathematics. They do not establish that every future caller will respect the same conventions.

The [matcher](../tools/physics_lint/scan.py) now consumes a unique valid key once. Duplicate keys invalidate every copy. With multiple occurrences, the first in sorted order consumes the exception and the rest fail. A reviewer must inspect all occurrences because the first one may be newly inserted. The [negative controls](../tests/tools/test_physics_lint.py) cover identical and conflicting duplicate entries, repeated same-line operations and reordered findings. A replacement at the same key can still pass. See [scanner governance](scanner-governance.md) for review requirements.
