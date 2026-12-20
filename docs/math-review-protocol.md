# Reviewing mathematical changes

Start with a specific claim, its domain and the convention used by the caller. Keep review evidence separate from the blackboard. No review tool can assign `SYMBOLIC_PASS` or `FORMALLY_PROVEN`.

## Four review steps

1. **Scan the diff.** For a physics change, run the [scanner checks](scanner-governance.md#reproduce-the-scan) from the checkout root. Resolve authoritative lint findings. Check the scope and reason of every relevant exception. Treat ast-grep matches as leads.
2. **Isolate the computation.** Use Serena's `find_symbol` and `find_referencing_symbols` or local search to trace inputs through the kernel to the first consumer. Record shapes, units, basis, signs and singular cases.
3. **Check the claim.** Derive an independent expected result. Use exact rationals, the local review tools or the existing GAP/SLA and Lean gates. Record inputs and outputs. A timeout, unavailable tool or solver returning unknown leaves the claim unresolved.
4. **Probe the numerics.** Use a local RNG and include a boundary case and a failing control. Check finite values before comparing. Vary the scale, phase or basis, then minimize any counterexample into a domain regression. Select the [affected tests](test-selection.md) under [AGENTS.md §6](../AGENTS.md#6-risk-based-validation-before-completion).

## Domain checks

- **Spin(10)** — Verify the identity at zero, orthogonality and determinant +1. Check complex right nullspaces with conjugation. Check unit Frobenius norms in the kinetic basis and opposite charges for the Higgs and fermion bilinear. Reconstruct the symmetric mass matrix as U diag(m) Uᵀ across scales and check NO and IO labels separately.
- **RG and cosmology** — Rotate both lepton Yukawas by V and the Weinberg operator by V W Vᵀ at both loop orders. Trace the Type-II initial condition −M_L/v² through the thresholds. Check weak and strong washout with fixed CP sign. Check Fierz normalization and the 23/20 and 11/20 hypercharge coefficients in proton decay.
- **SINDy and algebra** — Check ordered products, rational constants, even-grade wedges, single-monomial invariants and signed time steps. Check the exact Lie derivative including denominators and domain restrictions. For branching, check coroot orientation, common U(1) scaling and anomaly coverage across the whole stage.
- **Lean** — Trace the theorem statement back to payload objects and non-vacuity witnesses. Inspect positive and negative guards. Change Python emitters only. Run the static scan, warnings-as-errors build, publication audit and paranoid replay through `intertwiner verify-lean`.

## Local review tools

From the checkout root, install the optional dependencies with `uv pip install -e '.[review]'` and launch `.venv/bin/python -m tools.physics_review_mcp` over stdio. GAP with SLA is required only for branching. The [sample mcp.json](mcp.json) assumes a client supporting `cwd` and a separately installed Serena executable. Replace the absolute checkout paths and enable only the servers needed.

| Tool | Example arguments | Interpretation |
| --- | --- | --- |
| `check_dimensions` | `{"expression":"(p**2+m**2)/v","dimensions":{"p":1,"m":1,"v":1}}` | Mass power 1. Checks natural-unit homogeneity before cancellation. Makes no claim about denominator domains. |
| `check_conservation` | `{"quantity":"x**2+y**2","flow":{"x":"y","y":"-x"}}` | Exact derivative 0 along the supplied autonomous polynomial flow. All symbols must have flow entries. |
| `check_lie_branching` | `{"parent":"A2","subgroup":"A1 + U1","omit":2,"weight":[1,0]}` | Doublet and singlet from one regular Levi deletion. Roots are one-based Bourbaki indices. Rank ≤ 8 and sum of weight labels ≤ 2. |
| `check_smt` | `{"variables":{"x":"Int"},"predicate":[">=",["%","x",3],0]}` | Tests universal validity by solving the negation. Z3 uses Euclidean remainder. Only positive literal moduli are accepted so Python agrees. |

Use up to eight ASCII identifiers beginning with a letter. Expressions accept integers, parentheses, unary minus, addition, subtraction, multiplication and up to two powers with literal exponents 1 through 6. Only dimensions allow division. Conservation uses the project AST and SymPy with degree at most six. No expression is executed as Python. Inputs are limited to 256 characters per expression and 64 Python AST nodes.

SMT uses binary prefix arrays with Int or Real variables, integer constants, arithmetic `+ - * %`, comparisons `= < <= > >=` and Boolean `and or implies`. Check implication premises for satisfiability separately. The solver has two seconds. Each server call runs in a separate worker with an eight-second timeout, extended to 25 seconds for GAP.

## Checking matrix contracts

Use the [production Takagi contracts](matrix-contracts.md) when adding NumPy or PyTorch callers. Test a low-precision input before any cast and a malformed shape that would otherwise broadcast. Check reconstruction, unitarity and mass ordering independently.

## Checking proton-decay operators

Run the [Cadabra audit](cadabra-proton-audit.md) when changing heavy-vector matching, chiral overlaps or pion widths. It checks signed amplitudes and interference alongside the SymPy tensor identity. The offline CI job requires both checks.

## Checking nullable gates

Run `.venv/bin/pytest -q tests/tools/test_gate_predicates.py` with the review extra installed. The [Z3 tests](../tests/tools/test_gate_predicates.py) model grant presence, bridge endpoint and check shape, and algebraic anomaly declarations. Each compares the modeled acceptance predicate with the intended rule, checks that both acceptance and rejection are reachable, and requires a counterexample for a weakened guard. A solver timeout or unknown result fails the test. CI runs these tests after installing the optional review dependencies.

The models treat decoded field types and digest validity as inputs. They do not parse the DDL, verify a certificate's underlying mathematics or model every trigger. PostgreSQL accepts `UNKNOWN` in a `CHECK`, so test an absent key separately from a present JSON null. Pair the solver tests with the [live database tests](../tests/test_integration_live.py) on a disposable initialized database.

```bash
.venv/bin/pytest -q --run-live -m postgres tests/test_integration_live.py \
  -k 'grant or bridge_upgrade or anomaly'
```

Check the test counts. A skipped optional solver or database suite provides no evidence for that part of the review.

## Report each finding

- **Location** — File, symbol, line and revision.
- **Violated invariant** — Equation, conventions and admissible input domain.
- **Verification proof** — Reproducible command, minimal input, expected and observed results, tolerances and limits of the evidence.
- **Minimal fix** — Smallest change that restores the invariant and a regression that fails before the fix.
