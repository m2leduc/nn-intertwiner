# Physics scanner governance

A green lint gate answers a narrow question. Did the configured checks find a recognized violation outside a reviewed exception? It does not establish a physical invariant. For example, a transpose on a Majorana tensor may be essential for covariance even though the same spelling elsewhere signals a missing conjugate.

This guide records what runs, how to challenge it, and what remains dependent on human review. [AGENTS.md §6](../AGENTS.md#6-risk-based-validation-before-completion) sets contributor policy. [The review protocol](math-review-protocol.md) describes how to turn a lead into a reproducible finding.

## Two kinds of evidence

| Layer | Scope and implementation | Effect |
| --- | --- | --- |
| [Physics lint](../tools/physics_lint/scan.py) | Python files under `src/intertwiner` and `scripts`, plus SQL under `src/intertwiner/sql`. Python AST analysis and a separate textual SQL check. | [CI](../.github/workflows/ci.yml) runs the CLI and [architecture tests](../tests/test_architecture_invariants.py) check the result. Violations, stale exceptions and invalid reasons fail the gate. |
| [ast-grep](../sgconfig.yml) | The CI command scans `src scripts` with [Python rules](../tools/ast_grep/rules/). Individual rules can restrict paths further. | [Fixtures](../tools/ast_grep/rule-tests/) must pass. Current hints and warnings are review leads. CI still observes command failures. |
| Mathematical verification | Domain tests, independent numerical controls, exact algebra and applicable external verifiers. | Evaluate the actual claim under its stated conventions. Neither scanner can award `SYMBOLIC_PASS` or `FORMALLY_PROVEN`. |

The default production scans exclude `tests` and `tools`. Changes there still need review. For example, a regression test checking the determinant of a small rotation is a legitimate control for the determinant rule.

## Reproduce the scan

Run from the checkout root. Use the virtual environment's `ast-grep` executable because the system `sg` may be unrelated.

```sh
.venv/bin/python -m tools.physics_lint
.venv/bin/ast-grep test --skip-snapshot-tests
.venv/bin/ast-grep scan --inspect summary src scripts
```

For a scanner change, also run the [Python fixtures](../tests/tools/test_physics_lint.py) and the architecture gate.

```sh
.venv/bin/pytest -q tests/tools/test_physics_lint.py tests/test_architecture_invariants.py::test_physics_lint_rules_clean
```

For an exception audit, run `.venv/bin/python -m tools.physics_lint --no-allowlist --json` separately. Exit status 1 is expected when raw findings exist. Inspect the JSON and distinguish a finding from a tool failure. Never mask a failure in the normal gate.

For a compact review, redirect `.venv/bin/ast-grep scan --inspect summary --json=compact src scripts` to a local file. Compare the same command and tool version on both revisions. Group by rule, file and enclosing symbol. Retain the full output for inspection. Use `--inspect entity` to investigate unexpected changes in scope. Counts include overlapping matches and can include untracked files.

## What the enforced rules can establish

| [Rule](../tools/physics_lint/rules.py) | Signal | Remaining question |
| --- | --- | --- |
| PL001 | Recognized SVD right-vector tail slices without conjugation | Is the matrix real by construction? Reassignment, aliases and different slice forms can defeat name tracking. |
| PL002 | A three-way SVD assignment retains left vectors and discards the right factor | Is this a range basis, a Dirac rotation, or an incomplete Takagi factorization? Check how the result is used. |
| PL003 | Recognized explicit matrix inverses | Is a solve possible? If a small inverse is reused, verify conditioning and singular rejection. |
| PL004 | Certain numeric SQL `COALESCE` comparisons where NULL satisfies `=`, `!=` or `<>` | The matcher does not model general SQL or three-valued logic. Test missing, NULL and malformed inputs against the actual gate. |
| PL005 | Literal `torch.load` call without explicit `weights_only=True` | The matcher cannot resolve every alias, wrapper or data source. Review the loader and the trust boundary. |

### Exceptions and their limits

The [allow-list](../tools/physics_lint/allowlist.py) records rule ID, repository path, qualified scope, detail and reason. The first four fields form the key. The [matcher](../tools/physics_lint/scan.py) checks that each key is used and reasons contain at least 20 characters after trimming. It cannot verify the reason.

The December 2026 [operation-by-operation audit](physics-lint-audit.md) found **13 entries**. Three PL001 cases rely on real-valued nullspaces. Nine PL002 cases use range bases, Dirac rotations or intermediate Takagi seeds. The single PL003 case reuses a [Cartan inverse](../src/intertwiner/clifford_spinor_bridge/witten.py) after a singular-value check. These justifications depend on the input types, callers and subsequent operations remaining valid.

**One-to-one matching.** At `3d2f758`, two synthetic `torch.linalg.svd(M)` assignments in `_svd_ascending` both passed with one exception. The matcher now consumes each valid key once and rejects every copy of a duplicate key. A repeated occurrence fails even on the same line. Unused entries still fail as stale.

**Remaining limits.** Inspect all occurrences, their producers and their consumers. Matching order cannot establish which occurrence was reviewed. Details can be shortened to 80 characters. Replacing an expression at the same key or changing an upstream dtype can evade the check. Require a reason, a regression or independent calculation, and explicit approval for any exception change.

## Advisory review record

The December 2026 scan using ast-grep 0.51.4 found 48 hints before the stiff Lyapunov correction and 47 afterward. The latter working tree included the F1 changes on top of `ca3d7b2`. The scan reported 211 files, eight effective rules, 17 files with findings and 46 distinct matching lines. The snapshot included an untracked script. These figures document one run and are **not acceptance thresholds**.

| Advisory rule | After F1 | Disposition and limits |
| --- | ---: | --- |
| [Flavor transpose](../tools/ast_grep/rules/flavor-transpose-without-conj.yml) | 27 | Retain the reviewed transposes. Majorana congruences, Takagi reconstruction and bilinear actions need ordinary transposes. The rule is path-restricted and cannot infer representation conventions. |
| [Rational quantization](../tools/ast_grep/rules/unguarded-rational-quantization.yml) | 8 | Six sites already guard finiteness. F2 and F3 below need further work. The syntax match cannot prove a guard dominates a call. |
| [Exponential range](../tools/ast_grep/rules/unclamped-math-exp.yml) | 6 | Three log-grid reconstructions have an upper bound of 20,000 under normal integration inputs. Check the zero-beta limit in proton decay for custom spectra and the two RG scale conversions in F5. A nested `min` alone cannot prove a safe bound. |
| [General eigensolver](../tools/ast_grep/rules/general-eig-on-possibly-hermitian.yml) | 3 | The commutant, adjoint action and Koopman operator may be non-Hermitian. Preserve the general solver. F1 arose in the surrounding algorithm. |
| [Norm division](../tools/ast_grep/rules/unguarded-norm-division.yml) | 3 | Canonical Clifford operators are nonzero by construction. Two legacy buffer divisions deserve explicit validation under F4. An epsilon floor can conceal invalid input. |
| [Determinant](../tools/ast_grep/rules/direct-determinant.yml), [cancellation](../tools/ast_grep/rules/expm1-log1p-cancellation.yml), [numeric defaults](../tools/ast_grep/rules/falsy-zero-numeric-default.yml) | 0 | No recognized production matches. Equivalent spellings, aliases and unscanned paths remain possible. |

### Evidence behind the decisions

- **Transpose control.** With 32 random complex basis changes, the largest relative covariance error in the checked Majorana, Weinberg and intermediate-stage beta terms was below `9e-15`. A deliberately substituted adjoint in the Weinberg expression reached `0.9072`. See the [covariance properties](../tests/rg_cosmo/test_rg_flow_properties.py) and [stage tests](../tests/rg_cosmo/test_spin10_unification_and_cosmo.py). Covariance alone cannot establish the beta coefficients.
- **F1 — corrected in the reviewed tree.** For the constant Jacobian `[[-2,0],[513,-1]]` over two time units with an identity tangent frame, two steps gave leading finite-time growth `-1` while four gave `+2.04743122`. Both spectra summed to `-3`. The [new regression](../tests/ml_sindy/test_spectral_helpers.py) checks individual growth rates and time refinement against an analytic solution. The [propagator](../src/intertwiner/jet_sindy_poincare/_spectral_helpers.py) now retains coupling through exponential QR. This example shows why a trace-only check is insufficient.
- **F2 — charge reconstruction.** The [fallback](../src/intertwiner/clifford_spinor_bridge/decomposition.py) accepted `0.99996` as exactly 1 despite a requested relative tolerance of `1e-5`. Recheck finiteness and tolerance after fallback. The probe did not demonstrate false anomaly acceptance.
- **F3 — training features.** With 16 equally spaced inputs on [0, 1] and a constant derivative of `1e200`, [term feature extraction](../src/intertwiner/sindy_training_generator/features.py) returned three non-finite residual features. This stress case warrants scale-safe norms and output validation. Its frequency in generated data is unknown.
- **F4 — legacy VEV decomposition.** Zeroing the canonical right-handed buffer reduced three returned matrices to one in the [legacy path](../src/intertwiner/spin10_yukawa_blackboard/models.py). Prefer rejecting invalid buffers. Ordinary optimizer fits supply separated components.
- **F5 — RG diagnostics.** At log scale 710, [error formatting](../src/intertwiner/rg_gauge_yukawa/rge.py) raised an overflow while reporting invalid input. A scale of 40 produced the intended validation error. Report the log scale directly for out-of-range inputs.

F2–F5 were open observations at review time. This record does not suppress them or claim that a later revision still reproduces them.

### Follow-up after the five findings

By `3d2f758`, [F2](../tests/clifford_yukawa/test_spinor_decomposition.py), [F3](../tests/ml_sindy/test_sindy_term_features.py), [F4](../tests/clifford_yukawa/test_yukawa_vev_decomposition.py) and [F5](../tests/rg_cosmo/test_rg_scales.py) had regression tests. The scan returned 43 hints. F3 still matches despite a finiteness guard, and the RG scale property still matches despite rejecting unrepresentable conversions.

The [proton-decay follow-up](../tests/rg_cosmo/test_proton_decay_factors.py) reproduced a precision loss near zero beta and overflow in a synthetic spectrum. None of the 56 intermediate coefficients across the four chains and both bidoublet and Sigma switches vanishes. The [implementation](../src/intertwiner/spin10_unification_proton/proton_decay.py) now sums logarithms and rejects unrepresentable factors. The exponential still matches the hint. Clamping it would change the predicted lifetime. The total remained 43, although the matched operation changed.

### F6 — Weak-washout decay completion

At `140b528`, three exponential hints led to a [synthetic two-flavor regression](../tests/rg_cosmo/test_boltzmann.py). With thermal initial abundance and `K1 = 1e-10`, the cutoff at `z = 20000` left `N1 = 0.97959`. The evaluator accepted a predicted-to-observed baryon asymmetry ratio of 0.75552 in the window [0.25, 4]. Independent DOP853 integration of the same equations in log z gave 0.75554 there and 38.16161 at both 1.2 million and 1.5 million. This establishes a numerical false pass for the synthetic boundary. Its incidence in viable fits is unknown.

The [solver](../src/intertwiner/spin10_leptogenesis_cosmo/boltzmann.py) now reaches at least `12 / sqrt(K)` for positive K, rejects remaining abundance above `1e-18`, and integrates the residual ΔL = 2 washout analytically. Exactly zero K leaves the population unchanged. For zero initial abundance, evolving `Delta - eps N1` avoids cancellation of production against decay. The regression checks the quadratic weak limit independently. These checks address the integration endpoint. They do not certify the model or bound all time-discretization errors.

The working-tree scan after F6 reported **44 hints** across 212 scanned files. Three grid exponentials moved with the solver. Their arguments are bounded by the log of the finite endpoint, even for the smallest positive binary64 K. A fourth hint, `exp(-depth)`, runs only for finite depth above `1e-6`. It can decay to zero without overflowing. All four remain visible.

### F7–F9 — Rational coefficients and SINDy fitting

At `bbef280`, each of the seven rational quantization matches had a finite-value check. Inspecting support selection, conversion and evaluation together exposed three failure modes.

**F7 — Lost terms.** For 32 equally spaced samples on [0, 1] with `x = t²/2` and `y = 1e20 t`, the fitted equation for x was zero. The selected coefficient `1e-20` had rounded to zero at the denominator limit. This made x spuriously conserved in the emitted field. The global relative residual of `1.64e-16` concealed complete loss of that equation. The [regression](../tests/ml_sindy/test_sindy_fitting.py) checks the coefficient, symbolic equation, hash and predictions together. [Fitting and symmetry extraction](../src/intertwiner/jet_sindy_poincare/basis.py) now construct each numeric row and its AST from the same rationals. A small regression residual alone cannot establish an exact conservation law.

**F8 — Non-finite intermediate results.** A constant derivative of `1e154` overflowed the squared norm, yielding a zero equation and a NaN residual. Separately, the comparison `abs(c) > coeff_tol` silently discarded an active NaN. [STLSQ](../src/intertwiner/jet_sindy_poincare/_regression.py) now accumulates norms with `hypot` and checks weights before thresholding. [Fit results](../src/intertwiner/jet_sindy_poincare/sindy.py) include `residual_l2_by_coordinate` in symbol order, with absolute error for identically zero targets. A deliberately underfit constant model on the F7 trajectory has global error below `1e-12` and relative error about 0.512 on x. These diagnostics do not set an acceptance threshold.

**F9 — Invalid controls.** A NaN tolerance let strict reconstruction accept `0.99996` as 1 with a denominator limit of 120. A NaN magnitude bound admitted `1e14`. The [shared converter](../src/intertwiner/blackboard_ast/models.py) now validates the controls before returning zero and checks each approximation against the requested relative tolerance. The [boundary tests](../tests/core/test_rational_quantization.py) cover invalid limits and subnormal values. See the [conversion policies](blackboard-schema.md#key-exprast-design-guarantees) for the distinction between strict reconstruction and quantization.

The working-tree scan after F7–F9 reported **40 hints** across 213 files. Six denominator searches in three paths became two searches in the shared converter. The third remaining rational hint is in training feature extraction. The rule matches `Fraction(...).limit_denominator(...)`. It cannot see the conversion of a tiny measurement from its round-tripping decimal, so that fallback needs independent tests. No suppressions or rule changes were used.

## Review the scanner itself

1. Compare the [CI commands](../.github/workflows/ci.yml), scan roots, [configuration](../sgconfig.yml), rule paths, severities and ignore files. Check for disabled rules, filters, narrower globs, swallowed exit statuses and missing fixtures. A zero skipped-file count cannot establish that every intended file was discovered.
2. Look for inline suppression comments, relocated code, aliases and new wrappers. A temporary control matched `np.linalg.det(A)`. An inline `ast-grep-ignore` directive suppressed the same operation and a direct import of `det` escaped the rule. Review these cases even if the count improves.
3. Require a known violation and a legitimate control for changed detectors. For numerical findings preserve an independent mathematical test. Record the location, invariant, input, expected and observed behavior, and proposed disposition.
4. Keep raw findings visible. There is **no project ast-grep allow-list or automatic baseline**. If a reviewed summary is introduced, separate new, changed, unchanged and resolved occurrences. Require human review of changed assumptions and baseline edits. Never regenerate acceptance from a clean-looking count.

Human approval in [AGENTS.md](../AGENTS.md#scanner-governance) is a contributor rule. The scanner cannot authenticate approval. Enforcing reviewer ownership through protected branches, publishing scan artifacts and checking scan inventories would be additional controls. This repository's current workflow does not establish those guarantees.
