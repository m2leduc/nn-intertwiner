# Selecting local tests

Use the smallest repeatable check that can expose the suspected failure. [AGENTS.md §6](../AGENTS.md#6-risk-based-validation-before-completion) sets the minimum local scope. CI runs the full offline suite with branch coverage on every PR. Local coverage always requires prior user permission.

## Short path

1. Check `git status --short` and `git diff HEAD --name-only`. Include new files and distinguish unrelated work already present. For documentation, verify the changed links, examples and claims. Stop there unless behavior also changed.
2. For a known regression, run its [pytest node ID](https://docs.pytest.org/en/stable/how-to/usage.html) directly. For a local code change, include the owning test file and direct consumers. When the mapping is obvious, skip discovery.
3. If a symbol has multiple consumers, ask for filenames first. Check one more hop at the public entry point if necessary. Widen to the domain or full offline suite when scope remains uncertain. Do not spend a long session reconstructing a call graph.
4. Report the scope and result in one line, including why a wider gate was skipped or required. Reuse a valid run from the same working tree. Run long suites sequentially.

## Offline lookup with existing tools

For the stiff Lyapunov correction, the module regression and its public consumer are the starting points. This query returns paths without dumping function bodies.

```sh
.venv/bin/ast-grep run -l python -p 'propagate_stiff_schur_qr($$$ARGS)' --files-with-matches src tests
rg -l -w 'estimate_lyapunov_spectrum|analyze_jet_trajectories' tests
```

For a compact list of enclosing functions, use this one-hop query. Change the names in the regular expression. It runs independently of the configured physics scan and cannot substitute for that gate.

```sh
.venv/bin/ast-grep scan --report-style short --color never --inline-rules '
id: callers
language: Python
severity: hint
message: $CALLER
rule:
  kind: function_definition
  all:
    - has: {field: name, pattern: $CALLER}
    - has:
        stopBy: end
        kind: call
        has:
          field: function
          regex: "(^|[.])(propagate_stiff_schur_qr|estimate_lyapunov_spectrum)$"
' src tests
```

For this example the query finds two source functions and eight test functions in two test files. The public path goes from `analyze_jet_trajectories` through `estimate_lyapunov_spectrum` to `propagate_stiff_schur_qr`. A focused checkpoint can run the following cases.

```sh
.venv/bin/pytest -q tests/ml_sindy/test_spectral_helpers.py \
  tests/ml_sindy/test_jet_sindy.py::test_resdmd_stiff_schur_qr_dissipative_codim_equivariant_denoiser_and_id_baselines
```

Before handing off a numerical algorithm change, add the owning domain suite and relevant integrations. For example, check [trajectory recovery](../tests/test_integration_rg_clifford_and_gnn.py) and any consumers relying on the changed output. If collection is unclear, use `pytest --collect-only -q` on candidate files. Collection imports test modules, so avoid collecting the entire repository for a trivial edit.

The query matches names syntactically. A same-named method can produce a false match, and a nested call can also match its enclosing function. Aliases, re-exports, strings, callbacks and fixture injection can hide edges. Check old and new names for renames. A deleted symbol cannot be found by querying only the current definition.

## When a language server helps

Use [`tools.pyright_query`](../tools/pyright_query/) when aliases, re-exports or same-named methods leave the cheaper searches ambiguous. **Mypy remains the required type checker.** Pyright is optional for local navigation. CI and the offline tests work without Node or Pyright.

From the repository root, check the local installation. If the virtual environment was rebuilt, install the tested version with npm first. The install needs access to `registry.npmjs.org`. Queries run offline with Node on `PATH`.

```sh
# Only for setup or after rebuilding .venv
npm install --prefix "$PWD/.venv" --no-save --package-lock=false --ignore-scripts --no-audit --no-fund pyright@1.1.414

.venv/node_modules/.bin/pyright --version
test -x .venv/node_modules/.bin/pyright-langserver
```

Choose one query for the question at hand. Give the definition file and a symbol such as `function` or `Class.method`. Each invocation starts a fresh server and follows one hop.

```sh
jet=src/intertwiner/jet_sindy_poincare
.venv/bin/python -m tools.pyright_query callers "$jet/_spectral_helpers.py" propagate_stiff_schur_qr
.venv/bin/python -m tools.pyright_query callers "$jet/diagnostics.py" estimate_lyapunov_spectrum
.venv/bin/python -m tools.pyright_query callees "$jet/diagnostics.py" estimate_lyapunov_spectrum
.venv/bin/python -m tools.pyright_query references "$jet/diagnostics.py" estimate_lyapunov_spectrum --tests-only
```

| Query | LSP operation | What it tells you |
| --- | --- | --- |
| `callers` | `callHierarchy/incomingCalls` | Enclosing functions that call the definition. The first example finds the estimator and five tests. The second finds the analysis entry point and three more tests. |
| `callees` | `callHierarchy/outgoingCalls` | Project functions called by the selected definition. The estimator calls the stiff helper and `eval_F_and_J`. |
| `references` | `textDocument/references` | Use sites, including imports and uses as a value. Omit `--tests-only` to see package re-exports as well. |

Output is sorted and deduplicated by file, one-based line and symbol when present. Call queries show definition lines. References show use lines, so multiple uses on one line count once. Results cover Python files in `src/`, `tests/`, `scripts/` and `tools/`. Use `--tests-only` to filter any query to `tests/`. The default limit is 25 rows. Check stderr for truncation and raise `--limit` if necessary. Exit 0 means there were matches, 1 means none survived filtering, and 2 indicates an error.

The [stdio client](../tools/pyright_query/client.py) supplies `.venv/bin/python` and the `src/` import root. Pyright can answer immediately after initialization with only same-file callers. The client waits until workspace symbol search finds its own class at the expected path before opening the target. This checks discovery but cannot guarantee a complete graph. Queries time out after 30 seconds.

On this checkout the example lookups took roughly 1–3 seconds each and peaked around 400–670 MiB with Pyright 1.1.414. Run them sequentially. Lowering the output limit only reduces the number of rows displayed.

### When to widen the scope

A reference can be an unused import or a mock. A caller may be a fixture or helper. Confirm test node IDs before passing them to pytest. Check the owning tests and follow another hop only when useful. If Pyright is missing, the lookup fails or results are empty, use independent evidence or widen the suite. The [layering test](../tests/test_architecture_invariants.py) checks package direction and cannot establish test reachability.

For shared fixtures, SQL migrations, generated Lean/GAP code, plugin registration and subprocess entry points, use the relevant domain and integration gates even if the graph is empty. For broad or still ambiguous impact, run the full offline suite. A future automated selector should demonstrate that it finds known regressions across these boundaries before it can influence CI.
