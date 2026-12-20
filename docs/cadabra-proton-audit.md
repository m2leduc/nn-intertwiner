# Cadabra audit of gauge-mediated proton decay

The audit checks the relative signs of the two heavy-vector exchanges before the amplitudes are squared. A wrong relative sign can turn destructive interference into constructive interference even when the magnitude of each term is correct.

## Running the check

Use the project's Python 3.12 development environment on Linux. The [pinned wheel hashes](../tools/cadabra_audit/requirements.txt) cover x86-64 and aarch64. From the repository root, install once and repeat after cleaning `build/`.

```bash
uv pip install --python .venv/bin/python --target build/cadabra-audit \
  --only-binary :all: --no-deps --require-hashes -r tools/cadabra_audit/requirements.txt

CADABRA_AUDIT_REQUIRED=1 .venv/bin/pytest -q \
  tests/tools/test_cadabra_proton_decay.py tests/rg_cosmo/test_proton_decay_factors.py
```

The [Cadabra 2.6.1 Python wheel](https://pypi.org/project/cadabra2/2.6.1/) on CPython 3.12 Linux x86-64 is 2,422,234 bytes compressed and occupied about 6.7 MiB locally. The wheel includes Jupyter integration. Its full dependency set includes IPython kernel and plotting packages. The isolated install deliberately omits dependency resolution for this limited algebra workload. The project environment already supplies SymPy and mpmath. This setup does not configure notebooks, the GUI or the native command-line client.

The [offline CI job](../.github/workflows/ci.yml) installs the isolated wheel and requires the tests on every run. Ordinary local pytest runs discover the audit automatically when the directory exists. If it is absent the tests skip locally unless `CADABRA_AUDIT_REQUIRED=1` is set. A broken installation, a mismatched version, or a timeout fails the check. Reviewers can inspect the exact coefficients separately.

```bash
PYTHONPATH=build/cadabra-audit .venv/bin/python -m tools.cadabra_audit
```

## What runs where

| Location | Responsibility |
| --- | --- |
| [Cadabra algebra](../tools/cadabra_audit/__init__.py) | Eliminates a heavy vector and matches six weak components to scalar operators. All expressions are fixed. It imports neither the production package nor the SymPy reference test. |
| [Comparison tests](../tests/tools/test_cadabra_proton_decay.py) | Run the algebra once in a separate Python process with a 15-second timeout. Read signed coefficients from JSON, rotate the currents and compare with the production widths. |
| [Existing SymPy tests](../tests/rg_cosmo/test_proton_decay_factors.py) | Check all 16 Weyl tensor components and the minimal symmetric flavor limit independently of Cadabra. |
| [Production calculator](../src/intertwiner/spin10_unification_proton/proton_decay.py) | Computes flavor overlaps, running factors, widths and lifetimes. No Cadabra import, subprocess or dependency is added to production. |

The [project wheel](../pyproject.toml) ships the package under `src/`. Cadabra and the audit stay outside it. No audit result changes a blackboard state or grants formal verification.

## Starting assumptions

The gauge currents and their weak and color index assignments follow [Nath and Fileviez Pérez, equations 12–14 and 20–22](https://arxiv.org/pdf/hep-ph/0601023#page=19). They are inputs to this audit. The fourth operator, with a charge-conjugate neutrino singlet, is outside the calculator's three light-neutrino final states. The audit does not derive the gauge generators or their normalization from a Spin(10) representation.

Take a complex massive vector with conjugate components $X,Y$, even current sources $J,K$ and coupling $h=g/\sqrt{2}$. Neglect derivatives at tree level. Cadabra substitutes $X=-h K/M^2$ and $Y=-h J/M^2$ into $M^2 X Y+h(XJ+YK)$ and checks that the result is $-g^2 JK/(2M^2)$. Apply this step to each exchanged boson with its own mass.

## Weyl and color conventions

Use metric $(+,-,-,-)$ and $\bar\sigma^\mu=(1,-\vec\sigma)$. The two entries of each field are [anticommuting components](https://cadabra.science/manual/AntiCommuting.html). Cadabra expands the four components of each current, orders the Grassmann factors, canonicalizes the antisymmetric color and weak tensors, and collects exact terms. The audit compares every monomial with the scalar basis $(rs)(tu)$, where $(rs)=r_1s_2-r_2s_1$. A zero basis or unmatched residual fails.

The symbols $U,D,E$ denote conjugate singlet fields and $(Q,P)$ and $(N,L)$ the quark and lepton doublets. The first and third fields in each vector product are dotted. The color labels are renamed to the same external order before canonicalization. Operator III reverses the weak slots relative to II. The algebra uses explicit two-component currents so these choices remain visible.

| Operator | Vector field order | Color order | Weak slots | Scalar basis | Coefficient in units of $g^2/M^2$ |
| --- | --- | --- | --- | --- | ---: |
| I, up first | U Q E P | i j k | a b | (UE)(QP) | +1 |
| I, down first | U P E Q | i k j | b a | (UE)(QP) | +1 |
| II, charged | U Q D L | i j k | a b | (UD)(QL) | +1 |
| III, charged | D Q U L | k j i | b a | (UD)(QL) | +1 |
| II, neutral | U P D N | i j k | b a | (UD)(PN) | −1 |
| III, neutral | D P U N | k j i | a b | (UD)(PN) | −1 |

Both neutral terms carry the same minus sign in this convention. A common phase drops out of the width. The relative sign within each channel survives. The sign of the scalar projection includes the fermion reordering, which the bare [Weyl tensor identity](physics-engines.md#fierz-normalization-for-proton-decay) alone does not address.

## What the numerical comparison establishes

Two deterministic sets of complex unitary rotations define Yukawa matrices with nondegenerate singular values. The reference contracts the known mass eigenvectors directly. Production recovers its own rotations by SVD. The tests compare the electron and muon neutral-pion widths and the inclusive antineutrino charged-pion width with unequal heavy masses. The reference sums the three neutrino probabilities explicitly, while production eliminates the neutrino rotation by unitarity.

A separate fixture makes the charged-lepton left-channel contributions $-1/\sqrt{10}$ and $+1/\sqrt{10}$ at equal masses. They must cancel. Doubling the second heavy mass suppresses its term by four and restores a nonzero amplitude. The other chirality can still contribute to the total width.

The comparisons reuse the running factors, masses and lattice input of the production calculation. They test matching to that scalar convention. They do not validate the nonperturbative matrix element, derive the running, establish arbitrary flavor identities symbolically or verify higher-order corrections.
