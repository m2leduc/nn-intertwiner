from __future__ import annotations

from typing import Any

from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
    canonical_payload_hash,
)
from intertwiner.jet_sindy_poincare import (
    DynamicalInvariantSpec,
    JetDiscoveryArtifacts,
)
from intertwiner.lean4_verifier_plugin import (
    Lean4EnabledGateDispatcher,
    Lean4VerifierPlugin,
    LeanObligationBundle,
    compile_lie_structure_constant_blocks,
)

from .compiler import compile_sindy_conservation_bundle

# =============================================================================
# 4. Payload Helper & Extended Lean4VerifierPlugin / VerificationGateDispatcher
# =============================================================================

def attach_sindy_vector_field(
    discovery: JetDiscoveryArtifacts,
) -> dict[str, Any]:
    """
    Serialize a JetDiscoveryArtifacts DynamicalInvariantSpec payload using the
    official `vector_field_ast` schema field so Lean4ConservationPlugin proves
    algebraic Lie-derivative cancellation over Z without hash/schema divergence.
    """
    spec = discovery.spec
    if spec.vector_field_ast is None:
        spec = spec.model_copy(
            update={"vector_field_ast": dict(discovery.sindy_field.vector_field_asts)}
        )
    return spec.model_dump(mode="json")

class Lean4ConservationPlugin(Lean4VerifierPlugin):
    """
    Extends Lean4VerifierPlugin so DYNAMICAL_INVARIANT artifacts carrying
    `vector_field_ast` emit universal Lean 4 algebraic Lie-derivative cancellation
    proofs over Z (dh/dt = 0) and symmetry-commutator proofs ([L_a, F] = 0)
    alongside Lie/Jacobi proofs.
    """

    def __init__(
        self,
        *,
        verify_symmetries: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.verify_symmetries = verify_symmetries

    def compile_artifact_bundle(
        self, artifact_kind: ArtifactKind, payload: dict[str, Any]
    ) -> LeanObligationBundle:
        if artifact_kind == "DYNAMICAL_INVARIANT":
            spec = DynamicalInvariantSpec.model_validate(payload)
            if spec.vector_field_ast:
                phase_order = [s.name for s in spec.phase_symbols]

                # Also include Lie antisymmetry & Jacobi obligations directly (no string splitting)
                extra_blocks, extra_thms, extra_ax = compile_lie_structure_constant_blocks(spec)

                return compile_sindy_conservation_bundle(
                    spec.vector_field_ast,
                    spec.conserved_invariants,
                    phase_symbol_order=phase_order,
                    symmetry_generators=spec.symmetry_generators,
                    verify_symmetries=self.verify_symmetries,
                    structure_constants=spec.structure_constants or None,
                    extra_tail_blocks=extra_blocks,
                    extra_theorems=extra_thms,
                    extra_axioms=extra_ax,
                )

        return super().compile_artifact_bundle(artifact_kind, payload)

    def verify_sindy_discovery(
        self,
        discovery: JetDiscoveryArtifacts,
        *,
        current_epistemic_state: str = "SYMBOLIC_PASS",
        require_symbolic_pass: bool = True,
    ) -> GateEvaluationResult:
        """Direct convenience hook for verifying JetDiscoveryArtifacts from jet_sindy_poincare.py."""
        payload = attach_sindy_vector_field(discovery)
        c_hash = canonical_payload_hash("DYNAMICAL_INVARIANT", payload)
        return self.verify_artifact(
            canonical_hash=c_hash,
            artifact_kind="DYNAMICAL_INVARIANT",
            payload=payload,
            current_epistemic_state=current_epistemic_state,
            require_symbolic_pass=require_symbolic_pass,
        )

class Lean4ConservationDispatcher(Lean4EnabledGateDispatcher):
    """Drop-in VerificationGateDispatcher wired with Lean4ConservationPlugin."""

    def __init__(
        self,
        *,
        lean_plugin: Lean4ConservationPlugin | None = None,
        auto_promote_to_lean4: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lean_plugin=lean_plugin or Lean4ConservationPlugin(),
            auto_promote_to_lean4=auto_promote_to_lean4,
            **kwargs,
        )
