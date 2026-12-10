from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import BlobIntegrityError, BlobRecord, _atomic_create_binary, _hash_canonical_parts
from .serializers_jet import _JetArtifactStoreMixin


class _DomainArtifactStoreMixin(_JetArtifactStoreMixin):
    """Domain-specific NPZ/Parquet/PyTorch serializers mixed into LocalArtifactStore."""

    @staticmethod
    def _hash_neural_checkpoint(state_dict: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
        import torch

        tensor_specs: list[list[Any]] = []
        bufs: list[bytes] = []
        for k in sorted(state_dict.keys()):
            t = state_dict[k]
            if not isinstance(t, torch.Tensor):
                raise BlobIntegrityError(
                    f"Expected torch.Tensor for checkpoint key {k!r}, got {type(t).__name__}"
                )
            t_cpu = t.detach().cpu().contiguous()
            if (t_cpu.is_floating_point() or t_cpu.is_complex()) and not bool(
                torch.isfinite(t_cpu).all()
            ):
                raise ValueError(f"Non-finite tensor values in {k!r} cannot be content-hashed.")
            tensor_specs.append([k, str(t_cpu.dtype), list(t_cpu.shape)])
            bufs.append(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        hash_meta = {"metadata": dict(meta), "tensors": tensor_specs}
        return _hash_canonical_parts("NEURAL_CHECKPOINT", hash_meta, bufs)

    def put_neural_checkpoint(
        self,
        state_dict: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> BlobRecord:
        """Persist a PyTorch state_dict as a content-addressed NEURAL_CHECKPOINT (.pt) blob."""
        import torch

        if not isinstance(state_dict, Mapping) or not state_dict:
            raise ValueError("state_dict must be a non-empty mapping of tensor names to tensors.")
        cpu_sd: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if not isinstance(k, str):
                raise TypeError(f"Checkpoint state_dict keys must be str, got {type(k).__name__}")
            if not isinstance(v, torch.Tensor):
                raise TypeError(
                    f"Checkpoint state_dict value for {k!r} must be torch.Tensor, got {type(v).__name__}"
                )
            cpu_sd[k] = v.detach().cpu().contiguous()

        meta = dict(metadata or {})
        blob_hash = self._hash_neural_checkpoint(cpu_sd, meta)
        if self.exists(blob_hash):
            return self.get_record(blob_hash)

        data_path = self._data_path(blob_hash, "pt")
        with _atomic_create_binary(data_path) as fh:
            torch.save(cpu_sd, fh)
        return self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="NEURAL_CHECKPOINT",
            storage_format="pt",
            data_path=data_path,
            metadata=meta,
        )

    def load_neural_checkpoint(
        self, blob_hash: str, *, verify_hash: bool = True
    ) -> dict[str, Any]:
        """Load a NEURAL_CHECKPOINT (.pt) blob with weights_only=True and verify its SHA-256 hash."""
        import torch

        rec = self.get_record(blob_hash)
        if rec.blob_kind != "NEURAL_CHECKPOINT":
            raise TypeError(f"Expected NEURAL_CHECKPOINT, got {rec.blob_kind}")
        data_path = self._resolve_rel_path(rec.rel_path)
        if verify_hash and data_path.stat().st_size != rec.byte_size:
            raise BlobIntegrityError(
                f"NEURAL_CHECKPOINT byte_size mismatch for {blob_hash}: "
                f"expected {rec.byte_size}, got {data_path.stat().st_size}"
            )
        loaded = torch.load(data_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise BlobIntegrityError(
                f"NEURAL_CHECKPOINT payload for {blob_hash} must be a dict, got {type(loaded).__name__}"
            )
        if verify_hash:
            recomputed = self._hash_neural_checkpoint(loaded, rec.metadata)
            if recomputed != blob_hash:
                raise BlobIntegrityError(
                    f"NEURAL_CHECKPOINT hash mismatch: expected {blob_hash}, got {recomputed}"
                )
        return loaded
