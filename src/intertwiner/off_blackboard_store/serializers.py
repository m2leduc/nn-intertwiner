from __future__ import annotations

from .serializers_jet import _JetArtifactStoreMixin


class _DomainArtifactStoreMixin(_JetArtifactStoreMixin):
    """Domain-specific NPZ/Parquet serializers mixed into LocalArtifactStore."""
