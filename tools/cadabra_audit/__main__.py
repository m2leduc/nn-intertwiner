"""Emit a fixed algebra audit as JSON. No user expressions or database access."""
from __future__ import annotations

import json
from importlib.metadata import version

from . import derive_coefficients


def main() -> None:
    report = {"cadabra2": version("cadabra2"), "coefficients": derive_coefficients()}
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
