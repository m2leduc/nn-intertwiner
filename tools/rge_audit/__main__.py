"""Emit the independent RGE self-certification oracle summary as JSON."""
from __future__ import annotations

import json

from .susy_oracles import run_all_susy_oracles


def main() -> None:
    oracles = run_all_susy_oracles()
    report = {
        "max_oracle_error": max(oracles.values()),
        "oracles": oracles,
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
