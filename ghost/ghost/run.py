"""One-command runner for The Ghost Population add-on: python -m ghost.run"""

from __future__ import annotations

import json

from ghost.clean import clean_all_data
from ghost.pipeline import run_full_ghost_pipeline


def main() -> None:
    print("[1/2] Cleaning Ghost Population CSVs...")
    clean_report = clean_all_data()
    print(
        f"      Cleaned {clean_report['tables']['surveys']['rows_after']} surveys, "
        f"{clean_report['tables']['detector_outputs']['rows_after']} detector rows."
    )

    print("[2/2] Running Grouped CV, Full Occupancy Model, Bootstrap & Priority Ranking...")
    summary = run_full_ghost_pipeline()
    print("      Done! Outputs saved to ghost/outputs/:")
    print("      - occupancy.csv, losses.csv, site_priority.csv, cv_metrics.json, cleaning_report.md")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
