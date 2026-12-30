"""Persist per-run metadata without losing the original configuration on resume."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def begin_experiment_run(
    log_dir: str,
    run_info: dict[str, Any],
    runner_config: dict[str, Any],
    resumed_from: str | None,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Save a run's config and append its metadata when resuming."""
    directory = Path(log_dir)
    config_path = directory / "config.json"
    metadata_path = directory / "experiment.json"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    if resumed_from and config_path.exists():
        config_name = f"resume_{run_id}_config.json"
    else:
        config_name = "config.json"

    (directory / config_name).write_text(
        json.dumps(runner_config, indent=2, ensure_ascii=False, default=str) + "\n"
    )

    run_record = {
        **run_info,
        "run_id": run_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "resumed_from": resumed_from,
        "config_file": config_name,
        "status": "running",
    }

    if resumed_from and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        metadata.setdefault("resume_runs", []).append(run_record)
    else:
        metadata = run_record

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n"
    )
    return metadata, run_record, metadata_path


def finish_experiment_run(
    metadata: dict[str, Any],
    run_record: dict[str, Any],
    metadata_path: Path,
    elapsed_seconds: float,
    nan_rewards_zeroed: int,
    completed: bool,
) -> None:
    """Persist elapsed time and outcome while retaining earlier run records."""
    elapsed = round(elapsed_seconds, 1)
    run_record.update({
        "elapsed_seconds": elapsed,
        "nan_rewards_zeroed": nan_rewards_zeroed,
        "status": "completed" if completed else "failed_or_interrupted",
    })

    if run_record is not metadata:
        metadata["elapsed_seconds"] = round(
            float(metadata.get("elapsed_seconds", 0.0)) + elapsed, 1
        )
        metadata["nan_rewards_zeroed"] = (
            int(metadata.get("nan_rewards_zeroed", 0)) + nan_rewards_zeroed
        )
        metadata["last_resumed_from"] = run_record["resumed_from"]

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n"
    )
