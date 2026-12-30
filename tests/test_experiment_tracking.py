import json

from experiment_tracking import begin_experiment_run, finish_experiment_run


def test_resume_preserves_original_config_and_accumulates_run_metadata(tmp_path):
    log_dir = tmp_path / "logs" / "baseline"
    log_dir.mkdir(parents=True)
    baseline_config = {"max_iterations": 1001}
    metadata, run, metadata_path = begin_experiment_run(
        str(log_dir),
        {"exp_name": "baseline", "max_iters": 1001},
        baseline_config,
        resumed_from=None,
    )
    finish_experiment_run(metadata, run, metadata_path, 100.0, 1, completed=False)

    resumed_config = {"max_iterations": 400}
    metadata, run, metadata_path = begin_experiment_run(
        str(log_dir),
        {"exp_name": "baseline", "max_iters": 400},
        resumed_config,
        resumed_from="logs/baseline/model_600.pt",
    )
    finish_experiment_run(metadata, run, metadata_path, 50.0, 2, completed=True)

    assert json.loads((log_dir / "config.json").read_text()) == baseline_config
    assert json.loads((log_dir / run["config_file"]).read_text()) == resumed_config

    saved = json.loads(metadata_path.read_text())
    assert saved["max_iters"] == 1001
    assert saved["elapsed_seconds"] == 150.0
    assert saved["nan_rewards_zeroed"] == 3
    assert saved["resume_runs"][0]["max_iters"] == 400
    assert saved["resume_runs"][0]["status"] == "completed"


def test_fresh_run_records_actual_log_name_and_completion(tmp_path):
    log_dir = tmp_path / "logs" / "auto_named_run"
    log_dir.mkdir(parents=True)
    metadata, run, metadata_path = begin_experiment_run(
        str(log_dir), {"exp_name": log_dir.name}, {}, resumed_from=None
    )
    finish_experiment_run(metadata, run, metadata_path, 12.34, 0, completed=True)

    saved = json.loads(metadata_path.read_text())
    assert saved["exp_name"] == "auto_named_run"
    assert saved["elapsed_seconds"] == 12.3
    assert saved["status"] == "completed"
