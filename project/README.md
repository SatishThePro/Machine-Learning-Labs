# Fashion image classification — individual project

Lab 08 baseline milestone, based on `lab06/project_proposal.md`. Instructor approval remains pending unless separately confirmed.

## Reproduce
From the repository root run `.venv/Scripts/python.exe project/src/run_project.py`. Add `--train` to train fresh weights. Run `project/src/data_pipeline.py` separately to reproduce the data validation and hash.

## Baseline
- Source: fresh project training.
- Test accuracy: 89.94%.
- CPU median single-image latency: 0.1943 ms (in-memory preprocessing, forward and label decoding; excludes disk I/O).
- Serialized FP32 state dictionary: 84,690 bytes.

See `results/metrics.json`, `results/data_validation.json` and `results/failure_cases.csv`. INT8 optimization and deployment selection remain future project work. The baseline was not selected using these test measurements.
