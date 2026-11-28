# SimpleNet experiment configurations

Each YAML file under `experiments/` is the versioned source of truth for one
SimpleNet training and evaluation configuration. The launcher validates the
configuration, resolves paths relative to the SimpleNet repository, prevents
accidental checkpoint reuse, and records provenance beside the run output.

## Run an experiment

Install the small launcher dependency:

```bash
python3 -m pip install -r requirements-experiments.txt
```

Train:

```bash
PYTHON=python3 bash run_resized_imagesize_288.sh
PYTHON=python3 bash run_resized_imagesize_512.sh
```

Evaluate the checkpoint produced by the matching training configuration:

```bash
PYTHON=python3 bash test_resized_imagesize_288.sh
PYTHON=python3 bash test_resized_imagesize_512.sh
```

Inspect a resolved command without launching SimpleNet or creating artefacts:

```bash
python3 scripts/experiment_launcher.py train \
  experiments/xray-garments/resized-288-v1.yaml \
  --dry-run
```

The four root shell scripts are compatibility wrappers. New work should invoke
the launcher directly so the operation and configuration are explicit.

## Naming and versioning

Use a descriptive run identity:

```text
<dataset>-<variant>-<imagesize>-seed<seed>-v<version>
```

Examples:

```text
xray-resized-288-seed0-v1
xray-resized-512-seed0-v1
```

Configurations are immutable once used to produce a reported result. For a
material change, create a new YAML file, increment its version identifier, and
normally assign a new `run.name`. Training refuses to run when its target
`ckpt.pth` already exists; this prevents accidental continuation of a previous
experiment.

## Configuration schema

| Section | Purpose |
|---|---|
| `name` / `description` | Human-readable experiment identity and purpose |
| `dataset` | Parent path, MVTec loader, and dataset variant |
| `run` | Project, group, unique run name, seed, GPU, results root |
| `training` | Batch size, workers, resize compatibility value, and model image size |
| `model` | SimpleNet backbone and model hyperparameters |
| `evaluation` | Evaluation-only behavior such as segmentation images |

The current configurations use the legacy dataset root while the three planned
variants coexist as sibling dataset directories:

```text
experiments ... resized-288-v1.yaml -> ../xray-garments-resized/xray-garments
```

After consolidating the datasets, use:

```text
../xray-garments/
├── simplenet/
│   ├── train/
│   ├── test/
│   └── ground_truth/
├── resized/
│   ├── train/
│   ├── test/
│   └── ground_truth/
└── threshold-adaptive/
    ├── train/
    ├── test/
    └── ground_truth/
```

For that layout, set `dataset.path: ../xray-garments` and set
`dataset.variant` to `simplenet`, `resized`, or `threshold-adaptive`.

## Manifests and artefacts

Each non-dry run writes a unique `run-manifest-<operation>-<timestamp>.json`
inside its results directory. The manifest records:

- resolved command and configuration hashes;
- Git commit, dirty state, and source status;
- dataset path and deterministic file-tree fingerprint;
- Python/platform and key package versions;
- source/target checkpoint paths, hashes, and sizes;
- start/finish timestamps and process exit status.

The manifest is a record, not a replacement for the source YAML. Dataset images,
checkpoints, segmentation images, and logs remain outside version control.

## Unit tests

```bash
python3 -m unittest discover -s tests -p "test_experiment_launcher.py"
```
