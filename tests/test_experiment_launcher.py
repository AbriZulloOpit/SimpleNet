import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml


SIMPLE_NET_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMPLE_NET_ROOT / "scripts"))

import experiment_launcher as launcher


def experiment_config(dataset_path: Path, run_name: str = "resized-288-v1") -> dict:
    return {
        "version": 1,
        "name": run_name,
        "dataset": {
            "path": str(dataset_path),
            "variant": "resized",
            "loader": "mvtec",
        },
        "run": {
            "project": "project",
            "group": "group",
            "name": run_name,
            "seed": 0,
            "gpu": 0,
            "results_path": "results",
        },
        "training": {
            "batch_size": 2,
            "num_workers": 1,
            "imagesize": 288,
        },
        "model": {
            "backbone": "wideresnet50",
            "layers": ["layer2", "layer3"],
            "pretrain_embed_dimension": 1536,
            "target_embed_dimension": 1536,
            "patchsize": 3,
            "meta_epochs": 5,
            "embedding_size": 256,
            "gan_epochs": 4,
            "noise_std": 0.015,
            "dsc_hidden": 1024,
            "dsc_layers": 2,
            "dsc_margin": 0.5,
            "pre_proj": 1,
        },
        "evaluation": {"save_segmentation_images": True},
    }


class ExperimentLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "main.py").write_text("", encoding="utf-8")
        (self.root / "datasets" / "resized" / "train" / "good").mkdir(
            parents=True
        )
        (self.root / "datasets" / "resized" / "test" / "good").mkdir(
            parents=True
        )
        (self.root / "datasets" / "resized" / "train" / "good" / "001.png").write_bytes(
            b"image"
        )
        self.config_path = self.root / "experiment.yaml"

    def tearDown(self):
        self.tempdir.cleanup()

    def write_config(self, **updates):
        config = experiment_config(self.root / "datasets")
        config.update(updates)
        self.config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        return config

    def load_config(self):
        return launcher.load_experiment(self.config_path, self.root)

    def test_builds_train_and_test_commands_from_one_config(self):
        self.write_config()
        config = self.load_config()

        train = launcher.build_command("train", config, self.root, "python")
        test = launcher.build_command("test", config, self.root, "python")

        self.assertIn("--imagesize", train)
        self.assertEqual(train[train.index("--imagesize") + 1], "288")
        self.assertIn("resized", train)
        self.assertEqual(train.count("-le"), 2)
        self.assertIn("--test", test)
        self.assertIn("--save_segmentation_images", test)
        self.assertIn("resized-288-v1-test", test)

    def test_rejects_missing_required_field(self):
        config = self.write_config()
        del config["model"]["noise_std"]
        self.config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )

        with self.assertRaisesRegex(
            launcher.ExperimentError, "model.noise_std"
        ):
            self.load_config()

    def test_training_rejects_existing_checkpoint(self):
        self.write_config()
        config = self.load_config()
        checkpoint = launcher.checkpoint_path(config, "train", self.root)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"existing")

        with self.assertRaisesRegex(launcher.ExperimentError, "already exists"):
            launcher.prepare_checkpoints("train", config, self.root)

    def test_evaluation_requires_training_checkpoint_and_copies_it(self):
        self.write_config()
        config = self.load_config()

        with self.assertRaisesRegex(launcher.ExperimentError, "was not found"):
            launcher.prepare_checkpoints("test", config, self.root)

        source = launcher.checkpoint_path(config, "train", self.root)
        source.parent.mkdir(parents=True)
        source.write_bytes(b"checkpoint")
        prepared = launcher.prepare_checkpoints("test", config, self.root)

        target = Path(prepared["target"])
        self.assertEqual(target.read_bytes(), b"checkpoint")

    def test_manifest_contains_reproducibility_metadata(self):
        self.write_config()
        config = self.load_config()
        command = launcher.build_command("train", config, self.root, "python")

        manifest = launcher.create_manifest("train", config, command, self.root)

        self.assertEqual(manifest["status"], "running")
        self.assertEqual(manifest["experiment"]["name"], "resized-288-v1")
        self.assertIn("resolved_config_sha256", manifest["experiment"])
        self.assertIn("fingerprint", manifest["dataset"])
        self.assertIn("commit", manifest["git"])
        self.assertIn("python", manifest["environment"])
        self.assertEqual(manifest["command"], command)

    def test_resized_configs_have_distinct_runs_and_sizes(self):
        first = launcher.load_experiment(
            SIMPLE_NET_ROOT
            / "experiments"
            / "xray-garments"
            / "resized-288-v1.yaml",
            SIMPLE_NET_ROOT,
        )
        second = launcher.load_experiment(
            SIMPLE_NET_ROOT
            / "experiments"
            / "xray-garments"
            / "resized-512-v1.yaml",
            SIMPLE_NET_ROOT,
        )

        self.assertEqual(first["training"]["imagesize"], 288)
        self.assertEqual(second["training"]["imagesize"], 512)
        self.assertNotEqual(first["run"]["name"], second["run"]["name"])

    def test_manifest_checkpoint_hash_matches_file(self):
        checkpoint = self.root / "checkpoint.pth"
        checkpoint.write_bytes(b"checkpoint")

        metadata = launcher.checkpoint_metadata(checkpoint)

        self.assertEqual(
            metadata["sha256"], hashlib.sha256(b"checkpoint").hexdigest()
        )


if __name__ == "__main__":
    unittest.main()
