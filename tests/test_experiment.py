import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from typer.testing import CliRunner

from voicecompare import experiment
from voicecompare.cli import app


class BuildExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.dataset = self.root / "datasets" / "ds-002"
        (self.dataset / "prepared" / "originals").mkdir(parents=True)
        self.originals = {}
        for phrase_id in ("p02", "p01"):
            clip = self.dataset / "prepared" / "originals" / f"{phrase_id}.wav"
            clip.write_bytes(b"original")
            self.originals[phrase_id] = str(clip)
        self.write_yaml(
            self.dataset / "prepared" / "manifest.yaml",
            {"phrases": [
                {"id": "p02", "text": "Two", "clip": self.originals["p02"]},
                {"id": "p01", "text": "One", "clip": self.originals["p01"]},
            ], "references": [{"id": "narrator", "clip": "missing.wav"}]},
        )
        self.generated = self.dataset / "generated"
        for model in ("z-model", "a-model"):
            (self.generated / model / "clips").mkdir(parents=True)
        self.write_model("z-model", [
            {"id": "p01", "clip": self.write_clip("z-model", "p01")},
            {"id": "stale", "clip": self.write_clip("z-model", "stale")},
            {"id": "p02", "clip": self.write_clip("z-model", "p02")},
        ])
        self.write_model("a-model", [
            {"id": "p02", "clip": self.write_clip("a-model", "p02")},
            {"id": "outside", "clip": self.write_clip("a-model", "outside")},
        ])
        (self.generated / "unregistered").mkdir()
        (self.generated / "unregistered" / "clips").mkdir()
        (self.generated / "unregistered" / "clips" / "p01.wav").write_bytes(b"ignored")
        self.data_root_patch = patch.object(experiment, "DATA_ROOT", self.root)
        self.data_root_patch.start()
        self.addCleanup(self.data_root_patch.stop)

    def write_yaml(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(value), encoding="utf-8")

    def write_clip(self, model, phrase_id):
        path = self.generated / model / "clips" / f"{phrase_id}.wav"
        path.write_bytes(b"generated")
        return str(path)

    def write_model(self, model, clips):
        self.write_yaml(self.generated / model / "manifest.yaml", {"clips": clips})

    def test_uses_prepared_order_registered_clips_and_sorted_models(self):
        experiment_id, config = experiment.build_experiment("ds-002")
        self.assertEqual(experiment_id, "exp-002")
        self.assertEqual([row["id"] for row in config["phrases"]], ["p02", "p01"])
        self.assertEqual(config["phrases"][0]["models"], ["a-model", "z-model"])
        self.assertEqual(config["phrases"][1]["models"], ["z-model"])
        self.assertEqual(config["publication"], {"results_yaml": False, "audit_data": False})

    def test_rejects_bad_dataset_id_and_missing_registered_clip(self):
        with self.assertRaisesRegex(ValueError, "Некорректный ID"):
            experiment.build_experiment("ds-2x")
        missing = self.generated / "z-model" / "clips" / "p02.wav"
        missing.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "z-model.*p02"):
            experiment.build_experiment("ds-002")

    def test_rejects_missing_or_malformed_manifests_and_uncovered_phrase(self):
        prepared_path = self.dataset / "prepared" / "manifest.yaml"
        contents = prepared_path.read_text(encoding="utf-8")
        prepared_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest.yaml"):
            experiment.build_experiment("ds-002")
        prepared_path.write_text("phrases: [unterminated", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "некорректный манифест"):
            experiment.build_experiment("ds-002")
        prepared_path.write_text(contents, encoding="utf-8")
        self.write_yaml(self.generated / "a-model" / "manifest.yaml", {"clips": [
            {"id": "not-a-current-phrase", "clip": "ignored.wav"}
        ]})
        self.write_yaml(self.generated / "z-model" / "manifest.yaml", {"clips": [
            {"id": "not-a-current-phrase", "clip": "ignored.wav"}
        ]})
        with self.assertRaisesRegex(ValueError, "нет генераций"):
            experiment.build_experiment("ds-002")
        target = self.root / "experiments" / "exp-002" / "experiment.yaml"
        self.assertFalse(target.exists())

    def test_existing_yaml_is_preserved_byte_for_byte(self):
        target = self.root / "experiments" / "exp-002" / "experiment.yaml"
        target.parent.mkdir(parents=True)
        edited = b"# organizer edits\nid: exp-002\n"
        target.write_bytes(edited)
        with self.assertRaisesRegex(FileExistsError, "already|\u0443\u0436\u0435"):
            experiment.run_experiment("ds-002")
        self.assertEqual(target.read_bytes(), edited)


class ExperimentCommandTests(unittest.TestCase):
    def test_reports_success_path_and_nonzero_diagnostic(self):
        runner = CliRunner()
        with patch("voicecompare.cli.run_experiment", return_value=Path("voicecompare-data/experiments/exp-002/experiment.yaml")):
            result = runner.invoke(app, ["experiment", "--dataset", "ds-002"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("exp-002/experiment.yaml", result.output)

        result = runner.invoke(app, ["experiment", "--dataset", "invalid"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Некорректный ID", result.output)


if __name__ == "__main__":
    unittest.main()
