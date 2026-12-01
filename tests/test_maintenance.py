import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml

from voicecompare import maintenance
from voicecompare import prepare
from voicecompare import site_builder


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch.object(maintenance, "DATA_ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def write_yaml(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

    def test_finds_custom_config_and_private_only_without_suffix_collision(self):
        config = self.root / "experiments" / "exp-custom" / "experiment.yaml"
        self.write_yaml(config, {"phrases": [{"dataset": "ds-002"}]})
        private_only = self.root / "experiments" / "odd-name" / "private" / "manifest.yaml"
        self.write_yaml(private_only, {"phrases": [{"dataset": "ds-002"}]})
        other = self.root / "experiments" / "exp-002" / "experiment.yaml"
        self.write_yaml(other, {"phrases": [{"dataset": "ds-003"}]})
        (self.root / "experiments" / "exp-003").mkdir(parents=True)
        found = {item[0] for item in maintenance.related_experiments("ds-002")}
        self.assertEqual(found, {"exp-custom", "odd-name"})
        ds003 = {item[0] for item in maintenance.related_experiments("ds-003")}
        self.assertIn("exp-003", ds003)
        self.assertNotIn("exp-002", found)

    def test_clean_preserves_inputs_source_and_raw_responses(self):
        dataset = self.root / "datasets" / "ds-002"
        for subdir in ("source", "prepared", "generated/model"):
            (dataset / subdir).mkdir(parents=True)
            (dataset / subdir / "marker").write_text("keep", encoding="utf-8")
        other_dataset = self.root / "datasets" / "ds-003"
        (other_dataset / "prepared").mkdir(parents=True)
        (other_dataset / "generated" / "model").mkdir(parents=True)
        (other_dataset / "prepared" / "marker").write_text("keep", encoding="utf-8")
        (other_dataset / "generated" / "model" / "marker").write_text("keep", encoding="utf-8")
        exp = self.root / "experiments" / "exp-custom"
        shared_phrases = [{"dataset": "ds-002"}, {"dataset": "ds-003"}]
        self.write_yaml(exp / "experiment.yaml", {"id": "exp-custom", "phrases": shared_phrases})
        self.write_yaml(exp / "private" / "manifest.yaml", {"phrases": shared_phrases})
        (exp / "responses" / "raw").mkdir(parents=True)
        response = exp / "responses" / "raw" / "response.json"
        response.write_text("{}", encoding="utf-8")
        site = self.root / "site" / "experiments" / "exp-custom"
        site.mkdir(parents=True)
        (site / "survey.json").write_text("{}", encoding="utf-8")

        maintenance.run_clean("ds-002")

        self.assertTrue((dataset / "source" / "marker").is_file())
        self.assertFalse((dataset / "prepared").exists())
        self.assertFalse((dataset / "generated").exists())
        self.assertTrue((other_dataset / "prepared" / "marker").is_file())
        self.assertTrue((other_dataset / "generated" / "model" / "marker").is_file())
        self.assertTrue(response.is_file())
        self.assertFalse((exp / "experiment.yaml").exists())
        self.assertFalse(site.exists())
        self.assertEqual(maintenance.run_clean("ds-002"), [])

    def test_rejects_invalid_id_and_symlink_target(self):
        with self.assertRaisesRegex(ValueError, "Некорректный ID"):
            maintenance.run_clean("../ds-002")
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(outside.rmdir)
        target = self.root / "datasets" / "ds-002" / "prepared"
        target.parent.mkdir(parents=True)
        target.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "символьной ссылкой"):
            maintenance.run_clean("ds-002")

    def test_reports_filesystem_error_during_deletion(self):
        prepared = self.root / "datasets" / "ds-002" / "prepared"
        prepared.mkdir(parents=True)
        with patch.object(maintenance.shutil, "rmtree", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(PermissionError, "denied"):
                maintenance.run_clean("ds-002")
        self.assertTrue(prepared.is_dir())

    def test_info_reports_partial_coverage_missing_wav_and_stale_results_read_only(self):
        dataset = self.root / "datasets" / "ds-002"
        prepared = dataset / "prepared" / "manifest.yaml"
        self.write_yaml(prepared, {"phrases": [
            {"id": "p01", "clip": "missing-original.wav"},
            {"id": "p02", "clip": "missing-second.wav"},
        ]})
        generated = dataset / "generated" / "model-a"
        generated.mkdir(parents=True)
        (generated / "p01.wav").write_bytes(b"clip")
        self.write_yaml(generated / "manifest.yaml", {"clips": [
            {"id": "p01", "clip": str(generated / "p01.wav")},
            {"id": "p02", "clip": str(generated / "absent.wav")},
        ]})
        exp = self.root / "experiments" / "custom"
        self.write_yaml(exp / "experiment.yaml", {"phrases": [{"dataset": "ds-002"}]})
        self.write_yaml(exp / "private" / "manifest.yaml", {"content_signature": "new", "phrases": [{"dataset": "ds-002"}]})
        self.write_yaml(exp / "private" / "results.yaml", {"content_signature": "old"})
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

        output = StringIO()
        with redirect_stdout(output):
            maintenance.run_info("ds-002")

        self.assertIn("Модель model-a: 1/2 фраз", output.getvalue())
        self.assertIn("отсутствует WAV", output.getvalue())
        self.assertIn("нужен новый подсчёт", output.getvalue())
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})

    def test_info_handles_empty_dataset_and_corrupt_manifest(self):
        empty = StringIO()
        with redirect_stdout(empty):
            maintenance.run_info("ds-001")
        self.assertIn("Данные отсутствуют", empty.getvalue())
        inputs = self.root / "inputs" / "ds-002" / "transcript"
        inputs.mkdir(parents=True)
        (inputs / "samples.tsv").write_text("start\tend\ttext\n", encoding="utf-8")
        broken = self.root / "datasets" / "ds-002" / "prepared" / "manifest.yaml"
        broken.parent.mkdir(parents=True)
        broken.write_text("phrases: [broken", encoding="utf-8")
        output = StringIO()
        with redirect_stdout(output):
            maintenance.run_info("ds-002")
        self.assertIn("Выбранные фразы: есть", output.getvalue())
        self.assertIn("ПРОБЛЕМА", output.getvalue())

    def test_clean_updates_only_catalog_and_keeps_other_experiment_files(self):
        with patch.object(site_builder, "DATA_ROOT", self.root):
            removed_exp = self.root / "experiments" / "custom"
            self.write_yaml(removed_exp / "experiment.yaml", {"id": "custom", "phrases": [{"dataset": "ds-002"}]})
            self.write_yaml(removed_exp / "private" / "manifest.yaml", {"phrases": [{"dataset": "ds-002"}]})
            kept_exp = self.root / "experiments" / "keep"
            self.write_yaml(kept_exp / "experiment.yaml", {"id": "keep", "title": "Keep", "phrases": [{"dataset": "ds-003"}]})
            kept_site = self.root / "site" / "experiments" / "keep"
            (kept_site / "audio").mkdir(parents=True)
            for name in ("survey.json", "index.html", "report.html", "audio/sample.wav"):
                (kept_site / name).write_bytes(name.encode())
            preserved = {path: path.read_bytes() for path in kept_site.rglob("*") if path.is_file()}
            catalog = self.root / "site" / "index.html"
            catalog.parent.mkdir(parents=True, exist_ok=True)
            catalog.write_text("old", encoding="utf-8")

            maintenance.run_clean("ds-002")

            self.assertNotIn("custom", catalog.read_text(encoding="utf-8"))
            self.assertIn("keep", catalog.read_text(encoding="utf-8"))
            self.assertEqual(preserved, {path: path.read_bytes() for path in kept_site.rglob("*") if path.is_file()})

    def test_info_clean_info_prepare_reuses_saved_transcript(self):
        inputs = self.root / "inputs" / "ds-002"
        transcript_dir = inputs / "transcript"
        transcript_dir.mkdir(parents=True)
        wav_path = inputs / "recording.wav"
        with wave.open(str(wav_path), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(1000)
            writer.writeframes(b"\0\0" * 100)
        samples = transcript_dir / "samples.tsv"
        samples.write_text("start\tend\ttext\n0\t10\tReference\n20\t40\tPhrase\n", encoding="utf-8")
        dataset = self.root / "datasets" / "ds-002"
        with patch.multiple(
            prepare,
            dataset_dir=lambda _dataset: dataset,
            source_dir=lambda _dataset: dataset / "source",
            prepared_dir=lambda _dataset: dataset / "prepared",
            originals_dir=lambda _dataset: dataset / "prepared" / "originals",
            references_dir=lambda _dataset: dataset / "prepared" / "references",
            manifest_path=lambda _dataset: dataset / "prepared" / "manifest.yaml",
        ):
            first = StringIO()
            with redirect_stdout(first):
                maintenance.run_info("ds-002")
            self.assertIn("Следующий этап: prepare", first.getvalue())
            prepare.run_prepare("ds-002", wav=str(wav_path), samples_path=str(samples))
            maintenance.run_clean("ds-002")
            after_clean = StringIO()
            with redirect_stdout(after_clean):
                maintenance.run_info("ds-002")
            self.assertIn("Выбранные фразы: есть", after_clean.getvalue())
            self.assertIn("Следующий этап: prepare", after_clean.getvalue())
            prepare.run_prepare("ds-002", wav=str(wav_path), samples_path=str(samples))
            self.assertTrue((dataset / "prepared" / "manifest.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
