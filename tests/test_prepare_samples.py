import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
import yaml

from voicecompare import prepare
from voicecompare.infer import _find_reference, _load_manifest
from voicecompare.prepare import _read_whisper_samples, _slice_pcm_wav


class ReadWhisperSamplesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def write_tsv(self, content):
        path = self.root / "samples.tsv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_reads_columns_independent_of_order_and_keeps_text(self):
        path = self.write_tsv("text\tend\tstart\nРеференс\t2000\t1000\nФраза\t4000\t2500\n")
        self.assertEqual(
            _read_whisper_samples(path),
            [
                {"start_ms": 1000.0, "end_ms": 2000.0, "text": "Референс"},
                {"start_ms": 2500.0, "end_ms": 4000.0, "text": "Фраза"},
            ],
        )

    def test_rejects_missing_columns_and_less_than_two_rows(self):
        with self.assertRaisesRegex(ValueError, "отсутствуют колонки"):
            _read_whisper_samples(self.write_tsv("start\ttext\n0\tОдин\n"))
        with self.assertRaisesRegex(ValueError, "хотя бы одна тестовая"):
            _read_whisper_samples(self.write_tsv("start\tend\ttext\n0\t100\tОдин\n"))

    def test_rejects_invalid_time_text_and_unsorted_rows(self):
        for rows, message in (
            ("0\tnan\tРеференс\n200\t300\tФраза\n", "конечными числами"),
            ("0\t100\t   \n200\t300\tФраза\n", "текст фразы пуст"),
            ("200\t300\tРеференс\n100\t150\tФраза\n", "возрастанию start"),
            ("100\t100\tРеференс\n200\t300\tФраза\n", "start < end"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _read_whisper_samples(self.write_tsv("start\tend\ttext\n" + rows))


class SlicePcmWavTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.source = self.root / "recording.wav"
        with wave.open(str(self.source), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(1000)
            writer.writeframes(b"".join(struct.pack("<h", n) for n in range(100)))

    def test_cuts_exact_frames_and_preserves_pcm_properties(self):
        output = self.root / "clips" / "sample.wav"
        _slice_pcm_wav(self.source, 10, 20, output)
        with wave.open(str(output), "rb") as reader:
            self.assertEqual(reader.getparams()[:4], (1, 2, 1000, 10))
            values = struct.unpack("<10h", reader.readframes(10))
        self.assertEqual(values, tuple(range(10, 20)))

    def test_rejects_interval_beyond_recording(self):
        with self.assertRaisesRegex(ValueError, "выходит за длительность"):
            _slice_pcm_wav(self.source, 90, 101, self.root / "too-long.wav")

    def test_rejects_non_wav_input(self):
        broken = self.root / "not-wav.wav"
        broken.write_bytes(b"not a wav")
        with self.assertRaisesRegex(ValueError, "обычный PCM WAV"):
            _slice_pcm_wav(broken, 0, 1, self.root / "broken.wav")


class PrepareFromWhisperSamplesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.input_dir = self.root / "inputs" / "ds-test"
        self.transcript_dir = self.input_dir / "transcript"
        self.transcript_dir.mkdir(parents=True)
        self.wav = self.input_dir / "recording.wav"
        with wave.open(str(self.wav), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(1000)
            writer.writeframes(b"".join(struct.pack("<h", n) for n in range(100)))
        self.samples = self.transcript_dir / "samples.tsv"
        self.data_dir = self.root / "datasets" / "ds-test"
        self.dataset = self.data_dir
        self.source = self.data_dir / "source"
        self.prepared = self.data_dir / "prepared"
        self.originals = self.prepared / "originals"
        self.references = self.prepared / "references"
        self.manifest_path = self.prepared / "manifest.yaml"
        self.patches = patch.multiple(
            prepare,
            dataset_dir=lambda _dataset: self.dataset,
            source_dir=lambda _dataset: self.source,
            prepared_dir=lambda _dataset: self.prepared,
            originals_dir=lambda _dataset: self.originals,
            references_dir=lambda _dataset: self.references,
            manifest_path=lambda _dataset: self.manifest_path,
        )
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def write_samples(self, rows):
        self.samples.write_text("start\tend\ttext\n" + rows, encoding="utf-8")

    def run_prepare(self):
        prepare.run_prepare("ds-test", wav=str(self.wav), samples_path=str(self.samples))

    def test_creates_reference_originals_source_copies_and_manifest(self):
        self.write_samples("0\t10\tРеференс точный\n20\t40\tТестовая фраза\n")
        self.run_prepare()

        manifest = yaml.safe_load(self.manifest_path.read_text(encoding="utf-8"))
        inference_input = _load_manifest(self.manifest_path)
        inference_reference = _find_reference(inference_input, None)
        self.assertEqual(manifest["mode"], "whisper-samples")
        self.assertEqual(manifest["phrases"][0]["id"], "p01")
        self.assertEqual(manifest["phrases"][0]["text"], "Тестовая фраза")
        self.assertEqual((manifest["phrases"][0]["start"], manifest["phrases"][0]["end"]), (0.02, 0.04))
        self.assertEqual(manifest["references"][0]["id"], "narrator")
        self.assertEqual(manifest["references"][0]["text"], "Референс точный")
        self.assertEqual(inference_reference["text"], "Референс точный")
        self.assertEqual(inference_reference["clip"], str(self.references / "narrator.wav"))
        self.assertTrue((self.references / "narrator.wav").is_file())
        self.assertTrue((self.originals / "p01.wav").is_file())
        self.assertTrue((self.source / "recording.wav").is_file())
        self.assertTrue((self.source / "samples.tsv").is_file())

    def test_repeat_run_removes_stale_outputs_but_preserves_unrelated_clips(self):
        self.write_samples("0\t10\tРеференс\n20\t30\tПервая\n40\t50\tВторая\n")
        self.run_prepare()
        unrelated_original = self.originals / "manual.wav"
        unrelated_reference = self.references / "other.wav"
        unrelated_original.write_bytes(b"keep")
        unrelated_reference.write_bytes(b"keep")

        self.write_samples("0\t10\tНовый референс\n20\t30\tОбновлённая\n")
        self.run_prepare()

        self.assertTrue((self.originals / "p01.wav").is_file())
        self.assertFalse((self.originals / "p02.wav").exists())
        self.assertTrue(unrelated_original.is_file())
        self.assertTrue(unrelated_reference.is_file())

    def test_explicit_legacy_inputs_still_select_the_existing_prepare_path(self):
        phrases = self.input_dir / "phrases.tsv"
        references = self.input_dir / "reference.tsv"
        with patch.object(prepare, "_prepare_from_wav") as prepare_legacy:
            prepare.run_prepare(
                "ds-test",
                wav=str(self.wav),
                phrases_path=str(phrases),
                references_path=str(references),
            )
        prepare_legacy.assert_called_once()

    def test_clips_import_still_selects_the_existing_import_path(self):
        clips_dir = self.input_dir / "clips"
        clips_dir.mkdir()
        with patch.object(prepare, "_prepare_from_clips") as prepare_clips:
            prepare.run_prepare("ds-test", clips_dir=str(clips_dir))
        prepare_clips.assert_called_once()


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
