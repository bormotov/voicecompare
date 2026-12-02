import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, sentinel

import numpy as np
import soundfile as sf
import yaml

from voicecompare import infer


class InferenceRuntimeTests(unittest.TestCase):
    def test_mlx_selection_does_not_inspect_or_import_torch(self):
        with (
            patch.object(infer.platform, "system", return_value="Darwin"),
            patch.object(infer.platform, "machine", return_value="arm64"),
            patch.object(infer.importlib.util, "find_spec", side_effect=AssertionError("torch lookup")),
        ):
            self.assertEqual(infer._select_backend("cosyvoice3-mlx"), ("mlx", None))

    def test_mlx_rejects_unsupported_platform_before_loading_runtime(self):
        with (
            patch.object(infer.platform, "system", return_value="Darwin"),
            patch.object(infer.platform, "machine", return_value="x86_64"),
            patch.object(infer.importlib.util, "find_spec", side_effect=AssertionError("runtime lookup")),
            self.assertRaisesRegex(RuntimeError, "Apple Silicon"),
        ):
            infer._select_backend("cosyvoice3-mlx")

    def test_new_torch_adapters_select_cuda_or_cpu_without_mps(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.object(infer.importlib.util, "find_spec", return_value=sentinel.spec), patch.dict(
            sys.modules, {"torch": fake_torch}
        ):
            self.assertEqual(infer._select_backend("xtts"), ("cpu", fake_torch))
            fake_torch.cuda.is_available = lambda: True
            self.assertEqual(infer._select_backend("f5"), ("cuda", fake_torch))

    def test_f5_requires_transcript_before_loading_and_cli_text_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "reference.wav"
            sf.write(ref, np.zeros(100), 16000)
            prepared = root / "prepared.yaml"
            prepared.write_text(yaml.safe_dump({
                "phrases": [{"id": "p1", "text": "новая"}],
                "references": [{"id": "r1", "clip": str(ref), "text": "из манифеста"}],
            }, allow_unicode=True), encoding="utf-8")
            output_dir = root / "generated" / "f5-tts-russian" / "clips"
            manifest_out = output_dir.parent / "manifest.yaml"
            with (
                patch.object(infer, "manifest_path", return_value=prepared),
                patch.object(infer, "generated_clips_dir", return_value=output_dir),
                patch.object(infer, "generated_manifest_path", return_value=manifest_out),
                patch.object(infer, "_select_backend", return_value=("cpu", None)),
                patch.object(infer, "_load_model", return_value=object()),
                patch.object(infer, "_generate", return_value=(np.zeros(100), 24000)) as generate,
                patch.object(infer, "_is_referenced_by_experiment", return_value=[]),
            ):
                infer.run_infer("ds-test", "f5-tts-russian", reference_text="из CLI")
            self.assertEqual(generate.call_args.args[5], "из CLI")

            data = yaml.safe_load(prepared.read_text(encoding="utf-8"))
            data["references"][0].pop("text")
            prepared.write_text(yaml.safe_dump(data), encoding="utf-8")
            with (
                patch.object(infer, "manifest_path", return_value=prepared),
                patch.object(infer, "_load_model", side_effect=AssertionError("model loaded")),
                self.assertRaisesRegex(ValueError, "--reference-text"),
            ):
                infer.run_infer("ds-test", "f5-tts-russian")

    def test_existing_qwen_and_chatterbox_generation_calls_are_preserved(self):
        qwen = SimpleNamespace(generate_voice_clone=lambda **kwargs: ([np.array([0.1])], 22050))
        audio, rate = infer._generate(qwen, "qwen", "text", "Russian", Path("ref.wav"), "reference")
        self.assertEqual((audio.tolist(), rate), ([0.1], 22050))

        chatterbox = SimpleNamespace(
            sr=24000,
            generate=lambda *args, **kwargs: np.array([0.2]),
        )
        audio, rate = infer._generate(chatterbox, "chatterbox", "text", "Russian", Path("ref.wav"), None)
        self.assertEqual((audio.tolist(), rate), ([0.2], 24000))

    def test_single_phrase_preserves_other_wavs_and_manifest_records_actual_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "prepared.yaml"
            ref = root / "reference.wav"
            sf.write(ref, np.zeros(100), 16000)
            prepared.write_text(yaml.safe_dump({
                "phrases": [{"id": "p1", "text": "новая"}, {"id": "p2", "text": "другая"}],
                "references": [{"id": "r1", "clip": str(ref)}],
            }, allow_unicode=True), encoding="utf-8")
            output_dir = root / "generated" / "xtts-v2" / "clips"
            output_dir.mkdir(parents=True)
            preserved = output_dir / "p2.wav"
            preserved.write_bytes(b"preserve")
            manifest_out = root / "generated" / "xtts-v2" / "manifest.yaml"
            manifest_out.write_text(yaml.safe_dump({"clips": [{"id": "p2", "clip": str(preserved)}]}), encoding="utf-8")
            with (
                patch.object(infer, "manifest_path", return_value=prepared),
                patch.object(infer, "generated_clips_dir", return_value=output_dir),
                patch.object(infer, "generated_manifest_path", return_value=manifest_out),
                patch.object(infer, "_select_backend", return_value=("cpu", None)),
                patch.object(infer, "_load_model", return_value=object()),
                patch.object(infer, "_generate", return_value=(np.zeros(200), 32000)),
                patch.object(infer, "_is_referenced_by_experiment", return_value=[]),
            ):
                infer.run_infer("ds-test", "xtts-v2", phrase_id="p1")

            self.assertEqual(preserved.read_bytes(), b"preserve")
            written = yaml.safe_load(manifest_out.read_text(encoding="utf-8"))
            self.assertEqual({clip["id"] for clip in written["clips"]}, {"p1", "p2"})
            self.assertEqual(next(clip for clip in written["clips"] if clip["id"] == "p1")["sample_rate"], 32000)


if __name__ == "__main__":
    unittest.main()
