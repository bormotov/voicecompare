"""Локальная генерация речи для поддерживаемых TTS-моделей."""

from __future__ import annotations

import importlib.util
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from .directories import (
    DATA_ROOT,
    generated_clips_dir,
    generated_manifest_path,
    is_visible_entry,
    manifest_path,
)

MODELS = {
    "qwen3-0.6b": {
        "family": "qwen",
        "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "revision": None,
    },
    "qwen3-1.7b": {
        "family": "qwen",
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "revision": None,
    },
    "chatterbox-multilingual": {
        "family": "chatterbox",
        "repo": "ResembleAI/chatterbox",
        "revision": None,
    },
    "cosyvoice3-0.5b-mlx": {
        "family": "cosyvoice3-mlx",
        "repo": "mlx-community/Fun-CosyVoice3-0.5B-2512-8bit",
        "revision": None,
    },
    "xtts-v2": {
        "family": "xtts",
        "repo": "xtts_v2.0.2",
        "revision": "v2.0.2",
    },
    "f5-tts-russian": {
        "family": "f5",
        "repo": "Misha24-10/F5-TTS_RUSSIAN",
        "revision": "F5TTS_v1_Base_v2/model_last_inference.safetensors",
    },
}


def _select_backend(family: str = "torch") -> tuple[str, Any]:
    """Выбрать рантайм отдельно от общей записи результатов."""
    if family == "cosyvoice3-mlx":
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("CosyVoice MLX требует macOS на Apple Silicon (arm64)")
        return "mlx", None
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "Для infer требуется PyTorch. Установите окружение модели: "
            "just install-qwen-06b, just install-qwen-17b или just install-chatterbox"
        )
    import torch

    if torch.cuda.is_available():
        return "cuda", torch
    if family in {"xtts", "f5"}:
        return "cpu", torch
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps", torch
    return "cpu", torch


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Манифест prepare не найден: {path}")
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not data.get("phrases"):
        raise ValueError(f"В манифесте нет фраз: {path}")
    return data


def _find_reference(prepared: dict[str, Any], reference_id: str | None) -> dict[str, Any]:
    refs = prepared.get("references") or []
    if reference_id:
        found = next((ref for ref in refs if ref.get("id") == reference_id), None)
        if found is None:
            raise ValueError(f"Референс {reference_id!r} отсутствует в manifest.yaml")
        return found
    if not refs:
        raise ValueError("Для voice cloning добавьте референс через prepare --references")
    return refs[0]


def _load_model(family: str, backend: str, repo: str) -> Any:
    if family == "cosyvoice3-mlx":
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise RuntimeError("Для CosyVoice установите окружение: just install-cosyvoice3-mlx") from exc
        return load_model(repo)
    if family == "xtts":
        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError("Для XTTS установите окружение: just install-xtts-v2") from exc
        return TTS(repo).to(backend)
    if family == "f5":
        try:
            from cached_path import cached_path
            from f5_tts.api import F5TTS
        except ImportError as exc:
            raise RuntimeError("Для F5 установите окружение: just install-f5-tts-russian") from exc
        checkpoint = cached_path("hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base_v2/model_last_inference.safetensors")
        vocab = cached_path("hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base/vocab.txt")
        return F5TTS(model="F5TTS_v1_Base", ckpt_file=str(checkpoint), vocab_file=str(vocab), device=backend)
    if family == "qwen":
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "Для Qwen установите окружение: just install-qwen-06b или just install-qwen-17b"
            ) from exc
        if backend == "cuda":
            return Qwen3TTSModel.from_pretrained(repo, device_map="cuda:0")
        import torch

        model = Qwen3TTSModel.from_pretrained(repo)
        model.model.to(backend)
        model.device = torch.device(backend)
        return model
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    except ImportError as exc:
        raise RuntimeError(
            "Для Chatterbox установите окружение: just install-chatterbox"
        ) from exc
    return ChatterboxMultilingualTTS.from_pretrained(device=backend, t3_model="v3")


def _generate(
    model: Any,
    family: str,
    text: str,
    language: str,
    reference_wav: Path,
    reference_text: str | None,
    output_path: Path | None = None,
) -> tuple[Any, int]:
    if family == "qwen":
        if not reference_text:
            raise ValueError("Для Qwen Base укажите текст референса через --reference-text")
        audio, sample_rate = model.generate_voice_clone(
            text=text,
            language=language,
            ref_audio=str(reference_wav),
            ref_text=reference_text,
        )
        return audio[0], int(sample_rate)
    if family == "xtts":
        audio = model.tts(text=text, speaker_wav=str(reference_wav), language="ru" if language == "Russian" else language)
        return audio, int(model.synthesizer.output_sample_rate)
    if family == "cosyvoice3-mlx":
        import librosa
        import numpy as np
        import soundfile as sf

        ref_audio, reference_rate = sf.read(reference_wav, dtype="float32")
        if ref_audio.ndim == 2:
            ref_audio = ref_audio.mean(axis=1)
        if reference_rate != model.sample_rate:
            ref_audio = librosa.resample(ref_audio, orig_sr=reference_rate, target_sr=model.sample_rate)
        chunks = list(model.generate(
            text=text,
            ref_audio=ref_audio,
            ref_text=reference_text,
            stt_model=None,
        ))
        if not chunks:
            raise RuntimeError("CosyVoice не вернула аудио")
        return np.concatenate([np.asarray(chunk.audio).reshape(-1) for chunk in chunks]), int(chunks[0].sample_rate)
    if family == "f5":
        assert reference_text
        audio, sample_rate, _ = model.infer(ref_file=str(reference_wav), ref_text=reference_text, gen_text=text)
        return audio, int(sample_rate)
    audio = model.generate(
        text,
        language_id={"Russian": "ru", "English": "en"}.get(language, language),
        audio_prompt_path=str(reference_wav),
    )
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().squeeze().numpy()
    sample_rate = int(getattr(model, "sr", 24000))
    return audio, sample_rate


def _is_referenced_by_experiment(target: Path) -> list[str]:
    """Найти рабочие клипы, на которые ссылаются приватные манифесты тестов."""
    target_resolved = target.resolve()
    hits: list[str] = []
    experiments = DATA_ROOT / "experiments"
    if not experiments.is_dir():
        return hits
    for path in experiments.glob("*/private/manifest.yaml"):
        if not is_visible_entry(path.parent.parent):
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Не удалось проверить манифест теста {}: {}", path, exc)
            continue
        if _contains_path(data, target_resolved):
            hits.append(path.parent.parent.name)
    return hits


def _contains_path(value: Any, target: Path) -> bool:
    if isinstance(value, dict):
        return any(_contains_path(item, target) for item in value.values())
    if isinstance(value, list):
        return any(_contains_path(item, target) for item in value)
    if isinstance(value, str) and ("/" in value or "\\" in value):
        try:
            return Path(value).resolve() == target
        except (OSError, RuntimeError):
            return False
    return False


def run_infer(
    dataset_id: str,
    model_id: str,
    reference_id: str | None = None,
    reference_text: str | None = None,
    phrase_id: str | None = None,
    language: str = "Russian",
) -> None:
    """Сгенерировать все фразы или одну выбранную, сохраняя прочие клипы."""
    if model_id not in MODELS:
        raise ValueError(f"Неизвестная модель {model_id!r}; выберите: {', '.join(MODELS)}")
    prepared_path = manifest_path(dataset_id)
    prepared = _load_manifest(prepared_path)
    reference = _find_reference(prepared, reference_id)
    reference_text = reference_text or reference.get("text") or None
    if MODELS[model_id]["family"] == "qwen" and not reference_text:
        raise ValueError(
            "Для Qwen нужен текст референса. Добавьте его третьей колонкой "
            "в references.tsv и снова выполните just prepare "
            f"{dataset_id}, либо передайте --reference-text."
        )
    if MODELS[model_id]["family"] == "f5" and not reference_text:
        raise ValueError("Для F5-TTS нужен точный текст референса. Передайте --reference-text или добавьте текст в manifest.yaml.")
    reference_wav = Path(reference["clip"])
    if not reference_wav.is_file():
        raise FileNotFoundError(f"Аудио референса не найдено: {reference_wav}")

    phrases = prepared["phrases"]
    if phrase_id:
        phrases = [phrase for phrase in phrases if phrase.get("id") == phrase_id]
        if not phrases:
            raise ValueError(f"Фраза {phrase_id!r} отсутствует в {prepared_path}")

    model_config = MODELS[model_id]
    family = model_config["family"]
    backend, _runtime = _select_backend(family)
    logger.info("Backend selected: {} ({})", backend, model_config["repo"])
    if backend == "cpu":
        logger.warning("CPU backend selected; inference may be slow")
    model = _load_model(model_config["family"], backend, model_config["repo"])

    output_dir = generated_clips_dir(dataset_id, model_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path_out = generated_manifest_path(dataset_id, model_id)
    previous_manifest: dict[str, Any] = {}
    if manifest_path_out.is_file():
        try:
            previous_manifest = yaml.safe_load(
                manifest_path_out.read_text(encoding="utf-8")
            ) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Повреждён манифест инференса {manifest_path_out}: {exc}") from exc
    selected_ids = {phrase["id"] for phrase in phrases}
    records: list[dict[str, Any]] = [
        record
        for record in previous_manifest.get("clips", [])
        if record.get("id") not in selected_ids
    ]
    for phrase in phrases:
        output = output_dir / f"{phrase['id']}.wav"
        if output.exists():
            experiments = _is_referenced_by_experiment(output)
            if experiments:
                logger.warning(
                    f"ПРЕДУПРЕЖДЕНИЕ: {output} используется собранным тестом "
                    f"{', '.join(experiments)}. После обновления клипа пересоберите "
                    "и опубликуйте тест, затем соберите ответы заново. "
                    "Опубликованная WAV-копия останется без изменений до пересборки."
                )
        audio, sample_rate = _generate(
            model,
            family,
            phrase["text"],
            language,
            reference_wav,
            reference_text,
        )
        import soundfile as sf

        sf.write(str(output), audio, sample_rate)
        records.append({"id": phrase["id"], "text": phrase["text"], "clip": str(output), "sample_rate": sample_rate})
        logger.debug("Generated phrase {}: {}", phrase["id"], output)

    manifest = {
        "dataset": dataset_id,
        "model": model_id,
        "model_repo": model_config["repo"],
        "model_revision": model_config["revision"],
        "backend": backend,
        "device": backend,
        "language": language,
        "reference": {"id": reference.get("id"), "clip": str(reference_wav)},
        "reference_text": reference_text,
        "parameters": {"phrase_id": phrase_id, "generated_at": datetime.now(timezone.utc).isoformat()},
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "clips": records,
    }
    with manifest_path_out.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(manifest, stream, allow_unicode=True, sort_keys=False)
    output_files = [Path(record["clip"]) for record in records]
    output_files.append(manifest_path_out)
    for output_file in dict.fromkeys(output_files):
        logger.info("Output file: {}", output_file)
    logger.info(
        "Ended: infer dataset={} model={} generated_clips={}",
        dataset_id,
        model_id,
        len(phrases),
    )
