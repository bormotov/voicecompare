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
}


def _select_backend() -> tuple[str, Any]:
    """Выбрать доступное ускорение по установленному PyTorch и устройству."""
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "Для infer требуется PyTorch. Установите окружение модели: "
            "just install-qwen-06b, just install-qwen-17b или just install-chatterbox"
        )
    import torch

    if torch.cuda.is_available():
        return "cuda", torch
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
    return ChatterboxMultilingualTTS.from_pretrained(device=backend)


def _generate(
    model: Any,
    family: str,
    text: str,
    language: str,
    reference_wav: Path,
    reference_text: str | None,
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
    reference_wav = Path(reference["clip"])
    if not reference_wav.is_file():
        raise FileNotFoundError(f"Аудио референса не найдено: {reference_wav}")

    phrases = prepared["phrases"]
    if phrase_id:
        phrases = [phrase for phrase in phrases if phrase.get("id") == phrase_id]
        if not phrases:
            raise ValueError(f"Фраза {phrase_id!r} отсутствует в {prepared_path}")

    model_config = MODELS[model_id]
    backend, torch = _select_backend()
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
            model_config["family"],
            phrase["text"],
            language,
            reference_wav,
            reference_text,
        )
        import soundfile as sf

        sf.write(str(output), audio, sample_rate)
        records.append({"id": phrase["id"], "text": phrase["text"], "clip": str(output)})
        logger.debug("Generated phrase {}: {}", phrase["id"], output)

    manifest = {
        "dataset": dataset_id,
        "model": model_id,
        "model_repo": model_config["repo"],
        "model_revision": model_config["revision"],
        "backend": backend,
        "device": str(torch.device(backend)),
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
