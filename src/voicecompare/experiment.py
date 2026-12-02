"""Create an editable experiment configuration from dataset manifests."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .directories import DATA_ROOT, is_visible_entry

DATASET_PATTERN = re.compile(r"^ds-([0-9]+)$")
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _read_manifest(path: Path, field: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{field}: манифест не найден: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{field}: некорректный манифест {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{field}: ожидается YAML-объект в {path}")
    return value


def _records(value: Any, path: Path, key: str) -> list[dict[str, Any]]:
    rows = value.get(key)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: ожидается непустой список {key}")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: каждая запись {key} должна быть объектом")
    return rows


def _checked_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{field}: недопустимый ID {value!r}")
    return value


def build_experiment(dataset_id: str) -> tuple[str, dict[str, Any]]:
    """Validate manifests and return the target experiment ID and config."""
    match = DATASET_PATTERN.fullmatch(dataset_id)
    if not match:
        raise ValueError(f"Некорректный ID набора {dataset_id!r}; ожидается ds-<цифры>")
    experiment_id = f"exp-{match.group(1)}"
    prepared_path = DATA_ROOT / "datasets" / dataset_id / "prepared" / "manifest.yaml"
    prepared = _read_manifest(prepared_path, f"Набор {dataset_id}")
    phrases = _records(prepared, prepared_path, "phrases")

    model_manifests: list[tuple[str, Path, list[dict[str, Any]]]] = []
    generated_root = DATA_ROOT / "datasets" / dataset_id / "generated"
    if generated_root.exists() and not generated_root.is_dir():
        raise NotADirectoryError(f"Папка результатов моделей не является директорией: {generated_root}")
    if generated_root.is_dir():
        for model_dir in sorted(
            path for path in generated_root.iterdir() if path.is_dir() and is_visible_entry(path)
        ):
            path = model_dir / "manifest.yaml"
            if not path.exists():
                continue
            model_id = _checked_id(model_dir.name, f"ID модели в {path}")
            manifest = _read_manifest(path, f"Результат модели {model_id}")
            model_manifests.append((model_id, path, _records(manifest, path, "clips")))

    config_phrases: list[dict[str, Any]] = []
    seen_phrases: set[str] = set()
    for index, phrase in enumerate(phrases, start=1):
        phrase_id = _checked_id(phrase.get("id"), f"{prepared_path}: phrases[{index}].id")
        if phrase_id in seen_phrases:
            raise ValueError(f"{prepared_path}: повтор фразы {phrase_id!r}")
        seen_phrases.add(phrase_id)
        if not isinstance(phrase.get("text"), str):
            raise ValueError(f"{prepared_path}: у фразы {phrase_id!r} отсутствует текст")
        original = phrase.get("clip")
        if not isinstance(original, str) or not Path(original).is_file():
            raise FileNotFoundError(f"Оригинал фразы {phrase_id!r} не найден: {original!r}")

        available_models: list[str] = []
        for model_id, path, clips in model_manifests:
            matching = [clip for clip in clips if clip.get("id") == phrase_id]
            if len(matching) > 1:
                raise ValueError(f"{path}: повтор записи клипа для фразы {phrase_id!r}")
            if not matching:
                continue
            clip_path = matching[0].get("clip")
            if not isinstance(clip_path, str) or not Path(clip_path).is_file():
                raise FileNotFoundError(
                    f"Клип модели {model_id} для фразы {phrase_id!r} не найден: {clip_path!r}"
                )
            available_models.append(model_id)
        if not available_models:
            raise ValueError(f"Для фразы {phrase_id!r} нет генераций в манифестах инференса")
        config_phrases.append(
            {"dataset": dataset_id, "id": phrase_id, "models": sorted(available_models)}
        )

    return experiment_id, {
        "id": experiment_id,
        "title": "Сравнение голосовых моделей",
        "description": "Оцените каждый образец.",
        "publication": {"results_yaml": False, "audit_data": False},
        "phrases": config_phrases,
    }


def run_experiment(dataset_id: str) -> Path:
    """Create the experiment YAML without replacing an existing configuration."""
    experiment_id, config = build_experiment(dataset_id)
    target = DATA_ROOT / "experiments" / experiment_id / "experiment.yaml"
    if target.exists():
        raise FileExistsError(f"Конфигурация уже существует: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=".experiment-", delete=False
        ) as stream:
            temporary = stream.name
            yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise FileExistsError(f"Конфигурация уже существует: {target}") from exc
        return target
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
