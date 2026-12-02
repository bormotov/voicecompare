"""Read and remove local pipeline artifacts for one dataset."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from .directories import DATA_ROOT, is_visible_entry
from .experiment import DATASET_PATTERN
from .site_builder import catalog_snapshot, write_catalog_snapshot


def _load(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Повреждён файл {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Ожидается YAML-объект в {path}")
    return value


def _dataset_refs(path: Path) -> set[str]:
    value = _load(path)
    phrases = value.get("phrases", [])
    if not isinstance(phrases, list):
        raise ValueError(f"Ожидается список phrases в {path}")
    return {row["dataset"] for row in phrases if isinstance(row, dict) and isinstance(row.get("dataset"), str)}


def related_experiments(dataset_id: str) -> list[tuple[str, Path | None, Path | None]]:
    """Return experiments referenced by config/private manifest or safe numeric fallback."""
    root = DATA_ROOT / "experiments"
    found: list[tuple[str, Path | None, Path | None]] = []
    if not root.is_dir():
        return found
    for directory in sorted(p for p in root.iterdir() if p.is_dir() and is_visible_entry(p)):
        config = directory / "experiment.yaml"
        private = directory / "private" / "manifest.yaml"
        refs: set[str] = set()
        readable = False
        for metadata in (config, private):
            if metadata.is_file():
                try:
                    refs.update(_dataset_refs(metadata))
                    readable = True
                except ValueError as exc:
                    logger.warning("Не удалось определить набор по {}: {}", metadata, exc)
        numeric = re.fullmatch(r"exp-([0-9]+)", directory.name)
        if dataset_id in refs or (not readable and numeric and numeric.group(1) == dataset_id[3:]):
            found.append((directory.name, config if config.exists() else None, private if private.exists() else None))
    return found


def _safe_dataset_id(dataset_id: str) -> None:
    if not isinstance(dataset_id, str) or not DATASET_PATTERN.fullmatch(dataset_id):
        raise ValueError(f"Некорректный ID набора {dataset_id!r}; ожидается ds-<цифры>")


def run_info(dataset_id: str) -> None:
    _safe_dataset_id(dataset_id)
    inputs = DATA_ROOT / "inputs" / dataset_id
    dataset = DATA_ROOT / "datasets" / dataset_id
    print(f"Набор {dataset_id}")
    for label, path in (("Запись", inputs / "recording.wav"), ("Транскрипция Whisper", inputs / "transcript" / "recording.tsv"), ("Выбранные фразы", inputs / "transcript" / "samples.tsv"), ("Фразы", inputs / "phrases.tsv"), ("Подготовленные данные", dataset / "prepared" / "manifest.yaml")):
        print(f"  {label}: {'есть' if path.is_file() else 'нет'} ({path})")
    manifest_path = dataset / "prepared" / "manifest.yaml"
    phrases: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            data = _load(manifest_path)
            raw = data.get("phrases", [])
            if not isinstance(raw, list):
                raise ValueError("поле phrases должно быть списком")
            phrases = [x for x in raw if isinstance(x, dict) and isinstance(x.get("id"), str)]
            print(f"  Подготовка: {len(phrases)} фраз")
            for phrase in raw:
                if isinstance(phrase, dict) and phrase.get("clip") and not Path(str(phrase["clip"])).is_file():
                    print(f"  ПРОБЛЕМА: отсутствует WAV фразы {phrase.get('id')}: {phrase['clip']}")
        except ValueError as exc:
            print(f"  ПРОБЛЕМА: {exc}")
    if not phrases:
        print("  Следующий этап: prepare")
    else:
        generated = dataset / "generated"
        for model_dir in sorted(generated.iterdir()) if generated.is_dir() else []:
            if not model_dir.is_dir() or not is_visible_entry(model_dir):
                continue
            path = model_dir / "manifest.yaml"
            present: set[str] = set()
            if path.is_file():
                try:
                    rows = _load(path).get("clips", [])
                    if not isinstance(rows, list):
                        raise ValueError("поле clips должно быть списком")
                    for row in rows:
                        if isinstance(row, dict) and row.get("id") in {p["id"] for p in phrases}:
                            clip = row.get("clip")
                            if isinstance(clip, str) and Path(clip).is_file():
                                present.add(row["id"])
                            else:
                                print(f"  ПРОБЛЕМА: отсутствует WAV {model_dir.name}/{row.get('id')}: {clip}")
                except ValueError as exc:
                    print(f"  ПРОБЛЕМА: {exc}")
            print(f"  Модель {model_dir.name}: {len(present)}/{len(phrases)} фраз")
    experiments = related_experiments(dataset_id)
    for exp_id, config, private in experiments:
        print(f"  Эксперимент {exp_id}: конфиг {'есть' if config else 'нет'}, раскладка {'есть' if private else 'нет'}")
        site = DATA_ROOT / "site" / "experiments" / exp_id
        survey = site / "survey.json"
        print(f"    Анкета: {'собрана' if survey.is_file() else 'нет'}")
        if survey.is_file():
            try:
                public = json.loads(survey.read_text(encoding="utf-8"))
                for phrase in public.get("phrases", []):
                    for sample in phrase.get("samples", []):
                        url = sample.get("url")
                        if isinstance(url, str) and not (site / url).is_file():
                            print(f"    ПРОБЛЕМА: отсутствует WAV анкеты: {site / url}")
            except (OSError, UnicodeError, json.JSONDecodeError, AttributeError) as exc:
                print(f"    ПРОБЛЕМА: повреждена анкета {survey}: {exc}")
        raw = DATA_ROOT / "experiments" / exp_id / "responses" / "raw"
        raw_count = sum(1 for path in raw.glob("*.json") if is_visible_entry(path)) if raw.is_dir() else 0
        print(f"    Сырые ответы: {raw_count}")
        results = DATA_ROOT / "experiments" / exp_id / "private" / "results.yaml"
        status = "подсчёт не выполнен"
        if results.is_file():
            try:
                current = _load(private) if private and private.is_file() else {}
                status = "нужен новый подсчёт" if _load(results).get("content_signature") != current.get("content_signature") else "подсчитано"
            except ValueError as exc:
                status = f"проблема: {exc}"
        print(f"    Результаты: {status}")
    if not inputs.exists() and not dataset.exists() and not experiments:
        print("  Данные отсутствуют")


def run_clean(dataset_id: str) -> list[Path]:
    _safe_dataset_id(dataset_id)
    root = DATA_ROOT.resolve()
    targets = [DATA_ROOT / "datasets" / dataset_id / "prepared", DATA_ROOT / "datasets" / dataset_id / "generated"]
    experiments = related_experiments(dataset_id)
    catalog = DATA_ROOT / "site" / "index.html"
    catalog_html = None
    if catalog.is_file():
        if (
            catalog.is_symlink()
            or catalog.parent.is_symlink()
            or not catalog.parent.resolve().is_relative_to(root)
        ):
            raise ValueError(f"Каталог сайта выходит за пределы {root}: {catalog}")
        catalog_html = catalog_snapshot({experiment_id for experiment_id, _, _ in experiments})
    # Remove metadata last so a repeated or interrupted cleanup can still find custom IDs.
    for exp_id, config, private in experiments:
        exp = DATA_ROOT / "experiments" / exp_id
        targets.extend([exp / "private" / "results.yaml", exp / "private" / "audit.json", DATA_ROOT / "site" / "experiments" / exp_id])
    for _, config, private in experiments:
        if config:
            targets.append(config)
        if private:
            targets.append(private)
    checked: list[Path] = []
    for path in targets:
        if path.is_symlink() or (path.exists() and not path.resolve().is_relative_to(root)):
            raise ValueError(f"Путь выходит за пределы {root} или является символьной ссылкой: {path}")
        checked.append(path)
    removed: list[Path] = []
    try:
        for path in checked:
            if not path.exists():
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed.append(path)
            print(f"Удалено: {path}")
    except OSError as exc:
        print(f"Ошибка удаления {path}: {exc}")
        for item in removed:
            print(f"Уже удалено: {item}")
        raise
    if not removed:
        print(f"Для {dataset_id} удалять нечего")
    if any(
        (DATA_ROOT / "experiments" / exp / "responses" / "raw").is_dir()
        and any(
            is_visible_entry(path)
            for path in (DATA_ROOT / "experiments" / exp / "responses" / "raw").glob("*.json")
        )
        for exp, _, _ in experiments
    ):
        print("Предупреждение: сохранённые сырые ответы относятся к прежней анкете; удалите их перед новым подсчётом.")
    if removed and catalog_html is not None:
        write_catalog_snapshot(catalog_html)
        print(f"Обновлён каталог: {catalog}")
    return removed
