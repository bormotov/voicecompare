"""Import survey responses and calculate private experiment results."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from .directories import (
    DATA_ROOT,
    is_visible_entry,
    experiment_private_manifest_path,
    experiment_responses_raw_dir,
    experiment_results_path,
)

SCORES = (-2, -1, 0, 1, 2)
EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Не удалось прочитать манифест {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Ожидается YAML-объект в {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_samples(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    samples: dict[str, dict[str, Any]] = {}
    phrase_samples: dict[str, list[str]] = {}
    for phrase in manifest.get("phrases", []):
        phrase_id = phrase.get("id")
        if not isinstance(phrase_id, str):
            raise ValueError("В приватном манифесте найден образец без ID фразы")
        phrase_samples[phrase_id] = []
        for sample in phrase.get("samples", []):
            sample_id = sample.get("id")
            if not isinstance(sample_id, str) or sample_id in samples:
                raise ValueError(f"Некорректный или повторный ID образца: {sample_id!r}")
            source_key = sample.get("source_key")
            kind = sample.get("kind")
            model_id = sample.get("model")
            if not isinstance(source_key, str) or kind not in {"original", "model"}:
                raise ValueError(f"Некорректный источник образца {sample_id!r}")
            samples[sample_id] = {
                "phrase_id": phrase_id,
                "source_key": source_key,
                "kind": kind,
                "model": model_id,
            }
            phrase_samples[phrase_id].append(sample_id)
    if not samples:
        raise ValueError("В приватном манифесте нет образцов")
    return samples, phrase_samples


def _new_stats() -> dict[str, Any]:
    return {
        "responses": 0,
        "scored_responses": 0,
        "technical_skips": 0,
        "score_counts": {score: 0 for score in SCORES},
        "original_likely_count": 0,
        "original_likely_share": None,
        "mean_score": None,
    }


def _add_score(stats: dict[str, Any], value: int | None) -> None:
    stats["responses"] += 1
    if value is None:
        stats["technical_skips"] += 1
        return
    stats["scored_responses"] += 1
    stats["score_counts"][value] += 1
    stats["original_likely_count"] += value >= 1


def _finish_stats(stats: dict[str, Any], score_sum: int) -> dict[str, Any]:
    scored = stats["scored_responses"]
    stats["original_likely_share"] = (
        stats["original_likely_count"] / scored if scored else None
    )
    stats["mean_score"] = score_sum / scored if scored else None
    return stats


def _empty_comparison() -> dict[str, int]:
    return {"paired_responses": 0, "original_score_sum": 0, "model_score_sum": 0}


def _finish_comparison(value: dict[str, int]) -> dict[str, Any]:
    paired = value["paired_responses"]
    original_mean = value["original_score_sum"] / paired if paired else None
    model_mean = value["model_score_sum"] / paired if paired else None
    return {
        "paired_responses": paired,
        "original_mean_score": original_mean,
        "model_mean_score": model_mean,
        "mean_score_difference": model_mean - original_mean
        if paired
        else None,
    }


def _validate_response(
    path: Path, experiment_id: str, expected_ids: set[str]
) -> dict[str, int | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"некорректный JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("корневое значение должно быть JSON-объектом")
    if payload.get("experiment_id") != experiment_id:
        raise ValueError(
            f"чужой experiment_id: {payload.get('experiment_id')!r}"
        )
    answers = payload.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("поле answers должно быть объектом")
    actual_ids = set(answers)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unknown = sorted(actual_ids - expected_ids)
        raise ValueError(f"ID образцов не совпадают: отсутствуют={missing}, лишние={unknown}")
    normalized: dict[str, int | None] = {}
    for sample_id, value in answers.items():
        if value is None:
            normalized[sample_id] = None
        elif isinstance(value, int) and not isinstance(value, bool) and value in SCORES:
            normalized[sample_id] = value
        else:
            raise ValueError(
                f"недопустимая оценка для {sample_id}: {value!r}; "
                "ожидается целое от -2 до 2 или null"
            )
    return normalized


def _build_results(experiment_id: str) -> dict[str, Any]:
    manifest_path = experiment_private_manifest_path(experiment_id)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Не найдена собранная раскладка: {manifest_path}")
    manifest = _load_yaml(manifest_path)
    if manifest.get("experiment_id") != experiment_id:
        raise ValueError(f"ID в манифесте не совпадает с {experiment_id!r}")
    samples, phrase_samples = _expected_samples(manifest)
    expected_ids = set(samples)
    raw_dir = experiment_responses_raw_dir(experiment_id)
    raw_dir.mkdir(parents=True, exist_ok=True)

    source_stats: dict[str, dict[str, Any]] = {}
    phrase_stats: dict[str, dict[str, dict[str, Any]]] = {}
    phrase_texts: dict[str, str] = {}
    score_sums: dict[str, int] = defaultdict(int)
    phrase_score_sums: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    comparisons: dict[str, dict[str, int]] = defaultdict(_empty_comparison)
    phrase_comparisons: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(_empty_comparison)
    )
    for phrase in manifest.get("phrases", []):
        phrase_id = phrase["id"]
        phrase_texts[phrase_id] = phrase.get("text", "")
        phrase_stats[phrase_id] = {}
        for sample_id in phrase_samples[phrase_id]:
            sample = samples[sample_id]
            source_key = sample["source_key"]
            source_stats.setdefault(source_key, _new_stats())
            phrase_stats[phrase_id].setdefault(source_key, _new_stats())

    accepted_files: list[dict[str, str]] = []
    rejected_files: list[dict[str, str]] = []
    for path in sorted(path for path in raw_dir.glob("*.json") if is_visible_entry(path)):
        try:
            answers = _validate_response(path, experiment_id, expected_ids)
        except ValueError as exc:
            reason = str(exc)
            rejected_files.append({"filename": path.name, "reason": reason})
            logger.warning("Отклонён файл ответов {}: {}", path, reason)
            continue
        accepted_files.append({"filename": path.name, "sha256": _sha256(path)})

        by_phrase: dict[str, dict[str, int | None]] = defaultdict(dict)
        for sample_id, value in answers.items():
            sample = samples[sample_id]
            source_key = sample["source_key"]
            phrase_id = sample["phrase_id"]
            _add_score(source_stats[source_key], value)
            _add_score(phrase_stats[phrase_id][source_key], value)
            if value is not None:
                score_sums[source_key] += value
                phrase_score_sums[phrase_id][source_key] += value
            by_phrase[phrase_id][source_key] = value

        for phrase_id, values in by_phrase.items():
            original = values.get("original")
            if original is None:
                continue
            for source_key, model_value in values.items():
                if source_key == "original" or model_value is None:
                    continue
                comparisons[source_key]["paired_responses"] += 1
                comparisons[source_key]["original_score_sum"] += original
                comparisons[source_key]["model_score_sum"] += model_value
                phrase_comparisons[phrase_id][source_key]["paired_responses"] += 1
                phrase_comparisons[phrase_id][source_key]["original_score_sum"] += original
                phrase_comparisons[phrase_id][source_key]["model_score_sum"] += model_value

    for source_key, stats in source_stats.items():
        _finish_stats(stats, score_sums[source_key])
    for phrase_id, groups in phrase_stats.items():
        for source_key, stats in groups.items():
            _finish_stats(stats, phrase_score_sums[phrase_id][source_key])

    model_ids = sorted(
        {
            sample["model"]
            for sample in samples.values()
            if sample["kind"] == "model" and isinstance(sample["model"], str)
        }
    )
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "content_signature": manifest.get("content_signature"),
        "generated_at": datetime.now(UTC).isoformat(),
        "counting_rule": {
            "original_likely": "scores 1 and 2",
            "share_denominator": "all non-null scores, including 0",
            "technical_skip": "null, excluded from score denominator",
            "comparison": "paired non-null model and original scores for the same phrase in one response",
            "comparison_difference": "model mean score minus original mean score",
        },
        "response_count": len(accepted_files),
        "accepted_files": accepted_files,
        "rejected_files": rejected_files,
        "sources": source_stats,
        "phrases": {
            phrase_id: {
                "text": phrase_texts[phrase_id],
                "sources": phrase_stats[phrase_id],
                "comparison_with_original": {
                    source_key: _finish_comparison(phrase_comparisons[phrase_id][source_key])
                    for source_key in [f"model:{model_id}" for model_id in model_ids]
                    if source_key in phrase_comparisons[phrase_id]
                },
            }
            for phrase_id in phrase_samples
        },
        "comparison_with_original": {
            f"model:{model_id}": _finish_comparison(comparisons[f"model:{model_id}"])
            for model_id in model_ids
        },
    }


def _build_audit_export(experiment_id: str, results: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_yaml(experiment_private_manifest_path(experiment_id))
    samples, _ = _expected_samples(manifest)
    accepted_names = {item["filename"] for item in results["accepted_files"]}
    responses = []
    raw_dir = experiment_responses_raw_dir(experiment_id)
    for index, name in enumerate(sorted(accepted_names), start=1):
        answers = _validate_response(raw_dir / name, experiment_id, set(samples))
        responses.append({"response_id": f"response-{index:04d}", "answers": answers})
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "content_signature": manifest.get("content_signature"),
        "score_meaning": {
            "-2": "уверен, что генерация",
            "-1": "скорее генерация",
            "0": "не могу определить",
            "1": "скорее оригинал",
            "2": "уверен, что оригинал",
            "null": "технический пропуск",
        },
        "sample_mapping": {
            sample_id: {
                "phrase_id": sample["phrase_id"],
                "source_key": sample["source_key"],
                "kind": sample["kind"],
                "model": sample["model"],
            }
            for sample_id, sample in samples.items()
        },
        "responses": responses,
    }


def run_report(experiment_id: str | None = None) -> list[Path]:
    """Validate raw response JSON and write one private results.yaml per experiment."""
    logger.info("Started: report experiment={}", experiment_id or "all")
    try:
        experiments_root = DATA_ROOT / "experiments"
        if experiment_id:
            if not EXPERIMENT_ID.fullmatch(experiment_id):
                raise ValueError(f"Недопустимый ID эксперимента: {experiment_id!r}")
            experiments = [experiment_id]
        else:
            experiments = sorted(
                path.parent.name
                for path in experiments_root.glob("*/experiment.yaml")
                if is_visible_entry(path.parent)
            )
        if not experiments:
            raise FileNotFoundError(f"Нет экспериментов в {experiments_root}/*/experiment.yaml")
        outputs: list[Path] = []
        for current_id in experiments:
            results = _build_results(current_id)
            output = experiment_results_path(current_id)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                yaml.safe_dump(results, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
            audit_path = output.parent / "audit.json"
            audit_path.write_text(
                json.dumps(
                    _build_audit_export(current_id, results), ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
            outputs.append(output)
            logger.info(
                "Подсчёт {}: принятых файлов={}, отклонённых={}",
                current_id,
                results["response_count"],
                len(results["rejected_files"]),
            )
            logger.info("Output file: {}", output)
            logger.info("Private audit export: {}", audit_path)
        from .site_builder import refresh_report_pages

        refresh_report_pages()
        return outputs
    finally:
        logger.info("Ended: report experiment={}", experiment_id or "all")
