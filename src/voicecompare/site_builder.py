"""Сборка публичных клипов и приватной раскладки экспериментов."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from .directories import (
    DATA_ROOT,
    is_visible_entry,
    experiment_private_manifest_path,
    experiment_results_path,
    experiment_site_audio_dir,
    experiment_site_dir,
    experiment_site_report_dir,
)

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TARGET_SAMPLE_RATE = 24_000
TARGET_LOUDNESS = -23


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Некорректный YAML в {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Ожидается YAML-объект: {path}")
    return value


def _checked_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{field}: недопустимый идентификатор {value!r}")
    return value


def _resolve_clip(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}: путь к WAV не задан")
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"{field}: WAV не найден: {path}")
    return path


def _audio_duration(path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Для build-site требуется ffprobe (из комплекта FFmpeg)") from exc
    if result.returncode:
        raise RuntimeError(f"ffprobe не смог прочитать {path}: {result.stderr.strip()}")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise ValueError(f"Не удалось определить длительность аудио {path}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Некорректная длительность аудио {path}: {duration}")
    return duration


def _duration_threshold(manifest: dict[str, Any], dataset_id: str) -> float:
    threshold = manifest.get("duration_spread_threshold", 0.5)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(
            f"Набор {dataset_id}: duration_spread_threshold должен быть числом от 0 и выше"
        )
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(
            f"Набор {dataset_id}: duration_spread_threshold должен быть конечным числом от 0 и выше"
        )
    return threshold


def _check_phrase_durations(
    dataset_id: str, phrase_id: str, sources: list[dict[str, Any]], threshold: float
) -> None:
    durations = [(source["key"], _audio_duration(source["path"])) for source in sources]
    shortest = min(duration for _, duration in durations)
    longest = max(duration for _, duration in durations)
    spread = (longest - shortest) / shortest
    if spread > threshold:
        details = ", ".join(f"{key}={duration:.2f}s" for key, duration in durations)
        logger.warning(
            "Разброс длительностей выше порога для {}/{}: {spread:.1%} > {threshold:.1%} ({details})",
            dataset_id,
            phrase_id,
            spread=spread,
            threshold=threshold,
            details=details,
        )
        raise ValueError(
            f"Сборка остановлена: разброс длительностей {dataset_id}/{phrase_id} "
            f"составляет {spread:.1%}, порог — {threshold:.1%} ({details})"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_wav(source: Path, destination: Path) -> None:
    """Создать моно WAV 24 kHz с общей целевой громкостью."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map_metadata",
        "-1",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-af",
        f"loudnorm=I={TARGET_LOUDNESS}:TP=-2:LRA=7",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Для build-site требуется системный ffmpeg") from exc
    if result.returncode:
        raise RuntimeError(
            f"ffmpeg не смог обработать {source}: {result.stderr.strip()}"
        )


def _collect_samples(config: dict[str, Any], experiment_id: str) -> list[dict[str, Any]]:
    raw_phrases = config.get("phrases")
    if not isinstance(raw_phrases, list) or not raw_phrases:
        raise ValueError(f"Эксперимент {experiment_id}: укажите непустой список phrases")

    phrases: list[dict[str, Any]] = []
    phrase_keys: set[tuple[str, str]] = set()
    for phrase_index, row in enumerate(raw_phrases, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Эксперимент {experiment_id}: phrases[{phrase_index}] должен быть объектом")
        dataset_id = _checked_id(row.get("dataset"), f"phrases[{phrase_index}].dataset")
        phrase_id = _checked_id(row.get("id"), f"phrases[{phrase_index}].id")
        key = (dataset_id, phrase_id)
        if key in phrase_keys:
            raise ValueError(f"Эксперимент {experiment_id}: повтор фразы {dataset_id}/{phrase_id}")
        phrase_keys.add(key)

        prepared_path = DATA_ROOT / "datasets" / dataset_id / "prepared" / "manifest.yaml"
        prepared = _read_yaml(prepared_path)
        duration_threshold = _duration_threshold(prepared, dataset_id)
        source_phrase = next(
            (item for item in prepared.get("phrases", []) if item.get("id") == phrase_id),
            None,
        )
        if source_phrase is None:
            raise ValueError(f"Фраза {phrase_id!r} отсутствует в {prepared_path}")
        original = _resolve_clip(source_phrase.get("clip"), f"original {dataset_id}/{phrase_id}")

        models = row.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(f"phrases[{phrase_index}].models должен содержать хотя бы одну модель")
        sources: list[dict[str, Any]] = [
            {
                "key": "original",
                "kind": "original",
                "model": None,
                "path": original,
            }
        ]
        seen_models: set[str] = set()
        for model_value in models:
            model_id = _checked_id(model_value, f"phrases[{phrase_index}].models")
            if model_id in seen_models:
                raise ValueError(f"Повтор модели {model_id!r} для фразы {phrase_id!r}")
            seen_models.add(model_id)
            generated_path = (
                DATA_ROOT / "datasets" / dataset_id / "generated" / model_id / "manifest.yaml"
            )
            generated = _read_yaml(generated_path)
            generated_phrase = next(
                (item for item in generated.get("clips", []) if item.get("id") == phrase_id),
                None,
            )
            if generated_phrase is None:
                raise ValueError(
                    f"Результат модели {model_id!r} для фразы {phrase_id!r} отсутствует "
                    f"в {generated_path}"
                )
            clip = _resolve_clip(generated_phrase.get("clip"), f"{model_id}/{phrase_id}")
            sources.append(
                {
                    "key": f"model:{model_id}",
                    "kind": "model",
                    "model": model_id,
                    "path": clip,
                }
            )

        phrase_text = source_phrase.get("text")
        if not isinstance(phrase_text, str):
            raise ValueError(f"У фразы {dataset_id}/{phrase_id} нет текста")
        _check_phrase_durations(dataset_id, phrase_id, sources, duration_threshold)
        phrases.append(
            {
                "dataset": dataset_id,
                "id": phrase_id,
                "text": phrase_text,
                "sources": sources,
            }
        )
    return phrases


def _fingerprint(phrases: list[dict[str, Any]]) -> str:
    payload = {
        "phrases": [
            {
                "dataset": phrase["dataset"],
                "id": phrase["id"],
                "text": phrase["text"],
                "sources": [
                    {"key": source["key"], "sha256": _sha256(source["path"])}
                    for source in phrase["sources"]
                ],
            }
            for phrase in phrases
        ]
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _restore_or_shuffle_layout(
    phrases: list[dict[str, Any]], previous: dict[str, Any]
) -> list[dict[str, Any]]:
    previous_phrases = {
        (item.get("dataset"), item.get("id")): item
        for item in previous.get("phrases", [])
        if isinstance(item, dict)
    }
    rng = random.SystemRandom()
    for phrase in phrases:
        prior = previous_phrases.get((phrase["dataset"], phrase["id"]), {})
        by_key = {source["key"]: source for source in phrase["sources"]}
        ordered: list[dict[str, Any]] = []
        for old_source in prior.get("samples", []):
            source = by_key.pop(old_source.get("source_key"), None)
            if source is not None:
                ordered.append(source)
        new_sources = list(by_key.values())
        rng.shuffle(new_sources)
        ordered.extend(new_sources)
        phrase["sources"] = ordered
    return phrases


def _build_experiment(config_path: Path) -> dict[str, Any]:
    config = _read_yaml(config_path)
    experiment_id = _checked_id(config.get("id"), "id")
    if config_path.parent.name != experiment_id:
        raise ValueError(
            f"ID {experiment_id!r} должен совпадать с каталогом {config_path.parent}"
        )
    title = config.get("title")
    description = config.get("description", "")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Эксперимент {experiment_id}: укажите title")
    if not isinstance(description, str):
        raise ValueError(f"Эксперимент {experiment_id}: description должен быть текстом")
    publication = _publication_settings(config, experiment_id)

    phrases = _collect_samples(config, experiment_id)
    signature = _fingerprint(phrases)
    private_path = experiment_private_manifest_path(experiment_id)
    previous = _read_yaml(private_path) if private_path.is_file() else {}
    if previous and previous.get("content_signature") != signature:
        logger.warning(
            "Состав или аудио эксперимента {} изменились; после публикации обновлённой анкеты ответы нужно собрать заново",
            experiment_id,
        )
    phrases = _restore_or_shuffle_layout(phrases, previous)

    public_phrases: list[dict[str, Any]] = []
    private_phrases: list[dict[str, Any]] = []
    audio_dir = experiment_site_audio_dir(experiment_id)
    audio_dir.mkdir(parents=True, exist_ok=True)
    active_audio: set[str] = set()
    for phrase_number, phrase in enumerate(phrases, start=1):
        public_samples: list[dict[str, str]] = []
        private_samples: list[dict[str, str]] = []
        for variant_number, source in enumerate(phrase["sources"], start=1):
            sample_id = f"sample-{phrase_number:02d}-{variant_number}"
            filename = f"{sample_id}.wav"
            public_path = audio_dir / filename
            _normalize_wav(source["path"], public_path)
            active_audio.add(filename)
            logger.info("Output file: {}", public_path)
            public_samples.append({"id": sample_id, "url": f"audio/{filename}"})
            private_samples.append(
                {
                    "id": sample_id,
                    "source_key": source["key"],
                    "kind": source["kind"],
                    "model": source["model"],
                    "source_path": str(source["path"]),
                    "source_sha256": _sha256(source["path"]),
                }
            )
        public_phrases.append(
            {"id": phrase["id"], "text": phrase["text"], "samples": public_samples}
        )
        private_phrases.append(
            {
                "dataset": phrase["dataset"],
                "id": phrase["id"],
                "text": phrase["text"],
                "samples": private_samples,
            }
        )

    # Удаляем только прежние WAV, перечисленные приватным манифестом этого эксперимента.
    for old_phrase in previous.get("phrases", []):
        for old_sample in old_phrase.get("samples", []):
            old_name = Path(old_sample.get("public_path", "")).name
            if old_name.endswith(".wav") and old_name not in active_audio:
                stale = audio_dir / old_name
                if stale.is_file():
                    stale.unlink()

    private_manifest = {
        "experiment_id": experiment_id,
        "title": title,
        "content_signature": signature,
        "audio": {
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": 1,
            "loudness_lufs": TARGET_LOUDNESS,
        },
        "phrases": private_phrases,
    }
    # Записать публичный путь только в приватную раскладку.
    for phrase in private_manifest["phrases"]:
        for sample in phrase["samples"]:
            sample["public_path"] = f"audio/{sample['id']}.wav"
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_text(
        yaml.safe_dump(private_manifest, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    logger.info("Private manifest: {}", private_path)

    site_dir = experiment_site_dir(experiment_id)
    site_dir.mkdir(parents=True, exist_ok=True)
    public_manifest = {
        "experiment_id": experiment_id,
        "title": title,
        "description": description,
        "phrases": public_phrases,
    }
    (site_dir / "survey.json").write_text(
        json.dumps(public_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Output file: {}/survey.json", site_dir)
    logger.info(
        "Built experiment={} phrases={} public_samples={}",
        experiment_id,
        len(phrases),
        sum(len(phrase["sources"]) for phrase in phrases),
    )
    return {
        "id": experiment_id,
        "title": title,
        "description": description,
        "publication": publication,
    }


def _publication_settings(config: dict[str, Any], experiment_id: str) -> dict[str, bool]:
    value = config.get("publication", {})
    if not isinstance(value, dict):
        raise ValueError(f"Эксперимент {experiment_id}: publication должен быть объектом")
    settings = {
        "results_yaml": value.get("results_yaml", False),
        "audit_data": value.get("audit_data", False),
    }
    for key, enabled in settings.items():
        if not isinstance(enabled, bool):
            raise ValueError(
                f"Эксперимент {experiment_id}: publication.{key} должен быть true или false"
            )
    return settings


def _write_experiment_pages(record: dict[str, Any]) -> None:
    experiment_id = record["id"]
    site_dir = experiment_site_dir(experiment_id)
    survey = json.loads((site_dir / "survey.json").read_text(encoding="utf-8"))
    title = html.escape(survey["title"])
    description = html.escape(survey.get("description", ""))
    page = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#20242b}}
a{{color:#245ab5}}.nav{{display:flex;gap:1rem}}.phrase{{border:1px solid #d9dee7;border-radius:12px;padding:1rem;margin:1rem 0}}
.sample{{border:1px solid #ccd2dc;border-radius:10px;padding:.5rem 1rem 1rem;margin:1rem 0}}.sample>legend{{padding:0 .4rem;font-weight:600}}audio{{width:100%;max-width:36rem}}
.ratings{{display:flex;flex-wrap:wrap;align-items:center;gap:.65rem;margin-top:.7rem}}.ratings label,.technical-skip label{{border:1px solid #ccd2dc;border-radius:8px;padding:.45rem .6rem}}
.scale-legend{{background:#f3f5f8;border-radius:10px;padding:.8rem 1rem}}.scale-legend-values{{margin-top:.35rem}}.technical-skip{{margin-left:.8rem}}
button{{font:inherit;padding:.7rem 1rem}}#download-results:disabled{{opacity:.55}}#survey-status{{min-height:1.5em}}
</style></head><body><nav class="nav"><a href="../../index.html">Все эксперименты</a><a href="report/index.html">Отчёт</a></nav>
<h1>{title}</h1><p>{description}</p><p>Оцените каждый образец независимо. Источники аудио скрыты.</p>
<section class="scale-legend" aria-label="Легенда оценок"><strong>Шкала оценки</strong>
<div class="scale-legend-values"><div>−2 — Уверен, что это генерация</div><div>−1 — Скорее генерация</div><div>0 — Не могу определить</div><div>1 — Скорее оригинал</div><div>2 — Уверен, что это оригинал</div></div>
</section>
<div id="survey" aria-live="polite">Загрузка анкеты…</div>
<p id="survey-status" role="status"></p><button id="download-results" type="button" disabled>Скачать результат</button>
<script src="../../assets/survey.js" defer></script>
</body></html>""".format(title=title, description=description)
    (site_dir / "index.html").write_text(page, encoding="utf-8")
    _write_report_page(record, title)
    logger.info("Output file: {}/index.html", site_dir)
    logger.info("Output file: {}/report/index.html", site_dir)


def _format_stat(value: Any, percent: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.1%}" if percent else f"{value:.2f}"
    return str(value)


def _write_report_page(record: dict[str, Any], title: str) -> None:
    experiment_id = record["id"]
    report_dir = experiment_site_report_dir(experiment_id)
    report_dir.mkdir(parents=True, exist_ok=True)
    results_path = experiment_results_path(experiment_id)
    results = _read_yaml(results_path) if results_path.is_file() else None
    private_path = experiment_private_manifest_path(experiment_id)
    current_signature = (
        _read_yaml(private_path).get("content_signature") if private_path.is_file() else None
    )
    stale = bool(
        results
        and current_signature
        and results.get("content_signature") != current_signature
    )
    publication = record.get("publication", {})
    publish_results = publication.get("results_yaml", False) and results and not stale
    publish_audit = publication.get("audit_data", False) and results and not stale
    results_copy = report_dir / "results.yaml"
    audit_copy = report_dir / "audit.json"
    if publish_results:
        results_copy.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
    elif results_copy.exists():
        results_copy.unlink()
    private_audit = private_path.parent / "audit.json"
    if publish_audit and private_audit.is_file():
        shutil.copyfile(private_audit, audit_copy)
    elif audit_copy.exists():
        audit_copy.unlink()

    links = []
    if publish_results:
        links.append('<a href="results.yaml">Скачать results.yaml</a>')
    if publish_audit and private_audit.is_file():
        links.append('<a href="audit.json">Скачать данные для пересчёта</a>')
    links_html = "<p>" + " · ".join(links) + "</p>" if links else ""
    if stale:
        content = "<p>Результаты относятся к другой версии анкеты. Нужен новый подсчёт.</p>"
    elif results is None:
        content = "<p>Эксперимент в процессе</p>"
    elif not results.get("response_count"):
        content = "<p>Ответы ещё не поступили.</p>"
    else:
        rows = []
        for source_key, stats in results.get("sources", {}).items():
            score_counts = stats.get("score_counts", {})
            distribution = ", ".join(
                f"{score}: {score_counts.get(score, score_counts.get(str(score), 0))}"
                for score in (-2, -1, 0, 1, 2)
            )
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    html.escape(str(source_key)),
                    stats.get("responses", 0),
                    stats.get("technical_skips", 0),
                    html.escape(distribution),
                    _format_stat(stats.get("original_likely_share"), percent=True),
                    _format_stat(stats.get("mean_score")),
                )
            )
        table = """<table><thead><tr><th>Источник</th><th>Ответов</th><th>Пропусков</th><th>Распределение −2…+2</th><th>Доля +1/+2</th><th>Средняя оценка</th></tr></thead><tbody>{}</tbody></table>""".format(
            "".join(rows)
        )
        pairs = []
        for model_id, comparison in results.get("comparison_with_original", {}).items():
            pairs.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    html.escape(model_id.removeprefix("model:")),
                    comparison.get("paired_responses", 0),
                    _format_stat(comparison.get("original_mean_score")),
                    _format_stat(comparison.get("model_mean_score")),
                    _format_stat(comparison.get("mean_score_difference")),
                )
            )
        pair_table = ""
        if pairs:
            pair_table = (
                "<h2>Сравнение с оригиналом</h2><table><thead><tr><th>Модель</th>"
                "<th>Парных ответов</th><th>Средняя оценка оригинала</th>"
                "<th>Средняя оценка модели</th><th>Разница модель − оригинал</th>"
                "</tr></thead><tbody>{}</tbody></table>"
            ).format("".join(pairs))
        content = (
            f"<p>Принято анкет: {results['response_count']}.</p>"
            f"<h2>Оценки по источникам</h2>{table}{pair_table}"
        )
    report_page = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт: {title}</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#20242b}}a{{color:#245ab5}}table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #d9dee7;padding:.5rem;text-align:left}}th{{background:#f3f5f8}}</style></head><body>
<nav><a href="../../../index.html">Все эксперименты</a> · <a href="../index.html">К анкете</a></nav>
<h1>Отчёт: {title}</h1>{content}{links}
</body></html>""".format(title=title, content=content, links=links_html)
    (report_dir / "index.html").write_text(report_page, encoding="utf-8")


def refresh_report_pages() -> None:
    """Refresh report and catalog pages using the already-built survey snapshots."""
    records = []
    experiments_root = DATA_ROOT / "experiments"
    for config_path in sorted(
        path for path in experiments_root.glob("*/experiment.yaml") if is_visible_entry(path.parent)
    ):
        config = _read_yaml(config_path)
        experiment_id = _checked_id(config.get("id"), "id")
        title = config.get("title", experiment_id)
        if not isinstance(title, str):
            raise ValueError(f"Эксперимент {experiment_id}: title должен быть текстом")
        records.append(
            {
                "id": experiment_id,
                "title": title,
                "publication": _publication_settings(config, experiment_id),
            }
        )
    for record in records:
        if (experiment_site_dir(record["id"]) / "survey.json").is_file():
            _write_experiment_pages(record)
    _write_catalog(records)


def _write_survey_script() -> None:
    script = r"""(() => {
  const surveyRoot = document.getElementById("survey");
  const status = document.getElementById("survey-status");
  const downloadButton = document.getElementById("download-results");
  const choices = [
    "-2", "-1", "0", "1", "2",
  ];

  function makeChoice(sampleId, value, labelText) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = sampleId;
    input.value = value;
    input.addEventListener("change", updateStatus);
    label.append(input, document.createTextNode(` ${labelText}`));
    return label;
  }

  function updateStatus() {
    const groups = [...document.querySelectorAll("fieldset[data-sample-id]")];
    const answered = groups.filter((group) => group.querySelector("input:checked")).length;
    status.textContent = `Отмечено ${answered} из ${groups.length} образцов.`;
    downloadButton.disabled = answered !== groups.length;
  }

  function randomSuffix() {
    const alphabet = "abcdefghijklmnopqrstuvwxyz";
    const limit = 256 - (256 % alphabet.length);
    const chars = [];
    while (chars.length < 8) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      for (const byte of bytes) {
        if (byte < limit) chars.push(alphabet[byte % alphabet.length]);
        if (chars.length === 8) break;
      }
    }
    return chars.join("");
  }

  function render(survey) {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(survey.experiment_id)) {
      throw new Error("Некорректный ID эксперимента.");
    }
    for (const [phraseIndex, phrase] of survey.phrases.entries()) {
      const section = document.createElement("section");
      section.className = "phrase";
      const heading = document.createElement("h2");
      heading.textContent = `Фраза ${phraseIndex + 1}`;
      const text = document.createElement("p");
      text.textContent = phrase.text;
      section.append(heading, text);
      for (const sample of phrase.samples) {
        const card = document.createElement("fieldset");
        card.className = "sample";
        card.dataset.sampleId = sample.id;
        const sampleLegend = document.createElement("legend");
        sampleLegend.textContent = sample.id;
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = sample.url;
        audio.setAttribute("aria-label", `Аудиообразец ${sample.id}`);
        const options = document.createElement("div");
        options.className = "ratings";
        for (const value of choices) {
          options.append(makeChoice(sample.id, value, value));
        }
        const skip = document.createElement("div");
        skip.className = "technical-skip";
        skip.append(makeChoice(sample.id, "skip", "Технический пропуск"));
        options.append(skip);
        card.append(sampleLegend, audio, options);
        section.append(card);
      }
      surveyRoot.append(section);
    }
    updateStatus();
    downloadButton.addEventListener("click", () => {
      const answers = {};
      for (const group of document.querySelectorAll("fieldset[data-sample-id]")) {
        const selected = group.querySelector("input:checked");
        if (!selected) return;
        answers[group.dataset.sampleId] = selected.value === "skip" ? null : Number(selected.value);
      }
      const payload = { experiment_id: survey.experiment_id, answers };
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
      const link = document.createElement("a");
      const url = URL.createObjectURL(blob);
      link.href = url;
      link.download = `${survey.experiment_id}-${randomSuffix()}.json`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  fetch("survey.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then(render)
    .catch((error) => {
      surveyRoot.textContent = `Не удалось загрузить анкету: ${error.message}`;
      status.textContent = "";
    });
})();
"""
    asset_dir = DATA_ROOT / "site" / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    asset_path = asset_dir / "survey.js"
    asset_path.write_text(script, encoding="utf-8")
    logger.info("Output file: {}", asset_path)


def _write_catalog(records: list[dict[str, Any]]) -> None:
    _write_catalog_html(_catalog_html(records))


def _catalog_html(records: list[dict[str, Any]]) -> str:
    cards = "\n".join(
        "<li><a href=\"experiments/{}/index.html\">{}</a> — "
        "<span>{}</span></li>".format(
            html.escape(record["id"], quote=True),
            html.escape(record["title"]),
            html.escape(_catalog_status(record["id"])),
        )
        for record in records
    )
    catalog = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Слепые тесты голоса</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:800px;margin:2rem auto;padding:0 1rem;color:#20242b}}li{{margin:1rem 0}}a{{color:#245ab5}}</style></head>
<body><h1>Слепые тесты голоса</h1><ul>{cards}</ul></body></html>""".format(cards=cards)
    return catalog


def _write_catalog_html(catalog: str) -> None:
    site_root = DATA_ROOT / "site"
    site_root.mkdir(parents=True, exist_ok=True)
    target = site_root / "index.html"
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=site_root, prefix=".index-", delete=False
        ) as stream:
            temporary = stream.name
            stream.write(catalog)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    logger.info("Output file: {}/index.html", site_root)


def catalog_snapshot(excluded: set[str] | None = None) -> str:
    """Render the catalog without writing it, for safe preflight before cleanup."""
    excluded = excluded or set()
    records = []
    experiments_root = DATA_ROOT / "experiments"
    for config_path in sorted(
        path for path in experiments_root.glob("*/experiment.yaml") if is_visible_entry(path.parent)
    ):
        config = _read_yaml(config_path)
        experiment_id = _checked_id(config.get("id"), "id")
        if experiment_id in excluded:
            continue
        title = config.get("title", experiment_id)
        if not isinstance(title, str):
            raise ValueError(f"Эксперимент {experiment_id}: title должен быть текстом")
        records.append({"id": experiment_id, "title": title})
    return _catalog_html(records)


def write_catalog_snapshot(catalog: str) -> None:
    """Atomically replace only the shared experiment catalog."""
    _write_catalog_html(catalog)


def _catalog_status(experiment_id: str) -> str:
    result_path = experiment_results_path(experiment_id)
    if not result_path.is_file():
        return "Эксперимент в процессе"
    results = _read_yaml(result_path)
    count = results.get("response_count", 0)
    if not count:
        return "Ответы ещё не поступили"
    private_path = experiment_private_manifest_path(experiment_id)
    if private_path.is_file() and results.get("content_signature") != _read_yaml(
        private_path
    ).get("content_signature"):
        return "Анкета обновлена; требуется новый подсчёт"
    return f"Отчёт готов · ответов: {count}"


def run_build_site() -> None:
    """Собрать публичные WAV и приватные раскладки всех настроенных экспериментов."""
    logger.info("Started: build-site")
    try:
        experiments_root = DATA_ROOT / "experiments"
        config_paths = sorted(
            path for path in experiments_root.glob("*/experiment.yaml") if is_visible_entry(path.parent)
        )
        if not config_paths:
            raise FileNotFoundError(
                f"Нет конфигураций эксперимента в {experiments_root}/*/experiment.yaml"
            )
        records = [_build_experiment(path) for path in config_paths]
        _write_survey_script()
        for record in records:
            _write_experiment_pages(record)
        _write_catalog(records)
        logger.info("Built {} experiment(s)", len(records))
    finally:
        logger.info("Ended: build-site")
