"""Команда `prepare`: нарезка WAV по TSV и импорт готовых клипов.

Принимает либо исходную запись WAV с разметкой фраз (phrases.tsv) и
референсами (references.tsv), либо готовые клипы с привязкой по ID.
Сохраняет оригиналы и референсы отдельно и пишет YAML-манифест с
соответствием входным данным, сохраняя порядок фраз из исходного списка.
"""

from __future__ import annotations

import csv
import math
import subprocess
import wave
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger

from .directories import (
    dataset_dir,
    is_visible_entry,
    manifest_path,
    originals_dir,
    prepared_dir,
    references_dir,
    source_dir,
)


def _read_whisper_samples(path: Path) -> list[dict]:
    """Read selected Whisper TSV rows (start/end are milliseconds)."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            headers = [header.strip().lower() if header else "" for header in (reader.fieldnames or [])]
            required = {"start", "end", "text"}
            if not required.issubset(headers):
                missing = ", ".join(sorted(required - set(headers)))
                raise ValueError(
                    f"{path}: в заголовке Whisper TSV отсутствуют колонки: {missing}"
                )
            indexes = {name: headers.index(name) for name in required}
            samples: list[dict] = []
            previous_start = -1.0
            for lineno, row in enumerate(reader, start=2):
                values = list(row.values())
                if not values or not any((value or "").strip() for value in values):
                    continue
                try:
                    start_ms = float(values[indexes["start"]])
                    end_ms = float(values[indexes["end"]])
                    text = values[indexes["text"]].strip()
                except (IndexError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{lineno}: некорректная строка Whisper TSV") from exc
                if not math.isfinite(start_ms) or not math.isfinite(end_ms):
                    raise ValueError(f"{path}:{lineno}: таймкоды должны быть конечными числами")
                if start_ms < 0 or end_ms <= start_ms:
                    raise ValueError(
                        f"{path}:{lineno}: ожидаются таймкоды 0 <= start < end в миллисекундах"
                    )
                if start_ms < previous_start:
                    raise ValueError(f"{path}:{lineno}: строки должны идти по возрастанию start")
                if not text:
                    raise ValueError(f"{path}:{lineno}: текст фразы пуст")
                previous_start = start_ms
                samples.append({"start_ms": start_ms, "end_ms": end_ms, "text": text})
    except csv.Error as exc:
        raise ValueError(f"{path}: не удалось прочитать TSV: {exc}") from exc

    if len(samples) < 2:
        raise ValueError(f"{path}: нужны первая референсная строка и хотя бы одна тестовая фраза")
    return samples


def _slice_pcm_wav(
    source: Path, start_ms: float, end_ms: float, destination: Path
) -> None:
    """Write a PCM WAV slice using exact frame positions derived from milliseconds."""
    try:
        with wave.open(str(source), "rb") as reader:
            if reader.getcomptype() != "NONE":
                raise ValueError(f"{source}: ожидается PCM WAV без сжатия")
            params = reader.getparams()
            rate = params.framerate
            frame_count = params.nframes
            start_frame = math.floor(start_ms * rate / 1000)
            end_frame = math.ceil(end_ms * rate / 1000)
            if start_frame < 0 or end_frame <= start_frame:
                raise ValueError(f"{source}: некорректные границы фрагмента")
            if end_frame > frame_count:
                duration_ms = frame_count * 1000 / rate
                raise ValueError(
                    f"{source}: конец фрагмента {end_ms:g} мс выходит за длительность "
                    f"записи {duration_ms:.3f} мс"
                )
            reader.setpos(start_frame)
            frames = reader.readframes(end_frame - start_frame)
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            f"{source}: не удалось прочитать PCM WAV; конвертируйте запись в обычный PCM WAV"
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with wave.open(str(destination), "wb") as writer:
            writer.setparams(params)
            writer.writeframes(frames)
    except wave.Error as exc:
        raise ValueError(f"Не удалось записать WAV-фрагмент {destination}: {exc}") from exc


def _validate_whisper_sample_bounds(wav: Path, samples: list[dict]) -> None:
    """Validate the source format and all sample intervals before writing clips."""
    try:
        with wave.open(str(wav), "rb") as reader:
            if reader.getcomptype() != "NONE":
                raise ValueError(f"{wav}: ожидается PCM WAV без сжатия")
            rate = reader.getframerate()
            frame_count = reader.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            f"{wav}: не удалось прочитать PCM WAV; конвертируйте запись в обычный PCM WAV"
        ) from exc
    if rate <= 0 or frame_count <= 0:
        raise ValueError(f"{wav}: WAV не содержит аудиокадров с корректной частотой")

    duration_ms = frame_count * 1000 / rate
    for index, sample in enumerate(samples, start=1):
        end_frame = math.ceil(sample["end_ms"] * rate / 1000)
        if end_frame > frame_count:
            raise ValueError(
                f"samples.tsv, строка {index + 1}: конец фрагмента "
                f"{sample['end_ms']:g} мс выходит за длительность записи "
                f"{duration_ms:.3f} мс"
            )


def _remove_previous_whisper_outputs(dataset_id: str) -> None:
    """Remove only clips listed by the previous run of this preparation mode."""
    path = manifest_path(dataset_id)
    if not path.is_file():
        return
    try:
        previous = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return
    if not isinstance(previous, dict) or previous.get("mode") != "whisper-samples":
        return

    allowed_roots = (originals_dir(dataset_id).resolve(), references_dir(dataset_id).resolve())
    old_clips = [
        Path(item["clip"])
        for group in ("phrases", "references")
        for item in previous.get(group, [])
        if isinstance(item, dict) and item.get("clip")
    ]
    for clip in old_clips:
        resolved = clip.resolve()
        if any(resolved.parent == root for root in allowed_roots) and resolved.is_file():
            resolved.unlink()


def _run_ffmpeg(input_path: Path, start: float, end: float, output: Path) -> None:
    """Вырезать фрагмент WAV через ffmpeg без перекодирования."""
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ss",
        str(start),
        "-to",
        str(end),
        "-c",
        "copy",
        str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg не смог вырезать {input_path} [{start}..{end}] -> {output}: "
            f"{result.stderr.strip()}"
        )


def _read_phrases(path: Path) -> list[dict]:
    """Прочитать phrases.tsv (id \\t text \\t start \\t end)."""
    phrases: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.strip():
            raise ValueError(
                f"{path}: пустой файл, ожидается заголовок id\\ttext\\tstart\\tend"
            )
        for lineno, line in enumerate(fh, start=2):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                raise ValueError(
                    f"{path}:{lineno}: ожидаются 4 колонки (id\\ttext\\tstart\\tend), "
                    f"получено {len(parts)}: {line!r}"
                )
            pid, text, start_s, end_s = parts[0], parts[1], parts[2], parts[3]
            phrases.append(
                {
                    "id": pid,
                    "text": text,
                    "start": float(start_s),
                    "end": float(end_s),
                }
            )
    if not phrases:
        raise ValueError(f"{path}: нет фраз после заголовка")
    return phrases


def _read_references(path: Path) -> list[dict]:
    """Прочитать references.tsv (id \\t path [\\t text])."""
    refs: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.strip():
            raise ValueError(f"{path}: пустой файл, ожидается заголовок id\\tpath")
        for lineno, line in enumerate(fh, start=2):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(
                    f"{path}:{lineno}: ожидаются 2 колонки (id\\tpath), "
                    f"получено {len(parts)}: {line!r}"
                )
            ref = {"id": parts[0], "path": parts[1]}
            if len(parts) > 2:
                ref["text"] = parts[2]
            refs.append(ref)
    return refs


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    dst.write_bytes(src.read_bytes())


def run_prepare(
    dataset_id: str,
    wav: Optional[str] = None,
    phrases_path: Optional[str] = None,
    references_path: Optional[str] = None,
    clips_dir: Optional[str] = None,
    samples_path: Optional[str] = None,
) -> None:
    """Выполнить подготовку аудио для набора данных."""
    logger.info("Started: prepare dataset={}", dataset_id)
    ds_dir = dataset_dir(dataset_id)
    src_dir = source_dir(dataset_id)
    prep_dir = prepared_dir(dataset_id)
    orig_dir = originals_dir(dataset_id)
    ref_dir = references_dir(dataset_id)

    for directory in (src_dir, prep_dir, orig_dir, ref_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "dataset": dataset_id,
        "mode": None,
        "duration_spread_threshold": 0.5,
        "source": {},
        "phrases": [],
        "references": [],
    }
    previous_manifest_path = manifest_path(dataset_id)
    if previous_manifest_path.is_file():
        try:
            previous_manifest = yaml.safe_load(
                previous_manifest_path.read_text(encoding="utf-8")
            )
        except yaml.YAMLError:
            previous_manifest = None
        if isinstance(previous_manifest, dict) and "duration_spread_threshold" in previous_manifest:
            manifest["duration_spread_threshold"] = previous_manifest[
                "duration_spread_threshold"
            ]

    if clips_dir and samples_path:
        raise ValueError("--samples нельзя сочетать с --clips-dir")
    if clips_dir:
        _prepare_from_clips(dataset_id, clips_dir, phrases_path, manifest)
    elif samples_path:
        if phrases_path or references_path:
            raise ValueError(
                "--samples нельзя сочетать с --phrases/--references; выберите один формат входных данных"
            )
        if not wav:
            raise ValueError("Для --samples необходима исходная запись через --wav")
        _prepare_from_whisper_samples(
            dataset_id, Path(wav), Path(samples_path), manifest
        )
    else:
        if not wav or not phrases_path:
            raise ValueError(
                "Для нарезки по записи необходимы --wav и --phrases. "
                "Или укажите --clips-dir для импорта готовых клипов."
            )
        _prepare_from_wav(
            dataset_id,
            Path(wav),
            Path(phrases_path),
            Path(references_path) if references_path else None,
            manifest,
        )

    manifest_path_obj = manifest_path(dataset_id)
    manifest_path_obj.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path_obj.open("w", encoding="utf-8") as fh:
        yaml.dump(
            manifest, fh, allow_unicode=True, sort_keys=False, default_flow_style=False
        )

    output_files = [manifest_path_obj]
    output_files.extend(
        Path(value)
        for value in manifest.get("source", {}).values()
        if isinstance(value, str) and Path(value).is_file()
    )
    output_files.extend(
        Path(item["clip"])
        for group in ("phrases", "references")
        for item in manifest.get(group, [])
        if item.get("clip")
    )
    for output_file in dict.fromkeys(output_files):
        logger.info("Output file: {}", output_file)
    logger.info(
        "Prepare complete: dataset={} mode={} phrases={} references={}",
        dataset_id,
        manifest["mode"],
        len(manifest["phrases"]),
        len(manifest["references"]),
    )
    logger.info("Ended: prepare dataset={}", dataset_id)


def _prepare_from_wav(
    dataset_id: str,
    wav: Path,
    phrases_path: Path,
    references_path: Optional[Path],
    manifest: dict,
) -> None:
    """Нарезать исходную запись по phrases.tsv и скопировать референсы."""
    if not wav.exists():
        raise FileNotFoundError(f"WAV не найден: {wav}")
    if not phrases_path.exists():
        raise FileNotFoundError(f"phrases.tsv не найден: {phrases_path}")

    src_wav = source_dir(dataset_id) / "recording.wav"
    _copy_file(wav, src_wav)
    _copy_file(phrases_path, source_dir(dataset_id) / "phrases.tsv")

    phrases = _read_phrases(phrases_path)

    manifest["mode"] = "slice"
    manifest["source"] = {
        "wav": str(src_wav),
        "phrases": str(source_dir(dataset_id) / "phrases.tsv"),
    }

    if references_path and references_path.exists():
        _copy_file(references_path, source_dir(dataset_id) / "references.tsv")
        refs = _read_references(references_path)
        manifest["source"]["references"] = str(
            source_dir(dataset_id) / "references.tsv"
        )
        for ref in refs:
            ref_src = Path(ref["path"])
            if not ref_src.exists():
                raise FileNotFoundError(f"Референс не найден: {ref_src}")
            ref_dst = references_dir(dataset_id) / f"{ref['id']}.wav"
            _copy_file(ref_src, ref_dst)
            manifest["references"].append(
                {
                    "id": ref["id"],
                    "source_path": str(ref_src),
                    "clip": str(ref_dst),
                    "text": ref.get("text", ""),
                }
            )

    for phrase in phrases:
        pid = phrase["id"]
        out_clip = originals_dir(dataset_id) / f"{pid}.wav"
        _run_ffmpeg(src_wav, phrase["start"], phrase["end"], out_clip)
        manifest["phrases"].append(
            {
                "id": pid,
                "text": phrase["text"],
                "start": phrase["start"],
                "end": phrase["end"],
                "clip": str(out_clip),
            }
        )
        logger.debug(
            "Фраза {0}: {1:.3f}..{2:.3f} -> {3}",
            pid,
            phrase["start"],
            phrase["end"],
            out_clip,
        )


def _prepare_from_whisper_samples(
    dataset_id: str, wav: Path, samples_path: Path, manifest: dict
) -> None:
    """Prepare reference and original clips from selected Whisper TSV rows."""
    if not wav.is_file():
        raise FileNotFoundError(f"WAV не найден: {wav}")
    if not samples_path.is_file():
        raise FileNotFoundError(f"Список фраз Whisper не найден: {samples_path}")

    samples = _read_whisper_samples(samples_path)
    _validate_whisper_sample_bounds(wav, samples)

    src_wav = source_dir(dataset_id) / "recording.wav"
    src_samples = source_dir(dataset_id) / "samples.tsv"
    _copy_file(wav, src_wav)
    _copy_file(samples_path, src_samples)
    _remove_previous_whisper_outputs(dataset_id)

    reference = samples[0]
    ref_clip = references_dir(dataset_id) / "narrator.wav"
    _slice_pcm_wav(src_wav, reference["start_ms"], reference["end_ms"], ref_clip)
    manifest["mode"] = "whisper-samples"
    manifest["source"] = {"wav": str(src_wav), "samples": str(src_samples)}
    manifest["references"].append(
        {
            "id": "narrator",
            "source_path": str(src_wav),
            "start_ms": reference["start_ms"],
            "end_ms": reference["end_ms"],
            "clip": str(ref_clip),
            "text": reference["text"],
        }
    )
    logger.debug("Reference narrator: {}..{} ms -> {}", reference["start_ms"], reference["end_ms"], ref_clip)

    for index, sample in enumerate(samples[1:], start=1):
        phrase_id = f"p{index:02d}"
        out_clip = originals_dir(dataset_id) / f"{phrase_id}.wav"
        _slice_pcm_wav(src_wav, sample["start_ms"], sample["end_ms"], out_clip)
        phrase = {
            "id": phrase_id,
            "text": sample["text"],
            "start": sample["start_ms"] / 1000,
            "end": sample["end_ms"] / 1000,
            "start_ms": sample["start_ms"],
            "end_ms": sample["end_ms"],
            "clip": str(out_clip),
        }
        manifest["phrases"].append(phrase)
        logger.debug(
            "Фраза {}: {}..{} ms -> {}", phrase_id, sample["start_ms"], sample["end_ms"], out_clip
        )


def _prepare_from_clips(
    dataset_id: str,
    clips_dir: str,
    phrases_path: Optional[str],
    manifest: dict,
) -> None:
    """Импортировать готовые клипы с привязкой по ID файла."""
    clips_root = Path(clips_dir)
    if not clips_root.is_dir():
        raise NotADirectoryError(f"Директория клипов не найдена: {clips_root}")

    available: dict[str, Path] = {}
    for wav_file in sorted(path for path in clips_root.glob("*.wav") if is_visible_entry(path)):
        available[wav_file.stem] = wav_file

    if not available:
        raise ValueError(f"В {clips_root} не найдено WAV-файлов")

    phrases: list[dict] = []
    if phrases_path:
        phrases_path_obj = Path(phrases_path)
        if not phrases_path_obj.exists():
            raise FileNotFoundError(f"phrases.tsv не найден: {phrases_path_obj}")
        _copy_file(phrases_path_obj, source_dir(dataset_id) / "phrases.tsv")
        phrases = _read_phrases(phrases_path_obj)
        manifest["source"] = {
            "clips_dir": str(clips_root),
            "phrases": str(source_dir(dataset_id) / "phrases.tsv"),
        }
    else:
        for pid in sorted(available):
            phrases.append({"id": pid, "text": "", "start": 0.0, "end": 0.0})
        manifest["source"] = {"clips_dir": str(clips_root)}

    manifest["mode"] = "import"

    for phrase in phrases:
        pid = phrase["id"]
        if pid not in available:
            raise FileNotFoundError(
                f"Клип для фразы {pid} не найден в {clips_root} "
                f"(доступно: {', '.join(sorted(available))})"
            )
        out_clip = originals_dir(dataset_id) / f"{pid}.wav"
        _copy_file(available[pid], out_clip)
        manifest["phrases"].append(
            {
                "id": pid,
                "text": phrase["text"],
                "start": phrase["start"],
                "end": phrase["end"],
                "clip": str(out_clip),
            }
        )
        logger.debug("Импортирован клип {0} -> {1}", pid, out_clip)
