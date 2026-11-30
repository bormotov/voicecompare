"""Команда `prepare`: нарезка WAV по TSV и импорт готовых клипов.

Принимает либо исходную запись WAV с разметкой фраз (phrases.tsv) и
референсами (references.tsv), либо готовые клипы с привязкой по ID.
Сохраняет оригиналы и референсы отдельно и пишет YAML-манифест с
соответствием входным данным, сохраняя порядок фраз из исходного списка.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger

from .directories import (
    dataset_dir,
    manifest_path,
    originals_dir,
    prepared_dir,
    references_dir,
    source_dir,
)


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

    if clips_dir:
        _prepare_from_clips(dataset_id, clips_dir, phrases_path, manifest)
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
    for wav_file in sorted(clips_root.glob("*.wav")):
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
