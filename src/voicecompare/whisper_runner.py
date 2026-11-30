"""Run Whisper locally and log the transcript artifacts with Loguru."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from loguru import logger

from .logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Локально транскрибировать аудио Whisper")
    parser.add_argument("audio", type=Path, help="Входной аудиофайл")
    parser.add_argument("output_dir", type=Path, help="Папка для TSV-транскрипта")
    parser.add_argument("--model", default="small", help="Whisper model size")
    args = parser.parse_args()

    setup_logging()
    if not args.audio.is_file():
        logger.error("Input audio does not exist: {}", args.audio)
        raise SystemExit(2)

    output = args.output_dir / f"{args.audio.stem}.tsv"
    logger.info("Started: whisper input={} model={}", args.audio, args.model)
    command = [
        sys.executable,
        "-m",
        "whisper.transcribe",
        str(args.audio),
        "--language",
        "Russian",
        "--task",
        "transcribe",
        "--model",
        args.model,
        "--output_format",
        "tsv",
        "--output_dir",
        str(args.output_dir),
        "--model_dir",
        ".whisper-cache",
        "--fp16",
        "False",
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        logger.error("Ended: whisper failed with exit code {}", exc.returncode)
        raise SystemExit(exc.returncode) from exc

    if not output.is_file():
        logger.error("Ended: whisper did not create expected output {}", output)
        raise SystemExit(1)

    logger.info("Output file: {}", output.resolve())
    logger.info("Ended: whisper output={}", output.resolve())
