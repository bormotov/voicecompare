"""Общая настройка Loguru для всех команд voicecompare.

Файловый вывод пишет сообщения уровня DEBUG и выше в ./logs/ относительно
текущей директории запуска. Консольный вывод (stderr) пишет сообщения уровня
INFO и выше.
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "voicecompare.log"


def setup_logging() -> None:
    """Инициализировать логирование один раз при запуске любой команды."""
    logger.remove()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Файл: всё от DEBUG и выше.
    logger.add(
        LOG_FILE,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        enqueue=True,
        backtrace=True,
        diagnose=True,
    )

    # Консоль: рабочие этапы, результаты и ошибки.
    logger.add(sys.stderr, level="INFO", backtrace=True, diagnose=True)

    logger.debug("Логирование инициализировано: файл={0}, консоль=INFO", LOG_FILE)


def get_logger():
    return logger
