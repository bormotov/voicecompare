"""CLI voicecompare на Typer.

Команды: prepare, infer, build-site и report.
"""

from __future__ import annotations

import typer
from loguru import logger

from .experiment import run_experiment
from .infer import MODELS, run_infer
from .logging import setup_logging
from .maintenance import run_clean, run_info
from .prepare import run_prepare
from .reporting import run_report
from .site_builder import run_build_site

app = typer.Typer(
    name="voicecompare",
    help="Конвейер слепого сравнения речи: подготовка аудио, локальный инференс, "
    "статический сайт и подсчёт оценок.",
    no_args_is_help=True,
)


@app.command()
def info(dataset: str = typer.Argument(..., help="ID набора (например ds-002)")) -> None:
    """Показать состояние локального конвейера для набора."""
    try:
        run_info(dataset)
    except (OSError, ValueError) as exc:
        logger.error("Не удалось показать состояние набора: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command()
def clean(dataset: str = typer.Argument(..., help="ID набора (например ds-002)")) -> None:
    """Удалить производные данные локального конвейера для набора."""
    try:
        run_clean(dataset)
    except (OSError, ValueError) as exc:
        logger.error("Очистка не выполнена: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command()
def prepare(
    dataset: str = typer.Option(
        ..., "--dataset", help="ID набора данных (например ds-001)"
    ),
    wav: str | None = typer.Option(
        None, "--wav", help="Путь к исходной записи WAV для нарезки"
    ),
    phrases: str | None = typer.Option(
        None, "--phrases", help="Путь к phrases.tsv (порядок и текст фраз)"
    ),
    references: str | None = typer.Option(
        None, "--references", help="Путь к references.tsv (референсные фрагменты)"
    ),
    clips_dir: str | None = typer.Option(
        None, "--clips-dir", help="Директория с готовыми клипами (имя файла = ID фразы)"
    ),
    samples: str | None = typer.Option(
        None, "--samples", help="Путь к samples.tsv в формате Whisper (первый ряд — референс)"
    ),
) -> None:
    """Подготовить аудио: нарезка WAV по TSV или импорт готовых клипов."""
    setup_logging()
    try:
        run_prepare(
            dataset,
            wav=wav,
            phrases_path=phrases,
            references_path=references,
            clips_dir=clips_dir,
            samples_path=samples,
        )
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        logger.error("Подготовка не выполнена: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command()
def infer(
    dataset: str = typer.Option(..., "--dataset", help="ID подготовленного набора"),
    model: str = typer.Option(
        ..., "--model", help=f"Модель: {', '.join(MODELS)}"
    ),
    reference_id: str | None = typer.Option(
        None, "--reference-id", help="ID референса (по умолчанию первый из манифеста)"
    ),
    reference_text: str | None = typer.Option(
        None, "--reference-text", help="Точная расшифровка референса, обязательна для Qwen Base"
    ),
    phrase: str | None = typer.Option(
        None, "--phrase", help="Сгенерировать только фразу с этим ID"
    ),
    language: str = typer.Option("Russian", "--language", help="Язык генерации модели"),
) -> None:
    """Сгенерировать WAV локальной моделью по подготовленным текстам."""
    setup_logging()
    logger.info(
        "Started: infer dataset={} model={} phrase={}", dataset, model, phrase or "all"
    )
    try:
        run_infer(dataset, model, reference_id, reference_text, phrase, language)
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        logger.error("Инференс не выполнен: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command()
def build_site() -> None:
    """Собрать публичные клипы и страницы экспериментов."""
    setup_logging()
    try:
        run_build_site()
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        logger.error("Сборка сайта не выполнена: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command("experiment")
def experiment_config(
    dataset: str = typer.Option(..., "--dataset", help="ID набора данных, например ds-002"),
) -> None:
    """Создать редактируемую конфигурацию эксперимента из результатов."""
    setup_logging()
    try:
        path = run_experiment(dataset)
        logger.info("Конфигурация эксперимента создана: {}", path)
    except (
        FileExistsError,
        FileNotFoundError,
        NotADirectoryError,
        RuntimeError,
        ValueError,
    ) as exc:
        logger.error("Конфигурация эксперимента не создана: {}", exc)
        raise typer.Exit(code=1) from exc


@app.command()
def report(
    experiment: str | None = typer.Option(
        None, "--experiment", help="ID эксперимента (по умолчанию обработать все)"
    ),
) -> None:
    """Проверить файлы ответов и сохранить приватные результаты подсчёта."""
    setup_logging()
    try:
        run_report(experiment)
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        logger.error("Подсчёт не выполнен: {}", exc)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
