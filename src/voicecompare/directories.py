"""Схема рабочих каталогов voicecompare.

Все пути относительны к текущей директории запуска (CWD). При запуске из
корня проекта рабочие данные лежат в <корень проекта>/voicecompare-data/.
"""

from __future__ import annotations

from pathlib import Path

DATA_ROOT = Path("voicecompare-data")


def is_visible_entry(path: Path) -> bool:
    """Return whether an automatically discovered entry is not dot-prefixed."""
    return not path.name.startswith(".")


def dataset_dir(dataset_id: str) -> Path:
    return DATA_ROOT / "datasets" / dataset_id


def source_dir(dataset_id: str) -> Path:
    return dataset_dir(dataset_id) / "source"


def prepared_dir(dataset_id: str) -> Path:
    return dataset_dir(dataset_id) / "prepared"


def originals_dir(dataset_id: str) -> Path:
    return prepared_dir(dataset_id) / "originals"


def references_dir(dataset_id: str) -> Path:
    return prepared_dir(dataset_id) / "references"


def generated_dir(dataset_id: str, model_id: str) -> Path:
    return dataset_dir(dataset_id) / "generated" / model_id


def generated_clips_dir(dataset_id: str, model_id: str) -> Path:
    return generated_dir(dataset_id, model_id) / "clips"


def generated_manifest_path(dataset_id: str, model_id: str) -> Path:
    return generated_dir(dataset_id, model_id) / "manifest.yaml"


def manifest_path(dataset_id: str) -> Path:
    return prepared_dir(dataset_id) / "manifest.yaml"


def experiment_dir(experiment_id: str) -> Path:
    return DATA_ROOT / "experiments" / experiment_id


def experiment_private_dir(experiment_id: str) -> Path:
    return experiment_dir(experiment_id) / "private"


def experiment_private_manifest_path(experiment_id: str) -> Path:
    return experiment_private_dir(experiment_id) / "manifest.yaml"


def experiment_results_path(experiment_id: str) -> Path:
    return experiment_private_dir(experiment_id) / "results.yaml"


def experiment_responses_raw_dir(experiment_id: str) -> Path:
    return experiment_dir(experiment_id) / "responses" / "raw"


def experiment_site_dir(experiment_id: str) -> Path:
    return DATA_ROOT / "site" / "experiments" / experiment_id


def experiment_site_audio_dir(experiment_id: str) -> Path:
    return experiment_site_dir(experiment_id) / "audio"


def experiment_site_report_dir(experiment_id: str) -> Path:
    return experiment_site_dir(experiment_id) / "report"
