"""Run and independently verify the offline example pipeline."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEMO = Path(__file__).resolve().parent
WORK = DEMO / "work"
DATA = WORK / "voicecompare-data"
CLI = ROOT / ".venv" / "bin" / "voicecompare"


def run_cli(*args: str) -> None:
    subprocess.run([str(CLI), *args], cwd=WORK, check=True)


def prepare_generated_model(model_id: str) -> None:
    source = DEMO / "clips" / model_id / "p01.wav"
    model_dir = DATA / "datasets" / "demo-ds" / "generated" / model_id
    clips_dir = model_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, clips_dir / "p01.wav")
    manifest = {
        "dataset": "demo-ds",
        "model": model_id,
        "clips": [
            {
                "id": "p01",
                "text": "Это демонстрационный пример голосового сравнения.",
                "clip": str(clips_dir / "p01.wav"),
            }
        ],
    }
    (model_dir / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def write_control_responses() -> None:
    layout_path = DATA / "experiments" / "demo-exp" / "private" / "manifest.yaml"
    layout = yaml.safe_load(layout_path.read_text(encoding="utf-8"))
    sample_ids = {
        sample["source_key"]: sample["id"]
        for phrase in layout["phrases"]
        for sample in phrase["samples"]
    }
    control = yaml.safe_load((DEMO / "control-answers.yaml").read_text(encoding="utf-8"))
    raw_dir = DATA / "experiments" / "demo-exp" / "responses" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for index, values in enumerate(control["responses"], start=1):
        answers = {sample_ids[source]: score for source, score in values.items()}
        output = raw_dir / f"demo-control-{index:02d}.json"
        output.write_text(
            json.dumps({"experiment_id": "demo-exp", "answers": answers}, indent=2),
            encoding="utf-8",
        )


def verify_audit_recalculation() -> None:
    private = DATA / "experiments" / "demo-exp" / "private"
    audit = json.loads((private / "audit.json").read_text(encoding="utf-8"))
    results = yaml.safe_load((private / "results.yaml").read_text(encoding="utf-8"))
    mapping = audit["sample_mapping"]
    scores = (-2, -1, 0, 1, 2)
    source_counts: dict[str, dict[str, Any]] = {}
    comparison_values: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sample in mapping.values():
        key = sample["source_key"]
        source_counts.setdefault(
            key, {"responses": 0, "technical_skips": 0, "scores": {score: 0 for score in scores}}
        )
    for response in audit["responses"]:
        by_phrase: dict[str, dict[str, int | None]] = defaultdict(dict)
        for sample_id, value in response["answers"].items():
            sample = mapping[sample_id]
            key = sample["source_key"]
            group = source_counts[key]
            group["responses"] += 1
            if value is None:
                group["technical_skips"] += 1
            else:
                group["scores"][value] += 1
            by_phrase[sample["phrase_id"]][key] = value
        for values in by_phrase.values():
            original = values.get("original")
            if original is None:
                continue
            for key, score in values.items():
                if key != "original" and score is not None:
                    comparison_values[key].append((original, score))

    for key, counts in source_counts.items():
        result = results["sources"][key]
        scored = sum(counts["scores"].values())
        positive = counts["scores"][1] + counts["scores"][2]
        assert result["responses"] == counts["responses"]
        assert result["technical_skips"] == counts["technical_skips"]
        assert result["score_counts"] == counts["scores"]
        expected_share = positive / scored if scored else None
        assert result["original_likely_share"] == expected_share

    for key, pairs in comparison_values.items():
        result = results["comparison_with_original"][key]
        original_mean = sum(original for original, _ in pairs) / len(pairs)
        model_mean = sum(model for _, model in pairs) / len(pairs)
        assert result["paired_responses"] == len(pairs)
        assert math.isclose(result["original_mean_score"], original_mean)
        assert math.isclose(result["model_mean_score"], model_mean)
        assert math.isclose(result["mean_score_difference"], model_mean - original_mean)

    report = DATA / "site" / "experiments" / "demo-exp" / "report"
    page = (report / "index.html").read_text(encoding="utf-8")
    catalog = (DATA / "site" / "index.html").read_text(encoding="utf-8")
    assert "Оценки по источникам" in page
    assert "Отчёт готов" in catalog
    assert not (report / "results.yaml").exists()
    assert not (report / "audit.json").exists()
    print("Audit export recalculation and default-private publication passed.")


def main() -> None:
    if not CLI.is_file():
        raise SystemExit("Не найдено .venv/bin/voicecompare; сначала выполните just install.")
    WORK.mkdir(parents=True, exist_ok=True)
    run_cli(
        "prepare",
        "--dataset",
        "demo-ds",
        "--clips-dir",
        str(DEMO / "clips" / "original"),
        "--phrases",
        str(DEMO / "phrases.tsv"),
    )
    for model_id in ("demo-a", "demo-b"):
        prepare_generated_model(model_id)
    experiment = DATA / "experiments" / "demo-exp"
    experiment.mkdir(parents=True, exist_ok=True)
    (experiment / "experiment.yaml").write_text(
        """id: demo-exp
title: Демонстрационный прогон
description: Короткая синтетическая фраза для проверки конвейера.
publication:
  results_yaml: false
  audit_data: false
phrases:
  - dataset: demo-ds
    id: p01
    models: [demo-a, demo-b]
""",
        encoding="utf-8",
    )
    run_cli("build-site")
    write_control_responses()
    run_cli("report", "--experiment", "demo-exp")
    verify_audit_recalculation()
    print(f"Demo site: {DATA / 'site'}")
    print(f"Survey: {DATA / 'site/experiments/demo-exp/index.html'}")
    print(f"Report: {DATA / 'site/experiments/demo-exp/report/index.html'}")


if __name__ == "__main__":
    main()
