python := "3.12"
uv_env := "UV_CACHE_DIR=.uv-cache UV_PYTHON_INSTALL_DIR=.uv-python"

default:
    @just --list

install:
    {{uv_env}} uv sync --python {{python}}

prepare dataset: install
	@if [ -f "voicecompare-data/inputs/{{dataset}}/transcript/samples.tsv" ]; then .venv/bin/voicecompare prepare --dataset "{{dataset}}" --wav "voicecompare-data/inputs/{{dataset}}/recording.wav" --samples "voicecompare-data/inputs/{{dataset}}/transcript/samples.tsv"; elif [ -f "voicecompare-data/inputs/{{dataset}}/phrases.tsv" ]; then .venv/bin/voicecompare prepare --dataset "{{dataset}}" --wav "voicecompare-data/inputs/{{dataset}}/recording.wav" --phrases "voicecompare-data/inputs/{{dataset}}/phrases.tsv" --references "voicecompare-data/inputs/{{dataset}}/reference.tsv"; else echo "Не найдено voicecompare-data/inputs/{{dataset}}/transcript/samples.tsv или voicecompare-data/inputs/{{dataset}}/phrases.tsv"; exit 1; fi

info dataset: install
	@.venv/bin/voicecompare info "{{dataset}}"

clean dataset: install
	@.venv/bin/voicecompare clean "{{dataset}}"

build-site: install
	@.venv/bin/voicecompare build-site

experiment dataset: install
	@.venv/bin/voicecompare experiment --dataset "{{dataset}}"

report: install
	@.venv/bin/voicecompare report

report-experiment experiment: install
	@.venv/bin/voicecompare report --experiment "{{experiment}}"

demo: install
	@.venv/bin/python examples/demo/run_demo.py

install-qwen-06b:
    {{uv_env}} uv sync --project envs/qwen3-0.6b --python {{python}}

install-qwen-17b:
    {{uv_env}} uv sync --project envs/qwen3-1.7b --python {{python}}

install-chatterbox:
    {{uv_env}} uv sync --project envs/chatterbox-multilingual --python {{python}}

install-cosyvoice3-mlx:
    {{uv_env}} uv sync --project envs/cosyvoice3-mlx --python {{python}}

install-xtts-v2:
    {{uv_env}} uv sync --project envs/xtts-v2 --python {{python}}

install-f5-tts-russian:
    {{uv_env}} uv sync --project envs/f5-tts-russian --python {{python}}

install-whisper:
    {{uv_env}} uv sync --project envs/whisper --python {{python}}

infer-qwen-06b dataset: install-qwen-06b
	@HF_HOME=.hf-cache envs/qwen3-0.6b/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model qwen3-0.6b

infer-qwen-17b dataset: install-qwen-17b
	@HF_HOME=.hf-cache envs/qwen3-1.7b/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model qwen3-1.7b

infer-chatterbox dataset: install-chatterbox
	@HF_HOME=.hf-cache envs/chatterbox-multilingual/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model chatterbox-multilingual

infer-cosyvoice3-mlx dataset: install-cosyvoice3-mlx
	@HF_HOME=.hf-cache envs/cosyvoice3-mlx/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model cosyvoice3-0.5b-mlx

infer-xtts-v2 dataset: install-xtts-v2
	@HF_HOME=.hf-cache envs/xtts-v2/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model xtts-v2

infer-f5-tts-russian dataset: install-f5-tts-russian
	@HF_HOME=.hf-cache envs/f5-tts-russian/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model f5-tts-russian

infer dataset: install-qwen-06b install-qwen-17b install-chatterbox
	@HF_HOME=.hf-cache envs/qwen3-0.6b/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model qwen3-0.6b
	@HF_HOME=.hf-cache envs/qwen3-1.7b/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model qwen3-1.7b
	@HF_HOME=.hf-cache envs/chatterbox-multilingual/.venv/bin/voicecompare infer --dataset "{{dataset}}" --model chatterbox-multilingual

whisper dataset: install-whisper
	@envs/whisper/.venv/bin/voicecompare-whisper "voicecompare-data/inputs/{{dataset}}/recording.wav" "voicecompare-data/inputs/{{dataset}}/transcript" --model small

infer-help:
    @.venv/bin/voicecompare infer --help
