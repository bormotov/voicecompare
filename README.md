# voicecompare

A pipeline for blind comparison of text-to-speech (TTS) models. The organizer
prepares audio, runs local inference, builds a static survey, and calculates
listener ratings.

## Commands

- `prepare` — slice WAV recordings using TSV metadata or import finished clips
- `just prepare <dataset-id>` — prepare a dataset from the standard input paths
- `just info <dataset-id>` — inspect inputs, generated phrase coverage, surveys, and reports
- `just clean <dataset-id>` — remove derived results while keeping source audio, transcripts, and raw responses
- `infer` — run local inference with Qwen3-TTS Base or Chatterbox Multilingual
- `just experiment <dataset-id>` — create an experiment configuration from manifests
- `build-site` — build the static site and experiment surveys
- `just build-site` — build the site from all `experiment.yaml` files
- `just report` — calculate results for all experiments
- `just report-experiment <id>` — calculate results for one experiment
- `just demo` — run the full offline pipeline with the included demo clips

## Getting started

The example below uses dataset `ds-002` and experiment `exp-002`.

The goal is to assess whether TTS can replace a speaker. Use one short clip to
condition generation on the speaker's voice, then select several other phrases
from the same recording. Each generated phrase will be compared with the
speaker's original performance. Put the reference phrase first in `samples.tsv`.

1. Install the core dependencies and create the input directory:

   ```sh
   just install
   mkdir -p voicecompare-data/inputs/ds-002
   ```

2. Convert the source recording to mono, 24 kHz WAV and save it as
   `voicecompare-data/inputs/ds-002/recording.wav`. FFmpeg detects the input
   format; change `source.m4a` to your actual file name (for example, `.mp3`):

   ```sh
   ffmpeg -i voicecompare-data/inputs/ds-002/source.m4a -vn -ac 1 -ar 24000 -c:a pcm_s16le voicecompare-data/inputs/ds-002/recording.wav
   ```

3. Create a transcript with timestamps:

   ```sh
   just whisper ds-002
   ```

   Whisper writes `voicecompare-data/inputs/ds-002/transcript/recording.tsv`.
   Copy it and edit the list of selected phrases:

   ```sh
   cp voicecompare-data/inputs/ds-002/transcript/recording.tsv voicecompare-data/inputs/ds-002/transcript/samples.tsv
   ```

   In `samples.tsv`, keep the header and only the rows you want. The first data
   row is a short, clean voice reference; the following rows are phrases whose
   generated versions will be compared with the speaker's original performance.
   Keep Whisper's column order and millisecond timestamps. You do not need to add
   IDs or convert the times.

4. Slice the clips from the recording and prepare the dataset:

   ```sh
   just prepare ds-002
   ```

   The first row becomes `narrator.wav`; the remaining rows receive IDs `p01`,
   `p02`, and so on. The command writes the reference, original phrases, and
   manifest under `voicecompare-data/datasets/ds-002/prepared/`.

5. Run all configured models:

   ```sh
   just infer ds-002
   ```

   On the first run, separate model environments are installed and model weights
   are downloaded.

6. Generate the experiment configuration from the prepared and inference manifests:

   ```sh
   just experiment ds-002
   ```

   Then build the site:

   ```sh
   just build-site
   ```

   If the build stops because sample durations vary too much, review the clips.
   Adjust the threshold in `datasets/ds-002/prepared/manifest.yaml` if needed.

7. Preview the survey locally:

   ```sh
   python3 -m http.server 8000 --directory voicecompare-data
   ```

   Open `http://127.0.0.1:8000/site/experiments/exp-002/`. After publishing the
   site, participants can download their response JSON files.

8. Put the received JSON files in
   `voicecompare-data/experiments/exp-002/responses/raw/` and generate the report:

   ```sh
   just report-experiment exp-002
   ```

   The report is available at
   `http://127.0.0.1:8000/site/experiments/exp-002/report/`.

## Logging

Use `just info ds-002` to inspect progress. Output such as
`Модель qwen3-0.6b: 2/5 фраз` means WAV files exist for two of the five current
phrases; after preparation, the next step is `just infer ds-002`.

To rerun a dataset from its saved inputs, use `just clean ds-002`. It removes
`prepared/`, `generated/`, related experiment configs (including organizer
edits), private layouts and reports, and local survey and report pages. It keeps
source audio, transcripts, and raw response JSON. If raw responses exist, the
command warns that they belong to the old survey; remove them before counting
responses for a rebuilt survey.

All commands use the shared Loguru configuration:

- File logs at level `DEBUG` and above are written to `./logs/`, relative to the
  current working directory. When run from the project root, this is
  `<project-root>/logs/`.
- Console logs at level `INFO` and above are written to stderr.

The `prepare`, `infer`, and `whisper` commands log `Started`, `Ended`, and the
files they create.

## Working data

Private and public data are stored under `voicecompare-data/`, relative to the
current working directory:

```
voicecompare-data/
  datasets/<dataset-id>/
    source/
      recording.wav
      phrases.tsv
      references.tsv
    prepared/
      originals/
      references/
      manifest.yaml
    generated/<model-id>/
      clips/
      manifest.yaml
  experiments/<experiment-id>/
    experiment.yaml
    private/
      manifest.yaml
      results.yaml
    responses/raw/
  site/
    index.html
    experiments/<experiment-id>/
      index.html
      audio/
      report/index.html
```

- `datasets/` contains the organizer's private working data: source recordings,
  timestamps, references, prepared clips, and manifests.
- `experiments/<id>/private/` contains the private sample mapping and
  calculations, including `manifest.yaml` and `results.yaml`.
- `site/` contains the public static site (HTML, JS, and anonymized
  `sample-<pn>-<vn>.wav` clips), which can be served by any static host.

Experiment configuration is stored in
`voicecompare-data/experiments/<experiment-id>/experiment.yaml`. The `phrases`
list defines the phrase order, dataset and phrase IDs, and models selected for
each phrase:

```yaml
id: exp-001
title: Russian speech comparison
description: A short blind listening test.
phrases:
  - dataset: ds-001
    id: p01
    models: [qwen3-0.6b, qwen3-1.7b, chatterbox-multilingual]
publication:
  results_yaml: false
  audit_data: false
```

`just build-site` builds all configured experiments. Clips are normalized to
mono WAV at 24 kHz and a target loudness of −23 LUFS. The mapping from public
sample IDs to their sources stays in
`experiments/<experiment-id>/private/manifest.yaml`; the public `survey.json`
contains only phrase text, anonymized IDs, and audio paths.

The `duration_spread_threshold` setting in
`datasets/<dataset-id>/prepared/manifest.yaml` controls the allowed relative
difference between the longest and shortest sample for a phrase. The default
is `0.5` (50%). For example, `duration_spread_threshold: 1.0` allows a spread
of up to 100%. If the spread exceeds the threshold, the build logs a warning
and stops with an error. It is calculated as:
`(maximum duration - minimum duration) / minimum duration`.

To preview the site locally, run this from the project root:

```sh
python3 -m http.server 8000 --directory voicecompare-data
```

Open `http://127.0.0.1:8000/site/`. The `/site/` prefix also checks that links
work when the site is hosted under a path prefix. On the experiment page,
manually check playback, independent ratings, the technical skip, and JSON
downloads such as `exp-001-abcdefgh.json`.

The rating scale is: −2 “certain this is generated”, −1 “probably generated”,
0 “cannot tell”, +1 “probably original”, +2 “certain this is original”. Each
sample is rated independently. A technical skip is downloaded as `null`. The
download button remains disabled until every sample has a response. The JSON
contains `experiment_id` and an `answers` object keyed by sample IDs.

Save the received JSON files in
`voicecompare-data/experiments/<id>/responses/raw/`, then run `just report` for
all experiments or `just report-experiment <id>` for one. Files are accepted
based on their contents, even if their names have changed. Files for another
experiment or invalid files are reported and skipped. `results.yaml` and
`audit.json` are written to the experiment's private directory. The report page
is refreshed at its permanent URL after calculation.

Data publication is disabled by default. In `experiment.yaml`, set
`publication.results_yaml: true` to publish the aggregate results, or
`publication.audit_data: true` to publish anonymized responses and the mapping
from sample IDs to sources. Rebuilding the site removes public copies when the
corresponding setting is disabled.

The full source recording and voice-cloning references remain in the
organizer's working data and are not included in the public static site.

## Demo run

`just demo` imports the ready-made WAV clips, builds a static survey, loads
control responses, creates an HTML report, and independently reproduces the
calculations from the audit export. It does not run models and needs no GPU,
model weight downloads, or API keys. If the project environment is not yet
installed, `just install` may need access to PyPI. Run files are created under
`examples/demo/work/`.

The demo clips are synthetic Russian speech produced by the local system voice
at three speaking rates. They are fixtures for exercising the pipeline, not a
comparison or quality evaluation of TTS models.

## Local inference

Use `.venv` for regular commands. The `just` install recipes use Python 3.12
and the local `.uv-cache/` cache:

```sh
just install
```

Qwen3-TTS and Chatterbox require incompatible versions of `transformers`, so
each adapter is an independent `uv` project with its own `pyproject.toml`,
`uv.lock`, and `.venv`. These are not a workspace: each project resolves its
dependencies independently. Each installs the root `voicecompare` package from
the local path and only the model library it needs.

```text
envs/
  qwen3-0.6b/{pyproject.toml, uv.lock, .venv/}
  qwen3-1.7b/{pyproject.toml, uv.lock, .venv/}
  chatterbox-multilingual/{pyproject.toml, uv.lock, .venv/}
  cosyvoice3-mlx/{pyproject.toml, uv.lock, .venv/}
  xtts-v2/{pyproject.toml, uv.lock, .venv/}
  f5-tts-russian/{pyproject.toml, uv.lock, .venv/}
  whisper/{pyproject.toml, uv.lock, .venv/}
```

Whisper is installed in its own environment. Create a Russian transcript with
segment timestamps in TSV format:

```sh
just whisper ds-001
```

On the first run, the command installs the environment and downloads Whisper
weights to `.whisper-cache/`. It writes a UTF-8 TSV with readable Cyrillic and
segment timestamps in milliseconds. Processing is local; the audio is not sent
to an external service. Listen to and correct the text manually, especially if
the recording has background music. Convert timestamps to seconds before using
them in `phrases.tsv`. Whisper uses the system `ffmpeg` to read audio.

```sh
just install-qwen-06b
just install-qwen-17b
just install-chatterbox
```

The `infer` recipe runs all available models in sequence: Qwen 0.6B, Qwen 1.7B,
and Chatterbox Multilingual. Each uses the first reference, reads its text from
`reference.tsv`, and generates clips for every phrase in the dataset:

```sh
just infer ds-001
```

To run only one model, specify its backend. These recipes also install the
required environment on first run:

```sh
just infer-qwen-06b ds-001
just infer-qwen-17b ds-001
just infer-chatterbox ds-001
```

The optional backends have separate environments and do not change `just infer`:

```sh
just infer-cosyvoice3-mlx ds-001 # macOS arm64; MLX 8-bit checkpoint
just infer-xtts-v2 ds-001
just infer-f5-tts-russian ds-001
```

CosyVoice uses `mlx-community/Fun-CosyVoice3-0.5B-2512-8bit` and requires Apple
Silicon. XTTS-v2 uses the Coqui Public Model License. On the first inference,
Coqui displays its terms and asks for explicit confirmation; review them and
answer `y` only if you accept. The recipes do not set `COQUI_TOS_AGREED`.
F5-TTS Russian uses the v2 checkpoint
and vocabulary from `Misha24-10/F5-TTS_RUSSIAN`, with the upstream Vocos
vocoder. Supply an exact reference transcript with `--reference-text`, or put
it in the prepared manifest. Its model is CC BY-NC 4.0.

For direct CLI use, run the executable from `envs/qwen3-0.6b/.venv/`,
`envs/qwen3-1.7b/.venv/`, or `envs/chatterbox-multilingual/.venv/`. The CLI
automatically selects CUDA, then Apple MPS, then CPU. Hugging Face weights
launched through `just infer-*` are cached in `.hf-cache/`.

Results and `manifest.yaml` are stored in
`voicecompare-data/datasets/<dataset-id>/generated/<model-id>/`. Re-running one
phrase replaces only that phrase's WAV; neighboring WAV files and manifest
entries are preserved. If the private manifest of a built experiment refers to
the WAV being replaced, the CLI warns that responses must be collected again
after rebuilding the test. Published WAV files are separate copies and remain
unchanged until the site is rebuilt.

### Tested environments

Python 3.12.16 was installed with `uv` into a local project directory, and the
base `.venv` was created. Installing model packages requires access to PyPI.
Qwen3-TTS 0.6B, Qwen3-TTS 1.7B, and Chatterbox Multilingual were tested by
generating a short Russian phrase on macOS 27.2.1 arm64 using Apple MPS. CUDA
and CPU inference have not been tested on this project. The CLI selects CUDA,
then Apple MPS, then CPU; it prints a warning when CPU is selected.
