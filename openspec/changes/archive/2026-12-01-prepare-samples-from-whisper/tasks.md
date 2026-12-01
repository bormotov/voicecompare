# Tasks

## 1. Read Whisper sample selections and validate inputs

- [x] 1.1 Add a reader for Whisper TSV headers and selected rows, validating required columns, numeric finite millisecond bounds, non-empty text, ordered intervals, and at least two rows; verify with focused tests for valid/reordered headers and malformed or incomplete input.
- [x] 1.2 Add PCM WAV slicing for millisecond intervals with frame-boundary conversion and source-duration checks; verify with small generated WAV fixtures for sample rate, channels, boundaries, unsupported format, and out-of-range intervals.

## 2. Prepare the dataset from samples.tsv

- [x] 2.1 Build the new preparation path that uses the first row as `narrator` reference and subsequent rows as `p01`, `p02`, etc.; populate the existing manifest shape and source copies, and verify generated files and manifest fields with preparation tests.
- [x] 2.2 Ensure rerunning with fewer or changed rows cannot leave stale clips discoverable as active output; verify the behavior with a repeat-run regression test while preserving unrelated prepared files.
- [x] 2.3 Extend CLI and `just prepare <dataset>` to select the default `transcript/samples.tsv` workflow while preserving explicit `phrases.tsv`/`reference.tsv` and `--clips-dir` workflows; verify command help and recipe behavior for new and legacy inputs.

## 3. Document and verify the workflow

- [x] 3.1 Update Russian and English Getting Started instructions to describe copying Whisper output to `transcript/samples.tsv`, placing the reference phrase first, and running `just prepare <dataset>`; verify both guides show the same paths and behavior.
- [x] 3.2 Run the preparation test suite and validate the change with `openspec validate prepare-samples-from-whisper --strict`; confirm the sample workflow produces artifacts accepted by the existing inference input contract.
