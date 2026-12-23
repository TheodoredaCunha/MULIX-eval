# MuLiX audio evaluation

## Choose a trained MuLiX checkpoint

Set `model_variant` in the root `config.json` independently of `retrieval_task`.
The two checkpoints differ in MusicConRec pretraining. Both accept audio and text.

| Value | Pretraining | Weights |
| --- | --- | --- |
| `with_chord_beat` (default) | Chord-beat supervision | `model.safetensors` |
| `no_chord_beat` | Reconstruction only | `model_no_chord_beat.safetensors` |
| `both` | Run both sequentially | Both files |

After updating this repo on an existing server, update the classifier and
weights together once. Git ignores the downloaded `mulix/` directory.

```bash
cd /workspace/MULIX-eval
/venv/main/bin/hf download theodoredc/MuLiX-Text-Audio --revision ac3cc904c23067037fca824ceacc35360a62d775 --local-dir mulix
/venv/main/bin/python -m pip install -r mulix/requirements.txt
```

Use `--variant` for a single run without editing the config.

```bash
bash run_retrieval.sh --variant both --task combined
bash run_retrieval.sh --variant with_chord_beat --task main_caption
bash run_retrieval.sh --variant no_chord_beat --task alt_caption
```

With `both`, each checkpoint encodes the same dataset independently. The
two output directories share a timestamp. Each summary includes
`model_variant` and `checkpoint`. On Windows, run
`.\.venv\Scripts\python.exe evaluate_retrieval.py --variant both --device cpu`.

## Choose a MusicBench task

Set `"retrieval_task": "combined"` in the root `config.json` to any name
below. Override it for a single run
with `--task`. Use `python evaluate_retrieval.py --list-tasks` to list choices.

| Task | Evaluation |
| --- | --- |
| `prompt_ch` | Original chord prompt retrieval |
| `key` | Weighted key classification only |
| `main_caption` | Main captions A and B, scored separately |
| `alt_caption` | Alternate captions A and B, scored separately |
| `combined` | Original chord prompts and weighted key classification (default) |
| `captions` | Legacy name for main caption retrieval |
| `main_caption_A`, `main_caption_B` | One main-caption split |
| `attributes` | All five generated attribute retrieval tasks |
| `key_retrieval`, `mode`, `bpm`, `beats_per_bar`, `chord_progression` | One generated attribute retrieval task |

```bash
bash run_retrieval.sh --task prompt_ch
bash run_retrieval.sh --task key
bash run_retrieval.sh --task main_caption
bash run_retrieval.sh --task alt_caption
```

## New SSH server

On a fresh Vast.ai instance with Python 3.12 at `/venv/main/bin/python`,
clone the evaluation repo and run the following once. Reuse an existing
model download if already present.

```bash
cd /workspace/MULIX-eval
/venv/main/bin/python -m pip install huggingface_hub==0.36.2
/venv/main/bin/hf download theodoredc/MuLiX-Text-Audio --revision ac3cc904c23067037fca824ceacc35360a62d775 --local-dir mulix
/venv/main/bin/python -m pip install -r mulix/requirements.txt
```

Put the MusicBench tar in `dataset/`. For each run, including after reconnecting,
use the launcher from the repo root.

```bash
bash run_retrieval.sh
```

The launcher checks the MuLiX import before reading audio. If it detects the
`torchvision::nms` error with PyTorch `2.8.0+cu128`, it installs the matching
`torchvision 0.23.0+cu128` in the project and retries. It sets `PYTHONPATH`
for this run only. Other import errors are printed unchanged. Use
`bash run_retrieval.sh --help` to check imports without starting evaluation.
Set `MULIX_PYTHON` to an absolute interpreter path for a different environment.

## MusicBench retrieval metadata

Keep `MusicBench_test_A.json` and `MusicBench_test_B.json` in the project
root. Both contain one JSON object per line. Run with Python 3.10 or newer.

```bash
python musicbench_stats.py
```

The script creates `dataset/` if missing. Place the audio tar archive there
when available. The metadata check needs no audio or model dependencies.
It prints a summary and writes `results/musicbench_stats.json` with label
frequencies and cross-file comparisons. Re-running replaces this report.

Tracks are matched by `location` and counted once per file using the first
record for each location. Tempo uses exact BPM, beats per bar come from
`prompt_bt`, and chord progressions preserve chord order and repetitions.
Missing labels are excluded from their frequency counts. A singleton label
matches just one track. For labels shared by several tracks, attribute
retrieval can have multiple correct matches.

## MusicBench chord retrieval and key classification (default)

```bash
bash run_retrieval.sh
```

The default combined run encodes each recording once. Results go to
`results/musicbench_combined_<variant>_<timestamp>/`. Append `--task key` or
`--task prompt_ch` to run just one task.

### Key classification

All 400 recordings, including those without chord prompts, are compared
against 24 key descriptions using `musicbench_prompts.key`. The highest
cosine similarity determines the predicted key. The summary reports exact
accuracy and mean [MIREX weighted credit](https://mir-eval.readthedocs.io/latest/api/key.html).
Exact keys score 1, same-mode fifths in either direction 0.5, relative
major/minor 0.3, parallel major/minor 0.2 and other errors 0.
Enharmonic spellings are equivalent. See `key_classification.jsonl` for
each recording's prediction, reference, relationship and credit.

### Chord retrieval

MuLiX uses the original `prompt_ch` text with surrounding whitespace
removed. A and B agree on all 400 locations, so each recording is used once.
Chord retrieval excludes 22 blank prompts. Text-to-audio ranks
378 tracks for each of 361 distinct prompts. All recordings sharing the exact
prompt are relevant. Audio-to-text ranks the 361 prompts for each track.
Different wordings of the same chord sequence count as separate prompts.

Chord-only results go to `results/musicbench_prompt_ch_<variant>_<timestamp>/` for MuLiX. The summary
records excluded locations, Hit@10, Hit@50, recall, mAP and MRR.

## MusicBench main and alternate caption retrieval

Place the MusicBench tar archive in `dataset/` and run

```bash
bash run_retrieval.sh --task main_caption
bash run_retrieval.sh --task alt_caption
```

Each recording is encoded once. Test A and B are scored separately, each
with 400 recordings and 400 strings from the selected field. The evaluator
matches by `location`, so JSON line order has no effect. Each caption has
one correct recording and each recording has one correct caption per split.
MuLiX adds its usual text prefix. The caption token limit is 256 to fit both
files, including the longer B captions. No attribute prompts are added.

Read `results/musicbench_<task>_<variant>_<timestamp>/summary.json`. The split keys
under `metrics` use the selected field, for example `alt_caption_A` and
`alt_caption_B`. Each contains
`text_to_audio` and `audio_to_text` scores. With one positive per query,
Recall@K equals Hit@K and mAP equals MRR. The console and summary report
Hit@10 and Hit@50 using the full ranking. Four JSONL files record the
paired location, first correct rank and top ten matches per query.

## MusicBench attribute retrieval

Use the MuLiX installation below with the full-track classifier. Put one
MusicBench tar archive inside `dataset/` or supply an extracted directory.
WAV basenames must match the JSON locations. Wrapper directories are fine.
On the SSH server, use `bash run_retrieval.sh --task attributes`.

```bash
python evaluate_retrieval.py --task attributes
# Example with explicit overrides
python evaluate_retrieval.py --task attributes --dataset dataset/musicbench.tar.gz --device cpu
```

The evaluator streams archive members without extracting files. It checks
A and B for conflicting annotations and encodes each shared recording once.
It requires all 400 tracks by default. Use `--allow-partial` for smoke tests
only, since a smaller candidate pool changes the scores.

Edit `musicbench_prompts` in `config.json` to change the text queries.
Each prompt describes one attribute only. Full captions are unused.

| Attribute | Example value | Distinct texts | Labeled tracks |
| --- | --- | ---: | ---: |
| Key including mode | Bb major | 24 | 400 |
| Mode | major | 2 | 400 |
| Exact BPM | 166 | 119 | 400 |
| Beats per bar | 3 | 3 | 400 |
| Ordered chord progression | Ebm → Bm7 → Ebm → F#m | 353 | 378 |

Chord text uses a vertical bar between successive chords. Matching preserves
spelling, order and repetitions. Each field is scored separately by cosine
similarity. For text-to-audio, every track with the exact value is relevant.
For audio-to-text, each clip retrieves one correct text among distinct values.
Tied scores retain sorted candidate order.

Each attribute run writes `results/musicbench_attributes_<variant>_<timestamp>/summary.json` and a JSONL
file per attribute and direction with the top ten matches per query.
Metrics average equally across queries within a task. **mAP** averages precision
at each relevant rank. **MRR** averages the reciprocal first relevant rank.
**Hit@K** measures whether any relevant result was retrieved, while
**Recall@K** measures the fraction of all relevant results retrieved.
Hit rates use K = 10 and 50. Recall uses K = 1, 5, 10 and 50.
Cutoffs larger than the candidate pool are omitted.

## GTZAN genre classification

Install the plotting dependency once in your evaluation environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
```

Place clips in `dataset/` or set `dataset_path` in `config.json` to an absolute
path such as `D:/Music` or a path relative to this project. Subfolders are included.
Extract one copy of GTZAN, keeping the genre folders intact. Both
`dataset/genres/blues/blues.00000.au` and
`dataset/Data/genres_original/blues/blues.00000.wav` work.
The immediate parent folder supplies the true genre. Files outside the
configured genres are ignored. Edit the values in `genre_prompts` to change
the English descriptions. Run from PowerShell in this folder.

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Each run creates a timestamped JSON Lines file in `results/`. Each line contains
the relative filename and ranked predictions (label, score, cosine) or an error.
MuLiX processes the entire track in ten-second segments and averages their
embeddings by recorded duration before scoring. Scores depend on the
candidate descriptions. The matching `.summary.json` reports accuracy,
macro F1 across all configured genres (zero for undefined F1), per-genre
metrics and a confusion matrix with true genres as rows and predictions as
columns. Unreadable files are logged and excluded. The script exits with a
failure status after saving results if any clips failed.

All matching clips are evaluated. For a test split, point `dataset_path` at
that split alone, preserving genre folders. For unlabeled prediction, replace
`genre_prompts` with a `labels` array of candidate strings.

## Compare genre captions

Run `evaluate.py` once to compare all five prompt sets on the same tracks.
The baseline uses `genre_prompts` unchanged. Each entry in `caption_templates`
replaces `{genre}` with the baseline phrase after removing a trailing
` music`. For example, the jazz candidates across the five sets are

| Set | Jazz caption |
| --- | --- |
| baseline | jazz music |
| song | a jazz song |
| track | a jazz track |
| listening | I am listening to jazz music. |
| recording | a recording of jazz music |

MuLiX encodes each recording once. Each set ranks the ten genres separately
and its scores sum to one. The console compares accuracy and macro F1.
In both output files, the top-level fields retain the baseline results.
Look under `templates.song`, for example, for that set's ranked predictions
in the JSONL file and its metrics and confusion matrix in the summary.
Use `"caption_templates": {}` to run only the baseline.

Each labeled run with at least one successful prediction also saves one
confusion matrix PNG per set in `results/`, such as
`<timestamp>.00-baseline.confusion.png` and `<timestamp>.01-song.confusion.png`.
Rows show actual genres and columns show predictions. The orange outline
marks correct predictions. All plots in a run share the same count scale.

For prompt selection, compare templates on a validation split and reserve
a separate test split for the final score.

## Run GTZAN on the SSH server

After pulling the plotting changes, run
`python -m pip install -r /workspace/MULIX-eval/requirements-eval.txt`
once in the server's evaluation environment.

After connecting to the server, run these commands in Bash.

```bash
cd /workspace/MULIX-eval
export PYTHONPATH="$PWD/.mulix-packages:$PYTHONPATH"
python evaluate.py
```

Repeat the first two commands in each new SSH session. The export puts
the project's `torchvision 0.23.0+cu128` ahead of the incompatible server
version, avoiding the `operator torchvision::nms does not exist` error
with `torch 2.8.0+cu128`. This assumes the compatible package is already
installed in `.mulix-packages/` on the server.

## Update MuLiX from Hugging Face

Open PowerShell in `MULIX-eval`, the folder containing `evaluate.py`.
These commands use the project's virtual environment directly, so activation
is optional. If `.venv\Scripts\hf.exe` is missing, follow
[Recreate the local installation](#recreate-the-local-installation) first.

Finish any running evaluation and back up local edits inside `mulix/`.
The download can overwrite files there, including `mulix/config.json`.
Your evaluation settings belong in the **project root** `config.json`.
The commands leave that file, `evaluate.py`, `dataset/`, and `results/` alone.

### 1. Download the model and install its dependencies

Run each command separately. If the download fails, resolve the error and
retry it before installing dependencies.

```powershell
.\.venv\Scripts\hf.exe download theodoredc/MuLiX-Text-Audio --local-dir mulix
.\.venv\Scripts\python.exe -m pip install -r mulix/requirements.txt
```

The first command downloads the default branch of
[MuLiX-Text-Audio](https://huggingface.co/theodoredc/MuLiX-Text-Audio)
into `mulix/`. This includes the classifier, weights, tokenizer, and model
configuration. Keep `mulix/.cache/huggingface/` so the downloader can reuse
unchanged files on future updates.

The second command installs the versions required by the downloaded model
into `.venv`. It can change existing packages, including PyTorch. If you use
CUDA, check GPU availability after the update.

### 2. Verify the installation

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'mulix'); from classify import MuLiX; MuLiX(); print('MuLiX loaded on CPU')"
```

Expect `No broken requirements found.` followed by `MuLiX loaded on CPU`.
The second command loads the weights without reading your dataset.
For CUDA, also run the following command and confirm it prints `True` before
setting `device` to `cuda`.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

### 3. Run GTZAN again

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Compare the new timestamped summary in `results/` with earlier runs using
the same clips and prompts. For reproducible experiments, use the pinned
download below and record the revision with your results. Replace the hash
with the desired commit from the [model history](https://huggingface.co/theodoredc/MuLiX-Text-Audio/commits/main).

## Recreate the local installation

For a fresh setup, run these commands from the project root. They install
the specific revision previously tested with this evaluator. To use the
latest version instead, omit `--revision` and its hash.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m pip install huggingface_hub==0.36.2
.\.venv\Scripts\hf.exe download theodoredc/MuLiX-Text-Audio --revision ac3cc904c23067037fca824ceacc35360a62d775 --local-dir mulix
.\.venv\Scripts\python.exe -m pip install -r mulix/requirements.txt
```

For GPU inference, install matching CUDA builds of torch and torchaudio and set
`device` to `cuda` in the project config.
