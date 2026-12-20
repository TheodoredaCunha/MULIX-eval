# MuLiX audio evaluation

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
.\.venv\Scripts\python.exe -m pip install huggingface_hub==0.36.2
.\.venv\Scripts\hf.exe download theodoredc/MuLiX-Text-Audio --revision 1c959b0054bb987c9875cc8c9415309a7186ecd3 --local-dir mulix
.\.venv\Scripts\python.exe -m pip install -r mulix/requirements.txt
```

For GPU inference, install matching CUDA builds of torch and torchaudio and set
`device` to `cuda` in the project config.
