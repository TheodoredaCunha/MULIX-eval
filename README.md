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

## Update to the latest Hugging Face release

Save any local edits inside `mulix/` first. From the project root, run

```powershell
.\.venv\Scripts\hf.exe download theodoredc/MuLiX-Text-Audio --local-dir mulix
.\.venv\Scripts\python.exe -m pip install -r mulix/requirements.txt
```

## Recreate the local installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install huggingface_hub==0.36.2
.\.venv\Scripts\hf.exe download theodoredc/MuLiX-Text-Audio --revision 1c959b0054bb987c9875cc8c9415309a7186ecd3 --local-dir mulix
.\.venv\Scripts\python.exe -m pip install -r mulix/requirements.txt
```

For GPU inference, install matching CUDA builds of torch and torchaudio and set
`device` to `cuda` in the project config.
