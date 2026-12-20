"""Rank candidate descriptions for each audio file in the configured dataset."""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".wav", ".au", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}


def summarize(matrix):
    total = sum(sum(row.values()) for row in matrix.values())
    correct = sum(row[g] for g, row in matrix.items())
    metrics = {}
    for g, row in matrix.items():
        support = sum(row.values())
        predicted = sum(r[g] for r in matrix.values())
        metrics[g] = {
            "support": support,
            "precision": row[g] / predicted if predicted else 0,
            "recall": row[g] / support if support else 0,
            "f1": 2 * row[g] / (support + predicted) if support + predicted else 0,
        }
    return {
        "evaluated": total, "correct": correct,
        "accuracy": correct / total if total else None,
        "macro_f1": sum(m["f1"] for m in metrics.values()) / len(metrics) if total else None,
        "per_genre": metrics, "confusion_matrix": matrix,
    }


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    dataset = ROOT / Path(config["dataset_path"]).expanduser()
    prompts = config.get("genre_prompts")
    labels = list(prompts.values()) if prompts else config.get("labels")
    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) and label.strip() for label in labels
    ):
        raise SystemExit("Set nonempty genre prompts or labels in config.json.")
    if prompts:
        genre_for = {caption: genre for genre, caption in prompts.items()}
        if len(genre_for) != len(prompts):
            raise SystemExit("Each genre needs a distinct prompt.")
        matrix = {g: dict.fromkeys(prompts, 0) for g in prompts}
    if not dataset.is_dir():
        raise SystemExit(f"Dataset directory missing: {dataset}")
    clips = sorted(p for p in dataset.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    ignored = 0
    if prompts:
        matched = [p for p in clips if p.parent.name.lower() in prompts]
        ignored = len(clips) - len(matched)
        clips = matched
        if ignored:
            print(f"Ignoring {ignored} audio files outside recognized genre folders.")
    if not clips:
        if prompts:
            print("Expected audio directly inside folders named", ", ".join(prompts))
        print(f"No audio files found in {dataset}")
        return

    sys.path.insert(0, str(ROOT / "mulix"))
    from classify import MuLiX

    model = MuLiX(device=config["device"])
    output = ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    output.parent.mkdir(exist_ok=True)
    print(f"Saving predictions to {output}")
    failures = 0
    with output.open("x", encoding="utf-8") as stream:
        for index, clip in enumerate(clips, 1):
            row = {"file": clip.relative_to(dataset).as_posix()}
            if prompts:
                actual = clip.parent.name.lower()
                row["actual"] = actual
            try:
                row["predictions"] = model.classify(str(clip), labels)
                if prompts:
                    predicted = genre_for[row["predictions"][0]["label"]]
                    row.update(predicted=predicted, correct=actual == predicted)
                    matrix[actual][predicted] += 1
            except (RuntimeError, OSError, ValueError) as error:
                row["error"] = str(error)
                failures += 1
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(f"[{index}/{len(clips)}]", clip.name, row.get("error") or
                  row.get("predicted") or row["predictions"][0]["label"])
    if prompts:
        report = summarize(matrix)
        report.update(failed=failures, ignored=ignored, config=config)
        summary = output.with_suffix(".summary.json")
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Metrics saved to {summary}")
        if report["evaluated"]:
            print(f"Accuracy {report['accuracy']:.2%} | Macro F1 {report['macro_f1']:.4f}")
    if failures:
        raise SystemExit(f"{failures} clips failed. See {output} for details.")


if __name__ == "__main__":
    main()
