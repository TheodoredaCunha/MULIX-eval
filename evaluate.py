"""Rank candidate descriptions for each audio file in the configured dataset."""
import json
import re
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


def caption_sets(prompts, templates):
    sets = {"baseline": prompts}
    for name, template in templates.items():
        if name == "baseline" or not isinstance(template, str) or "{genre}" not in template:
            raise SystemExit(f"Invalid caption template {name!r}. Use {{genre}} and reserve baseline.")
        sets[name] = {
            genre: template.replace("{genre}", caption.strip().removesuffix(" music"))
            for genre, caption in prompts.items()
        }
    return sets


def rank_sets(predictions, sets):
    # MuLiX sorts by cosine. Normalize each template over its own genres.
    by_label = {item["label"]: item for item in predictions}
    rankings = {}
    for name, captions in sets.items():
        items = sorted((by_label[c] for c in captions.values()),
                       key=lambda item: item["cosine"], reverse=True)
        total = sum(item["score"] for item in items)
        rankings[name] = [dict(item, score=item["score"] / total) for item in items]
    return rankings


def save_confusion_plots(output, report):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    results = {"baseline": report, **report.get("templates", {})}
    # Keep colors comparable across all templates in this run.
    peak = max(max(row.values()) for result in results.values()
               for row in result["confusion_matrix"].values())
    for index, (name, metrics) in enumerate(results.items()):
        matrix = metrics["confusion_matrix"]
        genres = list(matrix)
        labels = ["Hip-hop" if g == "hiphop" else g.title() for g in genres]
        counts = [[matrix[g][p] for p in genres] for g in genres]
        fig = Figure(figsize=(10, 9), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(peak, 1))
        fig.colorbar(image, ax=ax, shrink=0.78, label="Track count")
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted genre", labelpad=12)
        ax.set_ylabel("Actual genre", labelpad=12)
        ax.set_title(f"MuLiX  /  {name}  •  {metrics['evaluated']} tracks\n"
                     f"Accuracy {metrics['accuracy']:.2%}    Macro F1 {metrics['macro_f1']:.4f}",
                     pad=16, fontsize=15)
        for i, row in enumerate(counts):
            ax.add_patch(Rectangle((i - .48, i - .48), .96, .96,
                                   fill=False, edgecolor="#dc8400", linewidth=2))
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > peak * .56 else "#102943",
                        weight="bold" if i == j else "normal")
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name)
        path = output.with_suffix(f".{index:02d}-{slug}.confusion.png")
        fig.savefig(path, dpi=180)
        fig.clear()
        print(f"Saved {path}")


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
        try:
            import matplotlib
        except ImportError:
            raise SystemExit("Install plotting dependencies with python -m pip install -r requirements-eval.txt")
        sets = caption_sets(prompts, config.get("caption_templates", {}))
        labels = list(dict.fromkeys(c for captions in sets.values() for c in captions.values()))
        matrices = {}
        for name, captions in sets.items():
            if len(set(captions.values())) != len(prompts):
                raise SystemExit(f"Each genre needs a distinct prompt in {name}.")
            matrices[name] = {g: dict.fromkeys(prompts, 0) for g in prompts}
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
                predictions = model.classify(str(clip), labels)
                if prompts:
                    rankings = rank_sets(predictions, sets)
                    row["templates"] = {}
                    for name, ranked in rankings.items():
                        predicted = next(g for g, c in sets[name].items() if c == ranked[0]["label"])
                        result = dict(predictions=ranked, predicted=predicted, correct=actual == predicted)
                        if name == "baseline":
                            row.update(result)
                        else:
                            row["templates"][name] = result
                        matrices[name][actual][predicted] += 1
                else:
                    row["predictions"] = predictions
            except (RuntimeError, OSError, ValueError) as error:
                row["error"] = str(error)
                failures += 1
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(f"[{index}/{len(clips)}]", clip.name, row.get("error") or
                  row.get("predicted") or row["predictions"][0]["label"])
    if prompts:
        report = summarize(matrices.pop("baseline"))
        report["templates"] = {name: summarize(matrix) for name, matrix in matrices.items()}
        report.update(failed=failures, ignored=ignored, config=config)
        summary = output.with_suffix(".summary.json")
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Metrics saved to {summary}")
        if report["evaluated"]:
            save_confusion_plots(output, report)
            for name, metrics in [("baseline", report), *report["templates"].items()]:
                print(f"{name:16} Accuracy {metrics['accuracy']:.2%} | Macro F1 {metrics['macro_f1']:.4f}")
    if failures:
        raise SystemExit(f"{failures} clips failed. See {output} for details.")


if __name__ == "__main__":
    main()
