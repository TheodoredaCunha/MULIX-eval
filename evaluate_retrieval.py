"""Bidirectional MusicBench retrieval using MuLiX cosine similarity."""
import argparse
import inspect
import io
import json
import sys
import tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

from musicbench_stats import ROOT, attributes, load

CAPTION_TOKENS = 256
CHECKPOINTS = {
    "with_chord_beat": "model.safetensors",
    "no_chord_beat": "model_no_chord_beat.safetensors",
}


def select_variants(config, override=None):
    choice = override if override is not None else config.get("model_variant", "with_chord_beat")
    if choice == "both":
        return tuple(CHECKPOINTS)
    if not isinstance(choice, str) or choice not in CHECKPOINTS:
        raise SystemExit("Set model_variant to with_chord_beat, no_chord_beat or both.")
    return (choice,)


HIT_CUTOFFS = (10, 50)
TASKS = {
    "prompt_ch": "Original MusicBench chord prompt retrieval",
    "key": "Weighted key classification only",
    "main_caption": "Main caption retrieval on A and B, scored separately",
    "alt_caption": "Alternate caption retrieval on A and B, scored separately",
    "combined": "Chord prompt retrieval and weighted key classification",
    "captions": "Main captions A and B (legacy name)",
    "main_caption_A": "Main captions from test A only",
    "main_caption_B": "Main captions from test B only",
    "attributes": "All five generated attribute prompts",
    "key_retrieval": "Key retrieval using generated prompts",
    "mode": "Major/minor mode retrieval",
    "bpm": "Exact BPM retrieval",
    "beats_per_bar": "Beats per bar retrieval",
    "chord_progression": "Chord retrieval using generated prompts",
}


def select_task(config, override=None):
    task = override if override is not None else config.get("retrieval_task", "combined")
    if not isinstance(task, str) or task not in TASKS:
        raise SystemExit(f"Invalid retrieval_task {task!r}. Choose from: {', '.join(TASKS)}")
    return task


def caption_metadata(splits="AB", caption_field="main_caption"):
    tracks = {}
    for split in splits:
        field = f"{caption_field}_{split}"
        for row in load(ROOT / f"MusicBench_test_{split}.json"):
            location = row["location"]
            caption = row.get(caption_field)
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Missing {field} for {location}")
            pair = tracks.setdefault(location, {})
            if field in pair:
                raise ValueError(f"Duplicate location in {split}: {location}")
            pair[field] = caption
    if not tracks or any(len(pair) != len(splits) for pair in tracks.values()):
        raise ValueError("Caption comparison requires matching locations in A and B")
    return tracks


def chord_prompt_metadata():
    tracks = {}
    for split in "AB":
        for row in load(ROOT / f"MusicBench_test_{split}.json"):
            location = row["location"]
            prompt = (row.get("prompt_ch") or "").strip()
            values = {"prompt_ch": prompt or None}
            if tracks.setdefault(location, values) != values:
                raise ValueError(f"Conflicting prompt_ch for {location}")
    return tracks


def metadata():
    tracks = {}
    for split in "AB":
        for row in load(ROOT / f"MusicBench_test_{split}.json"):
            location = row["location"]
            values = attributes(row)
            if tracks.setdefault(location, values) != values:
                raise ValueError(f"Conflicting annotations for {location}")
    return tracks


def sources(path, tracks):
    # Match MusicBench filenames even when the archive has a wrapper directory.
    names = {Path(location).name: location for location in tracks}
    if len(names) != len(tracks):
        raise ValueError("Ambiguous filenames in MusicBench metadata")
    if path.is_file():
        archives = [path]
    else:
        archives = [p for p in path.glob("*") if p.is_file() and
                    p.name.lower().endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))]
    if len(archives) > 1:
        raise SystemExit("Multiple archives found. Select one with --dataset PATH.")
    if archives:
        with tarfile.open(archives[0], "r|*") as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in names:
                    with archive.extractfile(member) as stream:
                        yield names[name], io.BytesIO(stream.read())
    else:
        for file in path.rglob("*"):
            if file.name in names and file.is_file():
                yield names[file.name], str(file)


def rank(scores, queries, candidates, expected, labels, output):
    """Rows are queries. All candidates with the same annotation are relevant."""
    cutoffs = [k for k in (1, 5, 10, 50) if k <= len(candidates)]
    rows = []
    for query, target, similarities in zip(queries, expected, scores, strict=True):
        order = sorted(range(len(candidates)), key=lambda i: -similarities[i])
        hits = [r for r, i in enumerate(order, 1) if labels[i] == target]
        metrics = {"mAP": mean(j / r for j, r in enumerate(hits, 1)),
                   "MRR": 1 / hits[0]}
        for k in cutoffs:
            if k in HIT_CUTOFFS:
                metrics[f"hit@{k}"] = int(hits[0] <= k)
            metrics[f"recall@{k}"] = sum(r <= k for r in hits) / len(hits)
        rows.append(metrics)
        record = {"query": query, "target": target, "relevant": len(hits),
                  "first_rank": hits[0], "average_precision": metrics["mAP"],
                  "top10": [{"candidate": candidates[i], "cosine": similarities[i],
                             "relevant": labels[i] == target} for i in order[:10]]}
        print(json.dumps(record, ensure_ascii=False), file=output)
    return {"queries": len(rows), "candidates": len(candidates),
            **{key: mean(row[key] for row in rows) for key in rows[0]}}


class MulixEncoder:
    def __init__(self, device, variant):
        sys.path.insert(0, str(ROOT / "mulix"))
        from classify import MuLiX

        options = {}
        if variant == "no_chord_beat":
            if "no_chord_beat" not in inspect.signature(MuLiX).parameters:
                raise SystemExit("Update the MuLiX classifier and weights using the README download command.")
            options["no_chord_beat"] = True
        self.model = MuLiX(device=device, **options)

    def encode_audio(self, source):
        return self.model._encode_track(source)

    def encode_text(self, texts, captions):
        encoder = self.model.model
        options = {"max_length": CAPTION_TOKENS} if captions else {}
        return encoder.text_projection(encoder.text_encoder(texts, **options))


def evaluate(model, audio, tracks, prompts, folder):
    import torch
    from torch.nn.functional import normalize

    results = {}
    for field, template in prompts.items():
        paths = sorted(p for p in audio if tracks[p][field] is not None)
        # In caption mode each text belongs to its source recording. Keep the
        # location as the relevance ID in both directions, independent of row order.
        captions = template is None
        values = paths if captions else [tracks[p][field] for p in paths]
        labels = sorted(set(values))
        texts = ([tracks[p][field] for p in labels] if captions else
                 [template.replace("{value}", v) for v in labels])
        stats = results[field] = {"excluded_missing_label": len(audio) - len(paths)}
        if not paths:
            continue
        text = torch.cat([model.encode_text(texts[i:i+32], captions or field == "prompt_ch")
                          for i in range(0, len(texts), 32)])
        clips = torch.cat([audio[p] for p in paths])
        scores = (normalize(text) @ normalize(clips).T).cpu()
        if not torch.isfinite(scores).all():
            raise ValueError(f"Non-finite similarities for {field}")
        for direction, matrix, queries, candidates, expected, targets in (
            ("text_to_audio", scores, texts, paths, labels, values),
            ("audio_to_text", scores.T, paths, texts, values, labels),
        ):
            with (folder / f"{field}.{direction}.jsonl").open("w", encoding="utf-8") as out:
                metrics = rank(matrix.tolist(), queries, candidates, expected, targets, out)
            stats[direction] = metrics
            hit_rates = "".join(
                f"  Hit@{k} {metrics[f'hit@{k}']:.2%}"
                for k in HIT_CUTOFFS if f"hit@{k}" in metrics
            )
            print(f"{field:20} {direction}  mAP {metrics['mAP']:.4f}  "
                  f"MRR {metrics['MRR']:.4f}{hit_rates}")
    return results


KEY_WEIGHTS = {"exact": 1.0, "fifth": 0.5, "relative": 0.3, "parallel": 0.2, "other": 0.0}
TONICS = "C C# D Eb E F F# G Ab A Bb B".split()


def parse_key(label):
    note, mode = label.split()
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    if mode not in ("major", "minor"):
        raise ValueError(f"Unknown mode: {mode}")
    return (base[note[0]] + {"": 0, "#": 1, "b": -1}[note[1:]]) % 12, mode


def key_relation(reference, prediction):
    ref, mode = parse_key(reference)
    pred, predicted_mode = parse_key(prediction)
    delta = (pred - ref) % 12
    if mode == predicted_mode:
        if delta == 0:
            return "exact"
        return "fifth" if delta in (5, 7) else "other"
    if delta == 0:
        return "parallel"
    return "relative" if delta == (9 if mode == "major" else 3) else "other"


def classify_keys(model, audio, keys, template, folder):
    import torch
    from torch.nn.functional import normalize

    labels = [f"{note} {mode}" for note in TONICS for mode in ("major", "minor")]
    texts = [template.replace("{value}", key) for key in labels]
    paths = sorted(p for p in audio if keys[p]["key"])
    if not paths:
        raise ValueError("No labeled tracks for key classification")
    text = normalize(model.encode_text(texts, False))
    clips = normalize(torch.cat([audio[p] for p in paths]))
    scores = (clips @ text.T).cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite key classification scores")
    counts = Counter()
    with (folder / "key_classification.jsonl").open("w", encoding="utf-8") as out:
        for path, row in zip(paths, scores):
            actual = keys[path]["key"]
            predicted = labels[row.argmax().item()]
            relation = key_relation(actual, predicted)
            counts[relation] += 1
            print(json.dumps(dict(location=path, actual=actual, predicted=predicted,
                                  cosine=row.max().item(), relation=relation,
                                  credit=KEY_WEIGHTS[relation])), file=out)
    n = len(paths)
    weighted = sum(counts[k] * w for k, w in KEY_WEIGHTS.items()) / n
    print(f"Key classification  Accuracy {counts['exact']/n:.2%}  Weighted accuracy {weighted:.2%}")
    return {"evaluated": n, "excluded_missing_label": len(audio) - n,
            "accuracy": counts["exact"] / n, "weighted_accuracy": weighted,
            "counts": {k: counts[k] for k in KEY_WEIGHTS}, "weights": KEY_WEIGHTS,
            "allow_descending_fifths": True, "template": template, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="MusicBench retrieval with MuLiX")
    parser.add_argument("--variant", choices=(*CHECKPOINTS, "both"),
                        help="Override model_variant in config.json")
    parser.add_argument("--task", choices=TASKS, help="Override retrieval_task in config.json")
    parser.add_argument("--list-tasks", action="store_true", help="Show task names and exit")
    parser.add_argument("--dataset", type=Path, help="MusicBench tar archive or directory")
    parser.add_argument("--device", help="Override config device, e.g. cpu or cuda")
    parser.add_argument("--allow-partial", action="store_true", help="Score incomplete audio coverage")
    args = parser.parse_args()
    if args.list_tasks:
        for name, description in TASKS.items():
            print(f"{name:20} {description}")
        return
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    args.task = select_task(config, args.task)
    variants = select_variants(config, args.variant)
    for variant in variants:
        weights = ROOT / "mulix" / CHECKPOINTS[variant]
        if not weights.is_file():
            raise SystemExit(f"Missing {weights}. Run hf download theodoredc/MuLiX-Text-Audio --local-dir mulix")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for variant in variants:
        print(f"MuLiX: {variant} ({CHECKPOINTS[variant]})", flush=True)
        run_evaluation(args, config, variant, run_id)


def run_evaluation(args, config, variant, run_id):
    print(f"Task: {args.task} — {TASKS[args.task]}")
    path = args.dataset or ROOT / config["dataset_path"]
    device = args.device or config["device"]
    excluded = []
    if args.task in ("combined", "key"):
        keys = metadata()
        key_template = config["musicbench_prompts"]["key"]
        if "{value}" not in key_template:
            raise SystemExit("The key prompt needs a {value} placeholder.")
    if args.task == "key":
        tracks, prompts = keys, {}
    elif args.task in ("combined", "prompt_ch"):
        tracks = chord_prompt_metadata()
        excluded = sorted(p for p, row in tracks.items() if not row["prompt_ch"])
        if len(excluded) == len(tracks):
            raise SystemExit("No nonempty prompt_ch values in MusicBench metadata.")
        if args.task == "prompt_ch":
            tracks = {p: row for p, row in tracks.items() if row["prompt_ch"]}
        prompts = {"prompt_ch": "{value}"}
        print(f"Excluding {len(excluded)} blank prompts from chord retrieval.")
    elif args.task in ("captions", "main_caption", "alt_caption", "main_caption_A", "main_caption_B"):
        splits = args.task[-1] if args.task in ("main_caption_A", "main_caption_B") else "AB"
        caption_field = "alt_caption" if args.task == "alt_caption" else "main_caption"
        tracks = caption_metadata(splits, caption_field)
        prompts = {f"{caption_field}_{split}": None for split in splits}
    else:
        field = "key" if args.task == "key_retrieval" else args.task
        fields = attributes({}) if args.task == "attributes" else [field]
        prompts = {}
        for name in fields:
            template = config["musicbench_prompts"].get(name)
            if not isinstance(template, str) or "{value}" not in template:
                raise SystemExit(f"Set musicbench_prompts.{name} with a {{value}} placeholder.")
            prompts[name] = template
        tracks = metadata()
    audio = {}
    for location, source in sources(path, tracks):
        if location in audio:
            raise SystemExit(f"Duplicate audio file: {location}")
        if not audio:
            import torch
            model = MulixEncoder(device=device, variant=variant)
        with torch.inference_mode():
            audio[location] = model.encode_audio(source)
        if len(audio) % 20 == 0:
            print(f"Encoded {len(audio)}/{len(tracks)} tracks", flush=True)
    missing = sorted(tracks.keys() - audio.keys())
    if not audio:
        raise SystemExit(f"No matching MusicBench audio in {path}. Add the tar archive or use --dataset.")
    if missing and not args.allow_partial:
        raise SystemExit(f"Missing {len(missing)} tracks including {missing[0]}. "
                         "Use --allow-partial only for a subset test.")
    folder = ROOT / "results" / f"musicbench_{args.task}_{variant}_{run_id}"
    folder.mkdir(parents=True)
    with torch.inference_mode():
        results = evaluate(model, audio, tracks, prompts, folder)
        if args.task in ("combined", "key"):
            results["key_classification"] = classify_keys(model, audio, keys, key_template, folder)
    report = {"source": str(path), "device": device, "tracks": len(audio),
              "model": "mulix", "model_variant": variant, "checkpoint": CHECKPOINTS[variant],
              "missing_audio": missing, "task": args.task, "metrics": results}
    if args.task in ("combined", "prompt_ch"):
        results["prompt_ch"]["excluded_missing_label"] = len(excluded)
        report["excluded_blank_prompts"] = excluded
    if any(template is None or field == "prompt_ch" for field, template in prompts.items()):
        report["max_text_tokens"] = CAPTION_TOKENS
    else:
        report["prompts"] = prompts
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved results to {folder}")


if __name__ == "__main__":
    main()
