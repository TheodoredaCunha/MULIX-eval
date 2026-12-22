"""Bidirectional MusicBench retrieval using MuLiX cosine similarity."""
import argparse
import io
import json
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from statistics import mean

from musicbench_stats import ROOT, attributes, load

CAPTION_TOKENS = 256
HIT_CUTOFFS = (10, 50)


def caption_metadata():
    tracks = {}
    for split in "AB":
        field = f"main_caption_{split}"
        for row in load(ROOT / f"MusicBench_test_{split}.json"):
            location = row["location"]
            caption = row.get("main_caption")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Missing {field} for {location}")
            pair = tracks.setdefault(location, {})
            if field in pair:
                raise ValueError(f"Duplicate location in {split}: {location}")
            pair[field] = caption
    if not tracks or any(len(pair) != 2 for pair in tracks.values()):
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
    name = "mulix"
    prefix = "musicbench"

    def __init__(self, device):
        sys.path.insert(0, str(ROOT / "mulix"))
        from classify import MuLiX

        self.model = MuLiX(device=device)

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


def main(encoder_class=MulixEncoder):
    parser = argparse.ArgumentParser(description=f"MusicBench retrieval with {encoder_class.name}")
    parser.add_argument("--task", choices=("prompt_ch", "captions", "attributes"), default="prompt_ch",
                        help="Retrieve chord prompts (default), main captions or musical attributes")
    parser.add_argument("--dataset", type=Path, help="MusicBench tar archive or directory")
    parser.add_argument("--device", help="Override config device, e.g. cpu or cuda")
    parser.add_argument("--allow-partial", action="store_true", help="Score incomplete audio coverage")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    path = args.dataset or ROOT / config["dataset_path"]
    device = args.device or config["device"]
    excluded = []
    if args.task == "prompt_ch":
        tracks = chord_prompt_metadata()
        excluded = sorted(p for p, row in tracks.items() if not row["prompt_ch"])
        tracks = {p: row for p, row in tracks.items() if row["prompt_ch"]}
        if not tracks:
            raise SystemExit("No nonempty prompt_ch values in MusicBench metadata.")
        prompts = {"prompt_ch": "{value}"}
        print(f"Using {len(tracks)} tracks, excluding {len(excluded)} blank chord prompts.")
    elif args.task == "captions":
        tracks = caption_metadata()
        prompts = {"main_caption_A": None, "main_caption_B": None}
    else:
        prompts = config["musicbench_prompts"]
        if set(prompts) != set(attributes({})) or any("{value}" not in t for t in prompts.values()):
            raise SystemExit("Provide all five musicbench_prompts with a {value} placeholder.")
        tracks = metadata()
    audio = {}
    for location, source in sources(path, tracks):
        if location in audio:
            raise SystemExit(f"Duplicate audio file: {location}")
        if not audio:
            import torch
            model = encoder_class(device=device)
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
    folder = ROOT / "results" / f"{model.prefix}_{args.task}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    with torch.inference_mode():
        results = evaluate(model, audio, tracks, prompts, folder)
    report = {"source": str(path), "device": device, "tracks": len(audio),
              "model": model.name, "missing_audio": missing, "task": args.task, "metrics": results}
    if args.task == "prompt_ch":
        results["prompt_ch"]["excluded_missing_label"] = len(excluded)
        report["excluded_blank_prompts"] = excluded
    if args.task in ("captions", "prompt_ch"):
        report["max_text_tokens"] = CAPTION_TOKENS
    else:
        report["prompts"] = prompts
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved results to {folder}")


if __name__ == "__main__":
    main()
