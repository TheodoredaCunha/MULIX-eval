"""Inspect MusicBench retrieval labels without loading audio or MuLiX."""
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def load(path):
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
            if not row.get("location"):
                raise ValueError(f"{path.name}:{line_no}: missing location")
            rows.append(row)
    return rows


def attributes(row):
    key = row.get("key") or []
    bpm = row.get("bpm")
    # prompt_bt uses "beat is N", "beat counts to N" and "time signature is N/4".
    beat = re.search(r"\b(\d+)(?:/4)?\b", row.get("prompt_bt") or "")
    return {
        "key": " ".join(key) if len(key) == 2 else None,
        "mode": key[1] if len(key) == 2 else None,
        "bpm": f"{bpm:g}" if bpm and bpm > 0 else None,
        "beats_per_bar": beat.group(1) if beat else None,
        "chord_progression": " | ".join(row.get("chords") or []) or None,
    }


def distribution(values):
    counts = Counter(values)
    missing = counts.pop(None, 0)
    return {
        "labeled": counts.total(),
        "missing": missing,
        "distinct": len(counts),
        "singleton_labels": sum(n == 1 for n in counts.values()),
        "labels_with_multiple_tracks": sum(n > 1 for n in counts.values()),
        "counts": dict(counts.most_common()),
    }


def summarize(rows):
    tracks = {}
    for row in rows:
        tracks.setdefault(row["location"], row)
    labels = {path: attributes(row) for path, row in tracks.items()}
    fields = {field: distribution(item[field] for item in labels.values())
              for field in attributes({})}
    bpms = [float(item["bpm"]) for item in labels.values() if item["bpm"]]
    return {
        "records": len(rows),
        "unique_tracks": len(tracks),
        "duplicate_locations": len(rows) - len(tracks),
        "missing_captions": {k: sum(not (r.get(k) or "").strip() for r in rows)
                             for k in ("main_caption", "alt_caption")},
        "bpm": {"min": min(bpms), "median": median(bpms), "mean": mean(bpms),
                "max": max(bpms)} if bpms else None,
        "attributes": fields,
    }, tracks, labels


def main():
    (ROOT / "dataset").mkdir(exist_ok=True)
    report = {}
    tracks, labels = {}, {}
    for split in ("A", "B"):
        path = ROOT / f"MusicBench_test_{split}.json"
        stats, tracks[split], labels[split] = summarize(load(path))
        report[split] = stats
        print(f"\n{path.name}: {stats['records']} records, {stats['unique_tracks']} tracks")
        print("BPM:", stats["bpm"])
        for name, data in stats["attributes"].items():
            print(f"  {name:20} {data['distinct']:3} labels, {data['missing']:3} missing,"
                  f" {data['labels_with_multiple_tracks']:3} shared by multiple tracks")

    a, b = tracks["A"], tracks["B"]
    shared = a.keys() & b.keys()
    report["overlap"] = {
        "unique_tracks_combined": len(a.keys() | b.keys()),
        "shared_tracks": len(shared),
        "only_A": len(a.keys() - b.keys()),
        "only_B": len(b.keys() - a.keys()),
        "different_main_captions": sum(a[p].get("main_caption") != b[p].get("main_caption")
                                       for p in shared),
        "attribute_differences": {
            k: sum(labels["A"][p][k] != labels["B"][p][k] for p in shared)
            for k in report["A"]["attributes"]
        },
    }
    print("\nOverlap:", report["overlap"])
    output = ROOT / "results" / "musicbench_stats.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved", output)


if __name__ == "__main__":
    main()
