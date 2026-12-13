"""Download the original UCI corpus and freeze a deduplicated 70/15/15 split."""
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
SOURCE = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    raw = data / "SMSSpamCollection"
    if not raw.exists():
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        raw.write_bytes(archive.read("SMSSpamCollection"))
        # Retain the dataset author's provenance and licensing information.
        (data / "source.txt").write_bytes(archive.read("readme"))
    rows = [line.split("\t", 1) for line in raw.read_text(encoding="utf-8").splitlines() if line]
    frame = pd.DataFrame(rows, columns=["label", "text"])
    assert set(frame.label) == {"ham", "spam"}
    keys = frame.text.map(lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip().casefold()))
    frame["key"] = keys
    conflicts = frame.groupby("key").label.nunique()
    conflicts = conflicts[conflicts > 1].index
    clean = frame[~frame.key.isin(conflicts) & frame.key.ne("")].drop_duplicates("key")
    clean = clean[["label", "text"]].reset_index(drop=True)
    clean.index.name = "id"
    clean.to_csv(data / "sms.csv", lineterminator="\n")
    train, rest = train_test_split(clean.index, test_size=0.3, stratify=clean.label, random_state=SEED)
    validation, test = train_test_split(rest, test_size=0.5, stratify=clean.loc[rest, "label"], random_state=SEED)
    split = {name: sorted(map(int, ids)) for name, ids in zip(("train", "validation", "test"), (train, validation, test))}
    write_json(data / "split.json", split)
    write_json(data / "manifest.json", {
        "source": SOURCE, "citation": "https://doi.org/10.24432/C5CC84",
        "feature": "text", "target": "label", "positive_class": "spam", "selection_metric": "validation F1(spam)",
        "seed": SEED, "raw_rows": len(frame), "rows": len(clean), "removed_rows": len(frame)-len(clean),
        "conflicting_keys": len(conflicts), "deduplication": "NFKC, casefold, collapsed whitespace; before split",
        "classes": clean.label.value_counts().to_dict(), "split_counts": {k: len(v) for k, v in split.items()},
        "sha256": {name: sha256(data / name) for name in ("SMSSpamCollection", "sms.csv", "split.json")},
    })
    print(json.dumps({k: len(v) for k, v in split.items()}))


if __name__ == "__main__":
    main()
