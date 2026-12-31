"""Materialize temporary evaluation inputs from file-hash-pinned public test splits.

Public results contain only dataset row indices, lengths and model statistics.
Do not commit the downloaded source files or the derived prompts.
"""

import argparse
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

FILES = {
    "gsm8k.jsonl": (
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    "mmlu.parquet": (
        "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
        "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    ),
    "wiki.parquet": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
}
SEED = 271261


def read_row(source):
    with source.open() as f:
        for line in f:
            yield json.loads(line)


def dump(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def prepare(root):
    import duckdb

    for name, (url, digest) in FILES.items():
        path = root / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name + " changed")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name + " changed")
    dest = root / "inputs"
    dest.mkdir()
    db = duckdb.connect()
    db.execute("SET threads=1")
    db.execute("SET preserve_insertion_order=true")
    rows = db.read_parquet(str(root / "mmlu.parquet")).fetchall()
    if len(rows) != 14042:
        raise ValueError("MMLU size")
    groups = defaultdict(list)
    for i, (_q, s, _c, _a) in enumerate(rows):
        groups[s].append(i)
    if len(groups) != 57:
        raise ValueError("MMLU subjects")
    rng = random.Random(SEED)
    mmlu = []
    for subject in sorted(groups):
        for i in sorted(rng.sample(groups[subject], 8)):
            q, _, choices, ans = rows[i]
            if len(choices) != 4 or not 0 <= ans < 4:
                raise ValueError(i)
            mmlu.append(dict(i=i, subject=subject, question=q, choices=choices, label=ans))
    rng.shuffle(mmlu)
    dump(dest / "mmlu.jsonl", mmlu)
    wiki = "\n\n".join(row[0] for row in db.read_parquet(str(root / "wiki.parquet")).fetchall())
    (dest / "wiki.txt").write_text(wiki)
    gsm = list(read_row(root / "gsm8k.jsonl"))
    if len(gsm) != 1319:
        raise ValueError("GSM8K size")
    indices = random.Random(SEED).sample(range(len(gsm)), 128)
    dump(
        dest / "gsm.jsonl",
        [
            dict(
                i=i,
                question=gsm[i]["question"],
                label=gsm[i]["answer"].rsplit("#### ", 1)[1].strip().replace(",", ""),
            )
            for i in indices
        ],
    )
    db.close()
    print("Prepared 456 MMLU, 128 GSM8K and", len(wiki), "WikiText characters")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    args = p.parse_args()
    args.private.mkdir(parents=True, exist_ok=True)
    prepare(args.private)


if __name__ == "__main__":
    main()
