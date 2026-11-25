"""Download the embeddings used by the experiments and verify their SHA256 sums.

msmarco: huggingface.co/datasets/Cohere/beir-embed-english-v3 (folder msmarco/),
         MS MARCO passages and dev queries embedded with Cohere embed-english-v3.0, about 2.1 GB.
dbpedia: huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M,
         first 7 of 63 files (about 110k entities, 3072 dims), about 2.8 GB.

Files are stored outside the repository (default ~/data/cs634, override with CS634_DATA)
because they are large and MS MARCO is licensed for non commercial research only,
so we do not redistribute it.

    python scripts/download_data.py                     # all datasets
    python scripts/download_data.py --dataset dbpedia   # one dataset
    python scripts/download_data.py --verify            # only verify
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MSMARCO = "https://huggingface.co/datasets/Cohere/beir-embed-english-v3/resolve/main/msmarco"
DBPEDIA = ("https://huggingface.co/datasets/Qdrant/"
           "dbpedia-entities-openai3-text-embedding-3-large-3072-1M/resolve/main/data")
DATASETS = {  # dataset: {local name: (url, size in bytes, sha256)}
    "msmarco": {
        "corpus_0000.parquet": (f"{MSMARCO}/corpus/0000.parquet", 2_118_624_298,
                                "54975b13fb21770eb6a516cc4698b048c1ac0e559688043ce79f09cc1448f004"),
        "queries_dev.parquet": (f"{MSMARCO}/queries/dev.parquet", 13_760_904,
                                "c10f47166ec7b883e7a4c43594fe8e55f164686351d82069e4d615a5fd37d6c0"),
        "qrels_dev.parquet": (f"{MSMARCO}/qrels/dev.parquet", 111_519,
                              "973bea871331018b6afe8108b507c139fdc695b7491a470ce53a375984eac30d"),
    },
    "dbpedia": {
        f"train-0000{i}-of-00063.parquet": (f"{DBPEDIA}/train-0000{i}-of-00063.parquet", size, digest)
        for i, (size, digest) in enumerate([
            (393_581_818, "2910a16e7acdb1bd806aefb385b8fc1a6536f70f1334ccbaeca85e22761179bf"),
            (393_593_913, "933a72b1c55c1a446af49a1f96a4794295078241e929d3ed5cfd17c50ee91e9d"),
            (393_581_065, "73fa4abc1a5c8d4194392485bc6dfe8b17f3e5fe5887d172f536d24018b6053f"),
            (393_604_553, "f84207964881ea29c3dda6bae656fe501e9ae6fde0ed21c8c0bc2001cd926c1e"),
            (393_604_454, "1e479e401c21bdb5b7920c1fd45367e90c9b1f93205ce733dca8b5f395217955"),
            (393_615_346, "a0f32f97d164dbd5c3fb16025641ffa5057b973f54c001a3114ad8d2d563bbfe"),
            (393_606_678, "53e33a907711d7f113b660a63a6db61982011067a431602d889f36ef5ad64dab"),
        ])
    },
}
ROOT_DIR = Path(os.environ.get("CS634_DATA", Path.home() / "data" / "cs634"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, out: Path) -> None:
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk); done += len(chunk)
            if total:
                print(f"\r  {out.name}: {done / total:6.1%}", end="", flush=True)
    print()
    tmp.rename(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="only check existing files")
    ap.add_argument("--dataset", choices=sorted(DATASETS), action="append",
                    help="dataset to fetch (repeatable); default all")
    args = ap.parse_args()
    ok = True
    for ds in args.dataset or sorted(DATASETS):
        dest = ROOT_DIR / ds
        dest.mkdir(parents=True, exist_ok=True)
        for name, (url, size, digest) in DATASETS[ds].items():
            path = dest / name
            if not path.exists() and not args.verify:
                print(f"downloading {ds}/{name} ({size / 1e6:,.0f} MB)")
                download(url, path)
            if not path.exists():
                print(f"MISSING  {path}"); ok = False; continue
            good = path.stat().st_size == size and sha256(path) == digest
            print(f"{'OK      ' if good else 'BAD HASH'} {path}")
            ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
