"""Downloads the 14 benchmark datasets from Hugging Face into data/ and checks them.

Every file is fetched from a fixed commit of its Hugging Face repository and compared
with the SHA-256 of the copy used in the paper, so the downloaded data are identical
to ours. Files that already exist with the right checksum are skipped.

    python py/download.py            # all datasets (about 0.9 GB)
    python py/download.py r8 gb_cohn # only some

Then convert them with py/prep_all.py (see README.md).
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/datasets"

# dataset -> (Hugging Face repository, commit, [(remote path, local path under data/, sha256)])
FILES = {
    "20ng": ("SetFit/20_newsgroups", "f1b91292074e7cfb69be58b642d583ec262f30ed", [
        ("train.jsonl", "20ng/raw/train.jsonl", "b696a1d6a43a306b2ea21cdf20be62c1e56a04908053f24e606707454e84a728"),
        ("test.jsonl", "20ng/raw/test.jsonl", "a0c1f20c01fa77f6b832fdb5e6218018660781e762f3e68ee3e6f279e7839bcc")]),
    "r8": ("dxgp/R8", "97c9e12642d1329d39e6f9928660b502917f4667", [
        ("train.csv", "r8/raw/train.csv", "38403910f8facfb509dd7db6aa2f117f4ed84ba194df922e3366688b1ccca143"),
        ("val.csv", "r8/raw/val.csv", "af2da6626ab1b11933452cebcc1f26c0d5c09a807b6a78fc5e216ecf4f37dde0"),
        ("test.csv", "r8/raw/test.csv", "083f6d98c42ad906f9c02243ac676277704599b1453bc1307af78f8f65f0fe6b")]),
    "ohsumed": ("joao-luz/ohsumed-single", "befd8b6552f4325c00530a4de9630d5d612e2576", [
        ("data/train-00000-of-00001.parquet", "ohsumed/raw/train-00000-of-00001.parquet",
         "6cd2f5ecdfde4d44e2127caa6a4e7409e98d498f611ab6e12716bc348698a3e7"),
        ("data/test-00000-of-00001.parquet", "ohsumed/raw/test-00000-of-00001.parquet",
         "2d477bf5bb7de065a5c27fb187fb878ec1ac615523062a5da1f0e2d8ec503549")]),
    "swahili": ("community-datasets/swahili_news", "e1bae765829a6b7ec2d3287f47012235dd15f323", [
        ("swahili_news/train-00000-of-00001.parquet", "swahili/raw/train-00000-of-00001.parquet",
         "c52ce535f7d22cf4afe979064dfa8ed528971358f3754a7eba91752f96440595"),
        ("swahili_news/test-00000-of-00001.parquet", "swahili/raw/test-00000-of-00001.parquet",
         "e997c51110d606b92dd7b972c53b071ac29967d1962e7466bcb237553a7d7a13")]),
    "kinnews": ("andreniyongabo/kinnews_kirnews", "06c636a0579c164ca7f74c6417b513202ee81f5d", [
        ("kinnews_cleaned/train/0000.parquet", "kinnews/raw/train.parquet",
         "d01ebbc9644496d1d9402869a4b6f7317124ea71e747e90dc6a63fd9a4d80881"),
        ("kinnews_cleaned/test/0000.parquet", "kinnews/raw/test.parquet",
         "b865e483733f9e5df12343bb3712a5bb6281255826cce37085ce5bd5c029079c")]),
    "ag": ("fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4", [
        ("data/train-00000-of-00001.parquet", "agnews/raw/train.parquet",
         "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee"),
        ("data/test-00000-of-00001.parquet", "agnews/raw/test.parquet",
         "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb")]),
    "dbpedia": ("fancyzhx/dbpedia_14", "9abd46cf7fc8b4c64290f26993c540b92aa145ac", [
        ("dbpedia_14/train-00000-of-00001.parquet", "dbpedia/raw/train-00000-of-00001.parquet",
         "0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee"),
        ("dbpedia_14/test-00000-of-00001.parquet", "dbpedia/raw/test-00000-of-00001.parquet",
         "05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631")]),
    "yahoo": ("community-datasets/yahoo_answers_topics", "6652a1e7c94f7260a0bfd0c9092dd48e2d536ea1", [
        ("yahoo_answers_topics/train-00000-of-00002.parquet", "yahoo/raw/train-00000-of-00002.parquet",
         "0089bdde22f78e563c1cf21a5e87a15724845c08641154f40ca9baa8d069a42a"),
        ("yahoo_answers_topics/train-00001-of-00002.parquet", "yahoo/raw/train-00001-of-00002.parquet",
         "6b3c9dc56fe11aa0d79158b7ef9c1b82d8a40109d9eb220c52b875fd91979f89"),
        ("yahoo_answers_topics/test-00000-of-00001.parquet", "yahoo/raw/test-00000-of-00001.parquet",
         "1ae212b4eccfc514668b9c9952f16aadf6d3b056a202cb897d30e3dd3671c690")]),
}

# Genomic Benchmarks (Gresova et al. 2023), parquet conversion on Hugging Face
_GB = {
    "gb_worm": ("demo_human_or_worm", "8d2f06d63ebaf64a9897174e4713318f8df13a3b",
                "c3ed5948545c16d5f08471182e0b7e289fecb095907901ba6ffa0a9ac610aecc",
                "ee721cdae8e55d1d4d01a3856f1e2fc799b3bc6baa6ecd227700ea2b25c3d930"),
    "gb_coding": ("demo_coding_vs_intergenomic_seqs", "6465cfbcbc4e5a6158db11b9a052d8beb7d899b0",
                  "dae922332436bf74c6ffdd139e21f77fef44d10ff3f14b6db86a1b0033e7a2bb",
                  "dfe13715a0227204cbae1ff6a167b2138337b749ca4f748da7c5a838a0049afe"),
    "gb_nontata": ("human_nontata_promoters", "5607d4b005cba22eada8f040af3d21541cca44ac",
                   "75e934078d6b880464c6a60f2e5ffd5b894204a11f32aac8c9607adcae625afa",
                   "baac2b635666547c56c6482d6c7dd53def995cdcc4acca367f980c82d15c9f39"),
    "gb_cohn": ("human_enhancers_cohn", "5c92493317ac6f7a3b9aae5f5c532b20943fc19e",
                "cb77822867ab7a607c84e2d0ffa04c71b5b3f9667035b8547ef7a548fe75df36",
                "0f1c92ae2047c4352b03374ab1945059f81b0c26c2c7e5888fda3e4dae90d002"),
    "gb_ocr": ("human_ocr_ensembl", "4feafff198cd927fdbdb8d50244b5c89de9ab142",
               "27aa4fdeab853a5a514aa7f8fd963eb602abf58a54c2bbf076e58bb60475bed6",
               "7eebddf1e5a2390e82f4f1354b972adbc3ae40e35e2394cb7f95d2052640f0b9"),
    "gb_reg": ("human_ensembl_regulatory", "a69a62f1363ab74f414231ed4276e2391dd43c36",
               "6a3c08af8c57fcb6d0ecca50441a5baecb9ac5840666e65f8120af34edeee22a",
               "8971bc7ca134ffee3353ec1fa941ba4bf8bbeabc897e86394c4d367971acdc7c"),
}
for _name, (_task, _commit, _tr, _te) in _GB.items():
    FILES[_name] = (f"katarinagresova/Genomic_Benchmarks_{_task}", _commit, [
        ("default/train/0000.parquet", f"dna_raw/{_task}/train.parquet", _tr),
        ("default/test/0000.parquet", f"dna_raw/{_task}/test.parquet", _te)])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dst):
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "triezip-download"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    tmp.replace(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(FILES), help="datasets (default: all)")
    a = ap.parse_args()
    bad = 0
    for name in a.names:
        repo, commit, files = FILES[name]
        for remote, local, digest in files:
            dst = ROOT / "data" / local
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and sha256(dst) == digest):
                fetch(f"{HF}/{repo}/resolve/{commit}/{remote}", dst)
            ok = sha256(dst) == digest
            bad += not ok
            print(f"{name:10s} {local:50s} {dst.stat().st_size / 1e6:8.1f} MB  {'ok' if ok else 'CHECKSUM MISMATCH'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
