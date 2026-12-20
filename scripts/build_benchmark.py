"""Build a reproducible, expression-disjoint benchmark from pinned museum snapshots."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from chronoagent.data.benchmark import (
    SOURCES,
    digest,
    expression_key,
    split_collections,
    strata_counts,
)
from chronoagent.data.records import LOADERS, write_jsonl
from chronoagent.data.splits import SplitConfig, clean, split_museum


def verified_snapshot(name: str, raw_dir: Path) -> Path:
    filename, url, sha256 = SOURCES[name]
    path = raw_dir / filename
    if not path.exists():
        with TemporaryDirectory(dir=raw_dir) as directory:
            temporary = Path(directory) / filename
            with urlopen(url, timeout=120) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if digest(temporary) != sha256:
                raise ValueError(f"Downloaded {name} snapshot has an unexpected SHA-256")
            temporary.replace(path)
    elif digest(path) != sha256:
        raise ValueError(f"Local {path} differs from the pinned {name} snapshot")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/benchmark-final"))
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--n-dev", type=int, default=120)
    parser.add_argument("--n-test", type=int, default=300)
    args = parser.parse_args()
    if args.n_dev <= 0 or args.n_test <= 0:
        parser.error("partition sizes must be positive")
    if args.output.exists():
        parser.error("output already exists; choose a new directory")

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    collections = {}
    development_expressions: set[str] = set()
    manifest = {
        "seed": args.seed, "n_dev": args.n_dev, "n_test": args.n_test, "collections": {},
    }
    for museum, (filename, url, sha256) in SOURCES.items():
        path = verified_snapshot(museum, args.raw_dir)
        records = list(LOADERS[museum](path))
        if museum != "nga":
            original = split_museum(museum, records, SplitConfig())
            development_expressions.update(expression_key(row.date_text) for row in original.dev)
        cleaned, dropped = clean(records, keep_label_conflicts=True)
        collections[museum] = cleaned
        manifest["collections"][museum] = {
            "filename": filename, "source": url, "sha256": sha256,
            "loaded": len(records), "cleaned": len(cleaned), "dropped": dict(dropped),
        }

    manifest["legacy_development_expression_exclusions"] = len(development_expressions)
    partitions = split_collections(
        collections, n_dev=args.n_dev, n_test=args.n_test, seed=args.seed,
        development_expressions=development_expressions,
    )
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staging = Path(directory) / "benchmark"
        staging.mkdir()
        for museum, split in partitions.items():
            manifest["collections"][museum]["partitions"] = {}
            for name in ("dev", "test", "memory"):
                records = getattr(split, name)
                path = staging / f"{museum}_{name}.jsonl"
                count = write_jsonl(records, path)
                manifest["collections"][museum]["partitions"][name] = {
                    "count": count, "sha256": digest(path), "strata": strata_counts(records),
                }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)


if __name__ == "__main__":
    main()
