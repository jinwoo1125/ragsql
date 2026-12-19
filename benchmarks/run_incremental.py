"""Incremental INGEST (#79): wall time and embedded chunks when part of a corpus changes.

The corpus is a seeded sample of Python standard-library modules (real prose and code),
copied to a temp directory. Each round edits a share of the files (half at the end, half at
the start, which shifts every chunk boundary after it) and re-runs the same INGEST.

    uv run python benchmarks/run_incremental.py                     # mock embedder
    uv run python benchmarks/run_incremental.py --provider local    # needs ragsql[local]
"""

from __future__ import annotations

import argparse
import random
import shutil
import sysconfig
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from ragsql import Engine, IngestResult
from ragsql.backends import DuckDBBackend
from ragsql.providers import EmbeddingProvider, LocalEmbeddingProvider, MockEmbeddingProvider

SHARES = (0.0, 0.01, 0.10, 0.50)
SQL = "INGEST FROM '*.py' INTO bench CHUNK BY (size = 500, overlap = 50)"


class Counting:
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner, self.count = inner, 0

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        self.count += len(texts)
        return self.inner.embed(texts, model=model)


def _corpus(root: Path, files: int, seed: int) -> list[Path]:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    pool = sorted(p for p in stdlib.glob("*.py") if 2_000 <= p.stat().st_size <= 20_000)
    picked = random.Random(seed).sample(pool, min(files, len(pool)))
    out = []
    for p in picked:
        dst = root / p.name
        shutil.copyfile(p, dst)
        out.append(dst)
    return out


def _edit(paths: list[Path], share: float, rng: random.Random, round_no: int) -> int:
    n = round(len(paths) * share)
    for i, path in enumerate(rng.sample(paths, n)):
        text = path.read_text(encoding="utf-8")
        note = f"# edited in round {round_no}\n"
        path.write_text(text + note if i % 2 == 0 else note + text, encoding="utf-8")
    return n


def _run(engine: Engine, counter: Counting) -> tuple[float, int, IngestResult]:
    counter.count = 0
    t0 = time.perf_counter()
    result = engine.execute(SQL)
    assert isinstance(result, IngestResult)
    return time.perf_counter() - t0, counter.count, result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=["mock", "local"], default="mock")
    parser.add_argument("--files", type=int, default=80)
    parser.add_argument("--seed", type=int, default=79)
    args = parser.parse_args(argv)
    inner = LocalEmbeddingProvider() if args.provider == "local" else MockEmbeddingProvider()
    counter = Counting(inner)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = _corpus(root, args.files, args.seed)
        engine = Engine(backend=DuckDBBackend(), embedder=counter, base_dir=root)
        if args.provider == "local":
            inner.embed(["warm up"])  # model load is not ingest time
        secs, embedded, result = _run(engine, counter)
        chunks = result.chunks_inserted
        print(f"Corpus: {len(paths)} files, {chunks} chunks | embedder: {args.provider}")
        print("| Files changed | Chunks embedded | Reused | Wall time | Full re-embed |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        print(f"| first ingest | {embedded} | 0 | {secs:.2f} s | {secs:.2f} s |")
        rng = random.Random(args.seed)
        for round_no, share in enumerate(SHARES, 1):
            changed = _edit(paths, share, rng, round_no)
            secs, embedded, result = _run(engine, counter)
            # The same INGEST into a fresh database: what every run cost before #79.
            full_counter = Counting(inner)
            full = Engine(backend=DuckDBBackend(), embedder=full_counter, base_dir=root)
            full_secs, _, full_result = _run(full, full_counter)
            assert full_result.chunks_inserted == result.chunks_inserted
            print(
                f"| {changed} ({share:.0%}) | {embedded} | {result.chunks_reused} | "
                f"{secs:.2f} s | {full_secs:.2f} s |"
            )


if __name__ == "__main__":
    main()
