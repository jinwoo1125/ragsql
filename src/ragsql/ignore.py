"""Which files under a folder to index: `.gitignore` rules plus a default ignore list (#82).

Shared by the folder watcher (`ragsql mcp --watch`) and by `INGEST` / `INGEST ... SYNC` (#83).
Matching follows git through `pathspec`: patterns are relative to the `.gitignore` that holds
them, deeper files override shallower ones, `!pattern` re-includes, and nothing inside an
ignored directory can be re-included (the walk never enters it).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import pathspec

# Version control, dependencies, virtualenvs, caches, build output, lock files and ragsql's
# own database files. A `.gitignore` can re-include any of them with `!pattern`.
DEFAULT_IGNORES: tuple[str, ...] = (
    ".git/",
    ".hg/",
    ".svn/",
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".idea/",
    ".vscode/",
    ".obsidian/",
    "dist/",
    "build/",
    "target/",
    ".DS_Store",
    "*.pyc",
    "*.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "*.min.js",
    "*.duckdb",
    "*.duckdb.wal",
)


class IgnoreRules:
    """Decides, for paths relative to `root`, whether they are ignored."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        use_gitignore: bool = True,
        defaults: Iterable[str] = DEFAULT_IGNORES,
    ) -> None:
        self.root = Path(root).resolve()
        self.use_gitignore = use_gitignore
        self._defaults = pathspec.GitIgnoreSpec.from_lines(list(defaults))
        self._specs: dict[str, pathspec.GitIgnoreSpec | None] = {}  # dir (posix, "" = root)

    def _spec(self, directory: str) -> pathspec.GitIgnoreSpec | None:
        if directory not in self._specs:
            spec = None
            path = self.root / directory / ".gitignore"
            if self.use_gitignore:
                try:  # is_file() itself raises inside a directory that cannot be searched
                    lines = (
                        path.read_text(encoding="utf-8", errors="replace").splitlines()
                        if path.is_file()
                        else None
                    )
                except OSError:
                    lines = None
                if lines is not None:
                    spec = pathspec.GitIgnoreSpec.from_lines(lines)
            self._specs[directory] = spec
        return self._specs[directory]

    def reload(self) -> None:
        """Forget cached `.gitignore` files (call after one changed)."""
        self._specs.clear()

    def is_ignored(self, rel: str, *, is_dir: bool = False) -> bool:
        """Whether `rel` (posix, relative to root) is ignored by its own rules.

        Ancestor directories are not checked here; `walk` prunes ignored ones, and a caller
        checking a single path should use `is_path_ignored`.
        """
        target = rel + "/" if is_dir else rel
        ignored = bool(self._defaults.check_file(target).include)
        parts = rel.split("/")
        for depth in range(len(parts)):
            directory = "/".join(parts[:depth])
            spec = self._spec(directory)
            if spec is None:
                continue
            sub = "/".join(parts[depth:]) + ("/" if is_dir else "")
            verdict = spec.check_file(sub).include
            if verdict is not None:
                ignored = verdict
        return ignored

    def is_path_ignored(self, rel: str) -> bool:
        """Whether `rel` or any directory above it is ignored."""
        parts = rel.split("/")
        for depth in range(1, len(parts)):
            if self.is_ignored("/".join(parts[:depth]), is_dir=True):
                return True
        return self.is_ignored(rel)

    def walk(self) -> Iterator[str]:
        """Every file under root that is not ignored, as sorted posix paths relative to root.

        Symbolic links are not followed, so the walk cannot leave the root.
        """
        for dirpath, dirnames, filenames in os.walk(self.root):
            base = Path(dirpath).relative_to(self.root).as_posix()
            prefix = "" if base == "." else base + "/"
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not os.path.islink(os.path.join(dirpath, d))
                and not self.is_ignored(prefix + d, is_dir=True)
            )
            for name in sorted(filenames):
                rel = prefix + name
                if os.path.islink(os.path.join(dirpath, name)) or self.is_ignored(rel):
                    continue
                yield rel
