"""Decide, without the filesystem, whether a stored source would match an INGEST glob.

Used by `INGEST ... SYNC` to find documents under the pattern whose files are gone. The
semantics are those of `glob.glob(root / pattern, recursive=True)` on Python 3.11+.
"""

from __future__ import annotations

import fnmatch
import functools
import os
import re
from pathlib import Path

_MAGIC_CHARS = frozenset("*?[")


def _has_magic(component: str) -> bool:
    return any(ch in _MAGIC_CHARS for ch in component)


@functools.lru_cache(maxsize=1024)
def _compile_component(pattern: str) -> re.Pattern[str]:
    # The same translation glob uses (fnmatch.filter); it handles runs of `*` itself.
    return re.compile(fnmatch.translate(os.path.normcase(pattern)), re.DOTALL)


def _match_component(pat_comp: str, src_comp: str) -> bool:
    if not _has_magic(pat_comp):
        return os.path.normcase(pat_comp) == os.path.normcase(src_comp)
    if src_comp.startswith(".") and not pat_comp.startswith("."):
        return False
    return _compile_component(pat_comp).fullmatch(os.path.normcase(src_comp)) is not None


@functools.lru_cache(maxsize=512)
def _split_pattern(pattern: str) -> tuple[str, ...]:
    parts = tuple(pattern.split("/"))
    if parts[-1] == "**":  # see source_matches
        parts += ("*",)
    return parts


def relative_pattern(pattern: str, root: Path) -> str | None:
    """The pattern as a POSIX pattern relative to `root`, or None when SYNC must not prune.

    The pattern is joined onto `root` exactly as `chunker._matched_files` does before
    globbing, so `../<root name>/docs/*.md`, absolute paths and (on Windows) `C:docs\\*.md` or
    `\\repo\\docs\\*.md` mean the same files here as there. The literal prefix (the components
    before the first wildcard) is then resolved like the matched files' stored sources are,
    so `..` and symlinked directories in it are followed on disk.

    None (prune nothing) when the pattern leaves the root, or when a `..` follows a wildcard:
    what `docs/**/../*.md` matches depends on which directories exist, so no stored source
    can be judged without the filesystem. `.` and empty components are dropped, as glob does.
    """
    if not pattern:
        return None
    root = root.resolve()
    if Path(pattern).is_absolute():
        seps = "".join(sep for sep in (os.sep, os.altsep) if sep)
        if re.split(f"[{re.escape(seps)}]", pattern)[-1] in ("", "."):
            return None  # a trailing / or /. makes glob match directories only
        joined = Path(pattern)
    else:
        joined = root / pattern  # like chunker: pathlib drops a trailing / or /. here
    parts = joined.parts  # anchor first; pathlib drops `.` and empty components, keeps `..`
    if parts[-1] == "..":
        return None  # names a directory, never a file
    # parts[0] is the anchor (`/`, `C:\\`, a UNC share): glob never treats it as a pattern.
    first_magic = next((i for i, part in enumerate(parts[1:], 1) if _has_magic(part)), len(parts))
    literal, rest = parts[:first_magic], parts[first_magic:]
    if ".." in rest or (not rest and len(literal) <= 1):
        return None  # see above; a bare anchor names no file
    # glob only looks inside literal directories that exist (`missing/..` or `file.md/..`
    # match nothing); for a pattern without wildcards the last component is the file.
    directory = Path(*literal) if rest else Path(*literal[:-1])
    name = () if rest else literal[-1:]
    try:
        if not directory.is_dir():
            return None
        prefix = directory.resolve().relative_to(root)
    except (OSError, ValueError):  # outside root (or on another drive)
        return None
    return "/".join([*prefix.parts, *name, *rest])


def source_matches(pattern: str, source: str) -> bool:
    """Whether `glob.glob(root / pattern, recursive=True)` would match the file `source`.

    `pattern` is the output of `relative_pattern`; `source` is a POSIX root-relative path.
    Every component but the last must be a directory for glob, so a trailing `**` (which
    also yields the directory itself) matches a file only one or more levels below:
    it behaves as `**/*`.
    """
    if not pattern or pattern == "." or not source:
        return False
    src_parts = tuple(source.split("/"))
    if "" in src_parts:
        return False
    return _match_parts(_split_pattern(pattern), src_parts)


def _match_parts(pat_parts: tuple[str, ...], src_parts: tuple[str, ...]) -> bool:
    """Component-level match; `**` takes zero or more non-hidden components.

    Dynamic programming over (pattern, source) positions: O(len(pat) * len(src)).
    """
    n_pat, n_src = len(pat_parts), len(src_parts)
    # ok[j]: pat_parts[i:] matches src_parts[j:], filled from the last pattern part back.
    ok = [False] * n_src + [True]
    for i in range(n_pat - 1, -1, -1):
        part = pat_parts[i]
        new = [False] * (n_src + 1)
        if part == "**":
            new[n_src] = ok[n_src]
            for j in range(n_src - 1, -1, -1):
                new[j] = ok[j] or (not src_parts[j].startswith(".") and new[j + 1])
        else:
            for j in range(n_src):
                new[j] = ok[j + 1] and _match_component(part, src_parts[j])
        ok = new
    return ok[0]
