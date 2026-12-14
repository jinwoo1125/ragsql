from __future__ import annotations

import glob
import random
import re
import sys
from pathlib import Path

import pytest

from ragsql.globmatch import relative_pattern, source_matches

_SAMPLE_FILES = (
    "root.md",
    "root.txt",
    "a**b.md",
    "a_long_b.md",
    "ab.md",
    ".hidden_root.md",
    ".hidden_root",
    "doc/a.md",
    "doc/b.txt",
    "docs/a.md",
    "docs/b.md",
    "docs/sub/a.md",
    "docs/sub/deep/c.md",
    "docs/.secret.md",
    "docs/.hidden_dir/inside.md",
    "etc/note.md",
    "etc/data.csv",
    ".hidden/file.md",
    ".hidden/sub/deep.md",
    ".hidden/.dotfile",
    "with spaces/my file.md",
    "brackets/[1].md",
    "brackets/file[a].txt",
    "한글/문서.md",
    "한글/하위/메모.txt",
)


def _create_tree(root: Path, files: tuple[str, ...] | list[str]) -> set[str]:
    sources: set[str] = set()
    for rel in files:
        if sys.platform == "win32" and any(ch in rel for ch in '*?"<>|'):
            continue  # not a valid Windows file name
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
        sources.add(rel)
    return sources


def _glob_matches(root: Path, pattern: str) -> set[str]:
    pattern_for_glob = pattern if Path(pattern).is_absolute() else str(root / pattern)
    return {
        Path(f).resolve().relative_to(root).as_posix()
        for f in glob.glob(pattern_for_glob, recursive=True)
        if Path(f).is_file()
    }


def test_relative_pattern_outside_root(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    outside = root.parent / "outside_dir" / "*.md"

    assert relative_pattern("../x/*.md", root) is None
    assert relative_pattern("docs/../../x", root) is None
    assert relative_pattern(str(outside), root) is None


def test_globmatch_against_glob(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    all_sources = _create_tree(root, _SAMPLE_FILES)

    patterns = [
        "*.md",
        "**/*.md",
        "docs/**",
        "docs/**/*.md",
        "**",
        "d?cs/*.md",
        "[de]*/*.md",
        "[!d]*/*",
        "docs/*/a.md",
        "./docs/*.md",
        "docs/sub/../*.md",
        ".hidden/*",
        "**/.*",
        "a**b.md",
        "root.md",
        "docs/sub/a.md",
        "with spaces/*.md",
        "brackets/[[]1].md",
        "brackets/file[[]a].txt",
        "brackets/[unclosed.md",
        "한글/**/*.md",
        str(root / "docs" / "*.md"),
        str(root / "**" / "*.txt"),
    ]

    for pat in patterns:
        rel_pat = relative_pattern(pat, root)
        assert rel_pat is not None, f"Expected relative pattern for {pat!r}"
        actual = {s for s in all_sources if source_matches(rel_pat, s)}
        expected = _glob_matches(root, pat)
        assert actual == expected, f"Mismatch for pattern {pat!r} (rel={rel_pat!r})"


def test_globmatch_randomized(tmp_path: Path) -> None:
    rng = random.Random(42)
    dir_tokens = ["a", "b", "ab", ".h", "sub"]
    file_tokens = ["x.md", "y.md", "x.txt", ".dot.md", "a1.md"]
    pat_tokens = ["*", "**", "a*", "?*", "[ab]*", "[!a]*", ".h", ".*", "x.md", "*.md"]

    for idx in range(200):
        case_root = (tmp_path / f"case_{idx}").resolve()
        case_root.mkdir(parents=True, exist_ok=True)

        files: list[str] = []
        for _ in range(rng.randint(3, 8)):
            depth = rng.randint(0, 3)
            parts = [rng.choice(dir_tokens) for _ in range(depth)]
            parts.append(rng.choice(file_tokens))
            files.append("/".join(parts))

        all_sources = _create_tree(case_root, files)

        pat_depth = rng.randint(1, 3)
        pat = "/".join(rng.choice(pat_tokens) for _ in range(pat_depth))
        rel_pat = relative_pattern(pat, case_root)
        expected = _glob_matches(case_root, pat)
        if rel_pat is None:  # e.g. a literal directory that does not exist
            assert expected == set(), f"Case {idx}: None for {pat!r}, but glob matches"
            continue
        actual = {s for s in all_sources if source_matches(rel_pat, s)}
        assert actual == expected, f"Case {idx} mismatch for {pat!r}"


@pytest.mark.skipif(sys.version_info < (3, 13), reason="glob.translate is new in Python 3.13")
def test_globmatch_matches_glob_translate_py313(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    all_sources = _create_tree(root, _SAMPLE_FILES)

    patterns = [
        "*.md",
        "**/*.md",
        "docs/**",
        "docs/**/*.md",
        "**",
        "d?cs/*.md",
        "[de]*/*.md",
        "[!d]*/*",
        "docs/*/a.md",
        ".hidden/*",
        "**/.*",
        "a**b.md",
        "with spaces/*.md",
        "한글/**/*.md",
    ]

    for pat in patterns:
        if any(part.startswith("[") for part in pat.split("/")):
            # glob.translate lets a component starting with `[` match hidden names, but
            # glob.glob (what INGEST uses, compared above) does not; we follow glob.glob.
            continue
        rel_pat = relative_pattern(pat, root)
        assert rel_pat is not None
        translated = re.compile(glob.translate(pat, recursive=True, include_hidden=False))
        expected = {s for s in all_sources if translated.fullmatch(s) is not None}
        actual = {s for s in all_sources if source_matches(rel_pat, s)}
        assert actual == expected, f"glob.translate mismatch for {pat!r}"


# --- relative_pattern: patterns SYNC must judge exactly like the glob in chunker ----------


def test_relative_pattern_normalizes_like_the_ingest_glob(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    _create_tree(root, ("docs/a.md", "docs/sub/b.md", "top.md"))
    assert relative_pattern("docs/*.md", root) == "docs/*.md"
    assert relative_pattern("./docs//*.md", root) == "docs/*.md"
    assert relative_pattern("docs/sub/../*.md", root) == "docs/*.md"
    assert relative_pattern(f"../{root.name}/docs/*.md", root) == "docs/*.md"  # re-enters root
    assert relative_pattern(str(root / "docs" / "*.md"), root) == "docs/*.md"
    assert relative_pattern("docs/a.md", root) == "docs/a.md"  # no wildcard
    assert relative_pattern("*.md", root) == "*.md"


@pytest.mark.parametrize(
    "pattern",
    [
        "docs/**/../*.md",  # what `..` after a wildcard reaches depends on the disk
        "docs/*/../*.md",
        "missing/../*.md",  # glob needs every literal directory to exist
        "top.md/../*.md",
        "docs/..",  # a directory, never a file
        "",
    ],
)
def test_relative_pattern_refuses_what_it_cannot_judge(tmp_path: Path, pattern: str) -> None:
    root = tmp_path.resolve()
    _create_tree(root, ("docs/a.md", "docs/sub/b.md", "top.md"))
    if sys.platform == "win32" and pattern in ("missing/../*.md", "top.md/../*.md"):
        # Windows collapses `..` before touching the disk, so glob finds top.md here.
        assert _glob_matches(root, pattern) == {"top.md"}
        assert relative_pattern(pattern, root) == "*.md"
        return
    assert relative_pattern(pattern, root) is None


@pytest.mark.parametrize("suffix", ["/", "/."])
def test_absolute_pattern_ending_in_a_separator_matches_no_file(
    tmp_path: Path, suffix: str
) -> None:
    root = tmp_path.resolve()
    _create_tree(root, ("docs/a.md",))
    pattern = str(root / "docs" / "*") + suffix
    assert _glob_matches(root, pattern) == set()
    assert relative_pattern(pattern, root) is None


def test_relative_pattern_follows_symlinked_directories(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    _create_tree(root, ("real/a.md", "real/b.md"))
    try:
        (root / "link").symlink_to(root / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    assert relative_pattern("link/*.md", root) == "real/*.md"
    assert relative_pattern("link/../real/*.md", root) == "real/*.md"
    assert _glob_matches(root, "link/*.md") == {"real/a.md", "real/b.md"}


def test_source_matches_boundaries() -> None:
    assert not source_matches("", "a.md")
    assert not source_matches(".", "a.md")
    assert not source_matches("*", "")
    assert not source_matches("a/*", "a//b")
    assert source_matches("***", "abc")
    assert not source_matches("***", ".abc")


@pytest.mark.parametrize("pattern", ["[!a-**]", "[a-**]", "[**]", "a**", "**b"])
def test_bracket_classes_with_stars_match_like_glob(tmp_path: Path, pattern: str) -> None:
    root = tmp_path.resolve()
    names = ["a", "b", "ab", "-"] + ([] if sys.platform == "win32" else ["*"])
    sources = _create_tree(root, [f"docs/{n}" for n in names])
    got = {s for s in sources if source_matches(f"docs/{pattern}", s)}
    assert got == _glob_matches(root, f"docs/{pattern}")


def test_bare_anchors_and_unresolved_roots(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    _create_tree(root, ("docs/a.md",))
    anchor = Path(root.anchor)
    assert relative_pattern(str(anchor), anchor) is None  # a bare anchor names no file
    assert relative_pattern(".", anchor) is None  # relative: joined onto the bare anchor
    try:
        (tmp_path / "alias").symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    assert relative_pattern("docs/*.md", tmp_path / "alias") == "docs/*.md"
