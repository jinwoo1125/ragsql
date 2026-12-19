"""Ignore rules for folder indexing (#82): .gitignore semantics plus default ignores."""

from __future__ import annotations

from pathlib import Path

from ragsql.ignore import IgnoreRules


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_default_ignores_skip_vcs_dependencies_and_databases(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            "README.md": "x",
            "src/app.py": "x",
            ".git/config": "x",
            "node_modules/pkg/index.js": "x",
            ".venv/lib/site.py": "x",
            "pkg/__pycache__/m.pyc": "x",
            "uv.lock": "x",
            "kb.duckdb": "x",
            "notes/.obsidian/workspace.json": "x",
            "notes/daily.md": "x",
        },
    )
    assert list(IgnoreRules(tmp_path).walk()) == ["README.md", "notes/daily.md", "src/app.py"]


def test_gitignore_patterns_nesting_and_negation(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {
            ".gitignore": "*.log\nsecret/\n!keep.log\n/top_only.md\n",
            "a.log": "x",
            "keep.log": "x",
            "secret/key.md": "x",
            "top_only.md": "x",
            "sub/top_only.md": "x",
            "sub/.gitignore": "draft_*.md\n!keep.log\n",
            "sub/draft_1.md": "x",
            "sub/final.md": "x",
            "sub/deep/draft_2.md": "x",
            "sub/deep/x.log": "x",
        },
    )
    rules = IgnoreRules(tmp_path)
    assert list(rules.walk()) == [
        ".gitignore",
        "keep.log",
        "sub/.gitignore",
        "sub/final.md",
        "sub/top_only.md",
    ]
    assert rules.is_path_ignored("secret/new.md")
    assert not rules.is_path_ignored("sub/final.md")


def test_gitignore_can_re_include_a_default(tmp_path: Path) -> None:
    _tree(tmp_path, {".gitignore": "!build/\n", "build/notes.md": "x", "dist/x.md": "x"})
    assert "build/notes.md" in list(IgnoreRules(tmp_path).walk())
    assert "dist/x.md" not in list(IgnoreRules(tmp_path).walk())


def test_gitignore_can_be_turned_off(tmp_path: Path) -> None:
    _tree(tmp_path, {".gitignore": "*.md\n", "a.md": "x"})
    assert list(IgnoreRules(tmp_path).walk()) == [".gitignore"]
    assert "a.md" in list(IgnoreRules(tmp_path, use_gitignore=False).walk())


def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _tree(outside, {"leak.md": "x"})
    root = tmp_path / "root"
    _tree(root, {"in.md": "x"})
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
        (root / "file_link.md").symlink_to(outside / "leak.md")
    except OSError:  # Windows without symlink rights
        return
    assert list(IgnoreRules(root).walk()) == ["in.md"]
