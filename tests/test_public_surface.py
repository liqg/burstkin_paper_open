#!/usr/bin/env python3
"""Check that the public repository contains only publishable material.

The checks are structural: no manuscript/SI trees, no raw or processed
objects, no internal absolute paths, and no analysis-level process notes.
"""
from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}
FORBIDDEN_DIR_NAMES = {"paper", "submission", "tmp", "backup", "logs", "cache"}
FORBIDDEN_SUFFIXES = {
    ".npz", ".npy", ".h5ad", ".h5", ".loom", ".mtx", ".rds", ".RData",
    ".pkl", ".pickle", ".pt", ".pth", ".ckpt",
    ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".html", ".docx",
    ".pyc",
}
ANALYSIS_NOTES = {
    "README.md", "QA.md", "REPORT.md", "STATUS.md", "DESIGN.md",
    "PREREGISTRATION.md", "TODO.md", "OPEN_QUESTIONS.md",
}
ABS_PREFIXES = ("/mnt/", "/home/", "/root/")
TEXT_SUFFIXES = {".py", ".R", ".sh", ".md", ".csv", ".json", ".txt",
                 ".yaml", ".yml", ".gitignore", ".dockerignore"}
MAX_BYTES = 20 * 1024 * 1024


def _walk_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_relative_to(ROOT / "tests"):
            continue
        yield path


class PublicSurfaceTests(unittest.TestCase):
    def test_no_manuscript_or_internal_trees(self):
        for name in FORBIDDEN_DIR_NAMES:
            self.assertFalse((ROOT / name).exists(), f"forbidden directory: {name}")
        self.assertFalse((ROOT / "analysis/TODO.md").exists())
        self.assertFalse((ROOT / "analysis/OPEN_QUESTIONS.md").exists())

    def test_no_analysis_process_notes(self):
        hits = [str(path.relative_to(ROOT))
                for path in (ROOT / "analysis").rglob("*")
                if path.is_file() and path.name in ANALYSIS_NOTES]
        self.assertEqual(hits, [], f"analysis notes present: {hits}")

    def test_no_forbidden_file_types(self):
        hits = [str(path.relative_to(ROOT)) for path in _walk_files()
                if path.suffix in FORBIDDEN_SUFFIXES]
        self.assertEqual(hits, [], f"forbidden files: {hits}")

    def test_no_large_files(self):
        hits = [(str(path.relative_to(ROOT)), path.stat().st_size)
                for path in _walk_files() if path.stat().st_size > MAX_BYTES]
        self.assertEqual(hits, [], f"files over 20 MiB: {hits}")

    def test_no_internal_absolute_paths(self):
        hits = []
        for path in _walk_files():
            if path.suffix not in TEXT_SUFFIXES and path.name not in {
                    ".gitignore", ".dockerignore"}:
                continue
            if path.stat().st_size > 5 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for prefix in ABS_PREFIXES:
                if prefix in text:
                    hits.append(f"{path.relative_to(ROOT)}: {prefix}")
        self.assertEqual(hits, [], f"internal absolute paths: {hits}")

    def test_top_level_contract(self):
        self.assertTrue((ROOT / "LICENSE").read_text().startswith("MIT License"))
        for name in ("README.md", "REPRODUCE.md", "Dockerfile", ".gitignore"):
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertTrue((ROOT / "analysis/sub300_native/NATIVE_RUNS.md").is_file())

    def test_expected_top_level_entries(self):
        expected = {"analysis", "docker", "tests", "README.md", "REPRODUCE.md",
                    "LICENSE", "Dockerfile", ".dockerignore", ".gitignore"}
        actual = {path.name for path in ROOT.iterdir()}
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
