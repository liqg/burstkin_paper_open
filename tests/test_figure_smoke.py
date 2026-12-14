#!/usr/bin/env python3
"""Optional integration smoke test: render every figure from source data.

These tests need the full analysis runtime (matplotlib, pandas, anndata, PIL)
and R for Fig. 1.  They are skipped unless ``BURSTKIN_INTEGRATION=1``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = os.environ.get("BURSTKIN_INTEGRATION") == "1"

FIG_DIRS = [
    ROOT / "analysis/fig1/figures",
    ROOT / "analysis/fig2/figures",
    ROOT / "analysis/fig3/figures",
    ROOT / "analysis/fig4/figures",
    ROOT / "analysis/fig5/figures",
]


@unittest.skipUnless(INTEGRATION, "set BURSTKIN_INTEGRATION=1 to render figures")
class FigureSmokeTests(unittest.TestCase):
    def setUp(self):
        self._existed = {path: path.exists() for path in FIG_DIRS}

    def tearDown(self):
        for path, existed in self._existed.items():
            if not existed:
                shutil.rmtree(path, ignore_errors=True)

    def _run(self, *command: str) -> None:
        result = subprocess.run(command, cwd=ROOT, text=True,
                                capture_output=True)
        if result.returncode != 0:
            self.fail(
                f"command failed: {' '.join(command)}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

    def test_si_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(sys.executable, "analysis/si_figures/make_si_figures.py",
                      "--out", tmp)
            png = sorted(Path(tmp).glob("*.png"))
            pdf = sorted(Path(tmp).glob("*.pdf"))
            self.assertEqual(len(png), 8, [p.name for p in png])
            self.assertEqual(len(pdf), 8, [p.name for p in pdf])

    def test_main_figure_assemblers(self):
        scripts = [
            "analysis/fig2/scripts/assemble_fig2.py",
            "analysis/fig3/scripts/assemble_fig3.py",
            "analysis/fig4/scripts/assemble_fig4_known.py",
            "analysis/fig5/scripts/assemble_fig5_final.py",
        ]
        for script in scripts:
            with self.subTest(script=script):
                self._run(sys.executable, script)
        for path in FIG_DIRS[1:]:
            self.assertTrue(list(path.glob("*.png")), f"no PNG in {path}")

    def test_fig1_plot(self):
        if shutil.which("Rscript") is None:
            self.skipTest("Rscript not available")
        self._run("Rscript", "analysis/fig1/scripts/06_fig1_plot.R")
        self.assertTrue((ROOT / "analysis/fig1/figures/Fig1.png").is_file())


if __name__ == "__main__":
    unittest.main()
