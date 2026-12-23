"""Regression tests for SR Scientist report rendering and CLI output paths."""

import json
import sys
import unittest
from contextlib import chdir, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import report_sr_scientist
from scripts.report_sr_scientist import render


class ReportTests(unittest.TestCase):
    def test_missing_or_empty_train_loss_uses_dash(self) -> None:
        record = {
            "config": {"train_split": "train", "search_epochs": 1, "use_llm": False},
            "baseline_pairs": 1,
            "test_split_used": False,
            "selection_rule": "both metrics",
            "baseline": {"psnr_db": 30.0, "ssim": 0.8},
            "runs": [],
        }
        run = {
            "id": "screen_01",
            "architecture": {"family": "cnn", "width": 8, "depth": 1},
            "parameters": 100,
            "epochs": 1,
            "learning_rate": 0.001,
            "loss_l1_weight": 1.0,
            "augment": False,
            "train_seconds": 0.0,
            "psnr_db": 31.0,
            "ssim": 0.81,
            "validation": {
                "psnr_db": {"mean": 31.0, "std": 0.0},
                "ssim": {"mean": 0.81, "std": 0.0},
            },
        }
        for loss_history, expected in ((None, "—"), ([], "—"), ([0.0], "0.00000")):
            with self.subTest(loss_history=loss_history):
                current = run.copy()
                if loss_history is not None:
                    current["train_loss"] = loss_history
                record["runs"] = [current]
                row = next(
                    line
                    for line in render(record).splitlines()
                    if line.startswith("| screen_01 |")
                )
                columns = [column.strip() for column in row.strip("|").split("|")]
                self.assertEqual(columns[8], "—")  # steps_this_stage fallback
                self.assertEqual(columns[13], expected)


class ReportCLITests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.record = {
            "config": {"train_split": "train", "search_epochs": 1, "use_llm": False},
            "baseline_pairs": 1,
            "test_split_used": False,
            "selection_rule": "both metrics",
            "baseline": {"psnr_db": 30.0, "ssim": 0.8},
            "runs": [],
        }

    def _write_record(self, name: str = "sr_scientist_run.json") -> Path:
        source = self.root / name
        source.write_text(json.dumps(self.record), encoding="utf-8")
        return source

    def _run_main(self, source: Path, out: Path | None = None) -> None:
        argv = ["report_sr_scientist.py", str(source)]
        if out is not None:
            argv += ["--out", str(out)]
        with patch.object(sys, "argv", argv):
            report_sr_scientist.main()

    def _assert_rejected(self, source: Path, out: Path | None = None) -> None:
        before = source.read_bytes()
        destination = out if out is not None else source.with_name("SR_EXPERIMENT_REPORT.md")
        stderr = StringIO()
        with redirect_stderr(stderr), patch.object(
            report_sr_scientist, "render",
            side_effect=AssertionError("output path must be checked before rendering"),
        ) as renderer:
            with self.assertRaises(SystemExit) as caught:
                self._run_main(source, out)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(str(source), stderr.getvalue())
        self.assertIn(str(destination), stderr.getvalue())
        self.assertIn("must differ", stderr.getvalue())
        renderer.assert_not_called()
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(destination.read_bytes(), before)

    def test_same_output_path_is_rejected(self) -> None:
        source = self._write_record()
        self._assert_rejected(source, source)

    def test_relative_output_alias_is_rejected(self) -> None:
        source = self._write_record()
        with chdir(self.root):
            self._assert_rejected(source, Path(source.name))

    def test_hard_link_output_alias_is_rejected(self) -> None:
        source = self._write_record()
        out = self.root / "report.md"
        try:
            out.hardlink_to(source)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        self.assertTrue(out.samefile(source))
        self._assert_rejected(source, out)

    def test_default_output_collision_is_rejected(self) -> None:
        source = self._write_record("SR_EXPERIMENT_REPORT.md")
        self._assert_rejected(source)

    def test_separate_output_is_written_and_preserves_input(self) -> None:
        source = self._write_record()
        before = source.read_bytes()
        out = self.root / "report.md"
        self._run_main(source, out)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(out.read_text(encoding="utf-8"), render(self.record))

    def test_default_output_is_written_and_preserves_input(self) -> None:
        source = self._write_record()
        before = source.read_bytes()
        self._run_main(source)
        out = self.root / "SR_EXPERIMENT_REPORT.md"
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(out.read_text(encoding="utf-8"), render(self.record))


if __name__ == "__main__":
    unittest.main()
