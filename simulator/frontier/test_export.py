"""Guard the H20 export boundary without importing Frontier or fitting models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulator.frontier.export import OUTPUT, export
from simulator.frontier.h20 import MODEL, profile_inputs
from simulator.frontier.time import GRID


class H20ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.profiles = self.root / "external" / "profiles"
        for method in ("cuda_event", "record_function"):
            parent = self.profiles / method / "compute" / "h20" / MODEL
            parent.mkdir(parents=True)
            for family in ("attention", "linear_op", "moe"):
                (parent / f"current.{family}").touch()
        for family in ("kernel_gap", "cpu_overhead"):
            parent = self.profiles / family
            parent.mkdir()
            (parent / f"current.{family}").touch()

    def test_profile_layout(self):
        paths = profile_inputs(self.profiles)
        self.assertEqual(len(paths), 8)
        self.assertEqual(paths["atten"].name, "attention_combined.csv")
        self.assertEqual(paths["atten_kernel_only"].name, "attention_combined_kernel_only.csv")
        self.assertEqual(paths["cpu_overhead"].name, "cpu_overheads.csv")
        self.assertEqual(paths["kernel_gap"].name, "kernel_gap.csv")
        for path in paths.values():
            self.assertTrue(path.is_relative_to(self.profiles))

    def test_no_fallback_to_flat_csv_or_default_data(self):
        path = profile_inputs(self.profiles)["moe_kernel_only"]
        path.touch()
        path.with_name("current.moe").unlink()
        with self.assertRaisesRegex(ValueError, "current.moe"):
            profile_inputs(self.profiles)

    def test_ambiguous_producer(self):
        (self.profiles / "current.kernel_gap").touch()
        with self.assertRaisesRegex(ValueError, "exactly one current.kernel_gap"):
            profile_inputs(self.profiles)

    @patch("simulator.frontier.export.check_source")
    def test_protect_baseline(self, _):
        source = self.root / "upstream"
        with self.assertRaisesRegex(ValueError, "separate"):
            export(source, OUTPUT, h20_profiles=self.profiles)
        output = self.root / "timing"
        output.mkdir()
        (output / GRID).write_text('{"gpu":"H200"}')
        with self.assertRaisesRegex(ValueError, "overwrite"):
            export(source, output, h20_profiles=self.profiles)


if __name__ == "__main__":
    unittest.main()
