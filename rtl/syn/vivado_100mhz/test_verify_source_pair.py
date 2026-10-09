import importlib.util
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "source_pair", Path(__file__).with_name("verify_source_pair.py"))
source_pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_pair)


class SourcePairTest(unittest.TestCase):
    def test_declared_patch_does_not_allow_stale_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline, candidate = (Path(directory) / n for n in ("a", "b"))
            for root in (baseline, candidate):
                (root / "rtl").mkdir(parents=True)
                (root / "rtl/pkg.sv").write_text("package p; endpackage\n")
                (root / "rtl/pe.sv").write_text("module pe; endmodule\n")
            (candidate / "rtl/pe.sv").write_text("module pe; wire x; endmodule\n")
            allowed = ["rtl/pe.sv"]
            self.assertTrue(source_pair.compare_sources(
                baseline, candidate, allowed, ["rtl"])["passed"])
            (candidate / "rtl/pkg.sv").write_text("package old; endpackage\n")
            result = source_pair.compare_sources(baseline, candidate, allowed, ["rtl"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["unexpected_changes"], ["rtl/pkg.sv"])
            (candidate / "rtl/pkg.sv").unlink()
            result = source_pair.compare_sources(baseline, candidate, allowed, ["rtl"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["removed_files"], ["rtl/pkg.sv"])

    def test_empty_scope_is_not_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(source_pair.compare_sources(root, root, [], ["rtl"])["passed"])


if __name__ == "__main__":
    unittest.main()
