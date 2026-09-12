"""Keep the CModel MQR4 staged trace tied to the CPU-v11 contract."""

from __future__ import annotations

import unittest
from pathlib import Path

from cmodel.tools.export_qwen25_mqr4_fixture import render


class Qwen25MatrixMqr4FixtureTests(unittest.TestCase):
    def test_checked_in_fixture_matches_contract_generator(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        fixture = project_root / "cmodel/tests/generated/qwen25_mqr4_fixture.h"
        self.assertEqual(fixture.read_text(encoding="utf-8"), render())


if __name__ == "__main__":
    unittest.main()
