from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import generate_transformer_e2e


def _result_with_dma(dma: dict[str, object]) -> SimpleNamespace:
    task = SimpleNamespace(
        name="__store_output_0",
        engine="dma",
        opcode="COPY_1D",
        descriptor={
            "common": {
                "src0": {
                    "space": "l1",
                    "addr": 0,
                    "dtype": "int8",
                },
                "dst": {
                    "space": "ddr",
                    "addr": 0,
                    "dtype": "int8",
                },
            },
            "dma": dma,
        },
    )
    return SimpleNamespace(tasks=[task])


class OutputStoreWriteRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dma = {
            "rank": 1,
            "shape": [8],
        }

    def test_accepts_descriptor_without_retired_fields(self) -> None:
        self.assertEqual(
            generate_transformer_e2e.output_store_write_requests(
                _result_with_dma(copy.deepcopy(self.dma))
            ),
            1,
        )

    def test_rejects_retired_source_field_even_when_zero(self) -> None:
        dma = copy.deepcopy(self.dma)
        dma["src_nibble"] = 0
        with self.assertRaisesRegex(RuntimeError, "fields are present"):
            generate_transformer_e2e.output_store_write_requests(
                _result_with_dma(dma)
            )

    def test_rejects_retired_destination_field_even_when_zero(self) -> None:
        dma = copy.deepcopy(self.dma)
        dma["dst_nibble"] = 0
        with self.assertRaisesRegex(RuntimeError, "fields are present"):
            generate_transformer_e2e.output_store_write_requests(
                _result_with_dma(dma)
            )


if __name__ == "__main__":
    unittest.main()
