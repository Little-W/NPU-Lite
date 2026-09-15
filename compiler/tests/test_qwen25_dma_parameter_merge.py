"""Regression tests for the narrow Qwen2.5 parameter-DMA merge pass."""

from compiler.tvm_backend import qwen25_static_full_token as full_token


def _copy(name, src, dst, size):
    return {
        "name": name,
        "engine": "dma",
        "opcode": "COPY_1D",
        "fields": {
            "common": {"src0": src, "dst": dst},
            "dma": {"shape": [size], "count": size},
        },
    }


def test_merges_only_contiguous_layer_parameter_preloads():
    tensors = {
        "full.layer0.post_attention_norm.constants_ddr": {
            "addr": 0x1000, "space": "ddr", "region_bytes": 1920,
        },
        "full.layer0.post_attention_norm.constants_l1": {
            "addr": 0x2000, "space": "l1", "region_bytes": 1920,
        },
        "full.layer0.ffn.parameters_ddr": {
            "addr": 0x1000 + 1920, "space": "ddr", "region_bytes": 640,
        },
        "full.layer0.ffn.parameters_l1": {
            "addr": 0x2000 + 1920, "space": "l1", "region_bytes": 640,
        },
    }
    operations = [
        _copy(
            "full.layer0.post_attention_norm.constants",
            "full.layer0.post_attention_norm.constants_ddr",
            "full.layer0.post_attention_norm.constants_l1",
            1920,
        ),
        _copy(
            "full.layer0.ffn.parameters",
            "full.layer0.ffn.parameters_ddr",
            "full.layer0.ffn.parameters_l1",
            640,
        ),
    ]

    assert full_token._merge_adjacent_parameter_dmas(tensors, operations) == 1
    assert len(operations) == 1
    assert operations[0]["fields"]["dma"] == {"shape": [2560], "count": 2560}
    assert tensors["full.layer0.post_attention_norm.constants_ddr"]["region_bytes"] == 2560
    assert tensors["full.layer0.post_attention_norm.constants_l1"]["region_bytes"] == 2560


def test_does_not_merge_when_ranges_have_a_gap():
    tensors = {
        "full.layer0.post_attention_norm.constants_ddr": {
            "addr": 0x1000, "space": "ddr", "region_bytes": 1920,
        },
        "full.layer0.post_attention_norm.constants_l1": {
            "addr": 0x2000, "space": "l1", "region_bytes": 1920,
        },
        "full.layer0.ffn.parameters_ddr": {
            "addr": 0x1000 + 1920 + 64, "space": "ddr", "region_bytes": 640,
        },
        "full.layer0.ffn.parameters_l1": {
            "addr": 0x2000 + 1920, "space": "l1", "region_bytes": 640,
        },
    }
    operations = [
        _copy(
            "full.layer0.post_attention_norm.constants",
            "full.layer0.post_attention_norm.constants_ddr",
            "full.layer0.post_attention_norm.constants_l1",
            1920,
        ),
        _copy(
            "full.layer0.ffn.parameters",
            "full.layer0.ffn.parameters_ddr",
            "full.layer0.ffn.parameters_l1",
            640,
        ),
    ]

    assert full_token._merge_adjacent_parameter_dmas(tensors, operations) == 0
    assert len(operations) == 2
