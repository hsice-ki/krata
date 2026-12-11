"""bench/prepare_qwen35_text.py on a tiny made-up checkpoint. CPU only."""
import json
import struct

import pytest

from bench.prepare_qwen35_text import full_attention_interval, main


def test_renames_tensors_and_keeps_data(tmp_path):
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    types = ["linear_attention", "full_attention"] * 2
    (source / "config.json").write_text(json.dumps({"layer_types": types}))
    header = json.dumps({"model.language_model.norm.weight":
                         {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    (source / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"abcd")

    main(source, output)

    blob = (output / "model.safetensors").read_bytes()
    length = struct.unpack("<Q", blob[:8])[0]
    assert length % 8 == 0
    assert list(json.loads(blob[8:8 + length])) == ["model.norm.weight"]
    assert blob[8 + length:] == b"abcd"
    assert json.loads((output / "config.json").read_text())["full_attention_interval"] == 2


def test_irregular_layer_types_rejected():
    with pytest.raises(ValueError, match="not periodic"):
        full_attention_interval(["full_attention", "linear_attention", "linear_attention"])
