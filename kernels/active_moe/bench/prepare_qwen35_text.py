"""Make bayliner1980/Qwen3.5-2B-MoE-A1.3B loadable by unmodified SGLang. Tensor data is copied unchanged.

  python3 prepare_qwen35_text.py SOURCE_DIR OUTPUT_DIR

Two things in the published checkpoint do not fit SGLang's text-only Qwen3.5 MoE class:
config.json lacks full_attention_interval, and the tensors are named model.language_model.*, not model.*.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

OLD, NEW = "model.language_model.", "model."
WEIGHTS = "model.safetensors"


def full_attention_interval(layer_types):
    """The n for which layers n-1, 2n-1, ... are full attention and all others linear."""
    n = layer_types.index("full_attention") + 1
    expected = ["full_attention" if (i + 1) % n == 0 else "linear_attention" for i in range(len(layer_types))]
    if layer_types != expected:
        raise ValueError(f"layer_types are not periodic with interval {n}")
    return n


def rename_header(header):
    """The safetensors header with OLD tensor name prefixes replaced; offsets are untouched."""
    renamed = {}
    for name, entry in header.items():
        if name != "__metadata__":
            if not name.startswith(OLD):
                raise ValueError(f"unexpected tensor name: {name}")
            name = NEW + name[len(OLD):]
        renamed[name] = entry
    return renamed


def main(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((source / "config.json").read_text())
    config["full_attention_interval"] = full_attention_interval(config["layer_types"])
    (output / "config.json").write_text(json.dumps(config, indent=2))
    for path in source.iterdir():
        if path.is_file() and path.name not in ("config.json", WEIGHTS):
            shutil.copy2(path, output / path.name)
    with open(source / WEIGHTS, "rb") as src, open(output / WEIGHTS, "wb") as dst:
        length = struct.unpack("<Q", src.read(8))[0]
        header = json.dumps(rename_header(json.loads(src.read(length))), separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)  # safetensors keeps the data 8-byte aligned
        dst.write(struct.pack("<Q", len(header)) + header)
        shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
    print(f"wrote {output}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
