"""Take the LoRA out of a training checkpoint and save it where ComfyUI finds it.

mflux and ComfyUI use a different name for one layer:
    mflux:    transformer_blocks.0.attn.to_out
    ComfyUI:  transformer_blocks.0.attn.to_out.0
Without the rename ComfyUI skips those layers and only writes a warning in its log.
"""

import argparse
import re
import zipfile
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
COMFY_LORAS = Path.home() / "ComfyUI-Shared" / "models" / "loras"

# Only the double blocks. "single_transformer_blocks" already has the right name.
TO_OUT = re.compile(r"((?:^|\.)transformer_blocks\.\d+\.attn\.to_out)\.(?!0\.)")


def rename(key: str) -> str:
    key = TO_OUT.sub(r"\1.0.", key)
    return key if key.startswith("transformer.") else f"transformer.{key}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="for example output/run1/checkpoints/0001000_checkpoint.zip")
    parser.add_argument("--name", default="dog", help="file name prefix in ComfyUI")
    parser.add_argument("--out-dir", type=Path, default=COMFY_LORAS)
    args = parser.parse_args()

    with zipfile.ZipFile(args.checkpoint) as archive:
        adapter = next(n for n in archive.namelist() if n.endswith("_adapter.safetensors"))
        extracted = Path(archive.extract(adapter, ROOT / "output" / "extracted"))

    weights = {rename(key): value for key, value in mx.load(str(extracted)).items()}
    step = int(adapter.split("_")[0])
    target = args.out_dir / f"{args.name}-step{step:05d}.safetensors"
    if target.exists():
        raise SystemExit(f"Already exists, choose another --name: {target}")
    mx.save_safetensors(str(target), weights)
    print(f"{len(weights)} weights -> {target}")


if __name__ == "__main__":
    main()
