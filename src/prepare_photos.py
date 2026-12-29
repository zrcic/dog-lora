"""Turn the original photos into training data: 01.png + 01.txt (caption), 02.png + 02.txt, ...

data/photos/         originals (HEIC, JPG, PNG), never changed
data/selection.json  which photos to use, how to crop them, and their captions
data/train/          result: cropped, smaller, without metadata (no GPS location)

crop is [left, top, right, bottom] as fractions of the photo, null = whole photo.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # iPhone photos are HEIC, Pillow cannot open them alone

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "data" / "photos"
TRAIN = ROOT / "data" / "train"
SELECTION = ROOT / "data" / "selection.json"


def prepare(photo: Path, crop: list[float] | None, max_side: int) -> Image.Image:
    with Image.open(photo) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")  # turn sideways phone photos upright
    if crop:
        left, top, right, bottom = crop
        w, h = image.size
        image = image.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))
    image.thumbnail((max_side, max_side))
    clean = Image.new("RGB", image.size)  # copy only the pixels, so no metadata is saved
    clean.paste(image)
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-side", type=int, default=1280, help="longest side in pixels")
    args = parser.parse_args()

    selection = json.loads(SELECTION.read_text())
    trigger = selection["trigger"]
    TRAIN.mkdir(parents=True, exist_ok=True)

    for number, item in enumerate(selection["photos"], start=1):
        image = prepare(PHOTOS / item["file"], item["crop"], args.max_side)
        image.save(TRAIN / f"{number:02d}.png")
        (TRAIN / f"{number:02d}.txt").write_text(item["caption"].format(trigger=trigger) + "\n")
        print(f"{number:02d}  {image.width}x{image.height}  {item['file']}")

    for number, prompt in enumerate(selection["previews"], start=1):
        (TRAIN / f"preview_{number}.txt").write_text(prompt.format(trigger=trigger) + "\n")
    print(f"\n{len(selection['photos'])} photos and {len(selection['previews'])} preview prompts in {TRAIN}")


if __name__ == "__main__":
    main()
