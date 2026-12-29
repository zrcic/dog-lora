"""Put the preview images of all checkpoints side by side: one column per step, one row per prompt."""
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE, HEADER = 400, 50

previews = {}
for path in (ROOT / "output/run1/preview").glob("*_preview_image_preview_*.png"):
    step, prompt = map(int, re.match(r"(\d+)_preview_image_preview_(\d+)", path.name).groups())
    previews[step, prompt] = path

steps = sorted({step for step, _ in previews})
prompts = sorted({prompt for _, prompt in previews})
grid = Image.new("RGB", (len(steps) * SIZE, HEADER + len(prompts) * SIZE), "white")
draw = ImageDraw.Draw(grid)
for (step, prompt), path in previews.items():
    x, row = steps.index(step) * SIZE, prompts.index(prompt)
    image = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    grid.paste(image, (x, HEADER + row * SIZE))
    draw.text((x + 12, 10), f"step {step}", fill="black", font=ImageFont.load_default(26))

out = ROOT / "results/checkpoints.png"
out.parent.mkdir(exist_ok=True)
grid.save(out)
print(out, "steps:", steps, "images:", len(previews))
