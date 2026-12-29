# Teach an image model my dog, on a Mac

20 photos of one dog, a LoRA [Low-Rank Adaptation: a small trained add-on, the big model stays frozen] for FLUX.2 Klein Base 4B, trained with [mflux](https://github.com/filipstrand/mflux) on a MacBook Pro (M4 Pro, 48 GB of memory), then used in ComfyUI.

The photos, the trained file and all pictures of the dog are private, so they are not in this repository. With your own photos you can run everything yourself.

## Result

| | |
|---|---|
| Training | 1,000 steps (20 photos × 50), 15 seconds per step, about 4 hours |
| Memory | about 20 GB |
| Trained weights | 24 million, 0.62% of the model |
| Trained file | 92 MB |
| Best checkpoint | step 750, chosen by looking at test pictures |

- **The loss fell by only 9%, but the pictures changed completely.** Each step gets a random photo and a random amount of noise, and that decides most of the loss. `src/replay_noise.py` finds the noise of every step. For steps with a lot of noise, the loss falls from 0.72 to 0.65.
- **Every dog became my dog**, also without the special name `sks`. The training had no other dogs in it. The [DreamBooth paper](https://arxiv.org/abs/2208.12242) calls this language drift and describes a fix, which is not part of this project yet.

![Training loss over 1,000 steps](charts/loss-curve.png)

## Notebooks

| Notebook | Question |
|---|---|
| `01-data` | what does the model learn from? |
| `02-lora-from-scratch` | what is trained? With a small version in PyTorch |
| `03-training` | what happens in one step? Loads the real model, needs about 20 GB of memory |
| `04-results` | did it work, and what went wrong? |

Pictures of the dog are removed from the notebooks. The numbers and charts are from the real run.

## Train your own

You need a Mac with Apple silicon. I only tested it with 48 GB of memory. The first training downloads the model, about 16 GB.

```
mise trust && mise install
mise exec -- pip install -r requirements.txt
```

1. Put 15 to 25 photos in `data/photos/`. Different places, light and poses, and only your dog in the picture.
2. Copy `data/selection.example.json` to `data/selection.json` and write a caption for each photo. Describe what changes (place, pose, light), not what is always there (fur, ears).
3. Prepare the photos. This also removes hidden data like the location:

```
mise exec -- python src/prepare_photos.py
```

4. Run a short test, then the real training. The script keeps the Mac awake and stops if the training needs more than 30 GB:

```
src/run_training.sh smoke-test
src/run_training.sh train
```

5. Look at the test pictures in `output/run1/preview/` and choose a checkpoint. `src/compare_previews.py` puts them side by side.
6. Export it for ComfyUI. By default, it goes to `~/ComfyUI-Shared/models/loras`. Use `--out-dir` for another folder:

```
mise exec -- python src/export_to_comfyui.py output/run1/checkpoints/0000750_checkpoint.zip
```

7. Open `workflows/dog-lora.json` in ComfyUI, choose your file in box 2 and set the strength to 1.

**Don't skip step 6.** mflux 0.25.0 and ComfyUI 0.46.4 use a different name for one type of layer. Without the export script, ComfyUI skips 5 of the 100 layers and only writes `lora key not loaded` in its log.

With another number of photos, change `num_epochs` in `configs/train.json`: steps = photos × epochs.

## License

[MIT](LICENSE) for the code in this repository. The model, mflux and ComfyUI have their own licenses.
