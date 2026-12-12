---
name: sketch-to-3d
description: >-
  Use when the user wants a 3D model (GLB) of a drawn character from a turnaround sheet or
  several drawn views (front, sides, back, optionally 3/4 diagonals or a slightly-from-above
  view), without hand-modelling in Blender. Fuses monocular depth from every view into one
  textured mesh and scores it with numbers.
metadata:
  version: "0.1.0"
---
# sketch-to-3d

Turn drawn views of one character into a textured GLB: masks (rembg) + relative depth (Depth Anything V2) per view, calibrated against the visual hull of all silhouettes, fused into one volume, meshed, and textured from the detailed art.

## Setup (once)

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt   # CPU is fine
```
Models download on first use (Hugging Face, rembg).

## Inputs

1. One image per view, same scale and framing, full body, plain background, character standing upright.
2. Best results: for each view a **clay version** (simplified, untextured, greyscale render of the same pose) for geometry, plus the **detailed art** for texture. Detailed art alone works but gives noisier depth. If the user only has detailed art and you can generate images, make clay versions first.
3. Cameras: yaw is how far the camera has orbited from the front toward the **character's own left** (0 front, 90 her left side, nose pointing to image-left; 180 back; 270 her right side). 45/135/225/315 are the diagonals. pitch > 0 is a camera slightly above. Getting a side mirrored is the classic mistake: check which way the nose points.

## Run

1. Copy `settings.example.toml` next to the images, list one `[[view]]` per image (image, texture, yaw, pitch).
2. Quick test first (8 mm voxels, about 15 s plus model downloads):
   `venv/bin/python scripts/sketch_to_3d.py settings.toml --quick`
3. Read only the printed summary (or `out/scores.json`). Don't open renders to judge quality:
   - `loo` (leave-one-out silhouette IoU) below `min_iou` means that view disagrees with the others and was DROPPED. Usually a wrong yaw, a mirrored side, or a different pose.
   - `IoU`: silhouette of the final model vs each input mask, 1.0 is perfect. Opposite views get warped onto each other, so the second of each pair scores lower.
   - `depth` rmse (mm): how far each view's own calibrated depth is from the fused model. Thickness rmse: front/back (and other opposite pairs) disagreement about body thickness.
4. If the numbers look sane, run the full quality without `--quick` (3 mm voxels, 160k faces, 4K texture; a few minutes on CPU, several GB of RAM).
5. Hand over `out/model.glb` and, if the user wants to see it, the single `out/compare.png` (row 1 input art, row 2 textured model, row 3 geometry, one column per view).

Outputs: `out/model.glb`, `out/scores.json`, `out/compare.png`, `out/cache/` (masks and depth maps keyed by image content + model name, so reruns skip the slow part).

## Benchmark

`venv/bin/python scripts/sketch_to_3d.py settings.toml --bench body.glb [--quick]` renders a known mesh (GLB/OBJ, Y up, facing +Z, e.g. an MPFB/MakeHuman base body) from the settings' cameras (or 8 around if none), runs the pipeline on those renders, and reports Chamfer and Hausdorff distance in mm, overall and per height band. Use it to check a change actually helps.

## Real-world scale

The model is `height_m` tall only as a unit choice. For true scale and body measurements, pass `out/model.glb` to the companion skill **sketch-to-ground-truth**.

## Licenses

Default depth model Depth Anything V2 Small is Apache-2.0. Base and Large are CC-BY-NC-4.0: only use them for non-commercial work, and tell the user. Default mask model isnet-general-use is Apache-2.0 (avoid `bria-rmbg` for commercial work).
