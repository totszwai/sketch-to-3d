<h1 align="center">sketch-to-3d</h1>

<p align="center"><em>Drawn turnaround in, textured 3D model out. No hand-modelling.</em></p>

An agent skill that turns several drawn views of a character (front, sides, back, and ideally the four 3/4 diagonals) into a textured GLB, and tells you with numbers how good it is.

## How it works

1. **Masks and depth per view.** We use rembg for masks and Depth Anything V2 for relative depth, both cached per image and model.
2. **Shared rig.** Each view is an orthographic camera around a vertical axis (yaw and pitch from the settings). Every view has the same scale, taken from the character's height in pixels, and its centre line comes from the crown of the head.
3. **Alignment and consistency.** Each view is shifted to best match the visual hull carved by the *other* views. Opposite views are warped onto each other. A view whose leave-one-out silhouette IoU is below `min_iou` is dropped and flagged.
4. **Calibration.** A depth model only gives relative depth, and it tilts from top to bottom. For each view we fit `height = b*disparity + cubic(height)` so that each row's nearest point lands on the visual hull, which is exact where the other silhouettes touch the body.
5. **Fusion.** All views go into one truncated signed-distance volume inside the hull. Space is carved only where enough views agree (`carve_votes`). Then a couple of consensus passes nudge each view toward the fused shape with a smooth correction.
6. **Mesh and texture.** Marching cubes, smoothing and decimation, then an xatlas UV unwrap. Each texel is painted from the detailed views that see it, favouring the most head-on view. The result is exported as GLB.
7. **Scores and one sheet.** We render the model from every input camera with a tiny built-in renderer, so no Blender is needed. The run writes `scores.json` and a single `compare.png`.

## Camera convention

World Y is up and units are metres. The character faces +Z, so **+X is the character's left**.

| yaw | view | in the image |
|-----|------|--------------|
| 0 | front | the character's left hand is on image-right |
| 45 | front-left 3/4 | |
| 90 | the character's **left** side | nose points to image-**left** |
| 180 | back | |
| 270 | the character's **right** side | nose points to image-**right** |

pitch > 0 means the camera is slightly above, looking down. All views must be drawn at the same scale.

## Usage

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
cp settings.example.toml my-character/settings.toml     # list your views in it
venv/bin/python scripts/sketch_to_3d.py my-character/settings.toml --quick   # ~15 s test (after model downloads)
venv/bin/python scripts/sketch_to_3d.py my-character/settings.toml           # full quality, a few minutes on CPU
```

Each view in the settings looks like this:

```toml
[[view]]
name = "front"
image = "views/front_clay.jpg"    # geometry: simplified clay version
texture = "views/front_raw.jpg"   # colour: the detailed art (optional)
yaw = 0
pitch = 0
```

Outputs go in `out/`: `model.glb`, `scores.json`, `compare.png` and `cache/`. The console prints a short summary only.

### Settings

| key | default | |
|-----|---------|--|
| `height_m` | 1.65 | model height (units only; see sketch-to-ground-truth) |
| `voxel_mm` | 3 (`--quick`: 8) | fusion resolution |
| `depth_model` | Depth-Anything-V2-Small-hf | any Hugging Face depth-estimation model |
| `mask_model` | isnet-general-use | any rembg model |
| `target_faces` | 160000 (30000) | mesh size |
| `texture_size` | 4096 (1024) | texture px |
| `refine_iters` | 2 (1) | consensus passes |
| `trunc_mm` | 20 | fusion band |
| `carve_votes` | 2 | views that must see past a voxel to carve it |
| `min_iou` | 0.85 | drop views whose leave-one-out silhouette IoU is lower |
| `face_relief` | true | extra head-crop depth pass on the yaw-0 view (skipped in quick mode) |

## Scoring

Every run prints, and saves in `scores.json`:

- **silhouette IoU** per view: the final model rendered from that input camera vs the input mask.
- **loo IoU**: the view's mask vs the hull carved by all the other views. This is the consistency check.
- **depth rmse** (mm): each view's calibrated depth vs the fused model's visible surface.
- **thickness rmse** (mm): for each opposite pair, how much their depths disagree about how thick the body is.

**Ground-truth benchmark:** `--bench body.glb` renders a known mesh (GLB or OBJ, Y up, facing +Z, for example an MPFB/MakeHuman base body) from the settings' cameras, or from 8 cameras around if none are set. It runs the pipeline on those renders and reports Chamfer and Hausdorff distance in mm, overall and for lower legs, upper legs, hips, torso and head.

Numbers:

- MPFB base body, 8 views, Small depth model: Chamfer **7.0 mm** at full quality (6–8 mm in every band) and 15 mm with `--quick`. Hausdorff is still large (about 18 cm) because of stray fins around the arms held out in the A-pose.
- 4 clay views, full quality: silhouette IoU 0.94 front and 0.89 side, against 0.90 and 0.85 for the original prototype on the same metric.

## How this skill came to be

We wanted a 3D humanoid Blender model, built from the character sketches.

Tripo, working from a single image, slimmed her body and flattened her face. Tripo's multiview mode, the one that might have helped, was behind a paywall.
Hunyuan3D-2mv took all four views and mangled her entirely.
Then the agent (good job Arty!) tried building the model in Blender the "proper" way... and the model came out so bad that it looks like it came straight out of MS Paint and couldn't stop laughing. LOL

Then I had an idea in shower. Blender was made for humans, not for agents, so we should stop using it the normal way.
I discussed with the agent and throw in the idea that Tesla FSD builds accurate depth map from plain 2D video frames.
If we feed the sketches to a depth estimator and we could technically combine them into one model.
Then I suggested to refine the sketches to be simpler, so the depth tool has higher accuracy in estimating depth.

It worked. It was the first model that actually looked like her drawings, with her real proportions.

What the agent learned on the way:

- **Clay views make better geometry.** A simplified, untextured grey version of each view gives much cleaner depth than the detailed art. We use the clay views for shape and the detailed art only for colour.
- **Mind the mirror.** At first our side cameras were mirrored. The convention is spelled out below; check which way the nose points.
- **Drawings don't agree with themselves.** Front and back never have quite the same leg spacing, so we warp each opposite view onto its partner row by row before fusing.
- **Judge with numbers, not screenshots.** Looking at renders burns time and tokens. Every run prints silhouette and depth scores, and there's a ground-truth benchmark.

What still needs work:

- The face is still fairly flat. A 4x head-crop depth pass adds some relief, but not enough.
- Fine hair are only painted on, not modelled.
- There's a hole or cap artefact at the top of the head when there's no view from above. An optional pitched view is supported but hasn't been tested on real art yet.
- Ridges on the back, and with only four views, thin fins of leftover volume between the arms and the body. The 3/4 diagonals should fix most of that.
- Hair colour smears onto the cheek at 3/4 angles, and there's a texture seam at the back of the belt.
- Side views' depth is the weakest (highest depth rmse), especially around arms held away from the body.

After thoughts, this technique is not really meant for creating humanoid 3D model per-se, but helps agent to turn any arbitrary 2D sketches into much more accurate 3D models.

## Licenses

This code is MIT (see LICENSE). The models are downloaded separately and keep their own licenses:

| model | license |
|-------|---------|
| Depth Anything V2 **Small** (default) | Apache-2.0 |
| Depth Anything V2 Base / Large | **CC-BY-NC-4.0, non-commercial only** |
| rembg (library) | MIT |
| isnet-general-use (default mask, DIS) | Apache-2.0 |
| u2net family | Apache-2.0 |
| birefnet family | MIT |
| bria-rmbg | non-commercial (BRIA license), avoid for commercial work |

## Companion: real-world scale

Depth models only know relative depth, so this model is the right *shape* but not a measured size. **sketch-to-ground-truth** takes this skill's `model.glb` and gives it real-world scale from a reference object drawn in the sketch (a banana, for scale) or a known measurement, plus a measurements report.

## Roadmap

- Test and tune 8-view sets (with the diagonals) and the slightly-from-above view on real art; down-weight views instead of only dropping them.
- Better faces and hair: higher-resolution head pass, and strand or braid geometry.
- Riggable, VRM-ready characters: morph a rigged MPFB base body to the fused shape, grow clothing as separate layers out from the body surface, and fit a FLAME face.
