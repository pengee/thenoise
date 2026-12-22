# VecShape (shape)

**A picture in, a coarse mesh out.**

VecShape is the first half of the two-model shape chain. It reconstructs a shape from one
reference photo the ordinary way — dense latent tokens a diffusion transformer walks, then a
shape-VAE decoder that turns them into a distance field — and writes a single surface as `.glb`,
`.obj` or `.stl`. On its own that is a complete, printable mesh; paired with
[Direct3D-V3](direct3dv3.md) it is the **coarse mesh** that cascade refines, which is what
upstream ships it for.

- **Two checkpoints**: the VecSet transformer (`--dit`) and the shape-VAE decoder, fetched as
  the `main` and `shape_vae` roles of one recipe
- Built-in defaults: **50 steps, guidance 5.0**, euler, **4096 tokens**, a 512 surface cut
- One picture per shape; geometry only — no texture, no UV layout
- The background is removed for you when it can be (BiRefNet), then the picture is fitted exactly
  the way the model was trained on it (DINOv2 `facebook/dinov2-large`, its whole patch grid)
- A standard **flow-matching walk** — no consistency sampler, `--sampler` picks the solver as it
  does for every other shape model here
- The cut is cleaned up afterwards the shared way: floaters, level of detail, smoothing

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`).
> On a [portable bundle](../setup.md) use `./bin/thenoise` and `./bin/python3` instead.

## Specs

| Spec | Data |
|---|---|
| Architecture | image-conditioned VecSet DiT (25 blocks, width 3072, 24 heads) over dense latent tokens, plus a 20-layer shape-VAE decoder that reads out the field |
| Download size | ~16.2 GB across the two files, plus the DINOv2 tower and BiRefNet pulled from Hugging Face at first run |
| Modes | picture-to-shape only |
| Input | one reference picture |
| Conditioning | DINOv2 ViT-L/14 (`facebook/dinov2-large`), its `last_hidden_state`; no text encoder |
| Sizes | the shape fills the volume it is sampled from; `--octree-resolution` sets the cut, `--scale` sets the units |
| Editing | — |
| Output | `.glb`, `.obj` or `.stl` |
| Post-processing | clean-up, level of detail, smoothing — each off until asked for |
| Default settings | 4096 tokens, 50 steps, guidance 5.0, euler, 512 cut, bounds 1.01, level 0.0 |

## Checkpoints

| Role | What `--dit` names | File |
|---|---|---|
| `main` | yes | `dit/model.safetensors` |
| `shape_vae` | — | `vae_decoder/model.safetensors` |

The DiT's geometry and the decoder's come from `dit/config.json` and `vae_decoder/config.json`
when they sit beside the weights, and from the released configs built into the engine otherwise —
which is what lets `models download` fetch the two `.safetensors` files and nothing else. The
picture conditioner is in neither file: it is a separate Hugging Face model, loaded once and kept
beside the two.

## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults:

- [VecShape.json](../../recipes/vecshape/VecShape.json) - the transformer and the shape-VAE
  decoder, 50 steps, guidance 5, 4096 tokens, a 512 surface cut kept down to 5 % of its triangles

## Download

```bash
./thenoise.sh models download VecShape
```

The conditioning models are not part of the recipe. They load from Hugging Face on the first run,
so caching them once keeps that run a generation instead of a download — and is what an offline
machine needs:

```bash
hf download facebook/dinov2-large                          # the conditioner
hf download ZhengPeng7/BiRefNet                            # the background remover (optional)
```

BiRefNet brings its own modelling code (`trust_remote_code`) and is best-effort: without it the
picture is used as given, only the cutout step is skipped. Both land in the same hub cache
`models download` writes to (`$HF_HUB_CACHE`).

A full-repo download works too and carries each `config.json` with it, which the engine then
reads from disk instead of its built-in table:

```bash
hf download wushuang98/VecShape --local-dir ~/models/VecShape
./thenoise.sh mesh --dit ~/models/VecShape/dit/model.safetensors ...
```

The shape-VAE decoder is found in the `vae_decoder` folder beside the DiT.

## Usage

On its own — a mesh straight from a picture:

```bash
./thenoise.sh mesh \
  --recipe VecShape \
  --image chair.png --out chair.glb
```

As the front of the chain — a coarse mesh for Direct3D-V3 to refine. Keep it coarse (`--triangles`)
and feed the *same* picture to both, so the two agree on what the object is:

```bash
# 1. a coarse mesh
./thenoise.sh mesh \
  --recipe VecShape \
  --image chair.png --triangles 0.05 \
  --out chair_coarse.glb

# 2. refine it (see docs/models/direct3dv3.md)
./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image chair.png --coarse-mesh chair_coarse.glb \
  --out chair.glb
```

Served over HTTP, a request carries the picture base64:

```bash
curl -fS http://127.0.0.1:8000/mesh -H 'content-type: application/json' \
  -d "{\"image\": \"$(base64 -w0 chair.png)\", \"triangles\": 0.05}" \
  -o chair.glb
```

| Body field | Type | Description |
|---|---|---|
| `image` | string | Required base64 picture. One only — this model has no multi-view tower |
| `latents`, `octree_resolution`, `bounds`, `mc_level`, `scale` | number | The fields this model varies; Direct3D-V3's `coarse_mesh`, `resolution` and `max_tokens` are refused here |
| `steps`, `guidance_scale`, `sampler`, `seed` | number | Sampling parameters |
| `floaters`, `triangles`, `smooth` | number | The finish chain after the cut |
| `output_format` | string | `glb`, `obj` or `stl` |

## The knobs

| Knob | Flag / field | Default | What it does |
|---|---|---|---|
| Latent tokens | `--latents` / `latents` | `4096` | Tokens to denoise; attention over them is quadratic, so this is the main cost dial |
| Surface cut | `--octree-resolution` / `octree_resolution` | `512` | Finest voxel grid the surface is cut from |
| Bounding volume | `--bounds` / `bounds` | `1.01` | Half-width of the sampled volume, in latent units |
| Surface offset | `--mc-level` / `mc_level` | `0.0` | The field value the surface is carved at |
| Steps | `--steps` | `50` | Length of the flow-matching walk |
| Guidance | `--guidance-scale` | `5.0` | CFG strength; `1` or less switches it off and halves the forwards |
| Sampler | `--sampler` | `euler` | Any solver the medium ships; the walk runs it |
| Level of detail | `--triangles` | `1.0` | Keep this fraction of the triangles. The recipe prefills `0.05` |
| Clean up | `--floaters` | `0.0` | Throw away pieces spreading less than this fraction of the widest piece |
| Smoothing | `--smooth` | `0.0` | Ease out what the cut leaves, holding creases |
| Export scale | `--scale` | `1.0` | Multiply the written coordinates; no mesh format carries a unit |

The cascade's own fields — `--coarse-mesh`, `--resolution`, `--max-tokens` — belong to
Direct3D-V3 and are refused here, because this model neither refines a mesh nor runs a cascade.

## Notes

- **One model at a time.** VecShape is a load; Direct3D-V3 is another. Chaining them is two
  commands, not one resident pipeline. An auto-chained `--cascade` convenience is planned.
- **The solver is the ordinary walk.** The released sampler is a flow-matching velocity walk under
  a time inversion (the DiT counts up from noise, so it is evaluated at `1 − σ`), which is exactly
  how the other shape models here are driven — `solve` is not overridden. The mapping is
  CPU-verified against a faithful port of the released loop to ulp precision.
- **Field sign.** The decoder's field is negative inside and carved at level 0, so the surface
  comes out closed and wound outward like upstream, which reversed the winding explicitly.
- **bf16.** Weights load at the run's `--dtype` (bf16 by default). Upstream kept its LayerNorms in
  fp32 under fp16 autocast; this port loads every weight at the one dtype, so expect small numeric
  drift rather than bit-for-bit agreement with a reference run.
- **Memory.** The 3.76 B-parameter DiT (~7 GB bf16) stages through the residency manager between
  conditioning, sampling and the cut; the DINOv2 tower and best-effort BiRefNet ride beside it.

## Status

The port is verified on CPU only: the DiT, the decoder field, the sampler mapping, the config keys
and the image front end all have weight-free tests (`tests/test_vecshape_dit.py`), and none of it
has run against the released weights on a GPU. Nothing above has been measured on a Strix Halo, so
this page carries no timing table. The device steps are in
[the Direct3D-V3 runbook](../../runbooks/direct3dv3-linux.md), whose chain starts here.

For every flag (views, scale, clean-up, containers), see the [CLI reference](../cli.md) and the
[HTTP API reference](../api.md).
