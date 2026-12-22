# Direct3D-V3 1.1 (shape cascade)

**A rough mesh in, a detailed one out.**

Direct3D-V3 answers the **mesh** medium the other way round from every other model here: it
does not invent a surface out of a latent, it refines a coarse mesh you hand it. Three
sparse-voxel transformers (512, 1024, 1536) each re-voxelise the surface in front of them — the
coarse mesh for the first one — and predict a sparse signed-distance field, which is cut back to
triangles before the next stage starts. There is no latent space and no VAE anywhere in it. A
DINOv3 tower reads the reference picture and every stage cross-attends to it.

- **It needs a coarse mesh beside the picture** (`--coarse-mesh`). A request with only an image
  is refused rather than guessed at
- **Three checkpoints, one per stage.** The run stops at the stage your `--resolution` names:
  512 runs one stage, 1536 runs all three
- Built-in defaults: **15 steps, guidance 4.0, output resolution 1024**, a **180 000-token**
  ceiling per stage
- The background is removed for you (BiRefNet), and the picture is then fitted exactly the way
  the model was trained on it (DINOv3 `facebook/dinov3-vith16plus-pretrain-lvd1689m`, blocks
  4/8/16/32 concatenated)
- **The solver is its own**: a consistency "sample-and-renoise" ladder with interval-gated
  CFG. `--sampler` picks nothing here
- Geometry only - no texture, no UV layout
- The cut is topped off with hole filling, then the shared finish chain cleans up, reduces
  triangles and smooths

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`).
> On a [portable bundle](../setup.md) use `./bin/thenoise` and `./bin/python3` instead.

## Specs

| Spec | Data |
|---|---|
| Architecture | three latent-free `SparseDiT` stages (22 blocks, hidden 1536, 16 heads of 96, windowed attention), sparse marching cubes at the end of each |
| Download size | ~18.6 GB bf16 in three files, plus the DINOv3 conditioner and BiRefNet pulled from Hugging Face at first run |
| Modes | picture-to-shape only, and only as a refinement of a mesh |
| Input | one reference picture + one aligned coarse mesh (`.glb` or `.obj`) |
| Conditioning | DINOv3 ViT-H/16+, four block outputs concatenated; no text encoder |
| Sizes | `--resolution` picks the last stage: 512, 1024 or 1536; `--max-tokens` caps the work per stage |
| Editing | — |
| Output | `.glb`, `.obj` or `.stl` |
| Post-processing | hole filling at the cut, then clean-up, level of detail, smoothing |
| Default settings | 15 steps, guidance 4.0, resolution 1024, 180 000 tokens, per-stage surface threshold 0.1 / 0.0 / 0.0 |

## Checkpoints

| Role | File |
|---|---|
| `main` — what `--dit` names | `shape_transformers_512/model.safetensors` |
| `shape_1024` | `shape_transformers_1024/model.safetensors` |
| `shape_1536` | `shape_transformers_1536/model.safetensors` |

Each stage's geometry and sampling ladder come from its `config.json` when one sits beside the
weights, and from the released 1.1 configs built into the engine otherwise. That is what lets
`models download` fetch three `.safetensors` files and nothing else. The picture conditioner is
in none of these files - it is a separate Hugging Face model, loaded once and kept resident
beside the stages.

## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults:

- [Direct3D-V3-1.1.json](../../recipes/direct3dv3/Direct3D-V3-1.1.json) - the three stage
  files, 15 steps, guidance 4, resolution 1024, 180 000 tokens, and a client prefill of 5 % of
  the triangles

## Download

```bash
./thenoise.sh models download Direct3D-V3-1.1
```

The two conditioning models are not part of the recipe. They load from Hugging Face on the
first run, so caching them once keeps that run a generation instead of a download - and is what
an offline machine needs:

```bash
hf download facebook/dinov3-vith16plus-pretrain-lvd1689m   # the conditioner
hf download ZhengPeng7/BiRefNet                            # the background remover
```

BiRefNet brings its own modelling code (`trust_remote_code`), so what sits in the cache is what
runs offline. Both land in the same hub cache `models download` writes to (`$HF_HUB_CACHE`).

A full-repo download works too, and carries each stage's `config.json` with it, which the engine
then reads from disk instead of its built-in table:

```bash
hf download wushuang98/Direct3D-V3-1.1 --local-dir ~/models/Direct3D-V3-1.1
./thenoise.sh mesh --dit ~/models/Direct3D-V3-1.1/shape_transformers_512/model.safetensors ...
```

Naming one stage is enough: the other two are found in the `shape_transformers_*` folders beside
it.

## A coarse mesh first

The coarse mesh has to be roughly the object in the picture, seen from roughly the same side.
The cascade recentres and rescales it to its own grid, but it never re-orients it, and a mesh
that disagrees with the picture gives a shape that tries to be both.

Upstream pairs Direct3D-V3 with **VecShape**, which makes that coarse mesh from the same picture.
It ships here as its own mesh recipe, so the pair is two commands — see
[VecShape](vecshape.md) for the first one. You can also point `--coarse-mesh` at a mesh you
already have: a blockout, a scan, or a shape another model made from the same picture.

## Usage

The chain is two commands, because the engine loads one model at a time - VecShape and
Direct3D-V3 are separate loads, not one resident pipeline. Use the *same* picture for both:

```bash
# 1. a coarse mesh from the picture (VecShape)
./thenoise.sh mesh --recipe VecShape \
  --image chair.png --triangles 0.05 --out chair_coarse.glb

# 2. refine it (Direct3D-V3)
./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image chair.png --coarse-mesh chair_coarse.glb \
  --out chair.glb
```

All the knobs at once - a full three-stage refinement, kept down to a printable preview:

```bash
./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image chair.png --coarse-mesh chair_coarse.glb \
  --resolution 1536 --max-tokens 180000 \
  --steps 15 --guidance-scale 4.0 \
  --triangles 0.05 --floaters 0.05 --smooth 0.3 \
  --out chair.glb
```

Judging the shape cheaply, one stage:

```bash
./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image chair.png --coarse-mesh chair_coarse.glb \
  --resolution 512 --out chair_512.glb
```

Served over HTTP, a request carries both files base64. The mesh tab grows a **Coarse mesh** slot
for this model - it appears whenever the loaded model answers `coarse` - or post the body
yourself:

```bash
curl -fS http://127.0.0.1:8000/mesh -H 'content-type: application/json' \
  -d "{\"image\": \"$(base64 -w0 chair.png)\",
       \"coarse_mesh\": \"$(base64 -w0 chair_coarse.glb)\",
       \"resolution\": 1024, \"triangles\": 0.05}" \
  -o chair.glb
```

| Body field | Type | Description |
|---|---|---|
| `image` | string | Required base64 picture. One only - this model has no multi-view tower |
| `coarse_mesh` | string | Required base64 `.glb` or `.obj` to refine |
| `resolution`, `max_tokens`, `scale` | number | The fields this model varies; the rest of the medium's shape fields are refused |
| `steps`, `guidance_scale`, `seed` | number | Sampling parameters |
| `floaters`, `triangles`, `smooth` | number | The finish chain after the cut |
| `output_format` | string | `glb`, `obj` or `stl` |

## The knobs

| Knob | Flag / field | Default | What it does |
|---|---|---|---|
| Output resolution | `--resolution` / `resolution` | `1024` | One of 512, 1024, 1536. Stages run in order up to the one you name, so this is the quality dial and the time dial at once |
| Token ceiling | `--max-tokens` / `max_tokens` | `180000` | The most sparse tokens a stage may use. A busier shape is scaled down to fit, so lowering it trades detail for memory. It is also what the run asks the device for |
| Steps | `--steps` | `15` | Per stage. `--resolution 1536` runs three 15-step ladders, not one 45-step one |
| Guidance | `--guidance-scale` | `4.0` | CFG strength. Applied only inside the stage's own `cfg_interval` (0.1–0.9 of the ladder); `1` or less switches it off and halves the forwards |
| Level of detail | `--triangles` | `1.0` | Keep this fraction of the triangles. The recipe prefills `0.05` |
| Clean up | `--floaters` | `0.0` | Throw away pieces spreading less than this fraction of the widest piece |
| Smoothing | `--smooth` | `0.0` | Ease out what the cut leaves, holding creases |
| Export scale | `--scale` | `1.0` | Multiply the written coordinates; no mesh format carries a unit |

Two things the released pipeline tunes are fixed per stage rather than exposed as request knobs.
The **surface threshold** is each stage's own config value — `0.1` for 512, `0.0` for 1024 and
1536 — and **decimation** is left to the finish chain (`--triangles` and friends). The medium
gives every shape field a single shared default, so a per-request `mc_threshold` would force the
same number on all three stages and undo the released 0.1 / 0.0 / 0.0; the model reads both
internally instead, and they become request knobs only once the medium can express a per-stage or
"the model decides" default.

The fields that belong to the one-file shape models - `--latents`, `--octree-resolution`,
`--bounds`, `--mc-level` - are refused here too, since this model has no voxel grid to set and
no occupancy field to carve.

## Notes

- **One model at a time.** The cascade is one resident phase that loops through its three
  denoisers internally; chaining with another mesh model is two runs, not one pipeline. An
  auto-chained `--cascade` convenience is planned, not available.
- **bf16.** Weights load at the run's `--dtype` (bf16 by default) and the forwards run under
  bf16 autocast. An on-disk `model_index.json` naming an inference dtype is honoured.
- **Memory.** Each stage is ~6 GB bf16; all three plus the DINOv3 tower are resident together
  for the cascade - ~20 GB of weights before activations, which a 128 GB unified Strix Halo
  does not mind. BiRefNet builds itself on first use and parks back on the CPU between images.
- **The sampler is not a walk.** Each step predicts a clamped `x0`, then fully renoises toward
  the next point of a `t: 0 → 1` ladder, with CFG gated by the stage's time interval. Nothing
  about it fits the euler/unipc solvers the other models use, so the shape is sampled and cut
  inside one step of its own.
- **After the cut.** Sparse marching cubes, then hole filling on the open edges (a failure there
  warns and carries on rather than losing the shape), then optional decimation and the normal
  finish chain. The marching-cubes triangle table is vendored beside the module, so a device run
  needs no scikit-image.
- A coarse mesh is read from its bytes, not its file name: an OBJ has to open with a `v ` or
  `#` line.

## Status

The port is verified on CPU only. The attention shim, the sparse DiT and its sampler, the
voxeliser, the surface cut, the image front end, the stage configs and the new wire fields all
have weight-free tests - `tests/test_direct3dv3_*.py` - and the device work has not been done
yet. Nothing above has been measured on a Strix Halo, which is why this page has no timing
table.

Open before a first device run (all device-only — none block a CPU test or the catalog):

- the attention shim, sampler, voxeliser and surface cut have weight-free CPU parity tests but
  have not been run against the released weights on gfx1151, so timings and a golden mesh diff are
  still owed — see the runbook
- the DINOv3 conditioner and BiRefNet load from Hugging Face on first use and want a device check
- chaining VecShape into Direct3D-V3 is two commands today; the one-command `--cascade`
  convenience is still to come

The exact commands, and what to measure, are in
[the Linux/gfx1151 runbook](../../runbooks/direct3dv3-linux.md).

For every flag (views, scale, clean-up, containers), see the [CLI reference](../cli.md) and the
[HTTP API reference](../api.md).
