# Direct3D-V3 + VecShape on Linux / gfx1151

Device validation for the Direct3D-V3 port and the VecShape model that feeds it. Everything merged
so far is **CPU-verified only**: the attention shim, the sparse DiT and its sampler, the voxeliser,
the sparse marching cubes, the image front ends, VecShape's DiT/decoder/walk mapping and the
medium's new fields all pass weight-free tests, and none of it has run on a GPU. The steps below
are the device half — M1 attention parity, then a VecShape → Direct3D-V3 cascade — plus the
environment work each one needs.

Model behaviour, flags and the knobs:
[Direct3D-V3](../docs/models/direct3dv3.md) and [VecShape](../docs/models/vecshape.md).

## Placeholders

Replace these wherever they appear:

| | |
|---|---|
| `~/thenoise` | the checkout |
| `~/d3v3` | a scratch directory for the image, the coarse mesh and the outputs |
| `$HF_HUB_CACHE` | the checkpoint store; `$HOME/.cache/huggingface/hub` if unset |

Target: Linux, AMD AI MAX+ 395 / Radeon 8060S (**gfx1151**), ROCm.

## 1. Install into the ROCm venv

**Never run `uv sync`.** It replaces the ROCm `torch` build with one from PyPI and breaks the
venv. Everything goes in with `uv pip install`, and `torch` stays out of `pyproject.toml`.

```bash
cd ~/thenoise

# One-off: creates .venv and installs the ROCm torch/torchvision wheels for gfx1151
GFX_ARCH=gfx1151 ./thenoise.sh --help

# The package and its runtime deps (never uv sync)
uv pip install --python .venv/bin/python -e .

# Dev extras, for the test suite in step 5
uv pip install --python .venv/bin/python -e ".[dev]"
```

The sparse marching-cubes triangle table is vendored beside the module
(`thenoise/dit/direct3dv3/_mc_cases_classic.npz`), so nothing extra is needed for a real cut —
no scikit-image at runtime.

Confirm the venv still holds a ROCm torch and sees the GPU:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

`torch.version.hip` must be non-empty and the device name must be the 8060S. Note the reported
capability in the log — it is the number a future flash-attention build has to match. If
`torch.version.hip` is `None`, a `uv` command replaced the ROCm build: reinstall with
`GFX_ARCH=gfx1151 ./thenoise.sh --help`.

## 2. Cache the models

The cascade and VecShape take their weights from the two recipes; the conditioner towers and the
background remover come from Hugging Face directly and would otherwise download mid-run.

```bash
cd ~/thenoise
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"

# The chain's own weights
./thenoise.sh models download Direct3D-V3-1.1   # ~18.6 GB: shape_transformers_{512,1024,1536}
./thenoise.sh models download VecShape           # ~16.2 GB: dit + vae_decoder

# The conditioners and the background remover, from Hugging Face
.venv/bin/hf download facebook/dinov3-vith16plus-pretrain-lvd1689m   # Direct3D-V3's tower
.venv/bin/hf download facebook/dinov2-large                          # VecShape's tower
.venv/bin/hf download ZhengPeng7/BiRefNet                            # both, best-effort
```

BiRefNet loads its modelling code from the repo (`trust_remote_code`), so cache it before a run
that has to work offline. Check everything landed:

```bash
find "$HF_HUB_CACHE" -iname '*.safetensors' \( -ipath '*Direct3D*' -o -ipath '*VecShape*' -o -ipath '*dinov3*' -o -ipath '*dinov2*' -o -ipath '*BiRefNet*' \) -exec du -h {} +
```

Note what a recipe fetch does **not** bring: the stage `config.json` files. That is fine — the
1.1 configs are embedded in `thenoise/dit/direct3dv3/keys.py` and used when no JSON sits beside
a weight. If you want the on-disk configs too (and a `model_index.json`, which can also pin the
DINOv3 id and inference dtype), fetch the whole repo and point at one stage instead:

```bash
.venv/bin/hf download wushuang98/Direct3D-V3-1.1 --local-dir ~/models/Direct3D-V3-1.1
```

Then use `--dit ~/models/Direct3D-V3-1.1/shape_transformers_512/model.safetensors` in place of
`--recipe`; the other two stages are found in the folders beside it.

## 3. M1 — attention parity on the device

The gate for the whole port. `flash_attn_compat` stands in for the three `flash_attn` entry
points Direct3D-V3 calls, on `scaled_dot_product_attention`. The CPU gate is in the suite and is
fp64; the device check is the same math at the dtypes the run actually uses.

**3a. The CPU gate, on this machine, first:**

```bash
cd ~/thenoise && .venv/bin/python -m pytest tests/test_direct3dv3_attention.py -q
```

**3b. The same three entry points on the GPU**, bf16 and fp32, against a naive fp32 reference:

```bash
cd ~/thenoise && .venv/bin/python - <<'PY'
import itertools
import torch
from thenoise.dit.direct3dv3 import flash_attn_compat as fa

def naive(q, k, v):                                   # [L,H,C] -> [L,H,C], fp32
    q, k, v = q.float(), k.float(), v.float()
    probs = torch.softmax(torch.einsum("lhc,mhc->hlm", q, k) * q.shape[-1] ** -0.5, dim=-1)
    return torch.einsum("hlm,mhc->lhc", probs, v)

def cu(lens):
    return torch.tensor(list(itertools.accumulate([0] + lens)), dtype=torch.int32, device="cuda")

def check(name, got, ref):
    err = (got.float() - ref).abs().max().item()
    print(f"{name:20s} {str(got.dtype):15s} max|err| = {err:.3e}")

for dtype in (torch.float32, torch.bfloat16):
    torch.manual_seed(0)

    # 1. uniform windows: [B, N, 3, H, C] — one window per batch row
    qkv = torch.randn(4, 32, 3, 16, 96, dtype=dtype, device="cuda")
    got = fa.flash_attn_qkvpacked_func(qkv)
    ref = torch.stack([naive(qkv[b, :, 0], qkv[b, :, 1], qkv[b, :, 2]) for b in range(4)])
    check("uniform windows", got, ref)

    # 2. ragged windows: [total, 3, H, C], segments packed by cu_seqlens
    lens = [32] * 24 + [13, 7, 1]
    qkv = torch.randn(sum(lens), 3, 16, 96, dtype=dtype, device="cuda")
    got = fa.flash_attn_varlen_qkvpacked_func(qkv, cu(lens), max(lens))
    ref = torch.cat([naive(qkv[s:s + n, 0], qkv[s:s + n, 1], qkv[s:s + n, 2])
                     for s, n in zip(itertools.accumulate([0] + lens), lens)])
    check("ragged windows", got, ref)

    # 3. cross-attention: segment i of q against segment i of kv
    qlens, klens = [512, 256, 33], [1024, 1024, 1024]
    q = torch.randn(sum(qlens), 16, 96, dtype=dtype, device="cuda")
    kv = torch.randn(sum(klens), 2, 16, 96, dtype=dtype, device="cuda")
    got = fa.flash_attn_varlen_kvpacked_func(q, kv, cu(qlens), cu(klens), max(qlens), max(klens))
    ref = torch.cat([naive(q[s:s + n], kv[ks:ks + m, 0], kv[ks:ks + m, 1])
                     for (s, n), (ks, m) in zip(zip(itertools.accumulate([0] + qlens), qlens),
                                                zip(itertools.accumulate([0] + klens), klens))])
    check("cross attention", got, ref)
PY
```

fp32 should land around `1e-5`. bf16 sits at the dtype's own resolution — low `1e-3` at these
magnitudes is expected. A `nan`, an error that grows with the number of windows, or anything
above `1e-2` in bf16 is a failure: stop and note which of the three paths it came from.

**3c. Timing, at a shape one stage really produces.** `window_size` is 32 / 64 / 96 by stage and
head_dim is 96 over 16 heads:

```bash
cd ~/thenoise && .venv/bin/python - <<'PY'
import time, torch
from thenoise.dit.direct3dv3 import flash_attn_compat as fa

for windows, size in ((1024, 64), (4096, 64), (1024, 96)):
    qkv = torch.randn(windows, size, 3, 16, 96, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        fa.flash_attn_qkvpacked_func(qkv)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(10):
        fa.flash_attn_qkvpacked_func(qkv)
    torch.cuda.synchronize()
    print(f"{windows} windows of {size}: {(time.perf_counter() - t0) / 10 * 1e3:.2f} ms")
PY
```

Record the numbers even if they look fine: the fallback lever (AMD's Triton flash-attention
behind the same shim) is judged against them. `THENOISE_D3V3_ATTN` is a forward hook for that
lever: today `scaled_dot_product_attention` is the only implementation, so the shim only accepts
`sdpa` and importing it with any other value raises — there is no silently-ignored backend to be
fooled by. Leave it unset for these runs.

**Gate:** 3a green, 3b within tolerance, 3c not so slow that a cascade is pointless. If SDPA is
unusably slow or the padded ragged path runs out of memory, that is the trigger for the
flash-attention lever rather than a reason to patch the shim quietly.

## 4. One generation, end to end

**4a. Pre-flight — is the adapter reachable?** The runtime picks a model by matching the
checkpoint against the catalog. `Direct3DV3ShapeModel` is registered in `MODEL_CATALOG`; confirm:

```bash
cd ~/thenoise && .venv/bin/python -c "from thenoise.models import MODEL_CATALOG; print([c.name for c in MODEL_CATALOG])"
```

`direct3dv3` must appear. If it does not, the checkout predates the registration — add it to the
list, otherwise every run below dies with `could not determine model type from ...`.

**4b. A coarse mesh to feed it — VecShape's first device run.** VecShape ships here, so make the
aligned coarse mesh with the model the cascade was designed for, from the *same* picture. This is
also VecShape's own first run on the device (it is CPU-verified only, like Direct3D-V3): it fetches
the DiT and shape-VAE decoder, loads DINOv2 (`facebook/dinov2-large`) and the best-effort BiRefNet
cutout, walks 4096 tokens and cuts a 512 surface. Keep it coarse:

```bash
mkdir -p ~/d3v3
cd ~/thenoise
./thenoise.sh mesh \
  --recipe VecShape \
  --image ~/d3v3/chair.png --triangles 0.05 \
  --out ~/d3v3/chair_coarse.glb
```

Watch for: the DINOv2 `last_hidden_state` width feeding the DiT's `context_width` (1024), the
strict state-dict load of `dit/model.safetensors` and `vae_decoder/model.safetensors`, and a closed
outward-wound surface at the cut. Any aligned mesh works as a stand-in if you want to exercise the
cascade alone — a Hunyuan3D mesh from the same picture (`--recipe Hunyuan3D-2.1-Shape ...`) or a
mesh you already have.

The coarse-mesh reader reads what TheNoise's own writer produces (one mesh, one primitive,
non-interleaved accessors) plus ordinary OBJ. A Blender or upstream export may not parse; if it
must be used, round-trip it through TheNoise first. The reader also sniffs bytes rather than file
names, so an OBJ has to start with a `v ` or a `#` line.

**4c. The cascade, one stage, then up:**

```bash
cd ~/thenoise
./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image ~/d3v3/chair.png --coarse-mesh ~/d3v3/chair_coarse.glb \
  --resolution 512 --out ~/d3v3/chair_512.glb
```

What should appear in the log, in this order:

```
Loading Direct3D-V3 stages [512, 1024, 1536] (torch.bfloat16)
Loading its DINOv3 conditioner (facebook/dinov3-vith16plus-pretrain-lvd1689m)
Direct3D-V3 ready on cuda:0 (bfloat16)
```

then BiRefNet loads on the first image, the DINOv3 forward runs per stage, and progress reports
per sampling step of each stage. The first run also pays the Triton/HIP JIT warmup, so time the
second one.

Then the full ladder, with wall time and peak RSS:

```bash
cd ~/thenoise
/usr/bin/time -v ./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image ~/d3v3/chair.png --coarse-mesh ~/d3v3/chair_coarse.glb \
  --resolution 1024 --out ~/d3v3/chair_1024.glb 2>&1 | tee ~/d3v3/run_1024.log

/usr/bin/time -v ./thenoise.sh mesh \
  --recipe Direct3D-V3-1.1 \
  --image ~/d3v3/chair.png --coarse-mesh ~/d3v3/chair_coarse.glb \
  --resolution 1536 --out ~/d3v3/chair_1536.glb 2>&1 | tee ~/d3v3/run_1536.log
```

`mc_threshold` deliberately needs nothing: unset, each stage keeps its own value (0.1 at 512,
0.0 at 1024 and 1536) and the decimation is left to the finish chain. `--triangles 0.05` on the
way out is the preview mesh; leave it off to judge the raw cut.

If **1536** is the problem it usually is, the knob is `--max-tokens`: the ceiling on sparse
tokens per stage, and the number the run claims on the device. Lower it and a busy shape is
scaled down to fit. Record what the default `180000` cost and what the largest workable value
is — that decides the Strix default.

Eyes on the shape at each resolution: is it the object in the picture, is the surface closed,
did the hole filler warn? A warning like `Hole filling failed: ...` is a warn-and-skip, not a
lost run, but it belongs in the notes.

**4d. Over HTTP,** the capabilities and the field list have to say what the model does before the
UI or a client can drive it:

```bash
./thenoise.sh serve --recipe Direct3D-V3-1.1 --host 127.0.0.1 --port 8000 &
curl -fsS http://127.0.0.1:8000/health | .venv/bin/python -m json.tool
```

Expect `capabilities.mesh` to answer `i2d: true` and `coarse: true` — that is what makes the web
UI's mesh tab show its **Coarse mesh** slot — and `mesh_fields` to list `scale`, `resolution`
(`512`/`1024`/`1536`) and `max_tokens`. Then post both files base64, by hand or through the tab:

```bash
curl -fS http://127.0.0.1:8000/mesh -H 'content-type: application/json' \
  -d "{\"image\": \"$(base64 -w0 ~/d3v3/chair.png)\",
       \"coarse_mesh\": \"$(base64 -w0 ~/d3v3/chair_coarse.glb)\",
       \"resolution\": 512}" \
  -o ~/d3v3/chair_http.glb
```

The refusal path is worth one check too: send only the image and expect
`direct3dv3 refines a coarse mesh: chain VecShape to generate one, or send an aligned mesh as
coarse_mesh`.

## 5. The test suite

Everything is weight-free and must stay that way:

```bash
cd ~/thenoise && .venv/bin/python -m pytest tests/ -q
```

The Direct3D-V3 files specifically:

```bash
cd ~/thenoise && .venv/bin/python -m pytest tests/ -q -k direct3dv3
```

If `conftest.py` itself blows up importing `comfy_kitchen`, the venv lost its ROCm install —
that is step 1, not the port.

## 6. What to write back

Fill these into the plan's progress log (`direct3dv3-integration-plan.md`, section 8), and correct
the model doc where it hedged:

- **M1**: the three parity errors at fp32 and bf16, and the `windows × window_size` timings.
- **Load**: whether each recipe resolved its weights (all three Direct3D-V3 stages; VecShape's DiT
  and `shape_vae` decoder), and whether the conditioner towers (DINOv3, DINOv2) and BiRefNet loaded
  from cache.
- **Per resolution**: wall time (second run), peak RSS, the `--max-tokens` the run needed, and
  whether the exported `.glb` opens.
- **VecShape itself**: the DINOv2 `last_hidden_state` width against the DiT's `context_width`
  (1024), a clean strict state-dict load of both files, a closed outward surface, and its own wall
  time and peak RSS — this is its first device run.
- **The chain**: whether VecShape's coarse mesh refines cleanly through Direct3D-V3, since that
  answers whether alignment — not just resolution — is what makes or breaks a refinement.
- Anything that needed a workaround: the coarse-mesh reader refusing an export, or a stage config
  that did not resolve. The catalog entries, the vendored marching-cubes table and the removed
  `--mc-threshold` / `--target-faces` flags are settled in this checkout — a failure there is a
  regression, not a known gap.

## Known gaps, as far as the code goes today

1. **Everything here is CPU-verified only.** The parity, sampler, voxeliser, surface-cut,
   VecShape DiT/decoder/walk-mapping and medium tests pass without weights, but no part has run
   against the released weights on gfx1151 — the numbers above are exactly what is owed. For
   VecShape the first device run is also where DINOv2 `facebook/dinov2-large` loads, its
   `last_hidden_state` width meets the DiT's `context_width`, and both `.safetensors` state dicts
   load strictly; expect small bf16 drift from upstream, not bit-exact agreement.
2. The UI's coarse-mesh slot (`coarse_mesh`) and the `coarse` capability it keys off, and the
   `coarse_mesh` HTTP field, are new and unexercised against a loaded cascade — check 4d rather
   than trusting them.
3. `mc_threshold` and decimation are fixed per stage (0.1 / 0.0 / 0.0, then the finish chain),
   not per-request knobs, so the default path matches the released pipeline exactly. They become
   request knobs only if the medium gains a per-stage default.
4. The `--cascade` convenience that would chain VecShape into Direct3D-V3 in one command is
   planned, not built; today it is the two commands above.
