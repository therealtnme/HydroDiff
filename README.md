[☕ Support HydroDiff's development](https://buymeacoffee.com/tnme)

# HydroDiff

HydroDiff is an experimental image diffusion model built on top of the Hugging Face Transformers architecture.

The project explores compute-efficient image generation through a **predicted noise mask**, a **predicted update mask** that removes tokens from the computation, and a **mixture-of-experts denoiser**.

HydroDiff is designed to remain compatible with the Transformers ecosystem (`PreTrainedModel`, `save_pretrained`, `from_pretrained`) while adding dynamic computation to the sampler.

## Text and image to image and video

From the outside HydroDiff works like other generative pipelines:

```python
from hydrodiff.pipeline_hydrodiff import HydroDiffPipeline, export_to_gif

pipe = HydroDiffPipeline.from_pretrained("runs/coco_ft/pipeline")
image = pipe("a red double decker bus on a city street").images[0]           # text -> image
image = pipe("the same street in winter", image=photo, strength=0.6).images[0] # text + image -> image
frames = pipe("waves rolling onto a beach", num_frames=16).frames[0]          # text -> video (video models)
frames = pipe("the dog starts to run", image=photo, num_frames=16).frames[0]  # text + image -> video
export_to_gif(frames, "video.gif")

shots = [
    {"prompt": "wide shot, a train crosses a snowy valley", "num_frames": 16, "transition": "cut"},
    {"prompt": "close-up of the conductor, same winter-film palette", "num_frames": 16, "transition": "cut"},
]
frames = pipe.generate_storyboard(shots, style_prompt="muted 35mm film palette", num_inference_steps=16).frames[0]
# For long output, stream each bounded shot instead of retaining all frames:
for i, chunk in enumerate(pipe.iter_storyboard(shots, num_inference_steps=16)):
    export_to_gif(chunk.frames[0], f"shot_{i}.gif")
```

`height` and `width` take any size (rounded to the nearest multiple of one patch), `negative_prompt`, `guidance_scale`,
`num_inference_steps`, `num_images_per_prompt` and `generator` work as usual, and every sampler option of
`generate` (`reuse`, `adaptive`, `solver`, `min_token_steps`, ...) can be passed through.
`generate_storyboard` accepts prompt-per-shot sequences with explicit hard cuts or last-frame-conditioned continuation;
`style_prompt` adds shared style text to each shot prompt.
`iter_storyboard` yields one shot at a time to bound generation memory. This composes clips with current capabilities; it
does not guarantee identity/style consistency across shots, and last-frame-only continuation can stagnate. The model has
no audio generation path yet.

What a model can do is fixed by what it was built and trained for, `config.modalities`:

| `modalities` | Text -> image | Text + image -> image | Text -> video | Text + image -> video |
| ------------ | :-----------: | :-------------------: | :-----------: | :-------------------: |
| `["image"]` | yes | yes (`strength`) | refused | refused |
| `["video"]` | refused | refused | yes | yes (first frame) |
| `["image", "video"]` | yes | yes | yes | yes |

Inside, nothing changes from the image model: every token still has its own noise level, the noise mask finishes sure
tokens early, the update mask removes finished tokens from the computation, and self-conditioning and interval guidance
are on. The additions reuse those parts:

* **Text** comes from a frozen CLIP text encoder. Its pooled embedding joins the per-token modulation, and its tokens
  are extra keys and values of every attention layer. Queries stay image tokens only, so the update mask still removes
  the whole cost of a finished token. Training swaps 10% of the prompts for a learned null prompt, which is the
  reference of classifier-free guidance (no extra text-encoder pass for the empty prompt).
* **Any size, no crop (dynamic resolution).** Rotary positions follow the actual grid of each image, so one model
  trains and samples at many sizes and aspect ratios. Training batches images of the same size together instead of
  cropping or padding. With `time_shift_base_tokens` the noise schedule follows the size too: the shift grows with the
  square root of the token count (SD3 / Flux), because at equal noise a larger image keeps more of its signal.
* **Video** is a stack of frames with a third rotary axis for time (`modalities` containing `"video"`); an image is a
  one-frame video.
* **Image conditioning needs no new parameters.** HydroDiff already treats tokens at noise level 0 as clean context that
  is computed once, cached and never trained on. Image-to-video gives the first frame at `t = 0` (trained on
  `image_cond_prob` of the clips); image-to-image starts every token at noise level `strength` and runs only that part
  of the trajectory.
* **Pixels or latents.** Models work on pixel patches by default (`patch_size=32` for photos, with the JiT bottleneck
  `patch_embed_dim=128`); a checkpoint with a `vae/` folder and `vae_scale_factor > 1` works on its latents instead.

### Training on a streamed caption dataset

```bash
python test/train_stream.py --out runs/coco --text-encoder models/clip-vit-base-patch32-text --max-bytes 0.9e9 --save-pipeline
# fine-tune on the photos after those (each photo is still trained once), for a wall-clock budget
python test/train_stream.py --out runs/coco_ft --init runs/coco/state.pt --text-encoder models/clip-vit-base-patch32-text     --minutes 180 --lr 6e-4 --muon-lr 6e-3 --set time_shift_base_tokens=300 --save-pipeline
python test/evaluate_text.py --pipeline runs/coco_ft/pipeline --clip models/clip-vit-base-patch32 --n 32 --grid grid.png
```

`train_stream.py` makes one pass (one epoch) over a Hugging Face parquet dataset streamed straight from the Hub. It
reads one row group at a time with range requests, fetches only the image and caption columns, writes nothing to disk,
and counts every byte it streams; it stops at `--minutes`, `--limit-images`, or before the row group that would pass
`--max-bytes`. `--init` fine-tunes a finished run on the rows after the ones it read; give it a lower learning rate (0.3x
of the peak measured best; the full rate undid the first run's decay). Images keep their full
frame (each side is scaled to the nearest multiple of 32 pixels). `evaluate_text.py` judges prompt following with a
separate CLIP model: the CLIP score, and how often an image's own prompt ranks first (top-1) or in the top 5 of all
prompts, against real photos and a flat mean-colour image as references. Its test photos are streamed into memory too.

### What one epoch under 1 GB of streamed data gives

One pass over 4,950 COCO photos (796 MB downloaded, 32 more held out), `hydrodiff-s` (5.2M parameters) with the
defaults of `train_stream.py`, 67 minutes elapsed. Prompt following on
32 COCO test captions ([`test/RESEARCH.md`](test/RESEARCH.md), section 14):

| | CLIP score | Prompt ranked first among 32 | s / image (16 steps) |
| --- | --- | --- | --- |
| real photos | 30.01 | 0.875 | - |
| flat image of each photo's mean colour | 19.23 | 0.031 | - |
| this model, default sampler | 17.06 | 0.031 (chance) | 2.3 |
| this model, `guidance_scale=1` | 17.66 | 0.031 (chance) | 1.3 |

**The model does not yet make useful images.** It denoises well (noised held-out photos come back coherent up to
noise level 0.9), and the prompt sets the colours and coarse light/dark layout ("a snowy mountain" is blue-grey, "a
pizza" orange-brown, the bus prompt darker above and blue below), but generated images have no objects and the 32x32
patches do not join up. Generation from pure noise needs far more training than 2,505 steps on 4,950 images: the
CIFAR-10 results below used 768,000 image presentations for a 32x32 class-conditional model.

![Prompts (left to right, top to bottom): a red double decker bus driving down a city street, a plate of food with broccoli and rice, a giraffe standing in a grassy field, a white bathroom with a toilet and a sink, a sandy beach under a clear blue sky, a snowy mountain with skiers, a green field with cows grazing, a pizza on a wooden table](test/figures/coco_samples.png)

What was measured to get here (each kept only if it paid for itself, section 14):

| Change | Effect | Status |
| --- | --- | --- |
| Pixel space instead of the TAESD latent autoencoder | the autoencoder alone took 2.2-2.9 s to encode and 2.9 s to decode a photo in the measured run, more than a training step | pixels, `patch_size=32` |
| JiT bottleneck patch embedding (`patch_embed_dim=128`) | 14% lower validation loss, 6% fewer parameters, same speed | default |
| Batch 2 instead of 8 | 11% lower validation loss from the same images; better and faster than a twice-as-large model | default |
| `time_shift=3` + `terminal_prob=0.1` (new) | 25% lower clean-image error at noise level 0.9-0.95, where layout is made; CLIP 17.1 against 15.6 | default |
| fp16 weights on disk | half the storage (134 MB for the whole pipeline), images differ by 0.12 of an 8-bit level | default for saved pipelines |
| Row-group streaming with range requests | about 2 GB peak memory instead of 3.2 GB and growing, and an exact count of downloaded bytes | default |
| `hydrodiff-b`, bf16, multithreaded | 1.75x slower for 6%; 14x slower; no faster than lower thread counts | dropped |

### Fine-tuned on 13,091 more streamed photos

Three more hours on the next 13,091 COCO photos (2.46 GB streamed, nothing stored; 18,041 different photos in all, each
trained once), with dynamic resolution on ([`test/RESEARCH.md`](test/RESEARCH.md), section 15):

| | Validation loss | Clean-image error at t = 0.9 | CLIP score | Prompt ranked first |
| --- | --- | --- | --- | --- |
| first run, 4,950 photos | 0.904 | 0.434 | 17.06 | 0.031 |
| **fine-tuned, + 13,091 photos** | **0.638** | **0.364** | **18.31** | 0.031 (chance) |

Every measure kept improving to the end of the run, so more photos are still the best lever. The prompt now sets the
colour scheme clearly and the patches look like photo texture, but there are still no objects: the model is better,
not yet useful.

![Fine-tuned model, same prompts and seed as above](test/figures/coco_ft_samples.png)

| Tried for the fine-tune | Effect at equal time | Status |
| --- | --- | --- |
| 0.3x learning rate, EMA continued | the full rate left the model worse than it started; 0.3x beat 0.1x and 1x | default for `--init` runs |
| Dynamic resolution (`time_shift_base_tokens=300`) | free; level on CLIP at 320x256 and 1024x768 (model too weak to tell) | default for new models |
| Masked training (50% of tokens, MaskDiT) | only 1.23x faster per photo, worse on every measure | dropped |
| Batch 4 / 8 | 1.1x / 1.34x faster per photo, no better; worse at high noise | batch 2 kept |
| REPA alignment to CLIP vision | about 4x the cost of a training step in the measured run | not run |

## Results

Every idea was measured on CIFAR-10 (32x32, class-conditional) with the 3M-parameter `hydrodiff-s`, trained for 4,000 and 12,000 steps. Quality is FID against 10,000 training images; compute is the number of token evaluations relative to a dense sampler with the same steps. All tables are in [`test/RESEARCH.md`](test/RESEARCH.md).

| Idea | What was measured | Status |
| ---- | ----------------- | ------ |
| Non-binary noise mask (per-token noise level) | The uncertainty head finds unpredictable detail (Spearman 0.53-0.67 against high-frequency energy). It is level with or slightly better than the dense sampler for 11% less compute at 16 steps and 16% less at 32 steps (final model: 0.5 FID better on both seeds at 16 steps). On briefly trained models it was up to 2.3 FID better. It needs mixed-level training and enough steps per token. | Default |
| Binary update mask (only active tokens are computed) | Finished tokens are skipped exactly; the key/value cache costs no measurable quality. With `reuse`, 32-step sampling uses 29-36% less compute at the same quality with DPM-Solver (39-43% less wall-clock time); with Euler on longer-trained models it costs 0.5-2 FID. Choosing the skipped tokens at random works about as well as choosing the surest. | Default (finished tokens); `reuse` is an option |
| Mixture-of-experts denoiser | No accuracy or speed gain at equal active compute at this scale; per-token routing makes single-image latency 57% worse. | Option, off by default |
| Per-token fresh noise (`churn`) | No gain; worse when strong. | Dropped (default `0`) |
| `hetero_start` (new) | Starts mixed-level training at the sampler's warmup; removes most of what mixed-level training costs the plain sampler. | Default |
| Share of mixed images (`hetero_prob`) | 0.25 beat 0.5 by 0.6-1.4 FID in every sampler setting at 12,000 steps. | Default `0.25` |
| Classifier-free guidance on noise levels 0.2-0.85 | Scale 3 on that interval is about 8 FID better than no guidance (32.16 / 32.00 against 41.45 / 40.04) and 1 FID better than the best scale on all levels. CFG-Zero\*, leaving a block out of the unconditional pass (MOSS-Image) and autoguidance did not help. Costs a second model pass. | Default |
| Self-conditioning | The model gets its previous clean-image estimate as an input: 30.36 / 30.48 against 31.86 / 31.50 with the default guidance at 12,000 steps (level at 24,000 steps), free at sampling time. Contrastive flow matching (4 FID worse), a dispersive loss (15 FID worse), v-prediction and high-noise training (from MOSS-Image) did not help. Training twice as long gave 27.45 / 27.20, four times as long 25.23 / 25.14; a longer EMA did not help. | Default in every preset |
| `min_token_steps` (new) | No token may take fewer steps than this (16 with Euler, 10 with DPM-Solver; `reuse` always keeps 16 evaluations); prevents the quality loss of fast tokens on too coarse a time grid. | Default |

### Compare speed and quality

Use matched seeds and the same checkpoint, sample count, data, and FID reference. At least three seeds are a useful first check; keep the result log and compare the frontier, not one hand-picked run:

```bash
python test/sampler_study.py --ckpt runs/final/ema --n 2000 --workers 1 --results runs/pareto.jsonl \
  "dense: steps=16 adaptive=false seed=0" "dense: steps=16 adaptive=false seed=1" "dense: steps=16 adaptive=false seed=2" \
  "adaptive: steps=16 adaptive=true seed=0" "adaptive: steps=16 adaptive=true seed=1" "adaptive: steps=16 adaptive=true seed=2"
python test/pareto.py runs/pareto.jsonl
```

FID is the quality proxy here; lower FID and lower milliseconds per image are better. A frontier point is kept when neither metric can improve without worsening the other. FID is noisy at small sample counts, so this is screening, not proof of a gain. Text/video work also needs prompt correctness, human review, and temporal metrics; FID alone is not enough.

### Final model

`hydrodiff-s` with the default configuration, trained for 12,000 steps (DPM-Solver; FID with 2,000 samples on two sampling seeds; speed measured alone, batches of 250):

| Sampler (DPM-Solver) | FID | Compute | ms / image |
| -------------------- | --- | ------- | ---------- |
| dense, 16 steps | 40.34 / 39.45 | 1.00 | 54 |
| **noise mask, 16 steps (default `generate()`)** | **39.87 / 38.91** | **0.89** | **47** |
| dense, 12 steps | 39.96 | 1.00 | 39 |
| dense, 32 steps | 41.61 | 1.00 | - |
| noise mask + `reuse=0.25`, 32 steps | 39.96 | 0.71 | - |

These numbers are without guidance. With the default guidance (scale 3 on noise levels 0.2-0.85) the same sampler gives **32.16 / 32.00** on the earlier final model (dense: 31.68), about 8 FID better, for about 2.4 times the time per image; `guidance_scale=1` turns it off (see [`test/RESEARCH.md`](test/RESEARCH.md), section 12).

![The same starting noise without guidance (left) and with the default guidance (right)](test/figures/guidance.png)

### Image quality

What raised image quality, step by step (`hydrodiff-s`, 16 DPM-Solver steps with the noise mask, FID with 2,000
samples on two seeds; [`test/RESEARCH.md`](test/RESEARCH.md), sections 12-13):

| Model and sampler | FID |
| ----------------- | --- |
| 12,000 steps, no guidance | 39.87 / 38.91 |
| + guidance 3 on noise levels 0.2-0.85 | 31.86 / 31.50 |
| + self-conditioning | 30.36 / 30.48 |
| 24,000 steps, guidance (with or without self-conditioning) | 27.45 / 27.20 |
| 48,000 steps, guidance | **25.23 / 25.14** |

![100 samples from the 24,000-step model with the default sampler, one class per column](test/figures/samples_24k.png)

The default sampler is 0.5 FID better than the dense sampler on both seeds and 13% faster. With Euler at 32 steps the noise mask gives 40.69 / 39.53 against 41.04 / 39.94 for 84% of the compute. An earlier final model (`hetero_prob=0.5`) was also checked with 5,000 samples: noise mask 33.52 against dense 33.43 (Euler, 32 steps, 84% of the compute).

![100 samples from the earlier final model, one class per column](test/figures/samples.png)

Two limits matter for the speed claims:

* On this bench every sampler reaches its best quality at 12-16 steps. The masks save compute at a given step count; they do not beat simply using a good solver with few steps (dense DPM-Solver with 12 steps is as good and as fast as the default sampler). They pay off where many steps are needed - larger images, harder data - which this small-image bench cannot reach.
* The savings are real wall-clock savings when images are generated in batches (the compute per step is large). For a single 32x32 image, each step is dominated by fixed costs, and the masks do not reduce latency.

## Features

### Rectified-flow diffusion transformer

HydroDiff is a diffusion transformer that works directly on pixel patches:

* Rectified flow: `x_t = (1 - t) x_0 + t * noise`, trained on the velocity `noise - x_0`
* Logit-normal noise-level sampling
* Clean-patch prediction (`prediction_type="x"`), as recommended for pixel-space transformers
* Per-token adaLN-single modulation (one shared projection, a learned offset table per block)
* Axial 2D rotary positional embeddings (RoPE) and QK-norm
* Gated (SwiGLU) MLPs
* Class conditioning with classifier-free guidance
* Muon optimizer for the hidden weight matrices

### Per-token noise levels

Every patch token carries its **own** noise level `t` in `[0, 1]`.

The model is conditioned on each token's noise level through per-token modulation. During training, a quarter of the images (`hetero_prob=0.25`) get tokens at different noise levels: from progress `hetero_start` on, each token gets a speed `r` between `1` and `max_rate`, so its progress is `q + (r - 1) * (q - hetero_start)`, where `q` is the progress of the image.

These are exactly the states that the adaptive sampler produces, so there is no gap between training and sampling. `hetero_start=0.25` matches the sampler's warmup: the tokens only separate once the image has some structure. This removes most of the accuracy that mixed-level training otherwise costs the plain sampler at high noise.

Tokens that are already clean (`t = 0`) are context, not targets: they take no part in the loss.

### Non-binary noise mask

At every sampling step the model **first predicts the noise mask**: the next noise level of every token. Each value is between `0` and `1`; values are not restricted to `0` or `1`.

The noise mask comes from an uncertainty head: a single linear layer that predicts the log mean squared error of each token's clean-patch estimate. It is trained with an exponential likelihood, so its output converges to the log of the expected error. The head reads detached features, so it does not change the denoiser.

The predicted uncertainty sets the speed of each token:

```text
uncertainty rank (0 = surest, 1 = least sure)
        │
        ▼
speed = max_rate ** (1 - rank)
        │
        ├── sure tokens (flat sky, smooth surfaces)
        │     move up to max_rate times faster and finish early
        │
        └── unsure tokens (fire, grain, dust, leaves, cracks)
              keep their noise longer, get every step,
              and are finished last against an already clean context
```

Unpredictable texture is therefore generated **after** the structure around it is known, which is the accuracy argument of the noise mask.

The uncertainty head does find that texture: its predicted error ranks against the high-frequency energy of the clean patch with a Spearman correlation of 0.57-0.67 at `t = 0.3` and 0.53-0.57 at `t = 0.6`, before the detail is visible. In generated images, sky and flat backgrounds finish first and objects and texture finish last:

![Generated images (top) and the step at which each token finished (bottom: dark = first, bright = last)](test/figures/noise_mask.png)

The `churn` option is the second reading of "how much noise is applied where": it replaces a share of each token's noise with fresh noise in every step, scaled by the same uncertainty rank. It was measured and gives no gain (worse when strong), so it defaults to `0`.

### Binary update mask

After the noise mask, the model **predicts the update mask**: which tokens need to be computed in this step. Each value is `0` or `1`.

* A token that has reached `t = 0` leaves the update mask for good. Skipping it is exact, and the cached keys and values cost no measurable quality.
* With `reuse > 0`, a share of the surest moving tokens also skips the network in a step and moves with its estimate from the step before (never two steps in a row, never on its last step). `reuse=0.5` takes a third of the compute out of 32-step sampling at equal quality. `reuse_by="random"` picks the skipped tokens at random instead; at `reuse=0.5` that works as well, so most of the gain comes from skipping, not from which tokens skip.

The update mask is **not** applied by running the denoiser on every token and restoring the masked tokens afterwards. HydroDiff gathers only the tokens in the update mask and runs the transformer on those tokens only:

At inference, `HydroDiffTokenCache` also reuses the unchanged prompt embedding, per-layer prompt keys/values, and rotary
angles across denoising steps. A changed prompt or dtype invalidates prompt caches. Exact-output, prompt-invalidation,
and CFG reuse tests pass; end-to-end latency gain is not yet measured ([details](test/RESEARCH.md)).
Use `generate(cache_conditioning=False)` or `--gen cache_conditioning=false` as an exact-output benchmark control.

```text
All tokens
     │
     ▼
Update mask
     │
     ├── Masked tokens ──► not computed; their keys and values
     │                     come from a cache (attention context only)
     │
     └── Active tokens ──► gathered, run through every block,
                           scattered back
```

The attention queries come only from the active tokens; the keys and values come from the active tokens plus the cache. Every block, MLP and expert therefore processes fewer values.

### Mixture-of-experts denoiser

The MLPs can be fine-grained mixtures of experts with one always-on shared expert. Three routing modes are available:

| `moe_routing` | Who chooses the expert                                                     |
| ------------- | -------------------------------------------------------------------------- |
| `token`       | Every token, by sigmoid top-k affinity (auxiliary-loss-free balancing bias) |
| `image`       | The whole image, from the mean of its tokens, for one layer and one step   |
| `time`        | No router: each token goes to the expert of its own noise level           |

Because the update mask removes tokens before the blocks run, the experts only process the tokens that are active in the step.

At the scale tested (3M active parameters), the experts gave no measurable gain in accuracy or speed at equal active compute, and per-token routing makes single-image latency 57% worse. Dense MLPs (`num_experts=0`) are therefore the default; `time` routing (no router, no balancing, no latency cost) is the mode to try first at a larger scale.

### Samplers

`generate` supports:

* `solver="dpm2m"` (default): DPM-Solver++(2M), run **per token** so that every token uses its own step sizes
* `solver="euler"`: first-order step on the clean-patch estimate (DDIM form)
* `steps` (default `16`)
* `guidance_scale`, `guidance_interval` (default: the configuration's scale 3 on noise levels 0.2-0.85): classifier-free guidance
* `guidance_schedule="linear"`, `cfg_zero`, `uncond_skip_layers`, `guide_model` (autoguidance): other guidance forms
* `adaptive`, `max_rate`, `warmup`, `min_token_steps`: the noise mask
* `reuse`, `reuse_by`, `skip_finished`, `refresh_finished`: the update mask
* `churn`: per-token fresh noise (Euler only)

DPM-Solver is the default because, on trained models, it is as good with 12-16 steps as Euler with 32, and it tolerates the coarser time grid of a fast token. On very briefly trained models Euler did better. `reuse` is meant for runs of about 24 steps or more; below that the `reuse` floor turns it off.

## Architecture

```text
              noisy patch tokens, one noise level per token
                               │
                               ▼
                   ┌───────────────────────┐
  noise mask ────► │      update mask      │ ──► masked tokens: key/value cache
                   └───────────┬───────────┘
                               │ active tokens only
                               ▼
                   ┌───────────────────────┐
                   │  HydroDiff blocks     │
                   │                       │
                   │  per-token adaLN      │
                   │  attention (2D RoPE)  │
                   │  MLP or experts       │
                   └───────────┬───────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       clean-patch estimate            uncertainty head
               │                               │
               ▼                               ▼
      per-token solver step         next noise mask and update mask
```

## Hugging Face Transformers Integration

HydroDiff implements Transformers-compatible model classes:

```python
HydroDiffPreTrainedModel
HydroDiffModel
HydroDiffForImageGeneration
```

HydroDiff also provides:

```python
register_hydrodiff_auto_classes()
```

This registers the model with `AutoConfig` and `AutoModel` so HydroDiff checkpoints using:

```text
model_type = "hydrodiff"
```

can be loaded through the standard Auto API.

## Model Outputs

### `HydroDiffOutput` (training)

| Field              | Description                                         |
| ------------------ | --------------------------------------------------- |
| `loss`             | Denoising loss plus the weighted uncertainty loss   |
| `denoise_loss`     | Velocity loss over the tokens that are not clean    |
| `uncertainty_loss` | Likelihood loss of the uncertainty head             |
| `prediction`       | Clean-patch (or velocity) prediction of every token |
| `timesteps`        | Per-token noise levels that were used               |

### `HydroDiffGenerationOutput` (sampling)

| Field          | Description                                                                 |
| -------------- | --------------------------------------------------------------------------- |
| `images`       | Generated images in `[-1, 1]`                                               |
| `compute`      | Token evaluations divided by `steps * tokens` (what a dense sampler spends) |
| `noise_masks`  | Noise level of every token after every step (`return_masks=True`)           |
| `update_masks` | Binary mask of the tokens computed in every step (`return_masks=True`)      |

## Training

`test/train.py` defaults to one complete shuffled epoch (including the final partial batch). Training stops at an epoch
boundary unless the user explicitly chooses `--steps` or `--minutes`; these options are mutually exclusive. The streamed
trainer also defaults to one dataset pass and has no time, image-count, or byte cap unless a cap is explicitly supplied.
Training and evaluation commands select CUDA, MPS, XPU, or CPU with `--device auto|cpu|cuda|mps|xpu` (`auto` prefers
CUDA, then MPS, XPU, CPU). Datasets stay in host memory and only active batches move to the accelerator. They cap CPU
threads and supported PyTorch accelerator allocations at half the resources available to the process.
`train_stream.py` also limits its image buffer to half of detected free host memory, with image count as a second cap.
These resource-sharing safeguards do not end or shorten training. `sampler_study.py` starts one worker by default and
divides the cap across workers if increased. The accelerator path uses standard PyTorch device APIs; actual speed and
support still depend on installed PyTorch/backend versions.
Training checkpoints save and restore both CPU and selected-accelerator RNG state for same-backend resume; older
CPU-only checkpoints still load. Cross-backend resume restores CPU RNG only.
Training can opt into Laplace log-SNR sampling with `--set timestep_distribution=laplace timestep_laplace_scale=0.5`;
the default logit-normal schedule is unchanged pending a matched HydroDiff quality comparison.
TREAD-like training compute can be tested with `--set train_route_ratio=0.5 train_route_start=3 train_route_end=4`
on the six-layer preset. It is disabled by default, trains normally through all data, and has only a tiny speed check so
far; quality on a useful image task is unknown. Routes cannot cross the feature midpoint or use `long_skips`.
Set `HYDRODIFF_RESOURCE_FRACTION` below `0.5` for a smaller budget. PyTorch's accelerator limit applies to its caching
allocator; it is not a complete operating-system memory limit. Python callers can apply the policy before model load:
`from hydrodiff.resources import configure_torch_resources; configure_torch_resources(torch)`.

## Research sources

HydroDiff measurements and negative results are in [test/RESEARCH.md](test/RESEARCH.md); external results below are
reported by their authors and are not HydroDiff results. [RAD](https://arxiv.org/abs/2611.38485) feeds learned semantic
latents back into denoising; [REPA](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d9e42b4d7163931f3689d6d6fbaa11d0-Abstract-Conference.html)
aligns denoiser features; [Uni-DAD](https://arxiv.org/abs/2511.18281) combines teacher distillation and few-shot
adaptation; [LogCD](https://openaccess.thecvf.com/content/CVPR2026/papers/Xie_LogCD_Local-to-global_Consistency_Distillation_for_Few-step_Image_Generation_CVPR_2026_paper.pdf)
distills to few-step sampling; [Fresco](https://arxiv.org/abs/2601.07462) studies progressive-resolution inference;
[Qwen-Image-2.1](https://arxiv.org/abs/2612.18943) studies multi-task post-training, distillation, and reference caching.
Current product references include the [MiniMax H3-Image release](https://www.minimax.io/blog/minimax-h3-image) and
[Ideogram 4.6 Dev card](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev); vendor/model-card claims are not matched benchmarks.
For data selection see [D²C](https://openaccess.thecvf.com/content/CVPR2026/papers/Huang_Accelerating_Diffusion_Model_Training_under_Minimal_Budgets_A_Condensation-Based_Perspective_CVPR_2026_paper.pdf)
and [LD-Diffusion](https://proceedings.mlr.press/v267/zhang25z.html); for motion-aware video ideas see
[VideoJAM](https://arxiv.org/abs/2502.02492) and the [LTX-2 report](https://arxiv.org/abs/2601.03233).
The [ICCV 2025 noise-schedule study](https://openaccess.thecvf.com/content/ICCV2025/papers/Hang_Improved_Noise_Schedule_for_Diffusion_Training_ICCV_2025_paper.pdf)
reports gains from concentrating log-SNR samples near zero; the Laplace option is an unverified HydroDiff experiment.
The [TREAD study](https://openaccess.thecvf.com/content/ICCV2025/papers/Krause_TREAD_Token_Routing_for_Efficient_Architecture-agnostic_Diffusion_Training_ICCV_2025_paper.pdf)
temporarily routes tokens around layer ranges during training; transfer remains untested here. For long video,
[Long Context Tuning](https://openaccess.thecvf.com/content/ICCV2025/papers/Guo_Long_Context_Tuning_for_Video_Generation_ICCV_2025_paper.pdf)
trains scene-level multi-shot context, while [LongLive](https://arxiv.org/abs/2509.22622) uses train-long-test-long,
prompt-aware KV recaching and short windows with persistent frame sinks. [StreamingT2V](https://openaccess.thecvf.com/content/CVPR2025/papers/Henschel_StreamingT2V_Consistent_Dynamic_and_Extendable_Long_Video_Generation_from_Text_CVPR_2025_paper.pdf)
warns that naïve last-frame chaining can stagnate and adds short/long-term memory. [LTX-2](https://arxiv.org/abs/2601.03233)
uses separate causal audio/video latents and bidirectional cross-modal attention; this is a research reference, not a
HydroDiff capability.
For this code's accelerator APIs see [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) and
[CUDA allocator limits](https://docs.pytorch.org/docs/stable/generated/torch.cuda.set_per_process_memory_fraction.html),
[MPS RNG state](https://docs.pytorch.org/docs/stable/generated/torch.mps.get_rng_state.html),
[CUDA RNG state](https://docs.pytorch.org/docs/stable/cuda.html#random-number-generator), and
[XPU RNG state](https://docs.pytorch.org/docs/stable/xpu.html#random-number-generator).
The separate [Hydrogen model](https://github.com/therealtnme/Hydrogen_v0.5) contains GQA, bounded cache, and local
convolution experiments; transfer ideas only after matched HydroDiff tests.

```bash
bash test/setup_bench.sh                       # packages, CIFAR-10 as .npz, InceptionV3 weights for FID
python test/train.py --preset hydrodiff-s --steps 12000 --out runs/final
python test/validate.py runs/final/ema
python test/evaluate.py --ckpt runs/final/ema --n 2000                                  # default sampler
python test/evaluate.py --ckpt runs/final/ema --n 2000 --gen steps=16 adaptive=false     # dense baseline
python test/evaluate.py --ckpt runs/final/ema --n 2000 --gen steps=32 reuse=0.25         # both masks
```

* `--set key=value` overrides any configuration field.
* Training saves its full state every 250 steps; running the same command again continues where it stopped.
* `test/validate.py` measures every checkpoint on the same fixed images, noise and noise levels.
* `test/evaluate.py` reports FID (InceptionV3), the sampling time per image and the compute of the sampler; `test/sampler_study.py` runs a list of sampler settings in parallel.
* `test/mask_analysis.py` measures what the noise mask finds and draws the figure above.
* `python -m pytest` runs the test suite. Tests check code contracts, not image/video/audio quality; follow [`test/TEST_POLICY.md`](test/TEST_POLICY.md) and use held-out experiments for quality claims.

## Example

The repository includes `example_generate.py` for basic interactive generation.

Run:

```bash
python example_generate.py
```

The example loads a pipeline folder (text prompts; `image: photo.jpg | prompt` adds an image, `frames: 16 | prompt` asks a video model for a GIF) or a class-conditional CIFAR-10 checkpoint (class names), selects CUDA when available, and saves what it generates.

## Repository Structure

```text
HydroDiff/
├── hydrodiff/
│   ├── __init__.py
│   ├── configuration_hydrodiff.py
│   ├── modeling_hydrodiff.py
│   ├── optimization_hydrodiff.py
│   └── pipeline_hydrodiff.py
├── test/
│   ├── RESEARCH.md
│   ├── figures/
│   ├── setup_bench.sh
│   ├── prepare_cifar10.py
│   ├── train.py
│   ├── train_stream.py
│   ├── evaluate_text.py
│   ├── validate.py
│   ├── evaluate.py
│   ├── sampler_study.py
│   ├── mask_analysis.py
│   ├── test_hydrodiff.py
│   └── test_multimodal.py
├── example_generate.py
├── LICENSE
└── README.md
```

## Research and Development

HydroDiff was developed through an AI-driven research and testing process.

All research and testing for the project was performed entirely by **Claude**, with minimal human interaction.

The human contribution was primarily to generate ideas and possible directions: the noise mask, the update mask and the mixture-of-experts denoiser.

The development process then followed an iterative loop:

```text
Human proposes an idea
        │
        ▼
Claude researches the idea
        │
        ▼
Claude determines how it could be implemented
        │
        ▼
Claude implements and tests it
        │
        ├───────────────┐
        │               │
        ▼               ▼
   Improves speed or   Does not
   accuracy            │
        │               ▼
        ▼          Drop or change the idea
   Keep and iterate
```

Research and testing ran in parallel through sub-agents: one reviewed the literature, two reviewed and tested the code (they found seven real defects, all fixed before any reported run), and seven remote Claude Code sessions trained and evaluated models in their own containers while the main session ran its own studies.

The measurements, the ideas that were kept and the ideas that were dropped are in [`test/RESEARCH.md`](test/RESEARCH.md).

## Project Status

HydroDiff is an experimental research project.

The architecture and implementation are subject to change as new ideas are tested.

The current implementation should therefore be treated as an experimental model architecture rather than a stable production API.
