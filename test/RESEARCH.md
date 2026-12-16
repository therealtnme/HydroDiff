# HydroDiff research notes

This file records what was tried, what was measured, and what was kept or dropped.

Pareto result ingestion now requires compute metadata to be present, finite, and non-negative. Focused tests cover null, NaN, infinity, and negative values. This closes a tooling correctness gap; it is not evidence of a model quality or speed gain.

Conditioning-cache screening: same random-initialized 2-layer, 64-wide text-conditioned model, 16×16 image, 16 steps, fixed prompt/seed; 2 warmups then 5 alternating timed runs per setting. Cached and uncached outputs were bitwise equal. CPU (one thread): median 7.954 ms cached vs 9.298 ms uncached (14.5% lower). MPS: 37.035 ms vs 46.422 ms (20.2% lower; synchronized). Retain the existing default-on cache. These tiny-model measurements can be dominated by fixed overhead and do not establish speed on a trained checkpoint, larger image/video, or batch; test those before claiming general gains. CUDA and XPU were unavailable.

MPS training smoke: a 1-layer, width-32, batch-1 real HydroDiff training forward/backward produced finite loss and gradients in FP32 and under FP16/BF16 autocast. This establishes basic operator-path viability only; no matched FP32 accuracy, optimizer/resume, throughput, peak memory, or convergence comparison was run. CUDA and XPU were unavailable.

## Pareto measurement and new hypotheses (2026-12-15)

The project now treats quality and latency as separate objectives. A point is dominated only when another point is no worse on both and strictly better on one. Keep all non-dominated settings; do not silently trade away the best quality or speed option. If an optimization hurts one objective, test the combined follow-up that recovers it before adopting the stack. A claimed exceptional trade-off must beat a current public baseline on the same credible benchmark; an unpaired headline is not enough.

`test/evaluate.py` now records seed and path-free model/evaluation labels. `test/pareto.py` aggregates only shared seeds for a matching checkpoint id, sample count, evaluation label, and FID reference size, then reports the FID/latency frontier. `test/sampler_study.py` resume keys include seed and evaluation label so it does not skip repeated-seed runs. FID and milliseconds per image are screening measures; use at least three paired seeds and add human prompt/realism review for text-to-image or temporal metrics for video. The report does not claim significance.

New reading: feature forecasting (TaylorSeer, ICCV 2025) and feature reuse with linear calibration (Diffusion on Demand, NeurIPS 2025) are promising inference-speed ideas. Both report large-model gains; no transfer to HydroDiff is established. A future test should log layerwise feature drift on paired prompts/seeds, use a conservative cache error gate, include cache overhead in wall time, and compare actual output quality against dense sampling.

ICCV 2025's Improved Noise Schedule reports that Laplace log-SNR sampling near zero (best reported scale 0.5 on ImageNet-256) beats its cosine baseline at equal iterations. HydroDiff's current logit-normal schedule remains default; the opt-in Laplace variant samples log-SNR then maps it through the rectified-flow signal/noise ratio. Seeded tests check support, center and determinism, not quality. Compare matched data, initialization, full epochs and multiple seeds; report validation/generation quality and wall time. [paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Hang_Improved_Noise_Schedule_for_Diffusion_Training_ICCV_2025_paper.pdf)

TREAD routes random tokens around contiguous layer spans and reinserts them; unlike random-token deletion, they return and still receive output loss. HydroDiff now has disabled-by-default `train_route_ratio/start/end`; routes run only in training, preserve full-grid positions/conditions, and reject long skips or crossing the feature midpoint. A tiny CPU microbenchmark (same weights/input, four-layer model, 50% routed around two blocks) measured median 8.85 vs 7.84 ms/step across three short timed groups (~11% faster). This is screening only: model is tiny, timing is local/noisy, and quality is unknown. Gradient/token-count tests pass. Keep opt-in until matched full training shows no quality loss and Pareto benefit. [TREAD (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/papers/Krause_TREAD_Token_Routing_for_Efficient_Architecture-agnostic_Diffusion_Training_ICCV_2025_paper.pdf)

Resume audit found accelerator trainers saved CPU RNG state only, so sampled noise/routes could change after same-device resume. Both trainers now save CPU plus selected-backend RNG and restore it, while accepting legacy CPU-only checkpoint tensors; cross-device resume restores CPU RNG only. Unit tests cover CPU replay and mock selected-device APIs. [PyTorch MPS RNG](https://docs.pytorch.org/docs/stable/generated/torch.mps.get_rng_state.html) [CUDA RNG](https://docs.pytorch.org/docs/stable/cuda.html#random-number-generator) [XPU RNG](https://docs.pytorch.org/docs/stable/xpu.html#random-number-generator)

## Long video, cuts and audio (2026-12-15)

HydroDiff accepts arbitrary `num_frames`, but the bidirectional attention sees all frame-patch tokens, so memory/compute grow roughly quadratically with total video tokens. There is no trained long-video checkpoint or quality-vs-duration curve, so no reliable maximum duration can be claimed. `iter_storyboard` and `generate_storyboard` now compose prompt-per-shot chunks; a hard cut starts an independent chunk, while `continue` fixes the previous final frame as the next first frame and drops that duplicate in output. Only chunk inference context is bounded; collected outputs still grow with total duration. This is API control, not learned multi-shot consistency.

Research transfer: Long Context Tuning (ICCV 2025) expands bidirectional full-attention training from single shots to multi-shot scenes, with interleaved 3D positions and asynchronous noise; this is the closest architectural fit, but full-context compute remains expensive. LongLive is causal and relies on train-long-test-long, prompt-aware KV recache, short windows and frame sinks; those assumptions do not directly fit HydroDiff's bidirectional denoiser. StreamingT2V finds naïve last-frame autoregression can stagnate and uses short-term attention plus long-term appearance memory. Therefore test hard cuts immediately through the new API, but do not treat last-frame continuation as a long-term solution. Measure frame quality, prompt adherence, appearance drift, motion, flicker and peak memory at increasing horizons; define the usable horizon from those curves on trained checkpoints. [LCT](https://openaccess.thecvf.com/content/ICCV2025/papers/Guo_Long_Context_Tuning_for_Video_Generation_ICCV_2025_paper.pdf) [LongLive](https://arxiv.org/abs/2509.22622) [StreamingT2V](https://openaccess.thecvf.com/content/CVPR2025/papers/Henschel_StreamingT2V_Consistent_Dynamic_and_Extendable_Long_Video_Generation_from_Text_CVPR_2025_paper.pdf)

Audio is not implemented. LTX-2's reference design uses causal modality-specific audio/video VAEs, an asymmetric dual transformer, bidirectional AV cross-attention, shared temporal conditioning, and modality-aware CFG; it is a 19B model and should not be copied wholesale. HydroDiff needs a compact audio latent codec, aligned AV-text clips, synchronized chunk clocks/positions, an audio stream with sparse cross-modal adapters, and separate AV-sync, speech-intelligibility, audio-prompt and visual-quality evaluations before it can claim audio output. [LTX-2 technical report](https://arxiv.org/abs/2601.03233)

For low-data training, CVPR 2026 D²C selects samples by diffusion difficulty and adds semantic/visual conditioning; ICML 2025 LD-Diffusion constrains denoiser capacity and uses mixed augmentation. These results suggest data coverage and useful conditioning can beat simply repeating a tiny set, but they are not validated on HydroDiff. Candidate small test: random subset vs difficulty-stratified/diversity-aware subset at equal training time, retain easy samples, and track held-out generation, prompt correctness, and nearest-neighbor train-copy rates. Augment only when the caption remains valid (flips can invert left/right relations). No trained checkpoint or local evaluation dataset is present in this checkout, so no model-level result was run.

For future audio-video work, LTX-2's technical report describes separate video/audio streams with bidirectional cross-attention and shared timestep conditioning; its large scale is a warning against copying the full design. The low-risk transfer is modular audio latents plus cross-modal adapters after video works, with sync and speech tests kept separate from visual quality. [D²C](https://openaccess.thecvf.com/content/CVPR2026/papers/Huang_Accelerating_Diffusion_Model_Training_under_Minimal_Budgets_A_Condensation-Based_Perspective_CVPR_2026_paper.pdf) [LD-Diffusion](https://proceedings.mlr.press/v267/zhang25z.html) [LTX-2](https://arxiv.org/abs/2601.03233)

## Bench

* Data: CIFAR-10, 32x32, class-conditional (50,000 training images; the first 1,000 test images for validation).
* Model: `hydrodiff-s` (width 192, 6 blocks, 3 heads, 4x4 patches = 64 tokens, 3.07M parameters) unless stated.
* Training: 4,000 steps at batch 64 (about 5 epochs), Muon + AdamW, warmup-stable-decay schedule, EMA 0.999, one
  thread per run, four runs in parallel. This is a very short budget: the numbers compare ideas against each other and
  are far from what the architecture reaches with a full training run.
* Validation (`test/validate.py`): fixed images, noise and noise levels for every checkpoint.
  * `v_uniform`: the training loss with one noise level per image.
  * `v_mixed`: the same with per-token noise levels (token speeds in [1, 2]).
  * `x0_mse@a-b`: unweighted error of the clean-image estimate for noise levels in [a, b).
* Sampling quality (`test/evaluate.py`): FID of generated samples against 10,000 training images (InceptionV3 pool
  features). With fewer than 50,000 samples FID is biased upwards, so numbers are only compared at the same sample count.
* Speed: `compute` is the number of token evaluations divided by `steps * tokens` (what a dense sampler spends);
  `ms / image` is measured wall-clock time (hardware details omitted).

FID noise: the same setting with a different sampling seed moved by 0.6-1.2 FID at 2,000 samples (51.99 / 51.36,
51.96 / 51.05, 49.27 / 48.09, 53.76 / 52.71). Every setting uses the same starting noise for the same seed, so
differences between settings are paired and somewhat less noisy than that, but differences under about 1 FID are not
evidence of anything.

## Summary

| Idea | Result | Kept? |
| --- | --- | --- |
| Non-binary noise mask: per-token noise level, set by a predicted uncertainty | Finds unpredictable detail (Spearman 0.53-0.67 against high-frequency energy). Keeps the dense sampler's quality for 11-16% less compute (sections 2, 9, 10). Improved FID by about 2 on briefly trained models, level on longer-trained ones. Needs mixed-level training, and enough steps per token (section 9). | Yes, default |
| Non-binary noise mask as per-token fresh noise (`churn`) | No gain; worse when strong (section 4). | Dropped |
| Binary update mask: skip finished tokens, cache their keys and values | Exact; the cache costs no measurable quality (sections 3, 9). | Yes, default |
| Binary update mask: `reuse` the surest tokens' estimates | 29-36% less compute at the same quality at 32 steps with DPM-Solver (section 10); costs quality with too few steps; random choice of tokens works about as well (section 3). | Yes, option |
| MoE denoiser (token, image or noise-level routing) | No accuracy or speed gain at equal active compute at 3M parameters; token routing is 57% slower for single images (section 6). | Option, off |
| `hetero_start` (new): start mixed-level training at the sampler's warmup | Removes most of the cost of mixed-level training for the dense sampler (section 7). | Yes, default |
| Share of mixed images `hetero_prob` | 0.25 beats 0.5 at 12,000 steps in every sampler setting (section 11). | Yes, default 0.25 |
| `min_token_steps` (new): no token on a time grid coarser than the saturation point | Removes the noise mask's losses at 16-20 steps (sections 9, 10). | Yes, default |
| DPM-Solver++(2M) per token | Worse than Euler on briefly trained models, better on trained ones and the better partner for the masks (sections 5, 9, 10). | Yes, default |
| Long skips, v-prediction | Help the dense sampler only; no change under the noise mask (section 8). | Options |
| Self-conditioning | 1.0-1.9 FID better in every guidance setting at 12,000 steps, level at 24,000; free at sampling time (section 13). Contrastive flow matching, the dispersive loss, v-prediction and high-noise training did not help. | Yes, in every preset |
| Classifier-free guidance, scale 3 on noise levels 0.2-0.85 | About 8 FID better than no guidance; the noise mask keeps its saving. CFG-Zero*, a skipped block in the unconditional pass and autoguidance did not help (section 12). | Yes, default |

The user's three hypotheses, as measured:

1. *Non-binary masks improve accuracy on unpredictable texture.* The mask does single out that texture and, by
   finishing it last, improved FID on briefly trained models; on longer-trained models the accuracy effect is within
   noise. What remains is a compute saving at equal quality.
2. *Binary masks improve speed by not computing what does not need computing.* Yes - only the active tokens are
   gathered and run, so the saving is real (19% wall-clock at the default 16 steps, about 40% at 32 steps with
   `reuse`), as long as the work per step is large enough (batches, not a single tiny image).
3. *A mixture of experts improves speed and accuracy.* Not at this scale: no gain at equal active compute, and
   slower training and single-image latency.

## 1. Mixed noise levels in training (`hetero_prob`)

The adaptive sampler puts tokens at different noise levels, so the model must be trained on such states. `base` trains
half of its images that way (`hetero_prob=0.5`, token speeds in [1, 2]); `nohetero` trains only on one level per image.

| Model | v_uniform | v_mixed | x0_mse t<0.1 | t 0.1-0.3 | t 0.3-0.6 | t 0.6-1 |
| --- | --- | --- | --- | --- | --- | --- |
| base (`hetero_prob=0.5`) | **0.1385** | **0.1314** | **0.00077** | **0.00577** | 0.02117 | 0.11307 |
| nohetero (`hetero_prob=0`) | 0.1444 | 0.1577 | 0.00096 | 0.00583 | 0.02115 | **0.11054** |

Mixed-level training makes the model better on mixed states (as it must) and 20% better at low noise, where the
cleaner neighbours help. It is 2.3% worse at high noise, and high noise decides the global structure that FID sees:

| FID (2,000 samples), Euler | 8 steps | 12 steps | 16 steps | 32 steps |
| --- | --- | --- | --- | --- |
| nohetero, dense sampler | **52.09** | **51.17** | **50.79** | **49.27** / 48.09 |
| base, dense sampler | 54.87 | 52.76 | 51.99 / 51.36 | 51.96 / 51.05 |

## 2. Noise mask (per-token speed from the uncertainty head)

### What the mask sees

`test/mask_analysis.py` ranks each token's predicted error against the detail of its clean patch (500 test images,
Spearman correlation per image, averaged):

| Noise level | vs high-pass energy (base, 4k steps) | vs pixel std (base, 4k) | vs high-pass energy (final, 12k) | vs pixel std (final, 12k) |
| --- | --- | --- | --- | --- |
| t = 0.3 | 0.67 | 0.39 | 0.57 | 0.32 |
| t = 0.6 | 0.57 | 0.33 | 0.53 | 0.30 |
| t = 0.9 | 0.25 | 0.12 | 0.09 | 0.07 |

The head finds the fine, unpredictable detail - the user's "fire, grain, dust, leaves, cracks" - not just edges or
contrast, and it does so long before the detail is visible (t = 0.6). In generated images, flat backgrounds and sky
finish first and objects and texture finish last:

![Generated images (top) and the step at which each token finished (bottom: dark = first, bright = last); final model, 32 steps](figures/noise_mask.png)

### Accuracy and compute

On the model trained for it (`base`), the noise mask is better than the dense sampler at every step count from 12 up,
with less compute, and keeps improving where the dense sampler has stopped:

| Euler, base model | FID dense | FID noise mask | compute of the noise mask |
| --- | --- | --- | --- |
| 8 steps | **54.87** | 55.85 | 0.96 |
| 10 steps | - | 53.44 | 0.94 |
| 12 steps | 52.76 | **52.44** | 0.91 |
| 16 steps | 51.99 / 51.36 | **51.03** | 0.89 |
| 20 steps | - | **50.33** | 0.87 |
| 32 steps | 51.96 / 51.05 | **49.67 / 48.91** | 0.84 |

At 32 steps the gain is 2.3 and 2.1 FID on two sampling seeds. Below about 10 steps the warmup leaves too few steps for
tokens to separate, and the mask neither helps nor saves compute.

On a model **not** trained on mixed states the mask hurts: `nohetero` goes from 49.27 to 50.20 (Euler, 32 steps) and
from 50.13 to 52.92 (DPM-Solver, 32 steps).

**Net result.** Mixed-level training costs about as much FID with the dense sampler (2-3) as the noise mask then wins
back, so at this budget `base` + noise mask (49.67 / 48.91 at 0.84 compute) is level with `nohetero` + dense sampler
(49.27 / 48.09 at full compute): the same quality for 16% less compute, not better quality. Sections 6-8 test whether
that training cost can be removed.

### Sampler settings

| Setting (DPM-Solver, 32 steps, base model) | FID | compute |
| --- | --- | --- |
| noise mask, `warmup=0.25` (default) | 53.08 | 0.84 |
| `warmup=0.1` | 53.08 | 0.81 |
| `warmup=0.5` | 53.67 | 0.91 |
| `max_rate=3` (trained with 2) | 50.84 | 0.74 |
| Euler, `max_rate=3` | 49.58 | 0.74 |
| Euler, `max_rate=3`, 16 steps | 52.24 (2: 51.03) | 0.79 |
| Euler, `max_rate=3`, 12 steps | 54.43 (2: 52.44) | 0.82 |

A wider speed spread at sampling (`max_rate=3`) keeps the quality at 32 steps for 12% less compute, but hurts at 12-16
steps, where there are too few steps to absorb a token that runs three times as fast.

## 3. Update mask

### Skipping finished tokens: the key/value cache is free

| DPM-Solver, 32 steps, base model | FID | compute |
| --- | --- | --- |
| noise mask, finished tokens skipped (cache) | 53.08 | 0.84 |
| noise mask, every token computed every step (`skip_finished=False`) | 52.94 | 1.00 |
| noise mask, no `t = 0` refresh of finished tokens | 53.19 | 0.81 |

Not computing finished tokens - they attend only through cached keys and values - costs nothing measurable. The `t = 0`
refresh (one more evaluation per finished token) does not measurably help either.

### Reusing the surest tokens' estimates (`reuse`)

`reuse` takes the surest moving tokens out of a step (they move with their previous clean estimate). It needs no
special training, because the tokens stay on their own clocks:

| Euler, 32 steps | FID | compute | ms / image |
| --- | --- | --- | --- |
| nohetero, dense | 49.27 / 48.09 | 1.00 | 252 |
| nohetero, `reuse=0.25` | 48.24 | 0.82 | 217 |
| nohetero, `reuse=0.25`, random tokens | 48.96 | 0.82 | 196 |
| nohetero, `reuse=0.5` | 48.81 / 47.76 | **0.64** | **151** |
| nohetero, `reuse=0.5`, random tokens | 48.87 | 0.64 | 139 |
| nohetero, `reuse=0.5`, DPM-Solver | 48.49 | 0.64 | 158 |
| nohetero, `reuse=0.25`, DPM-Solver | **47.63** | 0.82 | 221 |
| base, dense | 51.96 / 51.05 | 1.00 | 233 |
| base, noise mask | 49.67 / 48.91 | 0.84 | 202 |
| base, noise mask + `reuse=0.25` | 50.02 | 0.71 | 173 |
| base, noise mask + `reuse=0.5` | 50.76 | 0.60 | 146 |
| base, noise mask + `reuse=0.5` + `max_rate=3` | 51.88 | 0.55 | 129 |
| base, `reuse=0.5` only | 51.65 | 0.64 | 152 |

The update mask is the clearest speed win: it saves a third of the compute (1.6-1.7x less wall-clock time) at the same
or slightly better FID (paired over two seeds: 0.46 and 0.33 better for `nohetero`, `reuse=0.5`). Which tokens skip
matters little: at `reuse=0.5` picking them at random is as good as picking the surest (48.87 against 48.81), as DuCa
found for token caching; at `reuse=0.25` the uncertainty ranking is 0.7 FID ahead on one seed. The gain comes from
spending fewer evaluations per token while every token keeps a fine time grid.

It needs enough steps to work with. At 16 steps it costs quality instead: `nohetero`, `reuse=0.5` gives 51.61 (compute
0.66) against 50.79 dense, and base, `reuse=0.25` gives 53.04 (compute 0.76) against 51.03 for the noise mask alone
(0.89) - no better than simply taking fewer steps.

(`ms / image` was measured with concurrent evaluations; it tracks `compute` closely.)

## 4. Fresh noise per token (`churn`) - dropped

| Euler, 32 steps, base model | FID |
| --- | --- |
| noise mask | 49.67 |
| noise mask, `churn=0.2` | 49.68 |
| noise mask, `churn=0.5` | 52.19 |
| dense, `churn=0.2` | 51.93 (no churn: 51.96) |

Replacing part of the noise of unpredictable tokens with fresh noise does not help and hurts when strong. The
"how much noise where" idea works as a per-token noise *level* (section 2), not as per-token noise *injection*.
`churn` stays available but defaults to 0.

## 5. Solver on the briefly trained model: Euler beats DPM-Solver++(2M)

| base model, dense | 8 steps | 16 steps | 32 steps |
| --- | --- | --- | --- |
| Euler | 54.87 | 51.99 | 51.96 |
| DPM-Solver++(2M) | 55.53 | 53.44 | 53.76 / 52.71 |

With a small, briefly trained clean-patch predictor the second-order extrapolation does not pay off. This reverses
with longer training (sections 9 and 10), where DPM-Solver is as good with 12-16 steps as Euler with 32 and is the
better partner for the masks - so `dpm2m` became the default; use `euler` for briefly trained models.

## 6. Mixture-of-experts denoiser

All four models have the same active parameters per token: the MoE layers (blocks 1-5) hold one shared expert of 256
and eight routed experts of 256 with one active, against one dense MLP of 512. Sampling speed was measured alone
(fixed evaluation settings; hardware details omitted); FID with DPM-Solver, 32 steps, 2,000 samples.

| Model | Params | Train img/s | v_uniform | v_mixed | FID dense | FID noise mask | ms / image (batch 250) dense / mask | Latency, batch 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense | 3.07M | **31.8** | 0.1383 | 0.1313 | 53.12 | 51.79 | 93 / 79 | **377 ms** |
| MoE, token routing | 8.23M | 22.3 | **0.1380** | **0.1311** | 52.80 | 51.02 | 90 / 85 | 593 ms |
| MoE, noise-level routing (`time`) | 8.23M | 22.4 | 0.1386 | 0.1315 | 49.86 | 51.09 | 92 / 81 | 379 ms |
| MoE, image routing | 8.23M | 22.9 | 0.1381 | 0.1312 | 53.89 | 51.89 | 92 / **74** | 386 ms |

At equal active compute the experts do not make the model more accurate at this scale - the validation losses are
within 0.3% of each other and the FID differences are inconsistent between the two samplers (noise-level routing is
best with the dense sampler and level with the others under the noise mask). They do not make it faster either:
training is 30% slower (expert dispatch overhead), batch sampling costs the same, and per-token routing makes
single-image latency 57% worse, because every expert is a separate small matrix product. Noise-level and image routing
keep the latency of the dense model, since at batch 1 nearly every token goes to the same expert in a step.

This matches the literature: token-level MoE wins at equal active FLOPs from B scale up, with long training on
accelerators. `num_experts=0` (dense) stays the default; the three routing modes stay available, and `time` routing is
the one to try first at a larger scale (no router, no balancing, no latency cost).

## 7. Removing the training cost: `hetero_start`

The sampler's tokens only start to separate after its warmup (25% of the steps), but mixed-level training spread token
speeds from pure noise on. At high noise that teaches the model to copy from cleaner neighbours that it never has when
sampling. `hetero_start=0.25` starts the spread at the same progress as the sampler, so training covers the sampler's
states and nothing else:

| Model | v_uniform | v_mixed | x0_mse t<0.1 | x0_mse t 0.6-1 |
| --- | --- | --- | --- | --- |
| nohetero | 0.1444 | 0.1577 | 0.00096 | **0.11054** |
| base (`hetero_start=0`) | 0.1385 | **0.1314** | **0.00077** | 0.11307 |
| **hs25** (`hetero_start=0.25`) | **0.1380** | 0.1322 | 0.00078 | 0.11146 |
| hs25, `hetero_prob=0.25` | 0.1386 | 0.1339 | 0.00080 | 0.11136 |

| FID (2,000 samples), Euler | nohetero | base | **hs25** | hs25, `hetero_prob=0.25` |
| --- | --- | --- | --- | --- |
| dense, 16 steps | **50.79** | 51.99 / 51.36 | 51.00 | 50.96 |
| dense, 32 steps | **49.27 / 48.09** | 51.96 / 51.05 | 50.80 | 50.64 |
| noise mask, 20 steps (compute 0.87) | - | 50.33 | **49.26** | 49.85 |
| noise mask, 32 steps (compute 0.84) | 50.20 | 49.67 / 48.91 | **49.06** | 49.34 |
| noise mask + `reuse=0.5`, 32 steps (compute 0.60) | - | 50.76 | 49.61 | - |
| `reuse=0.5`, 32 steps (compute 0.64) | 48.81 | 51.65 | 50.44 | - |

`hetero_start` keeps the low-noise gain and recovers most of the high-noise loss: the dense sampler is now level with
`nohetero` at 16 steps and 1-2 FID behind at 32. With the noise mask, hs25 at 20 steps (17.4 effective steps) reaches
49.26 - 1.5 FID better than `nohetero` at 16 dense steps for about the same compute, and as good as `nohetero` at 32
steps for 54% of its compute. `hetero_start=0.25` is the default from here on; the share of mixed images (0.5 or 0.25)
makes no measurable difference.

### Share of mixed images and training spread (`hetero_start=0`)

A remote sub-agent trained a grid of `hetero_prob` and training `max_rate` (FID, Euler, 32 steps, compute in brackets):

| `hetero_prob` / training `max_rate` | x0_mse t 0.6-1 | dense | noise mask | noise mask, `max_rate=3` | noise mask + `reuse=0.5` |
| --- | --- | --- | --- | --- | --- |
| 0 (nohetero) | 0.11054 | 49.27 / 48.09 | 50.20 (0.84) | - | - |
| 0.15 / 2 | 0.11204 | 49.59 | 48.78 (0.84) | 48.94 (0.74) | 49.59 (0.60) |
| 0.3 / 2 | 0.11189 | 51.46 | 49.30 (0.84) | 48.97 (0.74) | 49.74 (0.60) |
| 0.5 / 2 (base) | 0.11307 | 51.96 / 51.05 | 49.67 / 48.91 (0.84) | 49.58 (0.74) | 50.76 (0.60) |
| 0.15 / 3 | 0.11180 | 50.70 | 49.02 (0.74) | - | 50.83 (0.55) |
| 0.3 / 3 | 0.11244 | 50.93 | **48.23** (0.74) | - | 50.19 (0.55) |

On every model trained with mixed levels the noise mask is as good as or better than the dense sampler for 16-26%
less compute, and with the noise mask all of them land within noise of each other (48.2-49.7). A small share of mixed
images (0.15) protects the dense sampler almost completely; `hetero_start` (above) does the same at the default share.

### Measured speed (hs25)

Alone, two repeats (hardware details omitted; the spread between repeats is up to 15%):

| Sampler | FID | Compute | ms / image, batch 250 | ms / image, batch 1 |
| --- | --- | --- | --- | --- |
| dense, 32 steps | 50.80 | 1.00 | 82 | 180 |
| dense, 16 steps | 51.00 | 1.00 | 37 | 103 |
| noise mask, 32 steps | **49.06** | 0.84 | 65 | 192 |
| noise mask, 20 steps | 49.26 | 0.87 | 46 | 129 |
| noise mask + `reuse=0.5`, 32 steps | 49.61 | 0.60 | **40** | 182 |
| `reuse=0.5`, 32 steps | 50.44 | 0.64 | 42 | 171 |
| noise mask, every token computed (`skip_finished=False`), 32 steps | - | 1.00 | 76 | 203 |

When images are generated in batches, wall-clock time follows the compute: the two masks together make 32-step
sampling 2x faster and better than the dense sampler (49.61 against 50.80), and they reach better quality than dense
16-step sampling (51.00) in about the same time. For a single image they do not help: a 64-token step is
dominated by fixed per-step costs, so only the number of steps matters, and the masks' bookkeeping (ranking, gather,
scatter) is not free. The masks pay off when the work per step is large - batches, larger images, more tokens.

## 8. Architecture ablations

Same training as `base` (`hetero_prob=0.5`, `hetero_start=0`), one change each. FID at 32 steps, two seeds:

| Model | Params | v_uniform | x0_mse t 0.6-1 | DPM dense | DPM noise mask | Euler dense | Euler noise mask |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control (x-prediction) | 3.07M | **0.1383** | 0.11259 | 53.12 | 51.79 | 51.36 / 50.07 | 49.39 / 48.12 |
| v-prediction | 3.07M | 0.1531 | 0.11316 | 49.76 | 49.41 | 49.87 / 48.50 | 49.93 / 48.59 |
| U-ViT long skips | 3.29M | 0.1384 | **0.11225** | 49.35 | **48.97** | **49.22 / 48.47** | 49.26 / 48.31 |
| trained with `max_rate=3` | 3.07M | 0.1392 | 0.11319 | 53.57 | 51.32 (compute 0.74) | - | - |

(`v_uniform` is not comparable between x- and v-prediction: the loss weights differ.)

* **DPM-Solver hid the picture.** With DPM-Solver the control looked 3-4 FID behind v-prediction and long skips; with
  Euler every model ends at the same quality under the noise mask (49.3 / 48.3).
* **Long skips and v-prediction help the dense sampler only.** They remove the dense-sampler cost of mixed-level
  training (dense = noise mask for both), so the noise mask has nothing left to win back; they do not raise the best
  result. Long skips cost 7% more parameters and about 7% more compute per token.
* **`max_rate=3` in training** is no better than training with 2 and sampling with 3 (section 2).

A second round combined them with `hetero_start=0.25` (Euler, 32 steps, compute in brackets):

| Model (`hetero_start=0.25`) | x0_mse t 0.6-1 | dense | noise mask (0.84) | noise mask + `reuse=0.5` (0.59) | `reuse=0.5` (0.64) |
| --- | --- | --- | --- | --- | --- |
| hs25 (x-prediction, section 7) | 0.11146 | 50.80 | 49.06 | **49.61** | 50.44 |
| long skips | 0.11144 | 48.89 | **48.87** | 51.37 | 49.92 |
| v-prediction | **0.11098** | **48.37** | 48.95 | 51.13 | **49.26** |
| long skips + v-prediction | 0.11212 | 49.58 | 49.44 | 51.47 | 50.31 |
| long skips, `hetero_prob=0` | 0.11172 | 50.93 | 50.91 | 51.78 | 51.02 |

With the noise mask every variant lands within noise of the others (48.9-49.4); long skips and v-prediction mainly
lift the dense sampler. None of the combinations moves the best result, so x-prediction without long skips stays the
default (the simplest model, and the safer choice for larger patches); both remain options.

## 9. Longer training (12,000 steps)

A remote sub-agent trained `base` (`hetero_prob=0.5`, `hetero_start=0`) for 12,000 steps (83 minutes) and
repeated the sampler study (FID, 2,000 samples; seed noise about 1):

| Validation | v_uniform | v_mixed | x0_mse t<0.1 | t 0.1-0.3 | t 0.3-0.6 | t 0.6-1 |
| --- | --- | --- | --- | --- | --- | --- |
| base, 4,000 steps | 0.1385 | 0.1314 | 0.00077 | 0.00577 | 0.02117 | 0.11307 |
| base, 12,000 steps | 0.1330 | 0.1242 | 0.00071 | 0.00557 | 0.02058 | 0.10906 |

| Sampler (12,000-step base) | 8 steps | 12 steps | 16 steps | 20 steps | 32 steps | compute at 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Euler, dense | 46.51 | 43.59 | 42.50 / 41.68 | - | 41.76 | 1.00 |
| Euler, noise mask | 50.54 | 46.16 | 44.09 | 42.89 | 41.60 | 0.84 |
| DPM-Solver, dense | 43.84 | - | 41.53 | - | 42.22 / 41.28 | 1.00 |
| DPM-Solver, noise mask | - | - | 41.30 | 41.14 | 41.98 | 0.84 |
| DPM-Solver, noise mask, `max_rate=3` | - | - | - | - | 41.10 | 0.74 |
| DPM-Solver, noise mask + `reuse=0.25` | - | - | - | - | **40.89** | **0.71** |
| DPM-Solver, `reuse=0.25` | - | - | - | - | 40.95 | 0.82 |
| DPM-Solver, noise mask + `reuse=0.5` | - | - | - | - | 42.88 | 0.60 |

| Other settings (DPM-Solver, 32 steps, noise mask) | FID | compute |
| --- | --- | --- |
| default (`warmup=0.25`, refresh on, cache on) | 41.98 | 0.84 |
| every token computed every step (`skip_finished=False`) | 41.93 | 1.00 |
| no `t = 0` refresh | 42.12 | 0.81 |
| `warmup=0.1` / `warmup=0.5` | 42.07 / 42.24 | 0.81 / 0.91 |
| Euler, `churn=0.2` / `churn=0.5` | 41.69 / 44.58 | 0.84 |

With three times the training, the picture changes in three ways:

* **At 32 steps the masks still save compute at equal quality:** 16% (noise mask), 26% (`max_rate=3`) and 29%
  (noise mask + `reuse=0.25`), all within noise of the dense sampler or better. `reuse=0.5` now costs about 1 FID.
* **The noise mask no longer improves accuracy, and at 16-20 Euler steps it costs quality** (44.09 against 42.50 /
  41.68 at 16 steps). A token that runs twice as fast in a 16-step run is denoised on an 8-step grid, and a better
  trained model is more sensitive to that than to the context it gains. With DPM-Solver the coarse grid does less harm
  (41.30 at 16 steps).
* **DPM-Solver catches up with Euler** (16 steps: 41.53 against 42.50 / 41.68), so the Euler advantage of section 5
  belongs to the briefly trained model.

The cache, the warmup and the refresh behave as before (no measurable effect), and `churn` again does not help.

A second sub-agent trained `nohetero` and `hetero_prob=0.25` (both `hetero_start=0`) for 12,000 steps:

| 12,000 steps | v_uniform | v_mixed | x0_mse t<0.1 | x0_mse t 0.6-1 |
| --- | --- | --- | --- | --- |
| nohetero | 0.1357 | 0.1533 | 0.00081 | **0.10759** |
| `hetero_prob=0.25` | **0.1331** | 0.1258 | 0.00073 | 0.10828 |
| `hetero_prob=0.5` (above) | 0.1330 | **0.1242** | **0.00071** | 0.10906 |

| FID, Euler (2,000 samples) | nohetero | `hetero_prob=0.25` | `hetero_prob=0.5` |
| --- | --- | --- | --- |
| dense, 16 steps | 41.04 | 40.97 | 42.50 / 41.68 |
| dense, 32 steps | **39.63 / 38.78** | 40.02 / 39.39 | 41.76 |
| noise mask, 16 steps (no speed cap) | 42.59 | 42.74 | 44.09 |
| noise mask, 20 steps (no speed cap) | 42.02 | 41.55 | 42.89 |
| noise mask, 32 steps (compute 0.84) | 41.89 / 41.80 | 40.19 / 39.73 | 41.60 |
| noise mask + `reuse=0.5`, 32 steps (compute 0.60) | 41.86 | 41.92 | - |

* A small share of mixed images costs the dense sampler almost nothing (40.02 / 39.39 against 39.63 / 38.78), and on
  that model the noise mask is level with the dense sampler for 16% less compute.
* Without a speed cap the noise mask is worse than the dense sampler at 16-20 steps on every model. This led to
  `min_token_steps` (default 16): no token may take fewer steps than that, so the mask only speeds tokens up when
  the run has steps to spare (16 steps: no speed-up; 20 steps: at most 1.36x; 32 steps: 2x as before).
* `reuse=0.5` with Euler now costs about 2 FID - more than the gap between 16 and 32 dense steps - so at this
  training length it is no better than taking fewer steps; `reuse=0.25` with DPM-Solver above is the better trade.

## 10. Final model

The default configuration at the time (`hydrodiff-s`, `hetero_prob=0.5`, `hetero_start=0.25`; section 11 then lowered
the default `hetero_prob` to 0.25) trained for 12,000 steps (92 minutes). Validation: v_uniform 0.1331, v_mixed 0.1256, x0_mse 0.00072 / 0.00558 / 0.02063 / 0.10843 - between the
12,000-step `hetero_prob=0.25` and `0.5` models of section 9 at high noise. The noise mask still follows detail
(Spearman 0.57 at t = 0.3, 0.53 at t = 0.6).

![100 samples, one class per column (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)](figures/samples.png)

FID with 5,000 samples (Euler, 32 steps):

| Sampler | FID | Compute | ms / image (4 parallel jobs) |
| --- | --- | --- | --- |
| dense | 33.43 | 1.00 | 259 |
| noise mask | **33.52** | **0.84** | 217 |
| noise mask + `reuse=0.25` | 34.46 | 0.71 | 172 |
| noise mask + `reuse=0.5` | 35.66 | 0.61 | 146 |

FID with 2,000 samples (two seeds where given):

| Sampler | FID | Compute |
| --- | --- | --- |
| Euler, dense, 16 steps | 42.63 | 1.00 |
| Euler, dense, 32 steps | 41.94 / 40.54 | 1.00 |
| Euler, noise mask, 32 steps | 42.08 / 40.32 | 0.84 |
| Euler, noise mask, 20 steps (speed cap 1.36x) | 42.35 | 0.97 |
| Euler, noise mask, 16 / 20 steps, no speed cap | 44.46 / 43.48 | 0.89 / 0.87 |
| Euler, noise mask, `max_rate=3`, 32 steps | 43.54 | 0.74 |
| Euler, `reuse=0.5`, 32 steps | 42.38 | 0.64 |
| DPM-Solver, dense, 12 steps | 41.72 | 1.00 |
| DPM-Solver, dense, 16 steps | 41.59 / 40.39 | 1.00 |
| DPM-Solver, dense, 32 steps | 42.66 | 1.00 |
| **DPM-Solver, noise mask, 16 steps (the default sampler)** | **41.45 / 40.04** | **0.89** |
| DPM-Solver, noise mask, 20 steps | 41.71 | 0.87 |
| DPM-Solver, noise mask, 32 steps | 42.70 | 0.84 |
| DPM-Solver, noise mask, `max_rate=3`, 32 steps | 41.75 | 0.74 |
| DPM-Solver, noise mask + `reuse=0.25`, 32 steps | **41.34** | **0.71** |
| DPM-Solver, `reuse=0.5`, 32 steps | 42.06 | 0.64 |
| DPM-Solver, noise mask + `reuse=0.25`, 16 steps (before the `reuse` floor) | 43.79 | 0.77 |

Speed alone (batch 250, two repeats; hardware details omitted):

| DPM-Solver sampler | ms / image | Compute |
| --- | --- | --- |
| dense, 12 steps | 33 | 1.00 |
| dense, 16 steps | 42 | 1.00 |
| **noise mask, 16 steps (default)** | **34** | 0.89 |
| dense, 32 steps | 82 | 1.00 |
| noise mask + `reuse=0.25`, 32 steps | 50 | 0.71 |
| `reuse=0.5`, 32 steps | 47 | 0.64 |

What this settles:

* **At their defaults the masks cost no quality and save 11-16% of the compute** (19% wall-clock at the default 16
  steps); at 32 steps, `reuse` raises the saving to 29-36% at the same quality with DPM-Solver (39-43% wall-clock).
* **With longer training, DPM-Solver is the better partner for the masks**: it is as good with 12-16 steps as Euler
  with 32, and it tolerates the coarser time grid of a fast token, where Euler loses quality. The defaults are
  therefore `solver="dpm2m"`, `steps=16`, and `min_token_steps` 10 for DPM-Solver (16 for Euler).
* **`reuse` needs the first-order floor even with DPM-Solver**: a reused token's next step is first order, and at 16
  steps `reuse=0.25` cost 2.2 FID. `reuse` therefore keeps every token at 16 or more evaluations unless
  `min_token_steps` is given, which in practice turns it on only for runs of about 24 steps or more.
* **The step count is the bigger lever on this bench.** Dense DPM-Solver with 12 steps is as good as anything
  measured, in about the same time as the default sampler. The masks save compute at a given step count; they do not
  move the quality-per-compute frontier past "use a good solver and few steps" here. They matter where many steps
  are needed - larger images, harder data, higher quality - which this bench cannot reach.

## 11. Default share of mixed images: `hetero_prob=0.25`

At 12,000 steps, `hetero_prob=0.25` (section 9, `hetero_start=0`) beat `hetero_prob=0.5` with both samplers. A remote
sub-agent trained the combination with `hetero_start=0.25` for 12,000 steps to confirm it before it became the default
(FID, 2,000 samples, two seeds where given):

| 12,000 steps | v_uniform | v_mixed | x0_mse t<0.1 | x0_mse t 0.6-1 |
| --- | --- | --- | --- | --- |
| nohetero | 0.1357 | 0.1533 | 0.00081 | 0.10759 |
| `hetero_prob=0.5`, `hetero_start=0.25` (section 10) | 0.1331 | 0.1256 | 0.00072 | 0.10843 |
| **`hetero_prob=0.25`, `hetero_start=0.25` (new default)** | 0.1332 | 0.1275 | 0.00074 | **0.10749** |

| Sampler | `hetero_prob=0.5` (section 10) | **`hetero_prob=0.25`** | nohetero (section 9) |
| --- | --- | --- | --- |
| Euler, dense, 16 steps | 42.63 | 41.66 | 41.04 |
| Euler, dense, 32 steps | 41.94 / 40.54 | 41.04 / 39.94 | 39.63 / 38.78 |
| Euler, noise mask, 32 steps (compute 0.84) | 42.08 / 40.32 | **40.69 / 39.53** | 41.89 / 41.80 |
| Euler, noise mask, 20 steps (speed cap 1.36x) | 42.35 | 41.22 | - |
| Euler, noise mask + `reuse=0.25`, 32 steps (compute 0.71) | 42.74 | 41.30 | - |
| DPM-Solver, noise mask + `reuse=0.25`, 32 steps (compute 0.71) | 41.34 | **39.96** | - |

The smaller share is better in every row, by 0.6-1.4 FID on paired seeds, and has the lowest high-noise error of all
12,000-step models. With it, the noise mask at 32 steps is level with or better than its own dense sampler on both
seeds (40.69 / 39.53 against 41.04 / 39.94) for 16% less compute, and the noise mask plus `reuse=0.25` with DPM-Solver
(39.96 at compute 0.71) is within noise of the best dense result of any model (nohetero, 39.63 / 38.78) for 29% less
compute. `hetero_prob=0.25` is the default from here on.

The default sampler on this model (FID, 2,000 samples; speed alone, batches of 250; hardware details omitted):

| DPM-Solver | FID | Compute | ms / image |
| --- | --- | --- | --- |
| dense, 12 steps | 39.96 | 1.00 | 39 |
| dense, 16 steps | 40.34 / 39.45 | 1.00 | 54 |
| **noise mask, 16 steps (default)** | **39.87 / 38.91** | **0.89** | **47** |
| dense, 32 steps | 41.61 | 1.00 | - |

On the default model the default sampler is 0.47 and 0.54 FID better than the dense sampler on the two seeds and 13%
faster - a small but consistent gain. Dense DPM-Solver with 12 steps is as good and faster still, so the conclusion of
section 10 stands: on this bench the step count is the bigger lever.

## 12. Image quality: guidance

Every number above samples without guidance (`guidance_scale=1`). This section looks for better images, with the
MOSS-Image technical report (arXiv 2610.23374) as one source: a 5B single-stream DiT that samples with classifier-free
guidance 3, leaves block 22 out of the unconditional pass, shifts the time grid by 5, and trains with an unweighted
velocity loss on noise levels skewed towards pure noise.

All on the 12,000-step model of section 10 (`hetero_prob=0.5`), DPM-Solver, 16 steps, noise mask, 2,000 samples. Two
values are two sampling seeds. Compute does not count the reference pass that guidance adds.

| Setting | FID | Compute |
| --- | --- | --- |
| no guidance (section 10) | 41.45 / 40.04 | 0.89 |
| scale 1.5 | 35.75 / 34.90 | 0.89 |
| scale 2 | 33.23 / 32.79 | 0.89 |
| scale 3 | 35.51 | 0.89 |
| scale 4 | 41.09 | 0.89 |
| scale 2, dense sampler | 32.98 | 1.00 |
| scale 2.5, noise levels 0.2-0.85 only | 33.03 / 32.77 | 0.89 |
| **scale 3, noise levels 0.2-0.85 only (new default)** | **32.16 / 32.00** | **0.89** |
| scale 3, noise levels 0.2-0.85, dense sampler | 31.68 | 1.00 |
| scale 3, noise levels 0.2-0.85, 12 steps | 32.51 | 1.00 |
| scale 3, noise levels 0.1-0.9 | 32.69 | 0.89 |
| scale 4, noise levels 0.2-0.85 | 32.27 | 0.89 |
| scale 2, linear schedule (`guidance_schedule="linear"`) | 32.88 | 0.89 |
| scale 3, linear schedule | 32.15 | 0.89 |
| scale 2, CFG-Zero* (`cfg_zero=True`) | 41.00 | 0.89 |
| scale 3, CFG-Zero* | 38.49 | 0.89 |
| scale 2, block 3 left out of the unconditional pass (as MOSS-Image) | 48.26 | 0.89 |
| scale 2, autoguidance (guide: the 4,000-step model) | 33.71 | 0.89 |
| scale 2, autoguidance, linear schedule | 35.88 | 0.89 |
| scale 2, time shift 2 | 34.23 | 0.89 |
| scale 2, Euler, 32 steps | 34.76 | 0.84 |

A remote sub-agent repeated the scale sweep on the default model (`hetero_prob=0.25`, section 11): no guidance
39.87 / 38.91, scale 1.5 35.17, scale 2 33.05 / 32.58 (dense: 32.76), scale 3 35.07, scale 4 40.77.

* Guidance is the largest quality gain of the project: about 8 FID. FID is U-shaped in the scale; with guidance on all
  noise levels the best scale is 2.
* Guidance only between noise levels 0.2 and 0.85 (Kynkäänniemi et al., 2024) allows a higher scale: scale 3 on that
  interval is about 1 FID better than scale 2 everywhere, on both seeds. A linear schedule (weak at pure noise, strong
  near the end) does as well. The interval is the default (`guidance_scale=3`, `guidance_min_t=0.2`,
  `guidance_max_t=0.85` in the configuration).
* The noise mask keeps its place under guidance: within 0.5 FID of the dense sampler for 11% less compute.
* What did not carry over to this scale: leaving a block out of the unconditional pass (MOSS-Image) costs 15 FID with
  6 blocks; CFG-Zero* costs 5-8 FID (it was designed for flow models whose first velocity estimate is poor); the
  time shift that suits 1024-pixel images is wrong for 32-pixel ones; autoguidance with an earlier checkpoint of a
  different run is worse than the unconditional reference.
* Cost: guidance runs a second pass for every token, so a guided image takes about 2.4 times as long (69 against
  29 ms per image in a batch of 100). `guidance_scale=1` gives unguided sampling.

![The same starting noise without guidance (left) and with the default guidance (right)](figures/guidance.png)

## 13. Image quality: training changes

`hydrodiff-s`, 12,000 steps unless stated, each change on its own against the default configuration of section 11;
DPM-Solver, 16 steps, noise mask, 2,000 samples, two sampling seeds. Remote sub-agents trained and measured these
models; the default row was also reproduced locally (same FID without guidance, 39.87).

| Model | No guidance | Scale 2 | Default guidance (scale 3 on 0.2-0.85) |
| --- | --- | --- | --- |
| default | 39.87 / 38.91 | 33.05 / 32.58 | 31.86 / 31.50 |
| **self-conditioning (`self_condition=True`)** | **38.69 / 38.03** | **31.16 / 31.27** | **30.36 / 30.48** (dense 29.72) |
| contrastive flow matching (`contrastive_weight=0.05`) | 43.76 / 43.36 | 36.48 / 36.59 | - |
| velocity prediction (as MOSS-Image) | 39.62 / 38.62 | 33.27 / 33.11 | - |
| noise levels skewed to pure noise (`timestep_mean=0.5`, as MOSS-Image) | 41.46 / 40.34 | 35.52 / 34.91 | - |
| EMA 0.99925 instead of 0.999 | 40.25 | - | 31.90 / 31.72 |
| default, 24,000 steps | 35.89 / 35.24 | 28.98 / 28.35 | **27.45 / 27.20** (dense 26.92) |
| default, 48,000 steps | 33.27 | 26.17 (all levels) | **25.23 / 25.14** |
| default, 48,000 steps, EMA 0.9995 | 33.47 | 26.59 (all levels) | 25.49 / 25.34 |
| default, 48,000 steps, EMA 0.9998 | 33.96 | 27.17 (all levels) | 25.99 / 25.77 |
| self-conditioning, 24,000 steps (local run) | 35.64 | - | 27.52 / 27.11 (dense 27.21) |
| `hydrodiff-b` (7.1M parameters), 12,000 steps | 35.69 / 35.58 | 28.58 / 28.85 | 27.79 / 28.16 |
| dispersive loss, first version (`dispersive_weight=0.25`) | 437 (diverged) | 437 | - |
| all three new losses (first dispersive version) | 393 (diverged) | 392 | - |
| self-conditioning + dispersive loss, normalised (`dispersive_weight=0.25`) | 52.08 | 46.16 (all levels) | 46.17 / 45.14 |

Patch size, at 4,000 steps (a separate pair of runs; FID is higher at this training length):

| Patches | Tokens | Training time | No guidance | Scale 2 | ms / image |
| --- | --- | --- | --- | --- | --- |
| 4x4 | 64 | 56 min | 50.54 | 43.65 / 42.70 | 33 |
| 2x2 | 256 | 204 min | 43.49 | 35.64 / 36.13 | 239 |

* **Self-conditioning** (Analog Bits, Chen et al., 2023): on half of the training steps the model first predicts the
  clean patches without gradients and gets that estimate as an extra input; when sampling, every step after the first
  gets the previous step's estimate, gathered with the active tokens like everything else. It is 1.0-1.9 FID better in
  every setting on both seeds at 12,000 steps and costs nothing at sampling time (one linear layer); training is about
  10% slower (80.6 against 89.4 images per second for the contrastive run in the same container). At 24,000 steps the
  gain is gone (27.52 / 27.11 against 27.45 / 27.20): it speeds up training rather than raising where training ends,
  at least at this scale. It is on in every preset, because it helps short runs and costs nothing at sampling time
  (old checkpoints load without it).
* **Training length** is still the largest lever: 24,000 steps are 4 FID better than 12,000 at every guidance
  setting, and 48,000 steps another 2.2 better (25.23 / 25.14 with the default guidance); the validation loss was
  still falling at 48,000 steps. The interval guidance keeps its 1 FID lead over the best constant scale.
* **A longer EMA does not help** at 48,000 steps: 0.9995 and 0.9998 (MOSS-Image uses 0.9999 for far longer runs)
  are 0.25 and 0.7 FID worse than the default 0.999, and their validation loss is no better.
* Contrastive flow matching costs 4 FID here: with ten classes and batches of 64 the "other" target often has the same
  class, and pushing away from it hurts. The two MOSS-Image training choices do not carry over to 32x32 pixels:
  v-prediction is level with x-prediction, and training on more high-noise levels is 1.6-2 FID worse.
* **Model size and patch size** buy quality at the same price as training length. `hydrodiff-b` at 12,000 steps
  (about twice the compute per step) equals `hydrodiff-s` at 24,000 steps, but samples about twice as slowly. 2x2
  patches are 7-8 FID better than 4x4 at the same step count, but cost 3.6 times the training time and 7 times the
  sampling time; `hydrodiff-s` with 4x4 patches trained for the same time (12,000 steps) is better. The defaults stay
  `hydrodiff-s` with 4x4 patches; more training is the cheapest way to better images.
* The first dispersive loss used the residual stream's mean features without normalising them. The model lowered the
  loss without limit by growing the features, and training diverged. The features are now unit vectors (the loss lies
  in [-8, 0]). The fixed version trains, but is 15 FID worse than self-conditioning alone: at weight 0.25 the
  loss can reach -2, more than ten times the denoising loss (about 0.14), so it dominates training. A much smaller
  weight was not tried; the option stays off.
* The EMA row is the run in which the extra EMAs were capped by a shared warmup (fixed in `train.py`); it compares
  0.999 with 0.99925 only.

## 14. Text-to-image on streamed COCO photos (one epoch)

Setting: one pass over COCO captions (`Multimodal-Fatima/COCO_captions_train`) streamed from the Hub with
`test/train_stream.py`, photos at full size (longest side 640 pixels, no crop), frozen CLIP ViT-B/32 text encoder,
`hydrodiff-s` with `patch_size=32` in pixel space (hardware details omitted). The A/B runs below each train on the
same first 960 images (one 165 MB parquet row group, 32 more images held out for validation) and run two at a time
with a fixed thread setting per run. Validation
loss is on fixed held-out images, noise and noise levels (EMA weights).

### Rules for keeping a change

A change that costs speed, memory or storage is kept only if it buys accuracy that nothing cheaper buys; a change that
costs accuracy is kept only if nothing else can win it back.

### Where the computation goes

| Measurement | Result | Decision |
| --- | --- | --- |
| TAESD latent space (tiny SD autoencoder) | encode 2.2-2.9 s and decode 2.9 s per 640x480 photo in this run, more than the whole training step (0.43-0.59 s) | pixel space with 32x32 patches: no autoencoder to run, store or load |
| bf16 autocast | 14 times slower (6.0 s against 0.43 s per image) in this run | fp32 |
| thread count | higher counts made little difference in this run | modest setting |
| `torch.compile` | not measured | not used |
| streaming memory | `datasets` streaming: 3.2 GB per process and growing; row-group reader with range requests: about 2 GB peak | row-group reader (also counts every downloaded byte) |
| buffered images | float32 pixels: 3.7 MB per photo; uint8: 0.9 MB | uint8 until the step that trains on them |
| fp16 weights on disk | 20.7 to 10.3 MB (transformer), 246 to 123 MB (text encoder); generated images differ by 0.12 of an 8-bit level on average | fp16 storage, fp32 compute |

The byte count of the row-group reader agrees with the network adapter within the HTTP/TLS overhead (165.2 MB counted,
180.8 MB received by the training run), so the full run uses a 0.9 GB payload budget to stay under 1 GB of traffic.

### A/B runs (960 images each)

| Run | Params | Steps | Val loss | Val loss (mixed levels) | Images / s | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (full patch embedding, batch 8) | 5.51M | 150 | 1.027 | 3.29 | 1.27 | - |
| JiT bottleneck `patch_embed_dim=128` | 5.17M | 150 | 0.879 | 2.98 | 1.28 | kept: 14% better, 6% smaller, as fast |
| + `time_shift=2` | 5.17M | 150 | 1.190 | 3.60 | 1.25 | dropped: no gain in CLIP score at chance level (16.2 against 14.5, both below a flat-colour image) |
| `hydrodiff-b` + bottleneck | 10.13M | 150 | 0.830 | 2.87 | 0.73 | dropped: 6% better for 1.75 times the compute and twice the storage; batch 2 is better and faster |
| bottleneck, batch 4 | 5.17M | 263 | 0.904 | 2.90 | 1.03 | - (level with batch 8 within noise) |
| **bottleneck, batch 2** | 5.17M | 495 | **0.782** | **2.74** | 0.87 | kept: 11% better than batch 8 |

With one epoch the data, not the compute, is the scarce resource, and more optimizer steps per image is the cheapest
way to learn more from it: batch 2 beats the twice-as-large model on both accuracy and speed. Its cost (1.5 times the
time per image of batch 8) comes from the fixed per-step work (Muon's orthogonalisation of every weight matrix, the
optimizer and the text encoder call), not from the model.

After 960 images (150-495 steps) none of the runs follows its prompt: the CLIP top-1 rank of the prompt among 32
is at chance, and the images are per-patch colour tiles without structure across patches.

### First full run (shift 1): one epoch of 4,950 images

0.9 GB payload budget: five row groups (796 MB downloaded; the sixth would have passed the budget), 32 images held
out, 4,950 trained once in 2,505 steps (batch 2), 61 minutes at 1.36 images/s. Validation loss 0.571
(EMA) against 0.674 (raw weights): the EMA is the better model. Prompt following on 32 COCO test captions, at the
photos' own sizes (real photos: CLIP score 30.01, top-1 0.875; a flat image of each photo's mean colour: 19.23):

| Sampler (16 steps unless noted) | CLIP score | Top-1 | Top-5 | s / image | Compute |
| --- | --- | --- | --- | --- | --- |
| default (noise mask, guidance 3 on 0.2-0.85) | 15.57 | 0.031 | 0.125 | 3.99 | 0.87 |
| raw weights | 15.77 | 0.031 | 0.188 | - | 0.87 |
| no guidance | 15.07 | 0.031 | 0.125 | 2.57 | 0.87 |
| guidance 2 | 15.34 | 0.031 | 0.125 | 3.74 | 0.87 |
| dense (`adaptive=False`) | 15.52 | 0.031 | 0.156 | 4.11 | 1.00 |
| 32 steps, `reuse=0.25` | 15.71 | 0.031 | 0.156 | 6.54 | 0.69 |

Every setting is at chance (top-1 1/32 = 0.031): the images have natural colours but no layout across patches.

**Diagnosis.** One-step clean-image estimates of noised held-out photos are good up to `t = 0.9` (coherent
photos at `t = 0.3-0.6`, the right blocky layout at `t = 0.9`) but noise-like at `t = 1`. Relative to guessing each
photo's mean colour (1 = no better):

| Model (batch 2) | t = 0.5 | t = 0.9 | t = 0.95 | t = 1 |
| --- | --- | --- | --- | --- |
| shift 1, 960 images | 0.217 | 0.662 | 1.016 | 1.490 |
| shift 1, full run (4,950 images) | 0.178 | 0.446 | 0.780 | 1.439 |
| shift 2, 960 images | 0.227 | 0.556 | 0.911 | 1.739 |
| shift 3, 960 images | 0.240 | 0.517 | 0.796 | 1.594 |
| shift 3 + `terminal_prob=0.05`, 960 images | 0.267 | 0.537 | 0.845 | 1.298 |
| **shift 3 + `terminal_prob=0.1`, 960 images** | 0.258 | **0.498** | **0.781** | **1.289** |

Five times the data barely moves the error at `t = 1`. Two causes: at 640x480 an image at `t = 0.9` still shows most
of its layout, so the logit-normal schedule (which samples `t > 0.95` 0.2% of the time) almost never trains the stage
where layout is made - a resolution shift moves training there (shift 3: 22% lower error at `t = 0.95` from the same
960 images); and no schedule ever samples `t = 1` itself, the state the sampler starts from, so the first estimate,
which sets the layout, maps noise to noise-like patches (the zero-terminal-SNR problem). The uniform validation loss
missed this (it rated shift 2 worse), which is why the earlier shift-2 run was dropped; the trainer now also logs the
error at `t = 0.9` and `t = 1`.

`terminal_prob` (new) gives that share of the training images pure noise. With shift 3 and 10% it is the best at every
high noise level (25% lower error at `t = 0.9`, 23% at `t = 0.95` and 13% at `t = 1` than shift 1) for no extra
compute; the cost is at `t = 0.5`, the detail stage. Its samples from the same 960 images are the first whose colours
follow the prompt (grey-white for "a snowy mountain", orange-brown for "a pizza"), still without layout across
patches. Both are the streaming trainer's defaults; the class default of `terminal_prob` stays 0 so the CIFAR-10
results above are unchanged.

### Final run: shift 3 + `terminal_prob=0.1`

The same data and budget as the first full run (4,950 images trained once, 796 MB downloaded, 67 minutes):

| Full run | t = 0.5 | t = 0.9 | t = 0.95 | t = 1 | CLIP (guidance 3) | CLIP (no guidance) | Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shift 1 | 0.178 | 0.446 | 0.780 | 1.439 | 15.57 | 15.07 | 0.031 |
| **shift 3 + terminal 0.1** | 0.222 | **0.438** | **0.578** | **1.287** | **17.06** | **17.66** | 0.031 |

(Clean-image errors relative to each photo's mean colour on the 32 COCO test photos. At `t = 1` the model knows only
the prompt, so even a perfect model stays above 1 against this per-photo oracle.) Guidance 3 no longer helps at this
stage (17.06 against 17.66 without, for 1.7 times the time per image), but the CIFAR-10 result for guidance is from
far longer training, so the default stays. The prompt now sets colours and coarse layout, but prompt ranking is
still at chance and the CLIP score below that of a flat mean-colour image: one epoch of 4,950 photos is far from
enough for a model that generates objects. The next levers, in order of expected value per training hour, are more images
(each one still lowers the high-noise error), then a larger model once there are enough images to use it.

![One-step estimates of noised COCO test photos from the shift-1 run: real, then noisy and estimated at t = 0.3, 0.6, 0.9 and 1](figures/coco_denoise.png)

## 15. More streamed photos: fine-tuning the one-epoch model

Nothing is stored: photos are streamed into memory, trained on once and dropped, so the amount of data is limited only
by training time. The question becomes what gives the most per training hour. Every run below fine-tunes the section-14
model (`runs/coco/state.pt`) on the COCO rows after the ones it read, so each photo is still seen once (one epoch), and
keeps its 32 held-out validation photos. `--init` loads the weights, EMA and optimizer moments; `--minutes` stops at a
wall-clock budget. The A/B runs had 25 minutes each, two at a time.

### Ideas from the literature

| Idea | Source | Verdict |
| --- | --- | --- |
| Resolution-dependent shift (dynamic resolution) | SD3 (Esser et al. 2024), Flux's `mu` from the sequence length | implemented, on by default for new models (below) |
| Masked training: train on a random half of the tokens | MaskDiT, "Stretching Each Dollar" (CVPR 2025) | measured, dropped |
| Representation alignment to a frozen encoder (REPA) | REPA; PixelREPA (2026) finds plain REPA hurts pixel-space JiT models and needs an adapter | not run: the only local encoder (CLIP ViT-B/32 at the photo's own size) costs about 4x a training step of this 5M model, so it would have to make each photo worth 4x as much |
| Contrastive flow matching, dispersive loss | section 13 | already measured, no gain |
| Larger batch now that photos are unlimited | - | measured, kept batch 2 |

### Fine-tuning learning rate, masking and batch size (equal time)

| 25 min fine-tune | Photos | Val (EMA / raw) | t = 0.9 | t = 1 |
| --- | --- | --- | --- | --- |
| start (section 14 model) | - | 0.904 / 0.938 | 0.434 | 1.527 |
| full learning rate (2e-3 / Muon 0.02), EMA warmup restarted | 1,576 | 0.948 / 0.970 | 0.430 | 1.495 |
| same + 50% masked tokens | 1,930 | 0.994 / 0.969 | 0.436 | 1.505 |
| **0.3x learning rate, EMA continued** | 1,484 | 0.909 / **0.901** | **0.419** | 1.507 |
| 0.1x learning rate, EMA continued | 1,484 | 0.911 / 0.912 | 0.424 | 1.516 |
| 0.3x, batch 4 | 1,668 | 0.906 / 0.898 | 0.424 | 1.513 |
| 0.3x, batch 8 | 1,987 | 0.904 / 0.902 | 0.429 | 1.520 |

* **Re-warming to the full learning rate undoes the decay** the first run ended with: 1,576 new photos left the model
  worse than it started. 0.3x of the peak is the best of the three rates. The fine-tune EMA also has to keep decay 0.999
  from its first step: its usual warmup would replace the averaged weights with the raw ones.
* **Masking is dropped.** Half the tokens made a step only 1.23x faster (with about 300 tokens per photo, the text keys,
  modulation and fixed per-step costs do not shrink), and it was worse on every measure even with 22% more photos.
  Under the keep-only-if-it-pays rule the change was removed from the code.
* **Batch size barely matters at equal time.** Batch 8 is 1.34x faster per photo but no better; batch 2 stays best at
  high noise, where layout is made, so it stays the default.

### Dynamic resolution

`time_shift_base_tokens=300` scales the shift with the square root of the token count, `s = 3 sqrt(n / 300)`, in
training and sampling (an explicit `time_shift` still overrides it). It costs nothing. On the section-14 model, CLIP
scores with the matching shift were level with the fixed shift (1024x768: 17.08 against 17.32; 320x256: 17.03 against
17.00, both within the noise of 32 prompts): the model is too weak for the score to show a difference. It is kept for
the reason SD3 adopted it (at equal noise a larger image keeps more of its signal), and it is on in the model below.

### Final fine-tune: 3 hours, 13,091 new photos

`--init runs/coco/state.pt --minutes 180 --lr 6e-4 --muon-lr 6e-3 --set time_shift_base_tokens=300`, batch 2:
6,586 steps, 1.2 photos per second, 2.46 GB streamed (nothing written to disk). With the first run, 18,041 different
photos, each trained once.

| Model | Val (EMA) | t = 0.9 | t = 1 | CLIP (guidance 3) | CLIP (no guidance) | Top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| section 14 (4,950 photos) | 0.904 | 0.434 | 1.527 | 17.06 | 17.66 | 0.031 |
| **fine-tuned (+13,091 photos)** | **0.638** | **0.364** | **1.434** | **18.31** | **18.10** | 0.031 |

Validation fell steadily for the whole run (0.910, 0.881, 0.838, 0.739, 0.666, 0.638 at 1,200 to 13,091 photos) and
the high-noise error every time, so the model is still far from saturating: more photos remain the best lever.
Guidance helps again (18.31 against 18.10). Prompts now set the colour scheme clearly (green fields, blue-grey snow,
orange pizza) and the patches look like photo texture, but the images still have no objects, the patches do not join
up, the CLIP score is still below a flat mean-colour image (19.23) and prompt ranking is at chance. Generation took
3.1 s per 640x480 image at 16 steps with guidance, 1.9 s without (the same compute as before, 0.87 of a dense
sampler; the measured speed differed from section 14).

![Fine-tuned model, same prompts and seed as the section-14 figure](figures/coco_ft_samples.png)

## Prior work

The three ideas each have close relatives in recent work. The review (2022-2026) shaped the design:

| Idea | Closest prior work | What HydroDiff takes from it |
| --- | --- | --- |
| Non-binary noise mask | Patch Forcing (CVPR 2026), AsyncPatch (2026), SRM (ICML 2025), Diffusion Forcing, MuLAN | Per-token noise levels with per-token conditioning; a cheap difficulty head; confident patches advance faster. Training states must look like sampling states: independent uniform levels per token train badly. |
| Binary update mask | RAS (CVPR 2026), ToCa, DuCa, DyDiT, DiffCR, SparseDiT, TREAD, MaskDiT | Gather only the active tokens; inactive tokens attend through cached keys and values; static shapes per step. |
| MoE denoiser | DiT-MoE, EC-DiT, DiffMoE, Race-DiT, DSMoE, Switch-DiT, DTR, eDiff-I | Fine-grained experts with a shared expert; the strongest small-scale evidence is for experts tied to the noise level, which motivated `moe_routing="time"`. |

Three warnings from the literature changed the user's original ideas:

1. **A learned noise allocation collapses.** A mask that is optimised against the denoising loss learns "add no noise"
   unless the mean noise level is fixed or an ELBO with a KL term is used (MuLAN). HydroDiff therefore does not learn
   where to put noise in training. The mask is applied at sampling time as a per-token *speed*, and training only has to
   cover the states the sampler can produce.
2. **A frozen token with a single global time is out of distribution.** RAS-style skipping reuses stale predictions
   and the model never saw frozen tokens in training. With per-token noise levels a skipped token is simply a token at
   its own noise level, which the model was trained on.
3. **MoE at tiny scale is unproven.** Token-level MoE beats dense models at equal active compute at B scale and above.
   At S scale the clear gains are from timestep specialisation. Both are measured here.

## Design decisions

### Noise mask = per-token speed

The user's description - "predict a mask that will determine how much noise is applied where" - can mean two things,
and both are implemented:

* **Per-token noise level** (`adaptive=True`, the default). The mask is each token's next noise level. A token's speed
  is `max_rate ** (1 - rank)`, where `rank` is the token's uncertainty rank among the tokens that still have noise.
  The surest token moves `max_rate` times faster than the schedule, the least sure one moves with the schedule and
  finishes on the last step.
* **Per-token fresh noise** (`churn`). A share of each token's noise is replaced with fresh noise in every step,
  scaled by the same rank, so the least predictable tokens are the most stochastic.

### Update mask = tokens that still change

* A token that reaches `t = 0` is never run again, so the update mask is exact: skipping it changes nothing about its
  own value. Its keys and values stay in the cache as context.
* `refresh_finished` runs a just-finished token once more at `t = 0`, so its cached keys and values describe the
  clean token, as the model saw clean tokens in training.
* `reuse` additionally lets the surest moving tokens skip one step with their last clean estimate (RAS-style), never
  two steps in a row and never on the step that finishes them.

### Bugs found by review agents

Two agents reviewed and tested the first version. Every training result in this file is from the corrected code.

| Defect | Effect | Fix |
| --- | --- | --- |
| adaLN-Zero init never ran | transformers skips custom-code modules without direct parameters, so the output projection and the modulation kept a random init | zero-init set on the linear layers themselves |
| Long skips connected each layer to itself | `long_skips=True` was only an extra linear map | only the first half of the blocks pushes |
| Top-1 router had no gradient | the normalised weight was exactly 1 | normalise only when `top_k > 1` |
| x-prediction target not clipped | a perfect prediction had loss 0.85 at `t = 0.01` | prediction and target share the clipped `1/t` |
| Image routing saw only active tokens at sampling | routing differed from training | cached router inputs for the whole image |
| FID crashed on SciPy 1.18 | `sqrtm(disp=...)` was removed | plain `sqrtm` with the finiteness fallback |
| `--compare` baseline was not dense | `reuse` stayed on | baseline keeps only `steps`, `solver`, `guidance_scale` |
| `evaluate.py --no-fid` dropped its result (found later by a remote sub-agent) | timing runs were not written to `--results` | the result is written in both paths |

### Resource budget follow-up (2026-12-15)

`hydrodiff/resources.py` applies a portable half-resource policy to CLI CPU threads, supported PyTorch accelerator
allocators, concurrent sampler workers, and streamed image buffers. This is a systems guardrail, not evidence of
better image quality. The cap does not cover all OS/library allocations; buffers also have a one-image minimum. New
research directions: VideoJAM's joint appearance-motion representation suggests testing a motion-aware auxiliary loss
without adding model width; step-by-step verifier/reward work suggests measuring object/count correctness and pairwise
human preference instead of trusting a single aesthetic score. Both are hypotheses for HydroDiff until evaluated on
matched seeds and held-out data. [VideoJAM](https://arxiv.org/abs/2502.02492) [Verify and Reinforce](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Lets_Verify_and_Reinforce_Image_Generation_Step_by_Step_CVPR_2025_paper.pdf)

### Training-default and new model research (2026-12-15)

`train.py` previously stopped after 30 minutes by default and sampled CIFAR examples with replacement. It now defaults
to one shuffled pass, trains the partial final batch, saves the shuffled order/cursor in resumable state, and only uses
step/time limits when explicitly supplied. `train_stream.py` already defaults to one pass with unlimited bytes, images,
and time. This is a default/iterator unit test, not a full optimizer training run.

RAD (arXiv:2611.38485) adds a semantic latent at each denoising step and feeds it back into the denoiser; the paper
reports much faster convergence and fewer parameters on ImageNet plus transfer to text-to-image. Test a tiny compact
representation head (teacher aligned vs internal) before considering larger architecture changes. Qwen-Image-2.1
describes task-specific post-training followed by on-policy distillation and reference KV caching; HydroDiff already
caches clean context K/V, so inspect current paths before optimizing it. These reports are hypotheses only until matched
HydroDiff ablations. [RAD](https://arxiv.org/abs/2611.38485) [Qwen-Image-2.1](https://arxiv.org/abs/2612.18943)

### External review audit and Hydrogen feature transfer (2026-12-15)

Two outside reviews flagged real gaps and speculative avenues. Confirmed: training/evaluation were CPU-only; the CLI now
has explicit device selection and moves only active batches. A tiny forward/backward on the selected accelerator passed;
no large run was launched. Inference now caches exact prompt embeddings, per-layer prompt K/V, and rotary angles. A new
test checks exact same-prompt outputs, prompt-change invalidation, and single projection under CFG. It first found that
inference tensors lack version counters; signatures now retain tensor identity and use version when available. This
proves correctness/reuse, not end-to-end speed; next benchmark latency and peak memory against a no-cache control.
`generate(cache_conditioning=False)` now provides that control; a fixed-seed tiny text-conditioned test is bitwise identical
while confirming projections repeat. Actual speed/memory comparison still requires a useful checkpoint and matched run.

The other ideas are conditional, not immediate fixes. LoRA/few-shot adaptation and Uni-DAD/LogCD distillation need a
useful pretrained teacher; HydroDiff's current checkpoint is not a useful image generator. Uni-DAD's method uses
source/target teachers, distribution matching, and a multi-head GAN, so it is not a lightweight from-scratch recipe.
HierarchicalPrune's INT4 gains are on much larger diffusion models and combine pruning, distillation, and quantization;
quantization on this 5M model is not expected to fix its semantic failure. Progressive-resolution methods report large
results on pretrained FLUX/video systems; HydroDiff has variable-resolution tokens, but no proven mid-trajectory
resolution transfer. Keep these as future, teacher/checkpoint-dependent experiments. [Uni-DAD](https://arxiv.org/abs/2511.18281)
[LogCD](https://openaccess.thecvf.com/content/CVPR2026/papers/Xie_LogCD_Local-to-global_Consistency_Distillation_for_Few-step_Image_Generation_CVPR_2026_paper.pdf)
[HierarchicalPrune](https://arxiv.org/abs/2508.04663) [Fresco](https://arxiv.org/abs/2601.07462)

Hydrogen_v0.5 was inspected from its public main branch. Its model code contains grouped-query attention, causal local
convolutions, and cache eviction; config comments describe session/novelty learning. The repo has no benchmark
log/tests sufficient to independently validate those claims. Transfer candidates: GQA may cut K/V projection and cache
memory for long video, but test backend support and matched quality; local spatial/temporal convolution may add useful
inductive bias, but its 1D causal convolution is not a direct image/video substitute. Do not transfer test-time weight
updates or eviction guarantees: image generation has no corresponding forget-gate bound or validated online update
objective. Its example device picker also omits MPS. [Hydrogen attention/model code](https://github.com/therealtnme/Hydrogen_v0.5/blob/main/hydrogen/modeling_hydrogen.py)
[Hydrogen config](https://github.com/therealtnme/Hydrogen_v0.5/blob/main/hydrogen/configuration_hydrogen.py)

Research priority: benchmark the exact static cache; verify accelerator backends; then test a compact RAD head when a
checkpoint/teacher and held-out prompt suite exist. Keep quantization, LoRA, MoE restructuring, GAN adaptation, and
distributed training behind a useful baseline and matched Pareto evidence.
