# HydroDiff project memory

Update this file when findings, interfaces, or measured results change. Keep claims tied to reproducible evidence; label ideas as untested.

## Goal

Build a small, resource-aware image/video generator that accepts text and image conditions and can later support synchronized audio. Improve fidelity, prompt accuracy, and temporal consistency without claiming success from a training loss alone. Prefer small, paired ablations and held-out evaluation. Never launch long training runs by default.

## Repo and current state

- Python package: `hydrodiff/`; model, config, optimization and generation pipeline are in `modeling_hydrodiff.py`, `configuration_hydrodiff.py`, `optimization_hydrodiff.py`, and `pipeline_hydrodiff.py`.
- Experiments/scripts: `test/`. `test/RESEARCH.md` has measured CIFAR-10 experiments and COCO streamed text-to-image experiments. README summarizes usage and limitations.
- Current main: `61607ef` (`Fine-tune on 13,091 more streamed photos; dynamic-resolution noise shift`). Main has text/image-conditioned image and video pipeline, streamed COCO trainer, CLIP evaluation, mixed-resolution training, and empirical sampler work.
- Remote heads inspected: `main` and `claude/text-video-hydrodiff` both resolve to `61607ef`; `claude/dreamy-wright-zs88g9` resolves to `690123c`. The latter is older. Its unique tip change is a support link; the branch snapshot removes newer pipeline, text/video tests, streamed trainer, evaluation, figures, and research. No unique implementation from it should be merged without reviewing its historical commits individually.
- Mac resource-fork `._*` files may reappear. `.gitignore` ignores `._*`; do not treat those as source. Git emitted a non-monotonic-index warning for a macOS `._` pack sidecar during this clone.

## What code does

- HydroDiff is a rectified-flow transformer. It predicts clean pixel patches, uses per-token noise levels and an uncertainty/noise mask, can skip finished tokens with cached attention keys/values, and supports optional MoE, CFG, self-conditioning, and DPM-Solver++ sampling.
- Text features come from frozen CLIP. The pipeline supports text-to-image, image-to-image, text-to-video, and image-conditioned video according to trained `config.modalities`. Video support is architectural/API-level; useful video generation requires real video training and temporal evaluation. There is no synchronized audio generation path yet. Audio needs an explicit codec/tokenizer or continuous audio representation, temporal conditioning/output heads, aligned audio-video-text data, and sync metrics.
- The README reports an honest baseline: a 5.2M parameter model trained once on 18,041 COCO photos improves held-out denoising metrics and CLIP score, but does not generate recognizable objects; prompt top-1 among 32 is chance (0.031). Do not describe this checkpoint as a useful image generator.
- Measured CIFAR-10 research says: mixed-level noise training is needed for the adaptive noise mask; finished-token skipping is safe; reuse can save compute at adequate step counts; MoE did not help at this scale; self-conditioning helped early training but not later; CFG helped this class-conditional benchmark. These are small CIFAR results, not proof of large-scale photo/video gains.

## Research reviewed (2026-12-15)

- MiniMax H3-Image official release describes text-to-image, multi-reference editing, up to 4K, and a combined post-training recipe (data, RL, fewer sampling steps, positional encoding and deployment). Those quality/speed statements are vendor claims, not an independent apples-to-apples evaluation. Useful lesson: treat high quality as a stack of data, alignment, sampler, and systems work, not a single loss trick. [Official release](https://www.minimax.io/blog/minimax-h3-image)
- Ideogram 4.6 Dev model card describes a 9.3B single-stream flow-matching DiT, joint text/reference/output token processing, Qwen3-VL-8B intermediate hidden states, multi-reference editing, and a 12-step no-CFG preset. Its multi-edit leaderboard is self-reported in the model card; weights have a non-commercial license. This is a capability reference, not a feasible small HydroDiff dependency. [Model card](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) [Inference docs](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md)
- REPA aligns noisy generator hidden states with frozen pretrained vision features and reports much faster DiT/SiT convergence (ICLR 2025). This is the best first transfer to test for data/compute efficiency, but HydroDiff previously measured REPA at about 4x a training step and did not run a quality comparison. Start with a small frozen DINO/CLIP patch feature cache or one auxiliary mid-layer loss; report wall-clock-to-quality and final held-out generation quality. Do not assume headline acceleration transfers to this tiny pixel model. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d9e42b4d7163931f3689d6d6fbaa11d0-Abstract-Conference.html)
- NeurIPS 2025 work says basic REPA can plateau/degrade later and explores early stopping/relational alignment. If REPA is tested, ramp it down or stop it early; compare against a no-REPA control through the same training budget. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c8033b6ed6dad2af747fc8fb48525996-Abstract-Conference.html)
- Human preference / DPO transfers from LLM alignment to image diffusion (Diffusion-DPO; FiFA filters preference examples by margin, text quality and diversity). Candidate only after the base can make recognizable images: rank paired samples on prompt compliance, object/count correctness, realism, and artifact rate; keep a held-out prompt set and regularize to the base to limit reward hacking. A single aesthetic score will reward glossy fake-looking images. [Diffusion-DPO](https://arxiv.org/abs/2311.12908) [FiFA](https://arxiv.org/abs/2410.10166)
- Video denoising loss can miss motion errors. MoGAN reports optical-flow discriminator + distribution-matching regularizer improving motion metrics; DOLLAR combines consistency/score distillation and latent reward tuning; MCM separates motion distillation from image appearance refinement. Transfer idea: separately score frame realism and temporal flow/warp consistency, and use image data for appearance while video data teaches motion. These methods were tested on much larger video models and are not drop-in evidence for HydroDiff. [MoGAN](https://arxiv.org/abs/2511.21592) [DOLLAR](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_DOLLAR_Few-Step_Video_Generation_via_Distillation_and_Latent_Reward_Optimization_ICCV_2025_paper.pdf) [MCM](https://www.microsoft.com/en-us/research/publication/motion-consistency-model-accelerating-video-diffusion-with-disentangled-motion-appearance-distillation/)

## Next work, in order

1. Establish a useful image baseline first. Fix training/evaluation gaps and compare a tiny run on the existing captioned data against clean held-out prompts and images; report CLIP plus a blinded grid and object/count checks. Avoid tuning on the eval set.
2. Try one REPA-style auxiliary objective on a small fixed subset; cache teacher features where storage allows. Compare equal wall-clock runs, trainable parameter count, held-out denoise error, prompt adherence, diversity and visual realism. Remove it if it costs more than it buys.
3. Improve data before model size: exact/near dedupe, image integrity/resolution checks, caption-image agreement, caption diversity, and balanced concept sampling. Keep licensing/provenance and split by source to reduce leakage. Do not blindly use aesthetic filtering; it can create glossy style bias and remove ordinary real-world scenes.
4. For realism, create a fixed challenge set for hands, text, counts, reflections, shadows, object interactions, camera geometry and unusual prompts. Use independent VLM/classifier checks as diagnostics plus human pairwise ratings; no one learned score proves factual accuracy.
5. For video, add a small true video dataset path and test temporal coherence (flow warping, identity drift, flicker) separately from per-frame quality. Add audio only after a stable video pathway and aligned AV data exist; evaluate synchronization and intelligibility separately.
6. Compress only after a quality-capable teacher exists: benchmark smaller width/depth/patch/latent choices, quantization, distillation and adapters at matched quality. Current 5M pixel model is small but not useful; reducing it more is not the current bottleneck.

## Change discipline

- Inspect local instructions and `git status` before edits. Do not overwrite user changes.
- Keep experiments small, fixed-seed, paired, and falsifiable. Avoid large runs unless explicitly requested. A test should exercise real training/inference paths; smoke-only passes do not establish production quality.
- Do not add dependencies, datasets, generated checkpoints, or claim a metric without recording how it was measured.
- Update this memory and `test/RESEARCH.md` when research/measurements change. Push only complete, reviewable changes; distinguish untested proposals from measured wins.
