# HydroDiff completion tracker

Mission checklist. `VALIDATED` requires measured model results, not only passing code/tests. User explicitly authorized pushing every successful change; keep commits scoped and never create releases or billable resources.

| Requirement | Status | Missing / next | Correctness test | Effectiveness experiment | Result / disposition / blocker |
|---|---|---|---|---|---|
| Recognizable image generation | IN PROGRESS | Improve semantic/layout quality | Full image generation/import/checkpoint tests | Matched seeds, held-out prompts/data, human + semantic metrics | Existing 5.2M checkpoint is not useful; no local checkpoint/data |
| Prompt/object/count/relation/style fidelity | NOT STARTED | Eval set + semantic training | Prompt conditioning tests | Object/count/relation/style benchmark, multiple seeds | No credible model comparison available |
| Laplace timestep sampling | IMPLEMENTED | Matched model run | Config/distribution/gradient tests | Same init/data/epoch, logit-normal vs Laplace | 68-test suite passed previously; quality unmeasured; default unchanged |
| TREAD-like routed training | IMPLEMENTED | Matched model run | Token/gradient/eval equivalence tests | Quality + throughput at same budget | Tiny CPU microbench ~11% faster; quality unknown; disabled by default |
| Few-shot / semantic teacher representation | NOT STARTED | Obtain suitable teacher/checkpoint | Alignment/adapter tests | Data/parameter/quality ablation | No useful teacher/checkpoint |
| Data selection / sample efficiency | NOT STARTED | Selection pipeline | Dedupe/selection tests | Random vs diverse/difficulty subsets, equal budgets | No dataset/checkpoint |
| Training defaults/resume/resource policy | TESTED | Backend matrix | Full pass/resume/resource tests | Throughput/memory across supported backends | Default full pass, half-resource policy; accelerator RNG replay checked |
| Conditioning cache | IN PROGRESS | Benchmark trained model, memory, larger sizes and video | Exactness/invalidation tests | On/off latency, memory, batch/resolution/video | Random tiny model: bitwise equal; CPU 14.5% and MPS 20.2% lower median latency, 5 samples; broader behavior unmeasured |
| Accelerator + FP32/FP16/BF16 | IN PROGRESS | Test optimizer/resume, precision parity, speed and memory on each backend | Finite gradients/output equivalence | Speed/memory/numerical quality per supported backend | MPS one-step FP32/FP16/BF16 forward-backward finite; CUDA/XPU unavailable; full matrix absent |
| Compression/distillation/parameter sharing | NOT STARTED | Useful trained teacher/checkpoint | Export/load/quant tests | Quality-resource Pareto | No suitable checkpoint |
| Real video loader/training/checkpoint | NOT STARTED | Clip/caption data interface | Fixture + train-resume integration | Trained video quality | No local video data/checkpoint |
| Per-shot prompt/camera/cut/style controls | IMPLEMENTED | Train/eval learned control; camera controls not implemented | Storyboard API + live tiny pipeline tests | Prompt and identity/camera benchmark | API composes chunks/shared style text; learned consistency not demonstrated |
| Long video/memory/duration limit | NOT STARTED | Long-context training + metrics | Memory/stream tests | Quality vs horizon and drift | No validated video model/data; no limit claimed |
| Audio and synchronized AV | NOT STARTED | Codec, stream, aligned AV data | Codec/conditioning/sync tests | Audio quality, intelligibility, AV sync | No audio path/data/checkpoint |
| Image/video/audio evaluation suite | IN PROGRESS | Image broadening; add video/audio metrics | Metric fixture tests | Held-out multi-seed + human review | Image FID/CLIP exists; video/audio suite absent |
| Full deployed size/resources/scalability | NOT STARTED | Count encoders/codecs and profile | Load/peak-memory tests | Quality vs params/data/latency/memory | Full-system figures absent |
| Test integrity / regression sensitivity | IN PROGRESS | Mutation-check new behavior tests; audit existing claims | Each test must fail for a plausible injected fault or use an independent oracle/control | Tests must establish stated effect; experiments establish quality/resource claims | Policy + AST tripwire added; Pareto, adaptive-skip, video-anchor, text-cache, half-resource, training-resume, and RNG-restore mutations detected; suite 74 passed; broader audit remains |
| Docs/tracker accuracy | IN PROGRESS | Maintain with every result | Link/CLI checks | Audit claims against artifacts | Sources in README/RESEARCH; tracker maintained; full suite 74 passed |

## Execution order

1. Run current tests and inspect actual model/trainer/evaluator behavior.
2. Identify locally available datasets/checkpoints/backend support without exposing identifying device details; do not download large assets by default.
3. Fix high-impact correctness gaps and establish small integration checks.
4. Add a genuine video path and horizon evaluation only if data/dependencies are available; otherwise implement fixture-tested interfaces and mark model validation blocked.
5. Implement audio only with a real codec/data route; no placeholder claims.
6. Run matched experiments, preserve negative results, update this table and docs. Push successful, reviewable changes; user explicitly authorized pushes.
