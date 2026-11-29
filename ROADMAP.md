# Rivulet — Roadmap

## Phase 1 (DONE) — CPU engine
GGUF parse, all llama.cpp quant dequant + matvec, qwen2/llama arch,
tokenizer (83/83 vs llama.cpp), batch ingest, streaming/LRU, sampling.
[Details: Status.md phase-1 section]

## Phase 2 — Vulkan backend + multimodal
- [x] 2.0 Vulkan skeleton, F32/F16/Q8_0 shaders, lavapipe verified
- [x] 2.5 cpu/gpu/hybrid modes, segmented weight cache, device LRU
- [x] 2.6 Q4_0/Q4_K shaders, subnormal-f16 fix, strict-C17
- [x] 2.7 Q5_0/Q6_K shaders — full q4_k_m weight set on device
- [x] 2.8 Q4_1/Q5_1/BF16/Q5_K/Q2_K shaders + q2_k/q3_k CPU dequant
      mapping fixes + q8_0 activation quantizer made llama-exact
- [~] 2.8 OPEN: q3_k shader (hmask mixed-bit), q2_k model gen garbage,
      engine-vs-oracle PPL measurement gap (root-caused as NOT an
      engine bug — engine matches pure-f32 numpy reference)
- [ ] real-GPU benchmark (user's PC — see IMPLEMENTED.md test list)
- [ ] context-shift / KV eviction (currently hard error at pos >= ctx)
- [ ] llama-family chat template (ChatML + SmolVLM2 only today)

## Phase 3 — scale
- MoE architectures, expert streaming, resident routers
- Big-model targets (GLM/DeepSeek/Kimi class)
- Quantized KV / paged KV; tied-embedding numerics audit
- Vision-tower SIMD (currently naive loops, ~78 s/encode)
- Server / REPL mode; CMake build

## Verification standard
Every "done" item above was run against llama.cpp (b12816) as the
oracle: token IDs, PPL windows, greedy continuations, or per-node
numerics. Items marked OPEN have failing tests documented in Status.md.
