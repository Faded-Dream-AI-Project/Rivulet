# Rivulet — Roadmap

## Phase 1 (DONE) — CPU engine
GGUF parse, all llama.cpp quant dequant + matvec, qwen2/llama arch,
tokenizer (83/83 vs llama.cpp), batch ingest, streaming/LRU, sampling.
[Details: Status.md phase-1 section]

## Phase 2 — Vulkan backend + multimodal + model coverage
- [x] 2.0 Vulkan skeleton, F32/F16/Q8_0 shaders, lavapipe verified
- [x] 2.5 cpu/gpu/hybrid modes, segmented weight cache, device LRU
- [x] 2.6 Q4_0/Q4_K shaders, subnormal-f16 fix, strict-C17
- [x] 2.7 Q5_0/Q6_K shaders — full q4_k_m weight set on device
- [x] 2.8 Q4_1/Q5_1/BF16/Q5_K/Q2_K/Q3_K shaders; q2_k/q3_k CPU
      dequant mapping fixes; q8_0 activation quantizer made
      llama-exact
- [x] q3_k shader hmask mixed-bit fix (`bit = chunk*4 + g/2`);
      `build/test_vk` Q3_K now passes (maxerr ~9e-8)
- [x] Multimodal end-to-end (SmolVLM2 image Q&A vs oracle)
- [x] Context shift / sliding KV window (no hard error at `pos >= ctx`)
- [x] Built-in chat templates: raw/chatml/llama3/mistral/gemma/phi3/
      zephyr/alpaca, auto-detection, `--template`/`--system`
- [x] Tokenizer pretokenizer variants: qwen2, llama-bpe (llama3),
      gpt-2; automatic BOS handling
- [x] Architecture expansion: qwen3 (per-head Q/K RMSNorm),
      mistral, yi
- [x] Llama 3.x `rope_freqs.weight` custom RoPE frequency factors
- [x] Embedding lookup fixed for F16/quantized embeddings with
      hidden > 1024 (single + batch paths); this was the Llama-3.2
      "!!!" root cause
- [x] 2.9 GPU weight budget is a hard cap (evict/reuse instead of
      over-allocating) + per-layer batched prefetch; a 6 GiB f16 3B
      model streams on a 4 GiB GTX 1050 Ti with no allocation spam
- [x] Q2_K model-level generation verified (Qwen2.5-7B Q2_K coherent;
      the old garbage was the fixed embedding overflow)
- [x] SentencePiece tokenizer support (`model="llama"`: score-based
      BPE, U+2581 normalisation, `<0xXX>` byte fallback); Mistral and
      Yi now produce correctly spaced text
- [ ] qwen35 (hybrid SSM + attention) architecture — Qwen3.5-4B and
      Qwen3.8-27B challenge models
- [ ] inkling2_loop (MoE + looped blocks + relative attn + SITU)
      architecture — Inkling-2-Mini-26B challenge model
- [ ] real-GPU benchmark (GTX 1050 Ti smoke test done; broader
      cross-GPU/driver benchmark still pending)

## Phase 3 — scale
- MoE architectures, expert streaming, resident routers
- Big-model targets (GLM/DeepSeek/Kimi class)
- Direct AVX2 K-quant kernels (remove dequant-to-scratch)
- Quantized KV / paged KV; tied-embedding numerics audit
- Vision-tower SIMD / batched matmul (currently ~78 s/encode)
- Server / REPL mode; CMake build

## Verification standard
Every "done" item above was run against llama.cpp (b12844 unless noted)
as the oracle: token IDs, PPL windows, greedy continuations, or per-node
numerics. Items marked open have their remaining uncertainty documented
in Status.md / IMPLEMENTED.md.
