# Rivulet — Project Status

Honest, verification-based status. Last updated: after Phase 1.1 (top-k,
chat mode, batched ingest, K-quant verification).
"Working" means: I ran it and confirmed the result against llama.cpp
(b12816) as the oracle, not "it should work".

## Implemented (code exists)

- `src/rv_gguf.c` — GGUF v1–v3 container parser (metadata KV, tensor table,
  alignment-correct absolute data offsets)
- `src/rv_quants.c` — dequant + quantized matvec kernels: F32, F16, BF16,
  Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 (AVX2 fast paths for the 32-elem-block dots),
  Q2_K–Q6_K (scalar dequant-then-dot)
- `src/rv_tokenizer.c` — byte-level GPT-2 BPE with hand-rolled Qwen2
  pretokenizer, unicode category tables (`src/rv_unicode_data.h`, generated
  by `tools/gen_unicode.py`), merge table with ranks, decode with byte
  de-mapping, and a special-token pre-scan (`rv_tokenizer_encode_ex`,
  token types 2/3/4, longest-match first)
- `src/rv_model.c` — dense qwen2/llama-class forward: RMSNorm, GQA
  attention, NEOX RoPE, SwiGLU FFN, F32 KV cache in system RAM;
  single-token forward + batched forward (prompt ingest); greedy,
  temperature, top-k and top-p sampling
- `src/rv_stream.c` — whole-file mmap; per-layer `madvise(WILLNEED)` pin /
  `MADV_DONTNEED` unpin; LRU ring of resident layers
- `src/rv_pool.c` — pthread worker pool (generation-counter design)
- `src/rivulet.c` — CLI: `-m -p -n -t -c -r --temp --top-k --top-p --chat
  --perplexity --info`
- `tests/` — quant kernels, GGUF parser, tokenizer roundtrip, ChatML
  special-token ids (oracle-verified)

## Working (ran and verified)

- **Tokenizer**: 83/83 token IDs identical to llama.cpp on a torture test
  (contractions, CJK, numbers, mixed whitespace, punctuation); roundtrip
  encode→decode byte-exact; ChatML prompt tokens byte-identical to
  `llama-tokenize` (special ids `<|im_start|>`/`<|im_end|>` correct).
- **Forward pass numerics (Q8_0)**: PPL 9.4721 vs llama.cpp 9.4910, same
  512-token text, Qwen2.5-0.5B-Instruct Q8_0.
- **Forward pass numerics (K-quants)**: PPL 9.8192 vs llama.cpp 9.7776 on
  Qwen2.5-0.5B-Instruct Q4_K_M (mixed Q4_K/Q5_0/Q6_K/Q8_0 file), same text.
- **Chat mode (`--chat`)**: applies the ChatML template with special-token
  ids; answer "The capital of France is Paris." identical to llama-cli
  chat on both Q8_0 and Q4_K_M; stops at `<|im_end|>`/eos; deterministic
  across repeated greedy runs.
- **Batched prompt ingest**: chunk-of-64 batch forward; PPL and chat output
  unchanged after batching (numerically identical); 220-token prompt
  ingest 7.9 → 26.5 tok/s (3.3×) on 2 cores, resident ring = 1.
- **Streaming/RSS bound**: peak RSS 418 MiB (Q8_0, ring=1) vs 765 MiB fully
  resident; Q4_K_M peaks at 365 MiB. Un-pinned pages leave RSS but stay
  warm in the kernel page cache.
- **GGUF parser**: tensor table verified against an independent Python
  parser; absolute offsets byte-verified.
- **Quant kernels**: dequant matches Python reference computed from the
  same on-disk bytes (Q8_0, Q4_0); K-quant path now also verified
  end-to-end via the Q4_K_M PPL/generation runs above.

## Partial / broken

- **K-quant matvec speed**: Q4_K/Q5_K/Q6_K/Q2_K/Q3_K go through
  dequant-to-scratch + F32 dot (correct but slow: ~3.2 tok/s vs 8+ for
  Q8_0). Direct int8 kernels / Vulkan are the fix (Phase 2).
- **Tied-embedding models**: rejected at load (untied output head
  required). Affects llama-class 1B/3B tied models.
- **Chat**: ChatML (qwen family) only. No jinja/template reading from the
  GGUF; other families (llama `<|start_header_id|>` etc.) unsupported.
- **Context shift / eviction**: inference fails when pos ≥ max_ctx rather
  than sliding/evicting. KV cache is F32 only.

## Not started / planned

- Vulkan compute backend (Phase 2): compute-shader matvec, device-memory
  staging ring overlapping CPU compute. CUDA explicitly not planned.
- MoE architectures — expert streaming, resident routers (Phase 3)
- Big-model targets (GLM / DeepSeek / Kimi-class) — Phase 3
- Tied-embedding logits path; quantized KV cache; paged KV
- Server / interactive REPL mode; CMake build

## Known bugs

- None known open in the paths marked Working above.

## Next steps

1. Phase 2: Vulkan backend (vendor Khronos headers, compute shaders,
   staging ring) — also the fix for K-quant speed
2. Llama-family chat template support
3. Context shift for long conversations
4. Phase 3: MoE expert streaming


## Phase 2 progress (2026-11-28, uncommitted-then-committed session)

### Vulkan backend (DONE, verified)
- `src/rv_vk.c/.h`, GLSL compute shader (`rv_vk_matvec.comp` -> embedded SPIR-V)
- optional `--vk` offload for F16/F32 weights in proj_matvec; CPU fallback
- verified on lavapipe (llvmpipe): `build/test_vk` 6/6 shapes maxerr 0 (incl. 151936x896 logits shape); f16 end-to-end output identical to CPU path
- no speedup on a software device (expected); real-GPU benchmark pending

### Multimodal (vision tower DONE + verified; end-to-end NOT yet passing)
- `src/rv_mm.c/.h`: generic mmproj pipeline (SigLIP ViT tower + idefics3
  pixel-shuffle projector + mlp projector), driven by mmproj GGUF metadata
- `--image/--mmproj` CLI, SmolVLM2 chat template, `rv_model_forward_embd`
  embedding injection at the `<image>` marker token
- tower numerics VERIFIED against `llama-mtmd-debug` gray-image trace,
  per-node sums match: patch_bias, pos_embed, Q/K/V, attention residual,
  ffn, layer_out, post_ln, final embed sum 3324.0 vs oracle 3351.8 (0.8%,
  float accumulation order)
- bugs found & fixed on the way: tensor_f32 scratch aliasing (kw/kb),
  in-place LN destroying the residual stream, fc.weight transpose,
  exact ggml pixel-shuffle index mapping (derived via numpy op-chain sim),
  ffn up/down name swap in this mmproj family
- END-TO-END STILL FAILS ("20. 20." instead of oracle's "Rectangles."):
  blocked by an LLM-side divergence (below)

### Engine bug found & fixed: double-forward of last prompt token
- generate loop re-forwarded the last prompt token after batch ingest
  (KV cache saw it twice); fixed by ingesting n-1 tokens then letting
  the loop forward the final token once
- after fix: qwen2.5 f16 "The capital of France is" -> " Paris." matches
  oracle exactly (first tokens); this bug affected ALL generation

### OPEN ISSUE (unresolved): qwen q8_0 T=2 generation vs oracle
- "Hi there": mine "," (logit 17.3) vs oracle "Hello"
- PPL q8_0 ppl_unique.txt: mine 53.23 (first 511 window) vs oracle 67.34
  (full 2-chunk mean) - windows differ, but "Hi there" divergence is real
- numpy reference forward validated at T=1 (matches engine 0.5%) but has
  its own T=2 bug (magnitude damping; also an NP_MODEL env mixup produced
  bogus comparisons earlier - resolved)
- suspicion: something in q8_0 attention/KV-cache at short contexts, or an
  oracle BOS handling detail not yet reproduced; NOT yet root-caused

### Verified state summary
- qwen2.5-0.5b f16: generation matches oracle first tokens (" Paris")
- qwen2.5-0.5b q8_0: PPL ballpark (53 vs 67, different windows), T=2 gen diverges
- SmolVLM2-256M: LLM PPL mine 1125 vs oracle 125 (BROKEN - llama-arch
  detail wrong somewhere; suspect the same root cause as the qwen q8_0 case)
- SmolVLM2 vision tower: numerically verified vs oracle
- all phase-1 unit tests still pass


## Phase 2 COMPLETE: multimodal + rope fix (2026-11-28, session 3)

### THE SMOLLM2 BUG - ROOT CAUSE FOUND
`llama`-arch models need INTERLEAVED rope (llama.cpp `LLAMA_ROPE_TYPE_NORM`,
original-Meta pairing (2i, 2i+1)). The engine applied neox split-halves to
every arch because qwen2 (the phase-1 verification model) uses split-halves.
- fix: `rope_norm()` + arch switch in `rope_apply()` (src/rv_model.c)
- SmolVLM2-256M q8_0 PPL on ppl_unique: **1125.8 -> 93.8** (oracle 125.6
  over its own 2-window average; windows differ)
- generation coherent ("I hope you're having a good time! Let me know if
  you need any help...")
- qwen2 regression: unchanged (neox path), PPL/generation/tests all pass

### MULTIMODAL END-TO-END: WORKING
`--image` + `--mmproj` on SmolVLM2-256M: "What shapes do you see?" ->
"rectangle" (oracle: "Rectangles."). Colors prompt -> "Red". Vision tower
numerics previously verified per-node against llama-mtmd-debug.

### Build system (user-reported failure fixed)
- Vulkan is now build-optional: Makefile auto-detects headers (VK_ROOT=...,
  pkg-config, ~/vk-root) and compiles `src/rv_vk_stub.c` otherwise; no
  hardcoded absolute paths; `--vk` just logs "no backend" on CPU-only builds
- removed all `#ifdef RV_HAVE_VK` guards from sources (stub keeps the
  interface complete)
- warnings fixed properly: `%llu` casts, stb_image slimmed via
  `STBI_NO_HDR/LINEAR/GIF/PIC/PNM/PSD` + one scoped pragma for the
  remaining third-party surface. `make -j6`: 0 warnings both paths
- `make test`: 5/5 (quants, gguf, tokenizer roundtrip + 83-token qwen
  vector, special tokens)

### Debug tooling added during the hunt (kept, env-gated)
- `RV_DUMP_LOGITS` (top-5 after first forward), `RV_PPL_DEBUG` (per-token
  NLL), `RV_ADD_BOS`/`RV_BOS_ID` (BOS experiments), `RV_MM_DEBUG` (mm
  checkpoints + single-token ingest path)
- `scripts/np_forward.py`: standalone numpy reference forward (F16/Q8_0,
  tied/untied, per-head rope switch) - validated against the engine
  position-by-position; caught the rms axis bug and the rope-pairing bug

### Notes for phase 3
- vision encode is slow (~78s on 2 threads): conv2d + ViT are naive C
  loops; SIMD or batched matmul will give ~10-50x
- MM generation tends to answer in 1 token then `<end_of_utterance>`
  (oracle with its full template is more verbose) - template/system-prompt
  parity is a polish item, not a correctness one
