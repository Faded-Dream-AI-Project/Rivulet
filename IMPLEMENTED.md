# Rivulet — What Is Implemented

Accurate inventory of the codebase after Phase 2.8 (last updated
2026-11-30). Everything listed here exists in the tree; items marked
**verified** were run against llama.cpp (b12844) as the oracle. Use this
file to avoid re-implementing something that already exists.

## Layout

- `src/` — all engine code, pure C17 (no C++ anywhere in the tree;
  the `.comp` files are GLSL Vulkan compute shaders, not C++)
- `shaders/` — GLSL compute sources, compiled to SPIR-V and embedded
  as `src/rv_vk_spv.h` by `scripts/spv_bundle.py`
- `tests/` — unit + device tests (`make test`, `build/test_vk`)
- `tools/gen_unicode.py` — generates `src/rv_unicode_data.h`
- `scripts/` — `spv_bundle.py` (shader bundle), `check_spv_embed.py`
  (verifies embedded bytes match the `.comp` files)

## GGUF container (`src/rv_gguf.c/.h`)

- GGUF v1, v2, v3 parse; metadata KV (string/int/array), tensor table
  with alignment-correct absolute file offsets
- Tensor types understood: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
- `rv_gguf_tensor(gguf, name)` lookup; `nbytes` recomputed from type
- Typed metadata getters (`u32`, `i32`, `f32`, `bool`, string, and
  float/string/u32 arrays) with defaults

## Quant kernels (`src/rv_quants.c/.h`)

- `rv_dequant_row` for ALL of the above types (scalar, exact)
- Quantized row-matvec `rv_matvec_quant` / `rv_matvec_quant_range`
  (range = hybrid split): AVX2 int8 (`maddubs`) fast paths for
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 + AVX2 FMA for F32/F16/BF16;
  K-quants (Q2_K..Q6_K) go dequant-to-scratch + F32 dot (correct,
  slower — direct K-quant AVX2 kernels are not implemented)
- `rv_quantize_row_q8_0` matches llama.cpp's reference exactly
  (inverse scale computed before the f16 store)
- `rv_f16_to_f32` with F16C fast path + correct bit-twiddle fallback,
  including subnormal renormalisation; `rv_bf16_to_f32`
- Known-answer regression test for Q3_K in `tests/test_quants.c`
  (`y[0]`, `y[127]`, `y[128]`, `y[144]`, `y[255]`, and row sum)

## Model / forward (`src/rv_model.c/.h`)

- Architecture families: **qwen2**, **qwen3**, **llama**, **mistral**,
  **yi** (all share the same tensor names / SwiGLU / RMSNorm / GQA
  layout; they differ in RoPE pairing and qwen3's per-head Q/K norm).
- **qwen35** (`general.architecture="qwen35"`): Qwen3.5 hybrid
  GatedDeltaNet + periodic full attention. Implemented and verified
  token-for-token against llama.cpp on Qwen3.5-4B-Q4_K_M (60-token
  greedy generations match exactly). Details:
  - layer type from `full_attention_interval`: every Nth layer is full
    attention, the rest are linear attention (`qwen35.ssm.*`)
  - full attention: fused `attn_q` emits interleaved `[q | gate]` per
    head, optional per-head Q/K RMSNorm, sigmoid output gate, IMROPE
    (text-only reduces to NeoX over the first `rope.dimension_count`
    channels, 64 for this family; the remaining head dims pass through)
  - linear attention: fused `attn_qkv` (q|k|v) + `attn_gate` (z),
    causal depthwise `ssm_conv1d` + SiLU over the q|k|v channels,
    per-key-head L2 norm, softplus/log-sigmoid decay gate
    (`ssm_alpha + ssm_dt`, scaled by `ssm_a`), per-value-head
    `head_dim x head_dim` delta-rule recurrence (`ssm_beta`), then
    RMSNorm gated by `silu(z)` (`ssm_norm`) and `ssm_out`
  - no separate pre-FFN norm: `post_attention_norm` normalises the
    post-attention residual and feeds the SwiGLU FFN
  - recursive state (conv history + delta-net matrices) lives in RAM;
    only the 1-in-N full-attention layers get a KV-cache slot, so a
    4B model uses 48 MiB of recurrence state and 8 KV layers instead
    of 32
  - MTP/NextN draft layers (`nextn_predict_layers`) are excluded from
    the executed stack (no speculative decoding yet)
  - batched prompt ingest processes tokens sequentially (the recurrent
    state is inherently sequential); only the last token runs the LM head
- qwen2 and llama are end-to-end verified; qwen3/mistral/yi use the same
  verified forward path and Mistral/Yi are verified with SPM prompts.
- `rv_model_arch_name()` for CLI/info output
- Dense transformer forward: RMSNorm, GQA attention, RoPE, SwiGLU
  FFN, optional Q/K/V biases (qwen2) and per-head Q/K RMSNorm (qwen3)
- The LM head now goes through the same device-capable projection path
  as layer weights (when the head fits the device budget this removes
  the largest per-token CPU cost; it is still tied-embedding aware)
- RoPE:
  - qwen2/qwen3: NEOX split-half pairs `(i, i+dim/2)`
  - qwen35: NeoX over the first `n_rot` dims only (IMROPE text path)
  - llama/mistral/yi: interleaved NORM pairs `(2i, 2i+1)`
  - `rope_freqs.weight` custom frequency factors are loaded once and
    applied as `theta / factor[i]` (llama 3.x llama3-scaling ramp;
    fixes Llama-3.2 models that carry the ramp as a tensor)
  - `RV_NO_ROPE_FREQS=1` disables the factors for A/B debugging
- Tied embeddings supported (`output.weight` missing -> `token_embd`)
- F32 KV cache in system RAM, `[kv_layers][max_ctx][n_kv_heads][hd]`
  (`kv_layers` is `n_layers` for dense models and only the full-attention
  layers for qwen35)
- Single-token forward AND batched prompt ingest (chunks of 64); the
  batch path shares one weight pass across the chunk
- Embedding lookup handles F32, F16, BF16, and every quant type
  block-by-block (no fixed scratch-size assumption; works for hidden
  sizes above 1024)
- **Sliding KV window / context shift**: absolute RoPE positions keep
  increasing; when the physical window fills, the oldest half is
  dropped with one `memmove` per layer (`kv_shift` / `kv_reserve`).
  Long generations no longer error at `pos >= max_ctx`.
- Default runtime context is `RV_DEFAULT_CTX` (8192) in the CLI,
  clamped to the model's training context; `-c` overrides. This avoids
  eagerly reserving tens of GB for a 128k training context.
- Sampling: greedy, temperature, top-k, top-p (`rv_model_sample`)
- `rv_model_forward_embd`: forward from raw embeddings (multimodal
  image-vector injection)
- Debug env hooks: `RV_DUMP_LOGITS`, `RV_PPL_DEBUG`, `RV_ADD_BOS`,
  `RV_BOS_ID`, `RV_MM_DEBUG`, `RV_DEBUG`, `RV_DUMP`, `RV_TRACE`,
  `RV_NO_ROPE_FREQS`

## Tokenizer (`src/rv_tokenizer.c/.h`)

Two families, selected from `tokenizer.ggml.model`:

- **GPT-2 byte-level BPE** (`model="gpt2"`: qwen, llama-3.x, gpt-2):
  hand-rolled pretokenizers selected from `tokenizer.ggml.pre`:
  - `qwen2` (default / qwen family)
  - `llama-bpe` / llama 3 (`\p{N}{1,3}` digit grouping)
  - `gpt-2` (single-digit grouping)
- **SentencePiece** (`model="llama"`/`"spm"`: Mistral, Yi, Llama-2):
  score-based BPE (the GGUF carries `tokenizer.ggml.scores`, not
  merges). Normalises spaces to U+2581 with a dummy prefix, merges the
  highest-scoring adjacent pair via a max-heap, and falls back to
  `<0xXX>` byte tokens. Decode maps U+2581 back to spaces.
- Unicode category tables in `src/rv_unicode_data.h`
- Merge ranks with a hash map; special-token pre-scan with longest
  match (`rv_tokenizer_encode_ex`, token types 2/3/4)
- `rv_tokenizer_decode` (invalid/special -> U+FFFD)
- Metadata/helpers: `rv_tokenizer_eos`, `_bos`, `_vocab_size`,
  `_token_text`, `_find_token`, `_pre`, `_add_bos`
- BOS is added automatically for plain prompts when
  `tokenizer.ggml.add_bos_token` is true
- **Verified**: 83/83 token IDs vs llama.cpp on a torture set;
  Llama-3.2 BPE prompt ids match `llama-tokenize` byte-for-byte;
  roundtrip is byte-exact. SentencePiece roundtrip (Mistral-7B,
  Yi-1.5-6B) is byte-exact modulo the dummy-prefix leading space;
  both models now produce correctly spaced text.

## Chat templates (`src/rv_chat.c/.h`)

- Built-in prompt builders, no jinja interpreter:
  `raw`, `chatml`, `llama3`, `mistral`, `gemma`, `phi3`, `zephyr`,
  `alpaca`
- Auto-detection from the GGUF `tokenizer.chat_template` string plus
  special-token vocabulary markers and architecture
- `--chat` enables the detected template; `--template NAME` forces one;
  `--system TEXT` adds a system turn where supported;
  `--list-templates` prints the list
- Per-template stop-token texts (`rv_chat_stop_texts`) so generation
  stops on `<|im_end|>`, `<|eot_id|>`, `</s>`, `<end_of_turn>`, etc.
- Verified: Qwen2.5 auto-selects ChatML and answers
  "The capital of France is Paris."; Llama-3.2 auto-selects `llama3`
  and answers coherently through `<|eot_id|>`

## Streaming / memory (`src/rv_stream.c/.h`)

- Whole-file mmap; per-tensor pin/unpin via `madvise` WILLNEED/
  DONTNEED; LRU ring of resident layers (`-r N`, default 1)
- Peak RSS on Qwen2.5-0.5B Q8_0: 418 MiB with ring=1 vs 765 MiB fully
  resident
- Persistent tensors (embeddings, output norm/head, all layer norms)
  stay pinned; the rest of each layer is brought in on demand

## Thread pool (`src/rv_pool.c/.h`)

- pthread worker pool, generation-counter broadcast design; used by
  quant matvec workers and the CPU half of hybrid mode

## Vulkan backend (`src/rv_vk.c/.h`, `src/rv_vk_stub.c`, `shaders/`)

- Build-optional: Makefile auto-detects Vulkan via `VK_ROOT`,
  `pkg-config`, or `~/vk-root`; `src/rv_vk_stub.c` keeps the interface
  when headers are absent
- Segmented device weight cache: LRU + FNV content hash (first/last
  4 KiB) guarding against host-pointer reuse; free-list allocator;
  multiple storage segments to dodge small `maxStorageBufferRange`
  (llvmpipe); over-budget blocks are skipped, not failed
- Hard byte budget (`RV_VK_BUDGET_MB`, default 3 GiB, also clamped to
  90% of the device-local heap). The cache never asks the driver for
  more VRAM than the budget: once the segments are full it evicts LRU
  spans and reuses them, so a model larger than VRAM streams layers
  through a fixed set of segments instead of spamming allocation
  errors.
- Per-layer GPU prefetch: at the start of each transformer layer the
  seven projection weights (q/k/v/o, gate/up/down) are uploaded as one
  group with a single transfer submission (`rv_vk_prefetch`), then the
  layer's matvecs hit the cache. This turns ~21 per-tensor uploads per
  layer into one batched transfer. When a layer is larger than the
  budget the prefetch is declined and the caller falls back to
  per-matvec streaming.
- Models that fit in the budget upload once and stay resident
  (steady-state decode = 100% cache hits); models larger than the
  budget stream every token (e.g. a 6 GiB f16 3B model on a 4 GiB
  GTX 1050 Ti runs at ~0.5 tok/s with no allocation spam).
- Execution modes: `--cpu` (default), `--gpu` (all supported matvecs
  on device), `--hybrid` (row-split GPU-async + CPU-threads overlap,
  self-calibrating split at load), `--vk` = alias for `--gpu`
- **Coalesced K-quant kernels** (Q4_K / Q5_K / Q6_K): a warp (32 lanes)
  produces 8 output rows at a time (`RV_VK_ROWS_PER_WG`), each lane
  owning 8 consecutive elements of every 256-element super-block. This
  makes a warp's weight reads contiguous (the original
  one-invocation-per-output-element layout had 32 lanes walking 32
  different rows, so each load pulled its own cache line) and reuses
  the input vector across 8 rows. The 32 lane sums are folded with one
  `subgroupAdd` (GL_KHR_shader_subgroup_arithmetic) instead of a
  shared-memory barrier tree, weight bytes are fetched with aligned
  `uvec2` loads, and the block scale is decoded once per lane. Two
  warps per workgroup (64 threads) recover the warp slots that
  32-thread blocks cannot fill (Pascal allows 32 blocks/SM, so one warp
  per block caps at 50% occupancy).
  Measured on the GTX 1050 Ti: Q4_K 17.1 GB/s, Q5_K 14.3, Q6_K 24.1
  (previously 1.2 GB/s for Q5_K/Q6_K). `rv_vk.c` grows the workgroup
  count accordingly (`wg_rows()` returns 0 for the generic layout) and
  falls back to CPU for these three types if the device's subgroup size
  is not 32 or lacks subgroup arithmetic, so an older driver cannot
  silently compute a half-warp reduction.
- Per-dispatch accounting (`rv_vk_destroy` at verbose level): total
  submit+wait, cache-lookup and x/y-copy time, plus a per-tensor-type
  breakdown of calls, seconds, ms/call, total GB and achieved GB/s.
  This is what identified the Q5_K/Q6_K bottleneck.
- `x`/`y` staging buffers prefer host-**cached** system memory
  (`pick_memtype`, `RV_MEM_HOST`). Reading results back out of the
  uncached device-local BAR window ran at ~25 MB/s and cost ~40% of a
  token; preferring `HOST_CACHED` dropped the copy time from 1.09 s to
  0.01 s over a 12-token run.
- 13 shaders, batch + range via push constants (Q4_K/Q5_K/Q6_K use the
  warp-per-row-group layout above; the rest use one invocation per
  `(row, vector)`):
  - `rv_vk_matvec_f32.comp` — F32
  - `rv_vk_matvec_f16.comp` — F16 (subnormal-correct in-shader decode)
  - `rv_vk_matvec_bf16.comp` — BF16
  - `rv_vk_matvec_q8_0.comp` — Q8_0 (34-byte blocks)
  - `rv_vk_matvec_q4_0.comp` — Q4_0 (18-byte blocks)
  - `rv_vk_matvec_q4_1.comp` — Q4_1 (20-byte blocks)
  - `rv_vk_matvec_q5_0.comp` — Q5_0 (22-byte blocks, qh bitmap)
  - `rv_vk_matvec_q5_1.comp` — Q5_1 (24-byte blocks)
  - `rv_vk_matvec_q4_k.comp` — Q4_K (144-byte super-blocks)
  - `rv_vk_matvec_q5_k.comp` — Q5_K (176-byte super-blocks)
  - `rv_vk_matvec_q6_k.comp` — Q6_K (210-byte blocks, signed scales)
  - `rv_vk_matvec_q2_k.comp` — Q2_K (84-byte super-blocks)
  - `rv_vk_matvec_q3_k.comp` — Q3_K (110-byte super-blocks,
    llama.cpp hmask bit layout)
- Model-side gate routes all 13 types in both single-token and batch
  paths, with CPU fallback if the device call fails
- Q3_K hmask fix (Phase 2.8): the shader now uses
  `bit = chunk*4 + g/2`; the CPU dequant advances the mask once per
  `j`. `build/test_vk` passes Q3_K random/typed tests (maxerr ~9e-8)
- F16 decoder in-shader is subnormal-correct (the earlier 2x-too-small
  subnormal bug is fixed in all shaders)

## Multimodal (`src/rv_mm.c/.h`)

- Generic mmproj pipeline: SigLIP-style ViT tower (conv2d patchify +
  bias, pos-embed, full attention, FFN), idefics3 pixel-shuffle
  projector + MLP projector — driven by mmproj GGUF metadata
- `--image FILE --mmproj FILE` CLI; SmolVLM2-256M verified: image Q&A
  matches the llama.cpp oracle ("rectangle" vs "Rectangles.")
- `stb_image` is vendored (header-only) for PNG/JPEG decode
- Vision encode is naive C (slow, ~78 s on 2 threads); SIMD/batched
  matmul not implemented

## CLI (`src/rivulet.c`)

```
-m model  -p prompt  -n tokens  -t threads  -c ctx  -r resident-ring
--temp F  --top-k N  --top-p F
--chat  --template NAME  --system TEXT  --list-templates
--cpu | --gpu | --hybrid | --vk (= gpu)
--image FILE --mmproj FILE
--perplexity FILE     mean NLL over the first 512 tokens
--info
```

## Tests / verification (Phase 2.8 state)

- `make test`: test_quants, test_gguf, test_tokenizer, test_special,
  test_chat — 5/5 pass. Model-dependent tests use `RIVULET_MODEL`,
  argv, or `models/` and SKIP cleanly when no model is present.
- `build/test_vk` (Vulkan device, lavapipe in this environment):
  F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K
  typed tests, row-range/hybrid, deterministic micros, subnormal probe,
  engine-capture replay, engine-shape 896x4864, batch (`nvec`) —
  all OK. Q3_K maxerr 8.94e-08.
- End-to-end, Qwen2.5-0.5B-Instruct f16:
  `"The capital of France is"` -> `" Paris. It is the largest city in
  Europe and the third"`; ChatML -> `"The capital of France is Paris."`
- End-to-end, Llama-3.2-3B-SAM f16 (28 layers, hidden 3072, 24/8
  heads, 128k training ctx, `rope_freqs.weight` present):
  plain -> `" Paris. The capital of Italy is Rome. ..."`;
  `--chat` (auto llama3) -> `"The capital of France is Paris."`
- Context shift: `-c 32 -n 60` on Qwen f16 completes without an
  overflow error (generation ended at EOS after 29 tokens).
- PPL (Qwen2.5-0.5B-Instruct, historical measurements):
  Q8_0 9.4721 vs oracle 9.4910; Q4_K_M 9.8192 vs 9.7776.

## Known NOT implemented / open (don't look for it)

- Direct AVX2 K-quant kernels (K-quants dequant then F32-dot)
- Q2_K **model-level** generation: the CPU dequant mapping and the
  device shader tests pass, but the previous q2_k model test produced
  garbage and no q2_k model remains locally to re-run end-to-end.
  Treat Q2_K end-to-end as unverified until a model is tested.
- jinja chat-template interpreter (only the eight built-ins)
- Context shift is a sliding window, not a paged/quantized KV cache;
  it keeps the newest `max_ctx` positions and re-rotates nothing
  (absolute RoPE positions are preserved)
- MoE architectures and big-model targets (Phase 3)
- Server / interactive REPL mode; CMake build (plain Makefile only)
- Vision-tower SIMD (naive loops)
- Real-GPU benchmark (validation so far is on lavapipe/llvmpipe)
