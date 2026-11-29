# Rivulet — What Is Implemented

Accurate inventory of the codebase as of Phase 2.7.
Everything listed here was verified by reading the code and, where
marked, by running it. Use this file to avoid re-implementing
something that already exists.

## Layout

- `src/` — all engine code, pure C17 (no C++ anywhere in the tree;
  the `.comp` files are GLSL Vulkan compute shaders, not C++)
- `shaders/` — GLSL compute sources, compiled to SPIR-V and embedded
  as `src/rv_vk_spv.h` by `scripts/spv_bundle.py`
- `tests/` — unit + device tests (`make test`, `build/test_vk`)
- `tools/gen_unicode.py` — generates `src/rv_unicode_data.h`
- `scripts/` — `spv_bundle.py` (shader bundle), `check_spv_embed.py`
  (verifies embedded bytes match the .comp files)

## GGUF container (`src/rv_gguf.c/.h`)

- GGUF v1, v2, v3 parse; metadata KV (string/int/array), tensor table
  with alignment-correct absolute file offsets
- Tensor types understood: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
- `rv_gguf_tensor(gguf, name)` lookup; `nbytes` recomputed from type

## Quant kernels (`src/rv_quants.c/.h`)

- `rv_dequant_row` for ALL of the above types (scalar, exact)
- Quantized row-matvec `rv_matvec_quant` / `rv_matvec_quant_range`
  (range = hybrid split): AVX2 int8 (maddubs) fast paths for
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 + AVX2 FMA for F32/F16/BF16;
  K-quants (Q2_K..Q6_K) go dequant-to-scratch + F32 dot (correct,
  slower — direct K-quant AVX2 kernels NOT implemented)
- `rv_quantize_row_q8_0` (used to quantize activations for int8 dots
  and in tests)
- `rv_f16_to_f32` with F16C fast path + correct bit-twiddle fallback

## Model / forward (`src/rv_model.c/.h`)

- Architectures: `qwen2` and `llama` arch classes (RoPE pairing
  auto-switch: qwen2 = neox split-halves, llama = interleaved NORM)
- Dense transformer forward: RMSNorm, GQA attention, RoPE, SwiGLU
  FFN, biases optional (qwen2/llama both handled)
- F32 KV cache in system RAM, `[n_layers][max_ctx][n_kv_heads][hd]`
- Single-token forward AND batched (chunk-of-64) prompt ingest
- Sampling: greedy, temperature, top-k, top-p (`rv_model_sample`)
- **Tied embeddings supported** (`output.weight` missing -> falls
  back to `token_embd`, same linear layout) — note: early Status.md
  said "rejected at load"; that is stale, tied models work
- Context overflow (pos >= max_ctx) is a hard ERROR, no sliding
  window / eviction yet
- `rv_model_forward_embd`: forward from raw embeddings (used by the
  multimodal path to inject image vectors at the `<image>` marker)
- Debug env hooks: `RV_DUMP_LOGITS`, `RV_PPL_DEBUG`, `RV_ADD_BOS`,
  `RV_BOS_ID`, `RV_MM_DEBUG`

## Multimodal (`src/rv_mm.c/.h`) — WORKING end-to-end

- Generic mmproj pipeline: SigLIP-style ViT tower (conv2d patchify +
  bias, pos-embed, full attention, FFN), idefics3 pixel-shuffle
  projector + mlp projector — driven by mmproj GGUF metadata
- `--image FILE --mmproj FILE` CLI; SmolVLM2 verified: image Q&A
  matches llama.cpp oracle ("rectangle" vs "Rectangles.")
- Vision encode is naive C (slow ~78 s on 2 threads) — SIMD/batch
  matmul NOT implemented

## Streaming / memory (`src/rv_stream.c/.h`)

- Whole-file mmap; per-tensor pin/unpin via madvise WILLNEED/
  DONTNEED; LRU ring of resident layers (`-r N`, default 1)
- Peak RSS on qwen 0.5B q8_0: 418 MiB with ring=1 vs 765 fully
  resident

## Thread pool (`src/rv_pool.c/.h`)

- pthread worker pool, generation-counter broadcast design; used by
  the quant matvec workers and hybrid CPU halves

## Vulkan backend (`src/rv_vk.c/.h`, `src/rv_vk_stub.c`, `shaders/`)

- Build-optional: Makefile auto-detects Vulkan headers (VK_ROOT,
  pkg-config, ~/vk-root); stub keeps the interface otherwise
- Segmented device weight cache: LRU + FNV content hash (first/last
  4 KiB) guarding against host-pointer reuse; free-list allocator;
  multiple storage segments to dodge 128 MiB maxStorageBufferRange
  (llvmpipe); over-budget blocks skipped, not failed
- Weights upload once, dispatch from device memory (steady-state
  decode = 100% cache hits); budget default 3 GiB, env
  `RV_VK_BUDGET_MB`
- Execution modes: `--cpu` (default), `--gpu` (all supported matvecs
  on device), `--hybrid` (row-split GPU-async + CPU-threads overlap,
  self-calibrating split at load), `--vk` = alias for `--gpu`
- Shaders (one invocation per (row, vector), batch + range via push
  constants):
  - `rv_vk_matvec_f32.comp` — F32
  - `rv_vk_matvec_f16.comp` — F16 (in-shader decode, subnormal-correct)
  - `rv_vk_matvec_q8_0.comp` — Q8_0 (34-byte blocks)
  - `rv_vk_matvec_q4_0.comp` — Q4_0 (18-byte blocks) [Phase 2.6]
  - `rv_vk_matvec_q4_k.comp` — Q4_K (144-byte super-blocks, 6-bit
    packed scales) [Phase 2.6]
  - `rv_vk_matvec_q5_0.comp` — Q5_0 (22-byte blocks, qh bitmap) [2.7]
  - `rv_vk_matvec_q6_k.comp` — Q6_K (210-byte blocks, signed int8
    scales, trailing f16 d) [2.7]
  - `rv_vk_matvec_q4_1.comp` — Q4_1 (20-byte blocks) [2.8, tested]
  - `rv_vk_matvec_q5_1.comp` — Q5_1 (24-byte blocks) [2.8, tested]
  - `rv_vk_matvec_bf16.comp` — BF16 [2.8, tested]
  - `rv_vk_matvec_q5_k.comp` — Q5_K (176B, 6-bit packed scales) [2.8, tested]
  - `rv_vk_matvec_q2_k.comp` — Q2_K (84B) [2.8, device test OK but
    q2_k MODEL generation broken on CPU too — open]
  - `rv_vk_matvec_q3_k.comp` — Q3_K (110B) [2.8, STILL FAILING
    maxerr 0.35 — hmask mixed-bit path; zero/ones-hmask pass]
  - Model-side gate routes all 13 types (F32/F16/BF16/Q4_0/Q4_1/
    Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K)
- Model-side gate (`vktype`) currently allows F32/F16/Q8_0/Q4_0/
  Q4_K/Q5_0/Q6_K in both single-token and batch paths, with CPU
  fallback if the device call fails. On qwen q4_k_m this puts the
  ENTIRE weight set on device (~235 MiB, 2 segments, 100% steady-
  state cache hits)
- hf() f16->f32 in-shader decoder is subnormal-correct (this was a
  real bug: subnormal scales decoded 2x too small; q4_k weights are
  ~99.7% subnormal scales — see Status.md Phase 2.6)

## Tokenizer (`src/rv_tokenizer.c/.h`)

- GPT-2 byte-level BPE with hand-rolled Qwen2 pretokenizer,
  unicode category tables, merge ranks
- `rv_tokenizer_encode` (specials not special),
  `rv_tokenizer_encode_ex` (specials encode to single ids),
  `rv_tokenizer_decode` (invalid -> U+FFFD)
- Verified: 83/83 token ids vs llama.cpp on a torture set;
  roundtrip byte-exact

## CLI (`src/rivulet.c`)

```
-m model  -p prompt  -n tokens  -t threads  -c ctx  -r resident-ring
--temp F  --top-k N  --top-p F
--chat                ChatML (qwen) / SmolVLM2 template
--cpu | --gpu | --hybrid | --vk (= gpu)
--image FILE --mmproj FILE
--perplexity FILE     mean NLL over first 512 tokens
--info
```

## Tests (all passing after Phase 2.7)

- `make test`: test_quants, test_gguf, tokenizer roundtrip,
  83-token qwen vector, special tokens — 5/5
- `build/test_vk` (needs a Vulkan device, tested on lavapipe):
  F32 (5 shapes + nvec), F16, Q8_0, Q4_0, Q4_K — typed, row-range,
  deterministic micros, subnormal probe, engine-capture replay,
  engine-shape 896x4864, Q5_0 random+micro, Q6_K random+engine-shape
  — all OK

## Known NOT implemented (don't look for it)

- Direct AVX2 K-quant kernels (K-quants dequant then F32-dot)
- Q3_K shader correctness (hmask bit path; see Status.md 2.8)
- Context-shift / KV eviction / quantized KV / paged KV
- MoE architectures, big-model targets (Phase 3)
- Llama-family chat template (ChatML + SmolVLM2 only)
- jinja/chat-template reading from GGUF metadata
- Server / interactive REPL mode; CMake build (plain Makefile only)
- Vision-tower SIMD (naive loops)
- Real-GPU benchmark (all validation so far on lavapipe/llvmpipe)
