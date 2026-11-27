# Rivulet — Project Status

Honest, verification-based status. Last updated: Phase 1 complete + Phase 1.1 in progress.
"Working" below means: I ran it and confirmed the result, not "it should work".

## Implemented (code exists)

- `src/rv_gguf.c` — GGUF v1–v3 container parser (metadata KV, tensor table,
  alignment-correct absolute data offsets)
- `src/rv_quants.c` — dequant + quantized matvec kernels: F32, F16, BF16,
  Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 (AVX2 fast paths for Q8_0/Q4_0-class dots),
  Q2_K–Q6_K (scalar dequant-then-dot)
- `src/rv_tokenizer.c` — byte-level GPT-2 BPE with hand-rolled Qwen2
  pretokenizer, unicode category tables (`src/rv_unicode_data.h`, generated
  by `tools/gen_unicode.py`), merge table with ranks, decode with byte
  de-mapping
- `src/rv_model.c` — dense qwen2/llama-class forward pass: RMSNorm, GQA
  attention, NEOX RoPE, SwiGLU FFN, F32 KV cache in system RAM, greedy and
  temperature/top-p sampling
- `src/rv_stream.c` — whole-file mmap; per-layer `madvise(WILLNEED)` pin /
  `MADV_DONTNEED` unpin; LRU ring of resident layers
- `src/rv_pool.c` — pthread worker pool (generation counter design)
- `src/rivulet.c` — CLI: `-m -p -n -t -c -r --temp --top-p --perplexity --info`
- `tests/` — quant kernel tests, GGUF parser test, tokenizer roundtrip test
- Build: plain `Makefile` (C17, AVX2 flags), no external dependencies

## Working (ran and verified)

- **Tokenizer**: 83/83 token IDs identical to llama.cpp `llama-tokenize`
  (b12816) on a torture test (contractions, CJK, numbers, mixed whitespace,
  punctuation). Roundtrip encode→decode reproduces input byte-for-byte.
- **Forward pass numerics**: perplexity 9.4721 vs llama.cpp 9.4910
  (llama-perplexity oracle) on the same 512-token text,
  Qwen2.5-0.5B-Instruct Q8_0. The small delta is expected quantization
  noise (both engines quantize activations to Q8_0; rounding differs).
- **Generation**: coherent greedy completions, e.g. "The capital of France
  is" → " located in the center of the country, in the region of Île-de-F..."
  (model is a raw completion; no chat template — see Partial).
- **Streaming/RSS bound**: on this 4.1 GB RAM / 2-core machine,
  `--resident 1` → peak RSS 418 MiB at 7.9 tok/s; fully resident
  (`--resident 24`) → 765 MiB at 9.5 tok/s. The un-pinned pages drop out of
  RSS while staying warm in the kernel page cache.
- **GGUF parser**: tensor count/dims/types/offsets for the Qwen2.5-0.5B
  Q8_0 file verified against an independent Python parser; absolute
  offsets byte-verified (this caught the data-start alignment bug).
- **Quant kernels**: dequant values match Python reference computed from
  the same on-disk bytes (Q8_0, Q4_0); unit tests green.

## Partial / broken

- **`--top-k` flag**: accepted by CLI but IGNORED by the sampler (only
  greedy / temp / top-p are implemented). Fixing in Phase 1.1.
- **K-quant matvec (Q2_K–Q6_K)**: implemented via dequant-to-scratch +
  F32 dot — correct by construction but SLOW (no direct int8 kernels, no
  AVX2). Only dequant paths unit-tested; NOT yet verified end-to-end
  against llama.cpp on a K-quant model file.
- **Prompt processing**: evaluates the prompt one token at a time, so the
  layer ring re-pins every layer per token (slow prompt ingest; generation
  itself is fine). Batching planned in Phase 1.1.
- **Tied-embedding models**: rejected at load with an error (untied output
  head required). Most large models are untied, but llama-class 1B/3B ties.
- **Chat**: no chat-template support at all; raw completion mode only.
  Qwen instruct models produce far better output with their ChatML
  template applied.

## Not started / planned

- Vulkan compute backend (Phase 2): compute shaders for matvec/attention,
  device-memory staging ring overlapping CPU compute. No code yet.
- MoE architectures — expert streaming, resident routers (Phase 3)
- Big-model targets (GLM / DeepSeek / Kimi-class) — depend on Phase 3
- Tied-embedding logits path
- Quantized KV cache; context-length > RAM scenarios (page-able cache)
- Server / interactive REPL mode
- CMake build (plain Makefile only)

## Known bugs

- None known open in what's marked Working. (Four bugs were found and
  fixed during bring-up: GGUF data-start alignment; NEOX RoPE split-half
  pairing; space-prefix in pretokenizer branch 2; thread-pool initial
  dispatch deadlock.)

## Next steps (Phase 1.1)

1. Real top-k sampling (currently ignored)
2. ChatML chat mode (`--chat`) for qwen instruct models
3. Batched prompt evaluation to amortize layer pinning
4. End-to-end K-quant verification vs llama.cpp (Q4_K_M file)
5. Then Phase 2: Vulkan
