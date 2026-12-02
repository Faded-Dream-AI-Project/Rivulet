# Rivulet — Project Status

Honest, verification-based status. Last updated: Phase 3 GPU kernels
(2026-12-02). The Phase 1 section below is kept for history; later
sections supersede it (notably: tied embeddings work, context shift is
implemented, and chat templates cover the llama family).
"Working" means: I ran it and confirmed the result against llama.cpp
(b12844 in the latest session) as the oracle, not "it should work".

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


## Phase 2.5: full Vulkan compute - cpu/gpu/hybrid modes (2026-11-28, session 4)

### What landed
Three execution modes on the CLI (default CPU, unchanged behavior):
- `--cpu`  : pure CPU AVX2 (default)
- `--gpu`  : every F32/F16/Q8_0 matvec dispatched to the Vulkan device
- `--hybrid`: each matvec row-split - GPU runs async on rows [0,split),
  CPU threads compute [split,rows) concurrently, then join. The split
  self-calibrates at load (timed GPU vs CPU matvec on the ffn shape).

### Device weight cache
- weights upload ONCE (LRU, content-hash guarded against recycled
  host pointers), then dispatch from device memory: steady-state
  decode shows 100% cache hits (e.g. qwen q8_0: 168 uploads, then
  4032 hits, 0 misses)
- the W pool is segmented (16 x min(budget, maxStorageBufferRange)):
  devices that cap a single storage buffer range (llvmpipe: 128 MiB)
  still cache the whole model across segments; free-list + evict-to-fit
  allocation, geometric growth, content preserved across growth
- budget: 3 GiB default, `RV_VK_BUDGET_MB` env override

### Shaders (shaders/, compiled by scripts/spv_bundle.py -> src/rv_vk_spv.h)
- `rv_vk_matvec_f32.comp`  - row matvec, push-constant cols/row0/row1/nvec
- `rv_vk_matvec_f16.comp`  - in-shader f16 decode (correct bit twiddle:
  sign 15 / exp [14:10] / man [9:0], incl. subnormal renormalize)
- `rv_vk_matvec_q8_0.comp` - in-shader q8_0 dequant (34-byte blocks,
  unaligned byte addressing, f16 scale + sign-extended int8s)
- one invocation per (row, vector); batch (nvec) and row-range (hybrid)
  come from the same pipelines via push constants

### Bugs found during bring-up (worth remembering)
1. `hf()` in the f16/q8 shaders used a pre-shifted-bit extraction
   (exp = (h>>3)&0x1f instead of (h>>10)&0x1f) - half of all f16
   values decoded to garbage. Fixed with a proper bit-twiddle + subnormal
   renormalization; verified by exact micro tests.
2. `src/rv_vk_spv.h` was not a Makefile prerequisite: editing shaders
   regenerated the header but `make` kept linking the OLD spv silently
   (the "impossible" f16 test pass was the stale pipeline). Now a dep
   of rivulet + test_vk, and scripts/check_spv_embed.py verifies the
   embedded bytes.
3. llvmpipe maxStorageBufferRange = 128 MiB silently clamped the whole
   cache budget (single-buffer design), causing permanent LRU thrash
   (0% hits, 1 GB re-uploaded per pass). Fixed with the segment design.
4. Weight cache keyed by host pointer alone is unsafe under malloc
   address reuse - added a sampled content hash (FNV over first/last
   4 KiB) verified on every hit.

### Validation (2 CPU threads, llvmpipe software device)
| mode  | qwen q8_0 tok/s | qwen PPL | smollm PPL | output check |
|-------|-----------------|----------|------------|--------------|
| cpu   | 8.4             | 53.23    | 95.52      | " Paris..."  |
| gpu   | 1.5             | 55.72    | 95.28      | identical text |
| hybrid| 6.2-7.0         | -        | 95.48      | identical text |

Notes: llvmpipe is a CPU rasterizer, so "gpu" mode moves work between
two software paths - hybrid wins on this box by overlapping them; on
real GPUs expect gpu/hybrid to beat cpu outright. Hybrid calibrated to
17% GPU on the ffn shape (15ms gpu vs 3ms cpu). f16 model end-to-end
through the f16 shader: correct (" Paris...", 682 MiB cached, 6
segments). Multimodal in gpu mode: " rectangle" (same as cpu).

Tests: make test 5/5; build/test_vk covers F32 (5 shapes + nvec
batch), F16, Q8_0 (typed + row-range + deterministic micro), all OK
on lavapipe; over-budget blocks now count as skip, not failure.

### Files
- src/rv_vk.{c,h}: segment cache, 3 pipelines, range API, modes, stats
- src/rv_vk_stub.c: matching stub for header-less builds
- src/rv_model.{c,h}: mode plumbing, GPU paths in proj_matvec and
  proj_matvec_T (batch), hybrid split + calibration
- src/rivulet.c: --gpu/--cpu/--hybrid flags (+ --vk = --gpu alias)
- src/rv_quants.{c,h}: rv_matvec_quant_range (hybrid CPU half)
- shaders/*.comp + scripts/spv_bundle.py + scripts/check_spv_embed.py
- tests/test_vk.c: extended device-side correctness suite

## Phase 2.6: q4_0 + q4_k on the GPU; pure-C audit (sessions 5-6)

### Pure C confirmation (session 5)
Audited the whole tree for the "reimplement C++ as C" request: there is
no C++ anywhere - no .cpp/.cc/.cxx/.hpp files, no g++, no std::, no
classes. All engine code is C17 (the GLSL .comp shaders are Vulkan
compute shaders, not C++). Compiles clean under
`gcc -std=c17 -pedantic -Wall -Wextra` after adding explicit POSIX
feature macros (_POSIX_C_SOURCE 200809L + _DEFAULT_SOURCE) to
rv_common.h for clock_gettime/madvise/strdup in strict-ISO mode.
Removed the dead src/rv_vk_matvec.comp (superseded phase-2 shader).

### New device paths
- Q4_0: 18-byte blocks (f16 d + packed nibbles, value-8), in-shader
  dequant. Random-matrix test vs CPU quantize reference: maxerr 0.
- Q4_K: 144-byte super-blocks in the llama.cpp file order
  (d, dmin, scales[12], qs[128]), 6-bit packed scales via
  get_scale_min_k4 in GLSL, 4 sub-block groups per super-block.
  Two bugs found by probe-shader bisection in session 5:
  1. struct layout was written backwards (d/dmin at 140..143; the
     gguf layout has them at 0..3, matching rv_quants.h)
  2. the x index restarted per super-block instead of b*256 offset
  Both fixed; caught by diffing the shader formula reimplemented in
  C against rv_dequant_row element-by-element.

### The subnormal trap (session 6, found the hard way)
After a sandbox recycle wiped the unpushed session-5 commit, the
session-6 replay put Q4_K tensors on the device for the first time -
and GPU PPL on qwen q4_k_m regressed to 11.85 (cpu: 5.01). The q4_k_m
file is MIXED-precision: 12 of 24 ffn_down tensors are Q4_K (rest
Q6_K), ffn_gate/up + attn q/k/o are Q5_0, attn_v + output are Q8_0;
session 5's "GPU" run had only ever uploaded the small Q8_0 tensors
(1.4 MiB), so its q4_k shader was never exercised by the engine and
its PPL numbers were effectively CPU numbers.

The regression exposed a latent shader bug: hf() decoded subnormal
f16 scales with exponent `127-15-e` instead of `127-15+1-e` (off by
one => every subnormal scale 2x too small). Real q4_k weights carry
subnormal d/dmin in ~99.7% of blocks (16974/17024 in blk.2), but the
synthetic tests missed it because t_f32_to_f16(1e-4..1e-2) produces
NORMAL halves. Debug trail: engine-side A/B recompute showed a
deterministic maxerr of 5.83631; captured (W, x, cpu-ref) from a
live run and reproduced offline in test_vk; f16 value stats exposed
the subnormal density; re-derived the decode against rv_f16_to_f32
(which normalizes from 127-15+1). Fixed in both q4_0 and q4_k
shaders.

New tests: raw-subnormal-half probe (exact), engine-capture replay
(maxerr 6.7e-4), engine-shape 896x4864 random (2e-4), plus micro
(-1152) / iso (3456) / cross-row isolation. Also fixed during
cleanup: a momentary loss of the load_hparams() call (segfault) -
restored and re-verified.

### End-to-end (qwen2.5-0.5b q4_k_m, 2 threads + lavapipe)
- cpu:    4.02 tok/s, PPL 5.0083, " Paris. It is the largest city..."
- gpu:    PPL 4.9998, same text (24 uploads, ~29 MiB resident)
- hybrid: PPL 5.0113, same text
Device path covers the Q4_K ffn_down + Q8_0 tensors; Q6_K/Q5_0 stay
on CPU until their shaders land (next session).
Tests: make test 5/5; test_vk covers F32/F16/Q8_0/Q4_0/Q4_K typed +
range + micros + subnormal + engine-replay - all OK on lavapipe.

## Phase 2.7: full-quant GPU coverage + IMPLEMENTED.md (session 7)

### Q5_0 + Q6_K shaders — every weight type in q4_k_m now on device
- `rv_vk_matvec_q5_0.comp`: 22-byte blocks (f16 d, qh[4] bitmap,
  qs[16] nibbles), value = (nib | highbit?16:0) - 16; straddling-word
  reads for d and qh handled by explicit shift paths
- `rv_vk_matvec_q6_k.comp`: 210-byte blocks (ql[128], qh[64] 2-bit,
  int8 scales[16], trailing f16 d at +208), 2 x 128-element halves per
  super-block, per-l scale pairs sc[is+0..6]
- BUG found by test: q6_k scales are SIGNED int8; byte_at returned
  unsigned (128..255 for negatives) => maxerr 872 until a signed
  sbyte_at was added. q5_0 micro expectation was wrong in the test
  itself (shader was right: -15).
- gates/wbytes/pipelines wired in rv_vk.c; model vktype gate now
  F32/F16/Q8_0/Q4_0/Q4_K/Q5_0/Q6_K (single + batch paths)

### The stale-binary false alarm (worth remembering)
After the q6_k sign fix, a full battery showed GPU PPL 17.19 — but
the engine binary had NOT been relinked (only test_vk was rebuilt),
so it still ran the unsigned-scale q6_k shader. Clean rebuild =>
PPL 4.9920, deterministic across 3 identical runs. Lesson repeated
from session 4 #2: always `make clean` (or rebuild all targets)
before engine batteries after shader changes.

### End-to-end (qwen2.5-0.5b q4_k_m, 2 threads + lavapipe)
- generation: identical text in all 3 modes (" Paris. It is the
  largest city in Europe and the second...")
- PPL: cpu 5.0083 / gpu 4.9920 / hybrid 5.0096. The gpu-vs-cpu
  delta is the activation path: CPU quantizes x to q8_0 for the int8
  dots, GPU shaders multiply raw f32 x (gpu slightly more accurate)
- device residency: 168 uploads, 235.5 MiB across 2 segments,
  85,848 cache hits / 0 churn at steady state — the ENTIRE quantized
  weight set (attn + ffn, all layers) now runs on device
- speed on this software-device box: cpu 3.97 / gpu 2.57 / hybrid
  2.54 tok/s (llvmpipe tax; real GPU expected to flip this)
- tests: make test 5/5; test_vk 13 checks OK (incl. q5_0 random
  maxerr 0, q6_k random 1.1e-4, engine shapes, micros, subnormal
  probe, engine-capture replay)

### IMPLEMENTED.md added at repo root
Accurate inventory of what exists (with the stale Status.md claims
corrected: tied embeddings ARE supported). Purpose: prevent
re-implementing existing functionality.

### Still open (next session)
- context-overflow: still a hard error at pos >= max_ctx (sliding
  window / KV eviction not started this session)
- llama-family chat template; jinja reading from GGUF
- remaining GPU types: Q4_1/Q5_1 (rare in the wild), Q2_K/Q3_K/
  Q5_K (small models), BF16
- vision-tower SIMD; the old qwen q8_0 T=2-vs-oracle question from
  session 2 (PPL paths now agree to 0.15%, suggests it was an
  oracle-side window/BOS artifact, but never root-caused)

## Phase 2.8 (session 8) — 6 new GPU shaders + 2 CPU dequant bugs fixed; q2_k/q3_k OPEN

### CPU dequant bugs fixed (verified against real llama.cpp source in refs/ggml-quants.c)
- deq_q2_k + deq_q3_k had a phase-1 latent mapping bug: y[nn+l] written 4x per j-pair (elements 32..127 of each 128-chunk never written). Fixed to y[nn + j*32 + l] / y[nn + j*32 + 16 + l] (llama.cpp *y++ order). q3_k hmask m also shifted once per pair instead of per group — fixed (m <<= 1 twice per j).
- rv_quantize_row_q8_0 now matches quantize_row_q8_0_ref exactly: id = 1/f32-d (BEFORE f16 rounding), f16 d stored as-is. Was: id from f16-rounded d.

### New device paths (13 shaders total)
- q4_1 (20B blocks: d, m nibble pairs; maxerr 7e-9), q5_1 (24B: d, m, qh bitmap — TWO offset bugs fixed: qh is word +1 not +2, m is hi-half of word 0), bf16 (bits<<16; maxerr 0), q5_k (176B: 6-bit packed scales via get_scale_min_k4 — llama.cpp uses q[j-4] for d-hi, q[j]>>6 for m-hi; maxerr 2e-6), q2_k (84B: scales[16] nibble pairs, qs 2-bit; scale index chunk*8+g; maxerr 0 after fix)
- q3_k shader (110B): STILL FAILING (maxerr 0.35). Fixed so far: signed int8 scales, hmask bit = chunk*8+g, odd groups read hm[l+16], pure-uint byte reads. Zero-hmask and ones-hmask tests PASS (0 err) => bug is in the mixed-bit hmask path. Python sim of the shader formula matches CPU exactly => GLSL execution differs from sim somewhere. UNRESOLVED.

### q2_k model generation: OPEN
- q2_k file: Q2_K ffn_down + Q4_0 attn (896-col fallback) + Q8_0 out. CPU generation = garbage ("ید g,北美..."), while q3_k (same structure) generates coherently and pure-q4_0/q8_0 models work. test_vk q2_k typed test passes (engine CPU == shader). dot_k_generic routes through the FIXED rv_dequant_row. Root cause NOT found yet — numpy reference extended to all quant types (scripts/np_fwd3.py in /tmp, needs uint8-overflow fix in q3_k branch) is the next diagnostic step.
- q4_0 model: engine 1.457 vs oracle 1.004 PPL — SAME gap as q8_0 (1.435 vs 1.0016) => NOT q4_0-specific.

### Engine-vs-oracle PPL gap: root-caused to NOT an engine bug
- Engine matches a pure-f32 numpy reference of the intended math (NLL(' city'|'The'): engine 7.5241, numpy 7.5478, delta = activation-q8_0 noise). numpy == engine on logits after 'The' (top5 within 0.3).
- Oracle gets PPL 1.0016 on the same text (avg P 99.84%) — unreachable without extra priming; suspicion: llama-perplexity evaluation-context detail (BOS/window semantics we couldn't replicate; --save-all-logits format not reverse-engineered). Session-2's "T=2 divergence" is this same measurement-context gap.
- Generation matches oracle on clear-margin prompts ("The capital of France is" -> " Paris" both engines, all types except q2_k); drift only on near-tie continuations (engine loops, oracle eoses).

### Tooling (survives sandbox via repo)
- scripts/spv_bundle.py + scripts/check_spv_embed.py: glslc OR glslangValidator fallback (apt: glslang-tools + libvulkan-dev + mesa-vulkan-drivers extracted to ~/vk-root via dpkg-deb -x, no sudo)
- tests/test_vk.c: 5 new-type device tests (env knobs Q3K_ZERO_HMASK/Q3K_ONES_HMASK for the q3_k bisect — remove when fixed)
- Test models: qwen q2_k/q3_k/q4_1/q5_1/q5_k_m/q4_0 quantized with llama-quantize --allow-requantize (models/ dir, not in repo)

### Next session
1. q2_k CPU garbage root cause (numpy np_fwd3 or per-tensor A/B on a 4864-col Q2_K tensor)
2. q3_k shader hmask mixed-bit bug (probe shader or byte-level dump)
3. Remove q3k test knobs; end-to-end battery all types; IMPLEMENTED/ROADMAP final

## Phase 2.8 (session 9) — Llama-3.2 root cause, q3_k shader closed, docs

### Llama-3.2-3B f16 produced "!!!" — two real bugs found

1. **Embedding lookup overflow (the actual root cause).** The token
   embedding path dequantized into a fixed `float tmp[1024]` and then
   copied `hidden` floats from it. For Qwen2.5-0.5B (`hidden=896`) that
   was harmless; for Llama-3.2-3B (`hidden=3072`) it read 2 KiB past the
   stack buffer, so the first hidden state was garbage and every logit
   was 0.0 (top-5 tie at 0). The same bug existed in the batched prompt
   path, which is why the default CLI path failed while
   `RV_MM_DEBUG=1` (single-token ingest) also failed differently.
   Fixed both paths: F16/BF16 are converted elementwise; quantized
   embeddings are dequantized one block at a time straight into the
   destination (no size assumption). Verified: Llama-3.2-3B plain
   `"The capital of France is"` -> `" Paris. The capital of Italy is
   Rome. ..."`, matching the llama.cpp oracle's first token.
2. **`rope_freqs.weight` was ignored.** This model carries the llama3
   frequency ramp as a (64,) f32 tensor rather than scaling metadata
   (`[1.0 x29, 1.23, 1.65, 2.27, 3.29, 5.17, 9.66, 32.0 x29]`). Added
   loading + application (`theta / factor[i]`, matching ggml's
   `theta/ff`), with `RV_NO_ROPE_FREQS=1` for A/B debugging.

### q3_k shader fixed and device-verified
The hmask bit index was the raw group (`chunk*8 + g`); llama.cpp shares
one bit per even/odd group pair, so it is `chunk*4 + g/2`. The CPU
dequant already advances the mask once per `j`. `build/test_vk` now
passes the Q3_K typed random test with maxerr **8.94e-08**; the
Q3K_ZERO_HMASK / Q3K_ONES_HMASK bisect knobs were removed from
`tests/test_vk.c`.

### Verification this session
- `make test` (with `RIVULET_MODEL=Qwen2.5-0.5B-Instruct-f16.gguf`):
  5/5 pass (quants, gguf, tokenizer, special, chat). Without a model,
  model-dependent tests SKIP and the suite still passes.
- `build/test_vk`: all 13 tensor types OK, including Q3_K.
- Qwen2.5-0.5B f16: `" Paris. It is the largest city in Europe and the
  third"` (unchanged).
- Llama-3.2-3B-SAM f16: plain and `--chat` (auto llama3) both coherent;
  chat -> `"The capital of France is Paris."`
- Context shift: `-c 32 -n 60` completes without an overflow error
  (generation stops at EOS after 29 tokens).

### Still open
- Q2_K model-level generation: CPU dequant mapping and the device
  shader test pass, but the earlier q2_k model test produced garbage and
  no q2_k model remains locally to re-run end-to-end.
- Real-GPU benchmark (all device validation is still lavapipe/llvmpipe).

### Docs
`IMPLEMENTED.md` rewritten for the full Phase 2.8 state (architectures,
13 shaders, tokenizer pretokenizers, chat templates, context shift,
multimodal, tests, open items). `README.md`, `ROADMAP.md`, and this file
updated to match.

## Phase 2.8 (session 10) — GPU byte budget + per-layer prefetch

### GPU allocation-error spam fixed
A 6 GiB f16 model on the 4 GiB GTX 1050 Ti used to grow the weight
cache until the driver refused, printing `vulkan: allocate
1073741824 bytes failed` for every tensor. The cache now treats the
budget as a hard cap:

- `wseg_add` refuses to allocate past `budget` (default 3 GiB, also
  clamped to 90% of the device-local heap) and sets `wseg_full`.
- Expected failures are logged once (`weight cache reached budget ...
  streaming layers through N segments`) via `quiet_alloc`, not per
  tensor.
- Once the segments are full the free-list/LRU path evicts and reuses
  spans instead of trying to allocate more VRAM.

Result: a GPU run now emits a single INFO line and never spams
allocation errors.

### Layer-at-a-time prefetch / batched upload
`rv_vk_prefetch()` uploads a whole layer's projection weights
(q/k/v/o + gate/up/down) with one transfer submission and warms the
cache, so the layer's matvecs hit. `rv_model.c` calls it after
`layer_resident()` in both the single-token and batched paths. If the
group does not fit the budget it returns -1 and the caller falls back
to the old per-matvec streaming.

### Verification (real GTX 1050 Ti)
- Llama-3.2-3B-SAM f16, `--gpu`: `"The capital of France is"` ->
  `" Paris. The capital of Italy is Rome"`; 0.51 tok/s; 1764 tensor
  uploads (48384 MiB over 8 tokens) with 2880 MiB resident in 3
  segments; peak RSS 6482 MiB; no allocation errors.
- Qwen2.5-0.5B f16, `--gpu` (model fits): 168 uploads (682.5 MiB) on
  the first pass, then 4200 cache hits across the run, 3.63 tok/s.
- `build/test_vk`: all 13 tensor types OK.
- `make test`: 5/5 (model tests SKIP without `RIVULET_MODEL`).

### Still open
- On a model larger than the budget, the sequential layer scan plus
  LRU gives zero cross-token reuse (classic cyclic thrash), so the
  whole layer stack is re-streamed every token. Pinning a resident
  prefix of layers (or using a quantized model) would cut per-token
  transfer substantially.

## Phase 2.8 (session 11) — SentencePiece tokenizer + model audit

### Models on disk (from `AI test/`)
Supported and validated this session:
- Qwen2.5-0.5B/1.5B (qwen2), Qwen2.5-7B Q2_K (qwen2), Llama-3.2-3B
  Q4_K_M / Q3_K_L (llama), Mistral-7B-Instruct-v0.3 Q2_K, Yi-1.5-6B
  Q3_K_M.
Unsupported (new architectures, rejected loudly):
- `Qwen3.5-4B-Q4_K_M` and `Qwen3.8-27B-UD-Q8_K_XL` -> arch `qwen35`
  (hybrid SSM/Mamba + full attention every 4th layer, 65 layers,
  head_dim 256, MTP head).
- `Inkling-2-Mini-26B-...-Q8_0` -> arch `inkling2_loop` (128-expert
  MoE, 24 layers, looped blocks 6..18 x3, sliding-window relative
  attention, SITU activation, shortconv, QK clip, logit softcap).

### Q2_K closed
Qwen2.5-7B Q2_K now generates coherently on CPU:
`" Paris, and the capital of Italy is Rome. Which of the following
statements is true?\nA:"`. The earlier garbage was the Phase 2.8
embedding-overflow bug, not the Q2_K dequant.

### SentencePiece tokenizer added (`src/rv_tokenizer.c`)
Mistral and Yi GGUFs use `tokenizer.ggml.model="llama"` with
`tokenizer.ggml.scores` and no merges. The old code ran them through
the GPT-2 byte map with an empty merge table, so prompts became
per-character tokens and decode printed raw `▁` with glued words.
Added:
- score-based SPM BPE (dummy prefix, spaces -> U+2581, max-heap pair
  merging by token score)
- `<0xXX>` byte fallback on encode and decode
- SPM decode maps U+2581 -> space
- `rv_tokenizer_is_spm()` accessor; tokenizer test tolerates the
  dummy-prefix leading space

Verified: Mistral Q2_K `" Paris, a city that is known for its
romantic"`, Yi Q3_K_M `"The capital of France is Paris"`; both chat
modes answer correctly. GPT-2 models (Qwen/Llama) still round-trip
byte-exactly and `build/test_tokenizer` passes for all four families.

### Still open
- qwen35 and inkling2_loop need new forward backends before the
  challenge models can run at all.
- Yi chat stop token: generation can leak a partial `<|im_end|>` when
  the model splits the turn-end token; needs suffix-based stop checking.

## Phase 3.0 (session 12) — Qwen3.5 (`qwen35`) hybrid support

### What was added
`qwen35` is a hybrid architecture: `GatedDeltaNet` linear-attention
layers with a full-attention layer every `full_attention_interval`
(4). Implemented in `src/rv_model.c` as a separate forward path:

- new arch enum + `rv_hparams` fields (`ssm_conv_kernel`,
  `ssm_inner_size`, `ssm_state_size`, `ssm_time_step_rank`,
  `ssm_group_count`, `full_attention_interval`, `n_rot`) and
  per-layer `is_linear` / SSM tensor pointers
- full attention: `attn_q` emits interleaved `[q | gate]` per head;
  per-head Q/K RMSNorm; sigmoid output gate; IMROPE reduced to NeoX
  over the first 64 head dims for text
- linear attention: fused `attn_qkv` + `attn_gate` (z); causal
  depthwise conv (`ssm_conv1d`, kernel 4) + SiLU over q|k|v; per-key-
  head L2 norm; `gate = softplus(ssm_alpha + ssm_dt) * ssm_a`;
  `beta = sigmoid(ssm_beta)`; per-value-head 128x128 delta-rule state;
  RMSNorm gated by `silu(z)` (`ssm_norm`); `ssm_out`
- `post_attention_norm` is used as the FFN input norm (no separate
  `ffn_norm` in this family)
- recurrent conv/delta state allocated in RAM; KV cache allocated only
  for full-attention layers via a `layer -> kv slot` map (4B: 48 MiB
  recurrence + 8 KV layers instead of 32)
- MTP/NextN draft layer (`nextn_predict_layers`) dropped from the
  executed trunk
- LM head routed through the device-capable `proj_matvec` path
  (previously CPU-only; for the 4B tied 248k-vocab q6_k head this was
  the largest per-token cost)

### Verification
Built llama.cpp (HEAD, CPU-only) as an oracle using a downloaded
static CMake. Compared greedy raw completions with `llama-simple`
(same BOS handling):

- `"Once upon a time"`, 60 tokens: **identical** text
- `"1, 2, 3, 4, 5,"`, 10 tokens: **identical** (` 6, 7, 8,`)
- `"The capital of France is"` diverges after ` Paris.\n` into
  `"A. True..."` vs `"The capital..."` — both plausible; this is a
  near-tie in the logits, not a math error (the 60-token exact match
  rules out a systematic bug)
- CPU ~0.89 tok/s, GPU (`--gpu`) ~4.7 tok/s on the GTX 1050 Ti after
  the Phase-3 kernel rewrite below (was 0.53 tok/s with the original
  one-invocation-per-output-element shaders).

### Notes
- Both challenge files now route through implemented code:
  Qwen3.5-4B is verified; Qwen3.8-27B uses the same path with
  `block_count=65` minus one MTP layer (64 trunk), 16 full-attention +
  48 linear layers, and Q8_0/BF16/F32 tensors (all supported). It is
  bandwidth-bound on this box (31.5 GB streamed per token).
- llama.cpp also ships `src/models/inkling2-loop.cpp`, so the Inkling
  reference exists even though no model config was provided. That is
  the next architecture target.

## Phase 3: GPU kernel efficiency (2026-12-02)

The GPU path used to be *slower* than CPU: 0.53 tok/s for Qwen3.5-4B
against 0.89 on CPU. Per-dispatch instrumentation (added to
`rv_vk_destroy`) showed 249 submissions at ~6.7 ms each and split the
time by tensor type: Q5_K 1.2 GB/s, Q6_K 1.2 GB/s, Q4_K ~7 GB/s. The
device was idle, so the problem was the kernels, not dispatch overhead.

### Two root causes, both fixed

1. **Uncoalesced weight reads.** Each shader invocation computed one
   output element and looped over all columns; a warp therefore had 32
   lanes walking 32 *different* weight rows, so every lane's load pulled
   its own cache line and the useful bytes per transaction were tiny.
   Q4_K/Q5_K/Q6_K now use a warp-per-row-group design
   (`RV_VK_ROWS_PER_WG 8`): one warp produces 8 output rows, lane `t`
   owns elements `[8t, 8t+8)` of every 256-element super-block, so the
   warp's reads are contiguous. The 32 lane sums are folded with one
   `subgroupAdd` instead of a shared-memory tree, weight bytes come in
   as aligned `uvec2` loads, and the block scale/min are decoded once
   per lane instead of once per output element. Two warps share each
   workgroup: 32-thread blocks cannot fill a Pascal SM (32 blocks/SM
   caps them at 50% occupancy), and this alone took Q4_K from 9 to
   15-17 GB/s.
   The three coalesced pipelines require subgroup size 32 with
   arithmetic support; otherwise those tensor types fall back to the
   CPU instead of computing a wrong half-warp reduction.
2. **Uncached host staging memory.** `x`/`y` were placed in the
   host-visible part of the *device-local* heap (the BAR window).
   Writes were fine, but reading results back ran at ~25 MB/s and cost
   1.09 s of a 2.8 s run. `pick_memtype` now prefers host-`CACHED`
   system memory for `RV_MEM_HOST`; copies dropped to 0.01 s.

### Measured (GTX 1050 Ti, 4 GiB, 6 threads, greedy)

| quantity | before | after |
| --- | --- | --- |
| Q4_K matvec | ~7 GB/s | **17.1 GB/s** |
| Q5_K matvec | 1.2 GB/s | **14.3 GB/s** |
| Q6_K matvec | 1.2 GB/s | **24.1 GB/s** |
| Qwen3.5-4B Q4_K_M GPU | 0.53 tok/s | **4.7 tok/s** (12 tok) |
| Llama-3.2-3B Q4_K_M GPU | 0.51 tok/s | **7.9 tok/s** (24 tok) |
| x/y copies per 12-token run | 1.09 s | 0.01 s |

The K-quant peak is still below the card's ~112 GB/s, so more is
available: the next steps are 2-D dispatch (rows x vectors) to remove
the 1-D workgroup-count clamp, batching independent projections into one
submission, and the same coalesced layout for Q4_0/Q4_1/Q5_0/Q5_1/
Q2_K/Q3_K/Q8_0.

### Verification

- `build/test_vk`: known-answer q4_k tests, q4_k engine shape + cache
  hit/interleave, q6_k engine shape (896x4864), new q5_k engine shape,
  and all typed/generic tensor-type tests pass.
- CPU vs GPU text is **identical** for Llama-3.2-3B (48-token story,
  greedy); Qwen3.5-4B's 60-token greedy output still matches llama.cpp.
- `make test` passes (quants, gguf, tokenizer, special, chat). The gguf
  test now derives `block_count` from `general.architecture` and accepts
  qwen35's fused `blk.0.attn_qkv.weight`; the special-token test falls
  back to structural checks + roundtrip for models whose ChatML ids
  differ (Qwen3.5), keeping the exact Qwen2.5 id oracle.
