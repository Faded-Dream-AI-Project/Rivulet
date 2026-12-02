# Rivulet

Rivulet is an inference engine built for machines that shouldn't be able
to run modern large models, but can. Instead of loading a whole model
into memory, Rivulet streams it through your hardware one layer at a
time, optimizing for the fastest possible layer loading. Your RAM is
spent on what matters: a large context window.

- Runs in a few hundred MiB of RAM with a small resident ring (or uses
  the whole model when it fits)
- Layer-by-layer weight streaming instead of full-model residency
- Large context kept in system RAM, with a sliding KV window for
  generations longer than the configured context
- Pure C17 engine: no C++ and no runtime dependencies on CPU builds
- Optional Vulkan compute offload (`--gpu`, `--hybrid`)

## Status: Phase 2.8 — CPU + Vulkan + multimodal

Rivulet implements the full inference pipeline in C17 and is verified
against llama.cpp as the reference oracle. Current coverage:

| Area | What works |
| --- | --- |
| Architectures | qwen2 / qwen2.5, qwen3, qwen3.5 (`qwen35` hybrid), llama 2/3.x, mistral, yi |
| Tensor formats | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Prompt ingest | single-token and batched (chunks of 64) |
| Sampling | greedy, temperature, top-k, top-p |
| Chat | built-in raw, ChatML, Llama-3, Mistral, Gemma, Phi-3, Zephyr, Alpaca; auto-detected, `--template` / `--system` overrides |
| Long context | sliding KV window / context shift (oldest half evicted) |
| GPU | Vulkan compute for all 13 tensor types, GPU/hybrid modes, segmented weight cache; warp-per-row-group kernels for Q4_K/Q5_K/Q6_K (Qwen3.5-4B reaches 4.7 tok/s and Llama-3.2-3B 7.9 tok/s on a GTX 1050 Ti, ~5-15x the CPU path) |
| Multimodal | mmproj vision tower + embedding injection (SmolVLM2 verified) |
| Tokenizer | byte-level BPE with qwen2 / llama3 / GPT-2 pretokenizers, special tokens, BOS handling |

### Verified against llama.cpp (b12844)

| Check | Rivulet | llama.cpp (oracle) |
| --- | --- | --- |
| Tokenizer torture set (contractions, CJK, whitespace, numbers) | 83/83 ids identical | reference |
| Llama-3.2 BPE prompt ids | identical (BOS added per metadata) | reference |
| Perplexity, Qwen2.5-0.5B Q8_0, same 512-token text | **9.4721** | 9.4910 |
| Perplexity, Qwen2.5-0.5B Q4_K_M, same text | **9.8192** | 9.7776 |
| Greedy "The capital of France is" (Qwen f16) | " Paris. It is the largest city..." | same first tokens |
| Greedy "The capital of France is" (Llama-3.2-3B f16) | " Paris. The capital of Italy is Rome..." | " Paris." |
| Chat, Qwen auto-ChatML | "The capital of France is Paris." | same |
| Chat, Llama-3.2 auto-Llama-3 | "The capital of France is Paris." | coherent |
| Greedy 60 tokens, Qwen3.5-4B Q4_K_M | identical text | reference |
| Mistral-7B / Yi-1.5-6B SPM prompts | " Paris...", "The capital of France is Paris" | coherent |
| Context shift, `-c 32 -n 60` | completes, no overflow error | — |
| Peak RSS, Qwen2.5-0.5B Q8_0, ring = 1 | **418 MiB** | 765 MiB (all resident) |

The perplexity delta is the expected activation-quantization noise in
the quantized matvec kernels (both engines quantize activations; the
rounding details differ slightly).

## The streaming design

All tensor data lives in a read-only `mmap` of the GGUF file. The
streamer controls residency per layer:

- **pin** — `madvise(MADV_WILLNEED)` (kernel readahead), then touch one
  byte per page so the mapping materializes and RSS is accounted.
- **unpin** — `madvise(MADV_DONTNEED)`: our pages drop out of RSS, but
  the kernel page cache keeps the bytes warm, so refaults are nearly
  free.
- A ring of `--resident N` layers stays pinned; the least-recently-used
  ring member is evicted when the walker advances.

This gives a hard RSS bound: model bytes resident ≈ N layers +
embeddings + output head, while a large KV cache (context) can safely
own the rest of RAM.

On the GPU the same idea applies to VRAM. `--gpu` keeps weights in a
segmented device cache with a hard byte budget (`RV_VK_BUDGET_MB`,
default 3 GiB, clamped to 90% of the device-local heap). When a layer
is needed it is uploaded as one batched transfer and its matvecs run
from VRAM; when the budget is full the least-recently-used spans are
reused. A model that fits stays resident (100% cache hits); a model
larger than VRAM streams layers without ever over-allocating.

Measured on a 2-core AVX2 machine, Qwen2.5-0.5B-Instruct Q8_0, 24
generated tokens:

| resident layers | peak RSS | speed |
| --- | --- | --- |
| 1 | 418 MiB | 7.9 tok/s |
| 4 | 463 MiB | 8.0 tok/s |
| 24 (all) | 765 MiB | 9.5 tok/s |

GPU, `--gpu` on a GTX 1050 Ti (4 GiB), greedy, 6 threads:

| model | weights | CPU | GPU |
| --- | --- | --- | --- |
| Llama-3.2-3B-Instruct Q4_K_M | 2.0 GiB | 0.5 tok/s | **7.9 tok/s** |
| Qwen3.5-4B Q4_K_M (`qwen35`) | 2.6 GiB | 0.9 tok/s | **4.7 tok/s** |

The K-quant kernels (Q4_K/Q5_K/Q6_K) process 8 output rows per warp with
contiguous weight reads and a subgroup reduction, two warps per workgroup
(half-occupancy 32-thread blocks were the earlier limit). Larger dense
models remain bound by storage: this machine's disk reads at ~535 MB/s,
so a 27B Q8 file (31 GB) needs ~60 s of I/O per token no matter how fast
the kernels are.

## Build

Requires a C17 compiler and `make`. The CPU build has no external
libraries. Vulkan is detected automatically (via `pkg-config`, `VK_ROOT`,
or `~/vk-root`); without Vulkan headers the engine still builds and runs
on CPU.

```sh
make                  # build/rivulet
make test             # unit tests (quants, gguf, tokenizer, chat)
make build/test_vk    # Vulkan device tests
./build/test_vk
```

Model-dependent tests look for `RIVULET_MODEL`, an argv path, or a file
under `models/`, and skip cleanly when none is present.

## Usage

```sh
# plain generation
./build/rivulet -m model.gguf -p "The capital of France is" -n 64

# chat (auto-detected template)
./build/rivulet -m model.gguf --chat -p "What is the capital of France?"

# force a template / system prompt
./build/rivulet -m model.gguf --template llama3 --system "Be concise." \
    -p "Explain RoPE in one sentence."

# list built-in templates
./build/rivulet --list-templates

# perplexity of a text file (mean NLL over the first 512 tokens)
./build/rivulet -m model.gguf --perplexity text.txt

# speed/memory tradeoff: keep 4 layers resident
./build/rivulet -m model.gguf -p "hello" -r 4

# sampling
./build/rivulet -m model.gguf -p "hello" --temp 0.7 --top-p 0.9

# long generation: the KV window slides instead of erroring
./build/rivulet -m model.gguf -p "..." -c 4096 -n 2000

# Vulkan
./build/rivulet -m model.gguf -p "hello" --gpu
./build/rivulet -m model.gguf -p "hello" --hybrid

# multimodal (mmproj + image)
./build/rivulet -m smolvlm.gguf --mmproj mmproj.gguf \
    --image photo.png --chat -p "What do you see?"
```

The default runtime context is 8192 tokens (clamped to the model's
training context) because the KV cache is allocated eagerly; pass `-c`
to change it.

## Supported models and formats

- **Architectures**: qwen2 / qwen2.5, qwen3, llama 2/3.x, mistral, yi,
  and qwen3.5 (`qwen35`). The first five share one dense tensor layout;
  unknown architectures are rejected loudly rather than producing
  garbage. Qwen2.5, Llama 3.x, Mistral and Yi are verified end-to-end;
  qwen3 uses the same forward path but was not run end-to-end here.
- **Qwen3.5 hybrid** (`qwen35`): GatedDeltaNet linear-attention layers
  interleaved with periodic full attention, fused QKV + gate
  projections, causal conv + SiLU, per-head L2 norm, delta-rule
  recurrent state, and a per-head output gate. Verified token-for-token
  against llama.cpp on Qwen3.5-4B-Q4_K_M (60-token greedy match). Only
  the full-attention layers allocate KV cache; the rest keep compact
  recurrent state in RAM. MTP draft layers are skipped.
- **Quantization**: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
  Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
- **Chat templates**: raw, ChatML, Llama-3, Mistral, Gemma, Phi-3,
  Zephyr, Alpaca, with automatic detection from GGUF metadata and
  vocabulary.
- **Multimodal**: mmproj GGUF files using the SigLIP + idefics3
  pixel-shuffle projector layout (SmolVLM2 verified).

## Limitations

- Q2_K model-level generation is verified (Qwen2.5-7B Q2_K produces
  coherent text on CPU); the earlier garbage was the embedding-overflow
  bug fixed in Phase 2.8.
- K-quant CPU matvec is dequant-then-F32-dot (correct, slower than the
  int8 fast paths); direct K-quant SIMD kernels are future work.
- Chat templates are built-in C builders, not a jinja interpreter.
- The sliding KV window keeps the newest positions; it is not a paged or
  quantized KV cache.
- Vision encoding is naive C and slow (~78 s per image on 2 threads).
- MoE models and the very large (GLM/DeepSeek/Kimi-class) targets are
  Phase 3.
- A model larger than the GPU weight budget streams its layers every
  token: a 6 GiB f16 3B model on a 4 GiB GTX 1050 Ti runs at ~0.5
  tok/s. It does not error or over-allocate, but it is transfer-bound;
  quantized weights fit far more of the model and run much faster.
- Device validation covers lavapipe/llvmpipe plus a GTX 1050 Ti
  (Vulkan 1.3); broader GPU/driver coverage is still welcome.

## Roadmap

See [ROADMAP.md](ROADMAP.md). Phase 2 (Vulkan + multimodal) is
complete apart from real-GPU benchmarking; Phase 3 covers MoE expert
streaming and big-model targets.

## Credits

Quant block layouts and dequantization math are byte-compatible with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), which was also
used as the correctness oracle for tokenization, perplexity, and
generation. Unicode category tables are generated from the Python
`unicodedata` database (Unicode 15.0).

## License

MIT — see [LICENSE](LICENSE).
