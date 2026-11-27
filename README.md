# Rivulet

Rivulet is an inference engine built for machines that shouldn't be able to run modern large models, but can. Instead of loading a whole model into memory, Rivulet streams it through your hardware one layer at a time, optimizing for the fastest possible layer loading. Your RAM is spent on what matters: a large context window.

- Runs on 4GB RAM and 4GB VRAM (or less)
- Layer-by-layer weight streaming instead of full-model residency
- Large context kept in system RAM
- Built for big MoE and dense models alike

## Status: Phase 1 (CPU) — complete and verified

Phase 1 implements the full inference pipeline in C17 with **zero dependencies**
(libc + pthreads only), verified against llama.cpp as the reference oracle:

| Check | Rivulet | llama.cpp (oracle) |
| --- | --- | --- |
| Tokenizer (83-token torture test: contractions, CJK, whitespace, numbers) | 83/83 token IDs identical | reference |
| Perplexity, Qwen2.5-0.5B-Instruct Q8_0, same 512-token text | **9.4721** | 9.4910 |
| Greedy completion "The capital of France is" | " located in the center of the country, in the region of Île-de-F..." | — |
| Peak RSS, resident ring = 1 layer | **418 MiB** | 765 MiB (all layers resident) |

The perplexity delta (9.47 vs 9.49) is the expected effect of activation
quantization noise in the Q8_0 matvec kernels (both engines quantize
activations to Q8_0; rounding details differ slightly).

## The streaming design

All tensor data lives in a read-only `mmap` of the GGUF file. The streamer
controls residency per layer:

- **pin** — `madvise(MADV_WILLNEED)` (kernel readahead), then touch one byte
  per page so the mapping materializes and RSS is accounted.
- **unpin** — `madvise(MADV_DONTNEED)`: our pages drop out of RSS, but the
  kernel page cache keeps the bytes warm, so refaults are nearly free.
- A ring of `--resident N` layers stays pinned; the least-recently-used ring
  member is evicted when the walker advances.

This gives a hard RSS bound: model bytes resident ≈ N layers + embeddings +
output head, while a large KV cache (context) can safely own the rest of RAM.

Measured on 2-core AVX2, Qwen2.5-0.5B-Instruct Q8_0, 24 generated tokens:

| resident layers | peak RSS | speed |
| --- | --- | --- |
| 1 | 418 MiB | 7.9 tok/s |
| 4 | 463 MiB | 8.0 tok/s |
| 24 (all) | 765 MiB | 9.5 tok/s |

## Build

Requires a C17 compiler and make. No external libraries.

```sh
make            # build/rivulet
make test       # unit tests: quant kernels, gguf parser, tokenizer
```

## Usage

```sh
# generation
./build/rivulet -m model.gguf -p "The capital of France is" -n 64

# perplexity of a text file (mean NLL over first 512 tokens)
./build/rivulet -m model.gguf --perplexity text.txt

# keep 4 layers resident (speed/memory tradeoff)
./build/rivulet -m model.gguf -p "hello" -r 4

# sampling
./build/rivulet -m model.gguf -p "hello" --temp 0.7 --top-p 0.9
```

Supported models (phase 1): dense **qwen2 / qwen2.5 / qwen3-class** and
**llama-class** GGUF files. Supported tensor formats: F32, F16, BF16, Q8_0,
Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the phased plan:
phase 2 brings Vulkan compute with pinned-device-memory layer staging;
phase 3 adds MoE expert-streaming and the big-model targets
(GLM, DeepSeek, Kimi-class), which are explicitly out of scope for phase 1.

## Credits

Quant block layouts and dequantization math are byte-compatible with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), which was also used
as the correctness oracle for tokenization and perplexity. Unicode category
tables are generated from the Python `unicodedata` database (Unicode 15.0).

## License

MIT — see [LICENSE](LICENSE).
