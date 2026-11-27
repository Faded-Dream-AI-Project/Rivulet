# Rivulet roadmap

## Phase 1 — CPU bring-up (DONE)
- GGUF v1-v3 parser (metadata, tensors, alignment-correct data offsets)
- Quant formats: F32/F16/BF16, Q8_0/Q4_0/Q4_1/Q5_0/Q5_1, Q2_K..Q6_K (AVX2 for Q8_0/Q4_0-class)
- Byte-level BPE tokenizer (Qwen2/GPT-2 pretokenizer, exact oracle match)
- qwen2/llama-class dense forward: RMSNorm, GQA, NEOX RoPE, SwiGLU
- mmap layer streaming: madvise pin/unpin ring, hard RSS bound
- Verified: tokenizer 83/83 IDs, PPL 9.4721 vs llama.cpp 9.4910

## Phase 2 — Vulkan compute (NEXT)
- Khronos Vulkan headers vendored (no SDK needed at build time)
- Compute shaders for: quantized matvec (q8_0/q4_0 fast paths), attention, rope
- Device-memory staging ring: layers uploaded while CPU computes the current one
- CPU+GPU hybrid: attention on GPU, matvec split by tensor type
- Vulkan is the priority backend; CUDA explicitly NOT planned

## Phase 3 — Big-model streaming
- MoE support (qwen3moe, deepseek, kimi-class archs): expert tensors streamed on demand, router resident
- Layer-tile prefetch pipelining (I/O overlap with compute)
- Tied embeddings, hybrid layouts, BF16 fast path
- Target: GLM/DeepSeek/Kimi-class models on 4GB RAM + 4GB VRAM class hardware
