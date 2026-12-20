# Local LLM VRAM & GQA KV-Cache Formulas

Zero-dependency reference formulas and JSON model presets for estimating local LLM GPU VRAM and unified memory consumption before downloading large GGUF checkpoints.

**Interactive browser calculator & full derivation:**
👉 [1VP Local LLM VRAM Calculator (Q4/Q8/FP16 + KV Cache)](https://1vp.app/tools/local-llm-vram-calculator/)

## Formula Overview

Total local inference memory is modeled as three additive terms plus hardware headroom:

```text
Total VRAM ≈ Weight Memory + GQA KV Cache + 1.0 GB Runtime Margin
```

1. **Quantized Model Weights**:
   `params × bytes_per_param` (`Q4_K_M ≈ 0.59`, `Q5_K_M ≈ 0.70`, `Q6_K ≈ 0.82`, `Q8_0 ≈ 1.06`, `FP16 = 2.0`).
2. **GQA-Scaled KV Cache**:
   `2 × num_layers × num_key_value_heads × head_dim × kv_bytes × context_length`
   Switching KV cache precision from `FP16` (2 bytes) to `Q8` (1 byte) cuts attention-state memory by 50%.
3. **Unified Memory Ceiling (Apple Silicon / Mini PCs)**:
   Use ~70% of total system RAM as the practical resident ceiling for stable inference without swap thrashing.
4. **MoE NVMe Offload (`Qwen4-35B-A3B`)**:
   Offloading the 20.5B Engram n-gram table (`llama-server --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) cuts resident weight VRAM by ~35%. See our [Qwen4-35B-A3B local deployment guide](https://1vp.app/ai-dev/run-qwen4-35b-a3b-locally-ollama-llamacpp-lmstudio/).

## Quick CLI Run

```bash
node vram.mjs
```

## Related Guides on 1VP.app

- [Local LLM VRAM Calculator](https://1vp.app/tools/local-llm-vram-calculator/)
- [Docker Sandbox Guide for AI Coding Agents (Claude Code & Codex CLI)](https://1vp.app/ai-dev/docker-sandbox-ai-agents-setup/)
- [Run Qwen4-35B-A3B Locally: Ollama, llama.cpp, vLLM](https://1vp.app/ai-dev/run-qwen4-35b-a3b-locally-ollama-llamacpp-lmstudio/)

## License

MIT
