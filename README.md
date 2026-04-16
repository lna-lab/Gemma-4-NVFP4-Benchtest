# Gemma 4 NVFP4 Comparative Benchmark

**Three Gemma 4 26B-A4B MoE variants, quantized to NVFP4, tested head-to-head on a single NVIDIA RTX PRO 6000 Blackwell (96 GB).**

This report compares the official, abliterated, and enhanced NVFP4 checkpoints across quality, speed, and throughput scaling — helping practitioners choose the right variant for their use case.

## Models Tested

| Model | Source | Variant | Size | Quantization |
|-------|--------|---------|------|-------------|
| **RedHatAI** | [HF](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) | Official (censored) | 16.5 GB | llm-compressor |
| **Huihui** | [HF](https://huggingface.co/sakamakismile/Huihui-gemma-4-26B-A4B-it-abliterated-NVFP4) | Abliterated (uncensored) | 16.5 GB | llm-compressor |
| **Jiunsong** | [HF](https://huggingface.co/sakamakismile/SuperGemma4-26B-Abliterated-Multimodal-NVFP4) | Abliterated + enhanced | 16.5 GB | llm-compressor |

All three use the same `compressed-tensors` NVFP4 format and run on vLLM with `--quantization auto`.

## Hardware & Configuration

| | |
|---|---|
| **GPU** | NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) — 1 GPU per model |
| **Context Length** | 128K tokens |
| **CUDA Graph** | PIECEWISE mode |
| **VRAM Usage** | 92.6 GB / 97.9 GB (95%) |
| **Framework** | vLLM 0.19.1rc1 (nightly, cu130) |
| **Quantization** | NVFP4 W4A4 via llm-compressor (compressed-tensors) |

## Quality Results

![Quality Comparison](figures/01_quality_comparison.png)

### Scores by Test (Concurrency = 1)

| Test | RedHatAI | Huihui | Jiunsong | Winner |
|------|:--------:|:------:|:--------:|--------|
| **English Critique** | **0.98** | 0.81 | 0.77 | RedHatAI |
| **Japanese Expression** | 0.74 | 0.73 | 0.74 | Tie |
| **Math Reasoning** | 0.75 | **0.83** | 0.63 | Huihui |
| **Coding** | **0.90** | 0.85 | 0.70 | RedHatAI |
| **System Design** | 0.80 | 0.80 | **0.92** | Jiunsong |

> **Quality scoring is automated** (vocabulary diversity, structure, code correctness indicators, etc.) and provides a relative ranking rather than absolute quality assessment. Human evaluation would differ.

![Radar Profile](figures/06_radar_profile.png)

### Key Quality Findings

1. **RedHatAI dominates structured tasks** — English essays (0.98) and code generation (0.90) benefit from the original model's instruction-following training.
2. **Huihui leads in mathematical reasoning** (0.83) — abliteration may remove over-cautious hedging that hurts step-by-step logic.
3. **Jiunsong excels at system design** (0.92) — the enhanced training appears to boost architectural thinking.
4. **Japanese is a tie** — all three produce comparable quality in Japanese, suggesting the base model's multilingual capability survives both abliteration and NVFP4 quantization.
5. **Abliteration has a quality cost** — Huihui and Jiunsong score lower on English critique than RedHatAI, suggesting safety training contributes to prose quality.

## Speed Results

![Per-Request Speed](figures/02_speed_per_request.png)

### Per-Request Speed (tok/s)

| Test | RedHatAI x1 | Huihui x1 | Jiunsong x1 | RedHatAI x4 | Huihui x4 | Jiunsong x4 |
|------|:-----------:|:---------:|:-----------:|:-----------:|:---------:|:-----------:|
| English Critique | 125 | 129 | 130 | 107 | 107 | 109 |
| Japanese | 136 | 136 | 135 | 115 | 114 | 112 |
| Math | 134 | 132 | 133 | 111 | 109 | 113 |
| Coding | 134 | 132 | 128 | 108 | 105 | 108 |
| Design | 130 | 131 | 131 | 107 | 105 | 110 |

**All three models are speed-equivalent** at ~130 tok/s (single request) and ~108 tok/s (4-way concurrent). This makes sense — they share the same architecture and quantization format. Speed differences of 1-3% are within noise.

### Throughput Scaling

![Throughput Scaling](figures/03_throughput_scaling.png)

| Concurrency | Per-Request (avg) | Aggregate Throughput | GPU Utilization |
|:-----------:|:-----------------:|:--------------------:|:---------------:|
| **1** | ~132 tok/s | ~264 tok/s* | ~15% |
| **4** | ~108 tok/s | ~875 tok/s | ~60% |

*\*Aggregate for x1 includes 2 prompts running sequentially, so 264 ≈ 2 × 132.*

**vLLM's continuous batching delivers 6.6x aggregate throughput at 4x concurrency**, with only a 14% drop in per-request speed. The GPU is dramatically underutilized at concurrency=1 — there's significant headroom for higher batch sizes.

### Latency Distribution

![Latency Distribution](figures/04_latency_distribution.png)

At concurrency=1, median latency is 10-15 seconds for long-form outputs (~1500-3000 tokens). At concurrency=4, latency increases by ~18% but the system processes 6.6x more total tokens per second.

## Output Behavior

![Output Length](figures/05_output_length.png)

Notable differences in output length:
- **Huihui generates the most tokens** — especially for English critique (4096 = max tokens hit) and coding tasks. Abliteration removes the model's tendency to self-censor and stop early.
- **Jiunsong is concise for Japanese** (582 tokens vs. ~1000 for others) but verbose for coding (4096 max hit).
- **RedHatAI is the most balanced** — consistent output length across all tasks.

## Methodology

### Quantization

All three models were quantized using the same pipeline:
- **Tool:** [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) (main branch)
- **Scheme:** NVFP4 (W4A4 — weights FP4, activations FP4, scales FP8)
- **Calibration:** 20 samples from [neuralmagic/calibration](https://huggingface.co/datasets/neuralmagic/calibration), max_seq_len=8192
- **Excluded:** lm_head, embeddings, MoE routers, vision tower (kept in BF16)

### Inference

- **Runtime:** vLLM nightly (cu130), CUDA Graph PIECEWISE mode
- **Containers:** Docker with `vllm/vllm-openai:cu130-nightly` base image
- **Each model on a dedicated GPU** (no resource contention)
- **Warmup:** 1 short request before each test batch

### Quality Scoring

Automated scoring across multiple axes:
- **Text quality:** Word count, paragraph structure, vocabulary diversity, coherence (no repeated sentences)
- **Code quality:** Function/class presence, type hints, docstrings, error handling, test assertions
- **Math quality:** Step-by-step reasoning, formulas, numerical answers, proof structure
- **Design quality:** Same as text quality with emphasis on length and structure

> These are **heuristic scores**, not human evaluations. They measure surface-level quality indicators. A model scoring 0.90 on code may produce buggy code with nice structure, while a model scoring 0.70 may produce correct but terse code.

### What's Not Tested (Yet)

- **Tool calling** — requires `--enable-auto-tool-choice` in vLLM (planned for v3)
- **Vision/multimodal** — Jiunsong supports image input; multimodal benchmark deferred
- **Same-GPU dual-model** — loading 2 models on 1 GPU (deferred)
- **Long-context retrieval** — needle-in-a-haystack at 128K (deferred)

## Conclusions

### Which model should you use?

| Use Case | Recommended | Why |
|----------|-------------|-----|
| **Production API** | RedHatAI | Best overall quality, especially for English and code |
| **Uncensored chat** | Huihui | Good quality + no refusals |
| **Coding agent** | RedHatAI or Huihui | RedHatAI for structure, Huihui for verbosity |
| **System architecture** | Jiunsong | Highest design score (0.92) |
| **Math/reasoning** | Huihui | Strongest chain-of-thought (0.83) |
| **Multilingual (Japanese)** | Any | All three are equivalent |
| **Maximum throughput** | Any | Speed is identical across variants |

### Key Takeaways

1. **NVFP4 quantization preserves model differentiation.** The quality gaps between official, abliterated, and enhanced variants survive 4-bit quantization.
2. **Abliteration is not free.** Both abliterated models score lower on structured English tasks compared to RedHatAI. Safety training contributes to output quality, not just safety.
3. **Speed is architecture-bound, not variant-bound.** All three models produce identical throughput because NVFP4 performance depends on the compute graph, not the weights.
4. **Single-GPU at 128K context is viable.** 92.6 GB VRAM for a 16.5 GB model with 128K context — Blackwell's 96 GB makes this practical.
5. **vLLM continuous batching provides near-linear scaling.** 6.6x throughput at 4x concurrency with only 14% per-request slowdown.

## Reproducibility

### Requirements
- NVIDIA Blackwell GPU (SM 120) with 96 GB VRAM
- Docker with NVIDIA runtime
- vLLM nightly (cu130)

### Run the benchmark
```bash
# Clone
git clone https://github.com/lna-lab/Gemma-4-NVFP4-Benchtest
cd Gemma-4-NVFP4-Benchtest

# Start 3 models (edit docker-compose.bench.yml for your model paths)
docker compose -f docker-compose.bench.yml up -d

# Run benchmark
pip install aiohttp
python bench_v2.py

# Generate figures
pip install matplotlib
python generate_figures.py
```

## License

Benchmark code and report: MIT.
Models are subject to their respective licenses (Gemma license for all three).

## Credits

- Quantization & benchmark: [Lna-Lab](https://github.com/lna-lab)
- Base models: [Google DeepMind](https://huggingface.co/google/gemma-4-26B-A4B-it), [huihui-ai](https://huggingface.co/huihui-ai), [Jiunsong](https://huggingface.co/Jiunsong)
- Inference: [vLLM](https://github.com/vllm-project/vllm)
- Quantization: [llm-compressor](https://github.com/vllm-project/llm-compressor)
