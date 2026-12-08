## Table of Contents

https://euclid.ee.duth.gr/theses/

<!--toc:start-->
- [Table of Contents](#table-of-contents)
- [Intro](#intro)
  - [Wikipedia entry for Speculative Decoding](#wikipedia-entry-for-speculative-decoding)
  - [How Speculative Sampling works in general](#how-speculative-sampling-works-in-general)
- [Model naming conventions](#model-naming-conventions)
  - [Reading a filename](#reading-a-filename)
  - [Parameter count](#parameter-count)
  - [Fine-tuning suffixes](#fine-tuning-suffixes)
  - [Quantization (GGUF / llama.cpp)](#quantization-gguf--llamacpp)
  - [Other ecosystems](#other-ecosystems)
  - [Picking SD pairs](#picking-sd-pairs)
- [Quantization](#quantization)
  - [What it is](#what-it-is)
  - [Why we do it - memory bandwidth is the bottleneck](#why-we-do-it---memory-bandwidth-is-the-bottleneck)
  - [Does it hurt quality?](#does-it-hurt-quality)
  - [Do other inference engines use it?](#do-other-inference-engines-use-it)
  - [How far to push it](#how-far-to-push-it)
  - [How quantization interacts with speculative decoding](#how-quantization-interacts-with-speculative-decoding)
- [Accelerating Large Language Model Decoding with Speculative Sampling](#accelerating-large-language-model-decoding-with-speculative-sampling)
  - [The problem](#the-problem)
  - [Solution](#solution)
  - [Algorithm](#algorithm)
  - [Notes](#notes)
  - [Choice of Draft Models](#choice-of-draft-models)
  - [Conclusion](#conclusion)
- [A Hitchhiker's Guide to Speculative Decoding](#a-hitchhikers-guide-to-speculative-decoding)
  - [Key takeaways](#key-takeaways)
- [Speculative Sampling Explained](#speculative-sampling-explained)
- [Fast Inference from Transformers via Speculative Decoding](#fast-inference-from-transformers-via-speculative-decoding)
  - [Key takeaways](#key-takeaways-1)
- [Reward-Guided Speculative Decoding for Efficient LLM Reasoning](#reward-guided-speculative-decoding-for-efficient-llm-reasoning)
  - [Key takeaways](#key-takeaways-2)
  - [Reward-Guided Speculative Decoding (RSD)](#reward-guided-speculative-decoding-rsd)
- [Speculative Speculative Decoding (SSD)](#speculative-speculative-decoding-ssd)
  - [Key takeaways](#key-takeaways-3)
- [Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices](#compiler-assisted-speculative-sampling-for-accelerated-llm-inference-on-heterogeneous-edge-devices)
  - [Key takeaways](#key-takeaways-4)
- [Quality Evaluation](#quality-evaluation)
  - [PPL of two samples is not a comparison](#ppl-of-two-samples-is-not-a-comparison)
  - [The acceptance rule and why it preserves the distribution](#the-acceptance-rule-and-why-it-preserves-the-distribution)
  - [The TV-distance bound on acceptance](#the-tv-distance-bound-on-acceptance)
  - [Perplexity as a sanity check](#perplexity-as-a-sanity-check)
  - [How the literature evaluates "quality is preserved"](#how-the-literature-evaluates-quality-is-preserved)
  - [When PPL actually matters (lossy variants)](#when-ppl-actually-matters-lossy-variants)
  - [n-gram Language Models](#n-gram-language-models)
- [Resources](#resources)
- [Transformer basics](#transformer-basics)
- [How a verify round works](#how-a-verify-round-works)
  - [One round in spectre](#one-round-in-spectre)
  - [Verifying three proposals](#verifying-three-proposals)
- [TL;DR](#tldr)
- [Defense Q&A](#defense-qa)
- [Glossary, Greek and English](#glossary-greek-and-english)
<!--toc:end-->

## Intro
> Η εργασία αυτή μελετά την τεχνική speculative sampling, με σκοπό την επιλογή ενός μικρού γλωσσικού μοντέλου (SLM) αντί ενός μεγάλου (LLM), όταν το SLM μπορεί να αποδώσει εξίσου καλά, ενεργοποιώντας το LLM μόνο όταν κρίνεται απαραίτητο.
> 
> Θα διεξαχθούν πειράματα για τη σύγκριση διαφορετικών προσεγγίσεων, με μετρήσεις χρόνου απόκρισης και κατανάλωσης ενέργειας σε σχέση με τα αρχικά μεγάλα μοντέλα.
> 
> Ιδιαίτερη έμφαση θα δοθεί (α) στην επιλογή των κατάλληλων μοντέλων και (β) στην επίδρασή τους στην ακρίβεια και στην αποδοτικότητα των αποτελεσμάτων.

> Inference scheduling problem. Compilers already have language for this: branch prediction, PGO, instruction scheduling. LLM decode is a pipeline; an AST is a pipeline too ([Abstract Syntax Tree](https://en.wikipedia.org/wiki/abstract_syntax_tree)).
>
> Speculative decoding by itself is 2-3x in the papers. Adaptive k / tree drafts / CPU-GPU split might help on long sequences or when the draft is often wrong. Might not. That's the experiment.

* SD pays off when the draft is cheap and most of its tokens get accepted.
* GPU: verifying several tokens in one pass is cheap, so this works.
* CPU: drafting itself is expensive, and tiny logit mismatches reject a lot.
* Speculative decoding in LLMs is speculative execution in CPUs.

### Wikipedia entry for Speculative Decoding
> [!TIP]
>
> [Source](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding)

* Speculative decoding is a method to accelerate token decoding.
* Similarly to speculative execution in CPUs, future tokens are computed quickly, then verified.
* If the quickly computed tokens are incorrect, they are discarded and computed slowly.
* The key factor in speculative decoding is that a transformer decoder can verify faster than it can decode, in the following sense.

### How Speculative Sampling works in general
from: [Reward-Guided Speculative Decoding for Efficient LLM Reasoning](#resources-reward-guided-speculative-decoding-for-efficient-llm-reasoning)
> The smaller model serves as a guide, proposing the overall sequences that the larger model can confirm or adjust, leading to faster inference without compromising quality.

On GPU this is a good fit:
* draft on tensor cores
* target on tensor cores
* kernels overlap
* bandwidth is huge

Doesn't help unless:
* draft is much cheaper per token than the target
* running both doesn't eat the savings
* acceptance is high enough (ballpark >60%)

What actually happens:
* Small model proposes a few next tokens (the draft).
* Large model scores them in one pass.
* Keep a proposal if it's likely under the large model. That's the speedup: the large model didn't decode those tokens one by one.
* Leviathan rule: accept with probability min(1, p/q), on reject resample from max(0, p - q). Output keeps the target's distribution. Good draft → faster, bad draft → slower than AR. See: [Branch predictor](https://en.wikipedia.org/wiki/Branch_predictor)
* Tree drafts: several paths instead of one sequence, prune the rest. Not in spectre.

## Model naming conventions

How to read a filename like Qwen3-30B-A3B-Instruct-Q4_K_M.gguf.

### Reading a filename

| Slot | Example | What it means |
|---|---|---|
| Family / version | Qwen3 | Model family and major version |
| Size | 30B-A3B | Parameter counts (see below) |
| Fine-tuning | Instruct | Training objective |
| Quantization | Q4_K_M | How weights are stored (see below) |
| Format | .gguf | File format (here, llama.cpp's GGUF) |

Examples:

```
Qwen2.5-Coder-3B-Instruct-IQ2_M.gguf
↑       ↑    ↑   ↑       ↑    ↑
fam     v    spec size  tune  quant (i-quant, 2-bit medium)

Nemotron-3-Nano-4B-BF16.gguf
↑        ↑ ↑    ↑  ↑
fam      v size size precision (no quant - full bf16)
```

Nano here is NVIDIA's size-class label (Nano < Mini < Small < Medium < Large)
rather than a separate slot.

### Parameter count

Dense models (the simple case):

```
8B    = 8 billion parameters, every one used per token
70B   = 70 billion parameters, every one used per token
1.5B  = 1.5 billion parameters
```

Memory ≈ params × bytes_per_param. A 70B model at FP16 is ~140 GB.

MoE models - the XB-AYB form. X is total, A is active per token:

```
30B-A3B            = 30 B total parameters, ~3 B active per token
Mixtral 8x7B       ≈ 47 B total, ~13 B active (top-2 of 8 experts)
DeepSeek-V3 671B-A37B = 671 B total, 37 B active
```

A Mixture-of-Experts layer holds N small "expert" sub-networks plus a router.
The router picks the top-k experts per token, and only those experts run.
Memory is paid for all 30 B parameters; compute is only ~3 B per token.

Why it matters for SD:

- Throughput tracks active params, not total. A 30B-A3B that fits in VRAM decodes closer to a dense 3B than to a dense 30B.
- SD ratios should use active params. Usual rule of thumb is draft ≈ target / 10..20. A 30B-A3B target is asking a 3B draft to keep up, which is harder than drafting for a dense 30B.
- Memory is still needed for all 30B unless experts are offloaded.

MoE models that show up a lot:

| Model | Total | Active | Notes |
|---|---:|---:|---|
| Mixtral 8x7B | 47 B | ~13 B | 8 experts, top-2 routed |
| Mixtral 8x22B | 141 B | ~39 B | larger Mixtral |
| Qwen3-30B-A3B | 30 B | 3 B | dense-draft-friendly active size |
| Qwen3-235B-A22B | 235 B | 22 B | flagship Qwen3 |
| DeepSeek-V3 | 671 B | 37 B | extreme MoE ratio (~5%) |

### Fine-tuning suffixes

| Suffix | Meaning |
|---|---|
| (none) or -Base | Pretrained on text completion only - no instruction following |
| -Instruct | SFT'd on instruction-following pairs |
| -Chat | Same idea, often with multi-turn formatting |
| -Coder | Continued pre-training on code |
| -Math, -Reasoning, -Thinking | Specialized variants |
| -DPO, -RLHF, -RLAIF | Indicates the preference-training method used |
| -it | Some labs use -it for "instruction-tuned" (Gemma) |

For SD, draft and target should be the same kind of fine-tune.
-Instruct with -Instruct. Mixing a base model with a chat model tanks
acceptance: same prompt template, different distributions.

### Quantization (GGUF / llama.cpp)

Bit-width prefix:

```
F32 / F16 / BF16  = full or half precision floats
Q8_0 / Q6_K       = 8 or 6 bits per weight
Q5_K / Q4_K       = 5 or 4 bits
Q3_K / Q2_K       = 3 or 2 bits
IQ4_XS / IQ3_M    = importance-matrix quants (i-quants)
IQ2_XXS / IQ1_S   = ultra-low-bit (1.5-2.5 bits effective)
```

Suffix tier. _S, _M, _L after a K-quant means
Small / Medium / Large mixed-precision variant:

```
Q4_K_S = mostly 4-bit; smallest size, lowest quality
Q4_K_M = 4-bit with critical layers (attention, output) bumped higher - best-balanced
Q4_K_L = even more critical layers kept higher
```

M is the usual pick. S is smaller and worse; L rarely worth it.

Q_K vs IQ_:

- Q_K (K-quants): groups of weights share a scale/min. Fast, simple. ~mid-2023.
- IQ_ (I-quants / importance-matrix): calibration set (the "imatrix") decides
  which weights keep more bits. Same bit budget, usually better quality, a bit
  slower on some hardware.

At 4 bits and below I prefer IQ if it exists. At 5+ bits Q_K_M is fine.

Legacy / non-K formats:

```
Q4_0, Q4_1, Q5_0, Q5_1   = older single-precision-per-block formats
Q8_0                      = 8-bit, used as the high-fidelity reference; "essentially lossless"
```

Q8_0 is worth remembering: half the size of FP16, effectively lossless.
Usually the right draft quant. Fast, small, and any quality drop is the
target's problem because the target verifies.

### Other ecosystems

| Format | Where |
|---|---|
| GPTQ | HuggingFace, AutoGPTQ, ExLlama - GPU-focused 4-bit |
| AWQ | activation-aware quantization, GPU |
| EXL2 | ExLlamaV2; per-layer mixed bit-width |
| MLX | Apple Silicon |
| safetensors (uncompressed) | the FP16/BF16 source weights from HF |

For llama.cpp work, only GGUF + the Q_K/IQ family is relevant.

Filenames sometimes also carry:

```
-128k      context window in tokens (e.g. Qwen2.5-Coder-7B-Instruct-128k)
-YaRN      rope-scaling extension method (rare in filenames)
-RAG       fine-tuned for retrieval-augmented generation
-Function  fine-tuned for tool-use / function calling
```

### Picking SD pairs

What actually moves SD:

1. Same family, same fine-tune. Vocab has to match. spectre checks this at startup.
2. Active-param ratio. Aim for draft active ≈ target active ÷ 8..20.
   - Dense 26B: draft 1.5B-3B.
   - MoE 30B-A3B: the ideal draft is 0.2B-0.4B, which almost never exists. So SD on MoE is harder, not easier.
3. Quant pair. Target Q5_K_M or higher (a noisy target wastes the verification). Draft Q4_K_M or Q8_0.

Self-speculation (same model, BF16 target + Q8_0 draft) is a useful baseline:
Q8 is cheaper and close enough that acceptance is high. Most papers use a
smaller draft instead. The thesis uses Qwen2.5-32B + Qwen2.5-0.5B.

## Quantization

The Q4_K_M / IQ2_M / BF16 bits in filenames. Quantization and SD both
try to spend less time waiting on memory. Quantization: smaller weights. SD:
fewer target weight-reads per output token.

### What it is

Store each weight in fewer bits than it was trained at.

Training is usually float32 (4 bytes) or bfloat16 (2 bytes). Quantization
packs that into 8, 4, sometimes 2 bits. Some precision is lost.

Simplest scheme (uniform int8):

```
original  weight   ∈ [-W_max, +W_max]                   (float, full range)
quantized weight   = round(weight × (127 / W_max))      → int8 ∈ [-128, +127]
restored  weight   ≈ quantized / (127 / W_max)          (back to float, lossy)
```

Store the int8 and the scale W_max/127. At inference, dequantize on the fly
for the matmul.

Actual formats (Q4_K_M, IQ3_M, ...) do more than that:

- Block-wise scaling: ~32 weights share a scale, so a few outliers don't wreck the tensor.
- Mixed precision: attention output / embeddings stay at higher bit-width than FFN.
- Importance weighting (the "I" in I-quants): a calibration set decides which weights get more bits.

### Why we do it - memory bandwidth is the bottleneck

"Doesn't fit in VRAM" is the symptom. Decode is bandwidth-bound. Compute is not.

One token from a 7B model on an A100:

| Operation | Numbers |
|---|---|
| Weights read from VRAM -> cache | ~7 B x 2 bytes = 14 GB |
| Math performed | ~7 B x 2 = 14 G FLOPs |
| A100 memory bandwidth | ~2 TB/s |
| A100 compute throughput (FP16) | ~312 TFLOP/s |
| Time spent moving weights | 14 GB / 2 TB/s = 7 ms |
| Time spent computing | 14 G / 312 T = 0.045 ms |

Compute 45 μs, memory 7 ms: decode waits on weights.

Same 7B, quantized:

| Quant | Bytes/weight | Read time | Implied tok/s |
|---|---:|---:|---:|
| F16 (baseline) | 2.0 | 7.0 ms | ~143 |
| Q8_0 | 1.0 | 3.5 ms | ~286 |
| Q4_K_M | 0.55 | 1.9 ms | ~526 |

This does not speed up the math. After dequant the GPU still computes in
higher precision. It speeds up the transfer. Since that's the wait,
tok/s scales almost with bytes/weight. Q4_K_M is ~3.7× vs F16 because the
weights are ~3.7× smaller.

### Does it hurt quality?

Yes. How much depends how far the quant goes. Usual measure: PPL gap vs FP16 on a
held-out corpus. Rough curve (shape is consistent, numbers move by model):

| Quant | Quality loss vs F16 | Size vs F16 |
|---|---|---:|
| F16 | 0 (reference) | 100 % |
| Q8_0 | ~0.0 % PPL Δ | 50 % |
| Q6_K | ~0.1 % | 38 % |
| Q5_K_M | ~0.5 % | 33 % |
| Q4_K_M | ~1-2 % | 28 %  ← practical sweet spot |
| Q3_K_M | ~3-6 % | 23 % |
| Q2_K | ~10-20 % | 19 %  ← starts to matter |
| IQ1_S | 30-50 %+ | 14 %  ← only useful in extremis |

Above ~4 bits the loss is often smaller than changing the seed. Below ~3 bits
it shows up, and long chains of reasoning start falling apart.

Bigger models survive this better. A 70B at 4-bit often beats a 13B at 16-bit
on both quality and speed, at similar memory. That's the local-inference
advice: go bigger, then quantize.

### Do other inference engines use it?

Yes:

| Engine | Quantization support |
|---|---|
| llama.cpp / GGUF | K-quants and I-quants (this thesis) |
| vLLM (Berkeley/UC, dominant server) | AWQ, GPTQ, FP8, INT8 KV cache, FP8 KV cache |
| TGI (HuggingFace) | bitsandbytes (8/4-bit), GPTQ, AWQ, EETQ |
| TensorRT-LLM (NVIDIA, production) | FP8 (heavily), INT8, INT4 weight-only |
| ExLlamaV2 | EXL2 - bespoke per-layer mixed bit-width |
| MLX (Apple) | INT4, INT8 quantization for Apple Silicon |
| MLC-LLM (mobile) | INT3, INT4 |
| Ollama, LM Studio, Jan | all wrap llama.cpp |

Research training is not quantized. Gradients blow up. (FP8 training
is a thing now at large scale.)

### How far to push it

- Q8_0: 50% memory, ~0 quality loss. Worth using. Q6_K / Q5_K_M almost the same.
- Q4_K_M: ~1-2% on standard benches, ~3-4× faster. Fine for a chatbot. Maybe not if the task is actually high-stakes.
- IQ2 / IQ1: real quality hit, only when the model wouldn't fit otherwise (70B on a 16 GB card).

### How quantization interacts with speculative decoding

1. Same bottleneck, different axis. Quant: fewer bytes per weight. SD: fewer
   target weight-reads per output token (verify N drafts in one pass). They
   multiply: 4× from Q4 × 2× from SD ≈ 8× vs F16 AR.

2. Self-spec (BF16 target + Q8 draft of the same model) is quant-as-draft. The Q8 is a
   noisy copy of the target, so acceptance stays high. LayerSkip / self-distillation
   papers treat this as its own family.

3. Quant choice moves acceptance even inside one family. Both at Q4_K_M → more
   correlated than FP16 target + Q4 draft, because they made similar rounding
   errors.

## Accelerating Large Language Model Decoding with Speculative Sampling
> [!TIP]
>
> auto-regressive sampling vs speculative sampling
>
> [Source](#resources-accelerating-large-language-model-decoding-with-speculative-sampling) 

### The problem
Transformer decoding remains a highly costly and inefficient process in this regime. Since each new token depends on the past, many such transformer calls are required to sample a new sequence. Whilst transformers can be trained efficiently and in parallel on TPUs and GPUs, samples are typically drawn auto-regressively. For most applications, auto-regressive sampling (ArS) is highly memory bandwidth bound and thus cannot make effective use of modern accelerator hardware (Shazeer, 2019). A memory bound model call only generates a single token for every sequence in the batch, hence generating multiple tokens introduces a large amount of latency in any system which makes use of it.

### Solution
Speculative Sampling (SpS): an algorithm for accelerating transformer decoding by enabling the generation of multiple tokens from each transformer call.

### Algorithm
1. Generate a short draft of length K (draft model)
2. Score the draft using the larger model (the target, the model we want to sample from)
3. Accept a subset of K from left to right (via a rejection sampling scheme) recovering the distribution of the target model in the process.

### Notes
1. The next token might sometimes be "obvious" therefore if there is strong agreement between the draft and target model's distributions on a given token or sub-sequence of tokens, this setup permits the generation of multiple tokens each time the target model is called.
2. The latency of parallel scoring of short continuations, generated by a faster but less powerful draft model, is comparable to that of sampling a single token from the larger target model

### Choice of Draft Models
1. Incorporating draft generation into the target model and train the model from the start.
2. Using sequence level distillation to generate a second model which predicts K tokens in parallel.
3. Set a portion of the activations of the target model as an input to the draft model, and train the draft model with this input.

### Conclusion
We show that the expected acceptance rate of draft tokens is sufficient to offset the overhead of the drafting process for large language models (LLMs), resulting in an effective and practical method for reducing sampling latency without the need for modifying the target model or biasing the sample distribution.

## A Hitchhiker's Guide to Speculative Decoding
> [!TIP]
>
> By Team PyTorch. May 2, 2024
>
> [Source](#resources-a-hitchhikers-guide-to-speculative-decoding)

### Key takeaways
1. Guess future tokens while generating the current one
2. One forward pass. No [backpatching](https://www.geeksforgeeks.org/compiler-design/backpatching-in-compiler-design/)
3. Assumes the model can predict more than one token per pass
4. Then verify
5. Output = vanilla decoding (same distribution)

## Speculative Sampling Explained
> [!TIP]
>
> Use a draft sampling to achieve the same sampling result as the target sampling
>
> [Source](#resources-speculative-sampling-explained)

## Fast Inference from Transformers via Speculative Decoding
> [!TIP]
>
> Inference from large autoregressive models like Transformers is slow - decoding K tokens takes K serial runs of the model
>
> [Source](#resources-fast-inference-from-transformers-via-speculative-decoding)

### Key takeaways
1. Accelerate existing off-the-shelf models without retraining or architecture changes
2. Sample from autoregressive models faster by computing several tokens in parallel. Why this works:
    - hard language-modelling tasks often include easier subtasks that can be approximated well by more efficient models
    - using speculative execution and a novel sampling method, we can run large models in parallel on the outputs of the approximation models and thus generate several tokens concurrently without changing the distribution
3. A single decode step from large autoregressive models (notably transformers) is significantly slower than a step from their smaller counterpart
4. Several approaches were developed to make inference from them faster.
    - Reduce the inference cost for all inputs equally
    - Adaptive Computation Method --> not all inference steps are equal, use the large models where it makes sense
5. Some inference steps are "harder" and some are "easier"
6. Inference from large models is often not bottlenecked on arithmetic operations, but rather on memory bandwidth and communication --> thus additional computation resources might be available

## Reward-Guided Speculative Decoding for Efficient LLM Reasoning
> [!TIP]
>
> Unlike normal speculative sampling we incorporate controlled bias to prioritize high-reward outputs.
>
> [Source](#resources-reward-guided-speculative-decoding-for-efficient-llm-reasoning)

### Key takeaways
1. Evaluate intermediate decoding steps and dynamically decide (threshold based) to invoke the target model.
2. Unbiasedness maintains theoretical fidelity but often reduces efficiency (especially when the draft diverges from the target)
3. Allowing controlled bias (where the final distribution deviates slightly from the large model) can improve performance
4. If a draft token is correct but does not match the large model's distribution exactly, strict rejection is counterproductive.
5. Reward-guided acceptance: keep partial solutions, fewer target calls, sometimes beats the large model on the task.

### Reward-Guided Speculative Decoding (RSD)
- Cheap draft evals + reward from the target
- Keep high-value drafts instead of dumping them on mismatch

## Speculative Speculative Decoding (SSD)
> [!TIP]
>
> Speculative Decoding relies on a sequential dependence between speculation and verification, so we parallelize these operations.
>
> [Source](#resources-speculative-speculative-decoding)

### Key takeaways
1. While a verification is ongoing, the draft model predicts likely verification outcomes and prepares speculations pre-emptively for them.
2. If the actual verification outcome is then in the predicted set, a speculation can be returned immediately, eliminating drafting overhead entirely.
3. The result is SAGUARO, an optimized SSD algorithm.

## Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices
> [!TIP]
>
> When speculative sampling and heterogeneous execution are jointly beneficial and is validated on an edge device
>
> [Source](#compiler-assisted-speculative-sampling-for-accelerated-llm-inference-on-heterogeneous-edge-devices)

### Key takeaways
1. SD at the edge is hindered by two major challenges:
    * Integrating SD into a compiler-based workflow without sacrificing performance or programmability
    * Exploiting the heterogeneous compute resources of modern SoCs through carefully designed partitioning strategies
2. Use an analytical cost model that explores heterogeneous hardware configurations and guides coarse-grained partitioning of LLM subgraphs, particularly with edge-typical short input sequence lengths.

## Quality Evaluation

> [!TIP]
>
> How do we know SD text is "as good as" what the target would have written alone?
> Vanilla SD: identical in distribution, by construction. Details below.

### PPL of two samples is not a comparison

First idea: run target alone, run SD, compare PPL of the two texts. Skip that.

1. They sample different sequences. PPL of a generated sequence under the model that generated it is self-evaluation. Two valid completions of the same prompt can have very different per-token PPL and both be fine.
2. For vanilla SD the comparison is empty. Correct SD is a sample from the target. PPL(SD | target) and PPL(AR | target) have the same distribution. "They match" proves nothing. "They differ" means the implementation is wrong.

So: PPL as a sanity check (did I implement acceptance correctly) and as a drift metric (lossy variants). Not as a quality bake-off between two lossless algorithms.

Same point in Greek (thesis wording):
```
Ο Leviathan εγγυάται ότι:

\[
X_{\mathrm{SD}}\sim P_{\mathrm{target}}
\quad\text{και}\quad
X_{\mathrm{AR}}\sim P_{\mathrm{target}}.
\]

Άρα τα perplexities έχουν την ίδια κατανομή, όχι υποχρεωτικά την ίδια τιμή:

\[
\operatorname{PPL}(X_{\mathrm{SD}})
\overset{d}{=}
\operatorname{PPL}(X_{\mathrm{AR}}),
\]

αλλά δύο ανεξάρτητα παραγόμενα κείμενα μπορούν να έχουν διαφορετικό PPL, όπως δύο ρίψεις του ίδιου δίκαιου νομίσματος δεν
δίνουν αναγκαστικά το ίδιο αποτέλεσμα.
```

### The acceptance rule and why it preserves the distribution

Let p(x | ctx) be the target distribution and q(x | ctx) the draft distribution at the current position. Draft proposes x ~ q. Speculative sampling accepts x with probability

```
α(x) = min(1, p(x) / q(x))
```

and, if rejected, resamples from the residual distribution

```
p̃(x) ∝ max(0, p(x) − q(x))     (normalized so it sums to 1)
```

Theorem (Leviathan et al. 2022; Chen et al. 2023): the accepted token is distributed as p(·|ctx). Exactly.

Proof sketch. Mass on a particular token x* after one step:
- accepted from draft: q(x*) * min(1, p(x*)/q(x*)) = min(q(x*), p(x*))
- residual after rejection: P(reject) * p_res(x*) where P(reject) = 1 - sum min(p(x), q(x)) and p_res(x*) = max(0, p(x*) - q(x*)) / P(reject)
- sum: min(p(x*), q(x*)) + max(0, p(x*) - q(x*)) = p(x*).

So vanilla SD output is statistically the same as target-only sampling. "Is the draft garbage?" reduces to "is the verifier correct." spectre has both this ratio rule and the simpler match rule (--verify ratio | match).

### The TV-distance bound on acceptance

The only dial that affects how much gets accepted is how close q is to p. Expected per-token acceptance probability:

```
E[α] = Σₓ q(x) · min(1, p(x)/q(x))
     = Σₓ min(p(x), q(x))
     = 1 − ½ Σₓ |p(x) − q(x)|
     = 1 − TV(p, q)
```

So TV(p, q) is the upper bound on per-token acceptance. Pinsker: TV ≤ √(½ KL(p ‖ q)), so high KL ⇒ low acceptance. The reverse is weaker.

For n-gram speculators, q is basically a Dirac on the predicted token:
- TV(p, q) = 1 − p(x_predicted)
- Acceptance at that position = p(x_predicted)
- Over many calls, A / G ≈ Bernoulli with parameter E[p(x_predicted)]

That's why A / G is a decent summary for n-gram drafting specifically.

### Perplexity as a sanity check

spectre writes the target probability of every accepted token to tokens.csv
(schema in the thesis, Appendix B).

Corpus PPL of a generated sequence:

```
PPL = exp( -mean( log p_target(x_t | x_<t) ) )
```

For vanilla SD this should match (within sampling noise) the PPL of a target-only
run with the same prompt and seed. If they disagree, the acceptance code is
wrong. --seed pins the sampler so the comparison is reproducible.

### How the literature evaluates "quality is preserved"

| Family | Examples | Quality battery |
|---|---|---|
| Vanilla SD (lossless) | Leviathan 2022, Chen 2023 | None required; PPL parity as sanity check |
| Self-speculation / n-gram | llama.cpp ngram_*, our PR #22055 | None required (still uses standard rejection rule) |
| Tree drafting (lossless) | SpecInfer, EAGLE, TALON | None required; ablations on tree topology |
| Soft / lossy acceptance | Medusa, Lookahead | HumanEval pass@1, MT-Bench, GSM8K, MMLU |
| Reward-guided | RSD (Liao 2025) | MATH, GSM8K, AIME - task-specific |
| Quantized draft | various | Corpus PPL on WikiText-103 / C4 + downstream |
| Biased acceptance (τ < 1) | various ablations | KL drift + downstream evals |

Standard datasets when downstream evaluation is required:
- Generation quality: MT-Bench, AlpacaEval, Arena-Hard
- Reasoning: GSM8K, MATH, AIME, MMLU
- Code: HumanEval, MBPP, LiveCodeBench
- PPL: WikiText-103, C4 validation, The Pile validation slice

What papers don't use for SD:
- BLEU / ROUGE / chrF - they punish valid alternative completions
- One-prompt qualitative "looks good" - not reproducible
- Multiple choice / reasoning benchmarks on lossless SD - they evaluate the target, not SD

### When PPL actually matters (lossy variants)

Lossless SD is the boring case (PPL preserved by construction). The interesting
stuff is lossy methods that trade exactness for speed:

1. Biased acceptance. α(x) = min(1, p(x)/q(x)) → α'(x) = min(1, τ · p(x)/q(x)) with τ > 1. More accepts, drift away from p. Plot speedup against KL(p ‖ p').
2. Medusa-style soft acceptance. Multiple heads vote, rejection is relaxed. They report PPL drift vs speedup.
3. Reward-guided (RSD). Acceptance is a reward threshold. Can beat the target on reasoning, at the cost of unbiasedness.
4. Aggressive draft quant (Q2/Q3 draft of a Q8 target). Raises TV(p, q). Either quality drift (strict rule) or more speed (relaxed rule).

### n-gram Language Models

The intuition of the n-gram model is that instead of computing the probability of a
word given its entire history, we can approximate the history by just the last few
words

The bigram model, for example, approximates the probability of a word given
all the previous words P(w_n|w_1:n−1) by using only the conditional probability given
the preceding word P(w_n|w_n−1)

The assumption that the probability of a word depends only on the previous word is
called a Markov assumption. Markov models are the class of probabilistic models
that assume we can predict the probability of some future unit without looking too
far into the past

n-gram --> looks n−1 words into the past

Sampling from a distribution means to choose random points
according to their likelihood. Thus sampling from a language model -- which rep
resents a distribution over sentences -- means to generate some sentences, choosing
each sentence according to its likelihood as defined by the model.

• Language models offer a way to assign a probability to a sentence or other
  sequence of words or tokens, and to predict a word or token from preceding
  words or tokens.
• N-grams are perhaps the simplest kind of language model. They are Markov
  models that estimate words from a fixed window of previous words. N-gram
  models can be trained by counting in a training corpus and normalizing the
  counts (the maximum likelihood estimate).
• N-gram language models can be evaluated on a test set using perplexity.
• The perplexity of a test set according to a language model is a function of
  the probability of the test set: the inverse test set probability according to the
  model, normalized by the length.
• Sampling from a language model means to generate some sentences, choos
  ing each sentence according to its likelihood as defined by the model.
• Smoothing algorithms provide a way to estimate probabilities for events that
  were unseen in training. Commonly used smoothing algorithms for n-grams
  include add-1 smoothing, or rely on lower-order n-gram counts through inter
  polation

## Resources
1. <span id="resources-speculative-sampling"></span> [Speculative Sampling](https://github.com/hemingkx/SpeculativeDecodingPapers)
2. <span id="resources-llama-cpp-docs-speculative-md"></span> [llama.cpp: docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
3. <span id="resources-must-read-papers-and-blogs-on-speculative-decoding"></span> [Must-read papers and blogs on Speculative Decoding](https://github.com/hemingkx/SpeculativeDecodingPapers)
4. <span id="resources-accelerating-large-language-model-decoding-with-speculative-sampling"></span> [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
5. <span id="resources-accelerating-llm-inference-with-staged-speculative-decoding"></span> [Accelerating LLM Inference with Staged Speculative Decoding](https://arxiv.org/abs/2308.04623)
6. <span id="resources-looking-back-at-speculative-decoding-hacker-news"></span> [Looking Back at Speculative Decoding HN](https://news.ycombinator.com/item?id=43216518)
7. <span id="resources-instantaneous-grammatical-error-correction-with-shallow-aggressive-decoding"></span> [Instantaneous Grammatical Error Correction with Shallow Aggressive Decoding](https://arxiv.org/abs/2106.04970)
8. <span id="resources-a-hitchhikers-guide-to-speculative-decoding"></span> [A Hitchhiker's Guide to Speculative Decoding](https://pytorch.org/blog/hitchhikers-guide-speculative-decoding)
9. <span id="resources-looking-back-at-speculative-decoding"></span> [Looking back at speculative decoding](https://research.google/blog/looking-back-at-speculative-decoding)
10. <span id="resources-learning-harmonized-representations-for-speculative-sampling"></span> [Learning Harmonized Representations for Speculative Sampling](https://arxiv.org/abs/2408.15766)
11. <span id="resources-llama-cpp-speculative-sampling-2x-faster-inference-for-large-models"></span> [Llama.cpp speculative sampling: 2x faster inference for large models](https://news.ycombinator.com/item?id=37390024)
12. <span id="resources-speculative-poc-for-speeding-up-inference-via-speculative-sampling-by-ggerganov"></span> [Speculative: PoC for speeding-up inference via speculative sampling by ggerganov](https://news.ycombinator.com/item?id=37357783)
13. <span id="resources-speculative-sampling-explained"></span> [Speculative Sampling Explained](https://saibo-creator.github.io/post/2024_03_08_speculative_sampling)
14. <span id="resources-llama-add-example-for-speculative-sampling-2030"></span> [llama : add example for speculative sampling #2030](https://github.com/ggml-org/llama.cpp/issues/2030)
15. <span id="resources-speculative-poc-for-speeding-up-inference-via-speculative-sampling-#2926"></span> [speculative : PoC for speeding-up inference via speculative sampling #2926](https://github.com/ggml-org/llama.cpp/pull/2926)
16. <span id="resources-enable-speculative-decoding-5800"></span> [Enable speculative decoding #5800](https://github.com/ollama/ollama/issues/5800)
17. <span id="resources-understanding-llm-system-with-3-layer-abstraction"></span> [Understanding LLM System with 3-layer Abstraction](https://ralphmao.github.io/ML-software-system)
18. <span id="resources-speculative-decoding-for-2x-faster-whisper-inference"></span> [Speculative Decoding for 2x Faster Whisper Inference](https://huggingface.co/blog/whisper-speculative-decoding)
19. <span id="resources-speculative-refactor-and-add-a-simpler-example-10362"></span> [speculative : refactor and add a simpler example #10362](https://github.com/ggml-org/llama.cpp/pull/10362)
20. <span id="resources-fast-inference-from-transformers-via-speculative-decoding"></span> [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
21. <span id="resources-speculative_decoding-ipynb"></span> [speculative_decoding.ipynb](https://colab.research.google.com/github/sanchit-gandhi/notebooks/blob/main/speculative_decoding.ipynb#scrollTo=af0b3757-72dc-48a8-9d9d-fc135386cae5)
22. <span id="resources-medusa:-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads"></span> [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)
23. <span id="resources-reward-guided-speculative-decoding-for-efficient-llm-reasoning"></span> [Reward-Guided Speculative Decoding for Efficient LLM Reasoning](https://arxiv.org/abs/2501.19324)
24. <span id="resources-speculative-speculative-decoding"></span> [Speculative Speculative Decoding](https://arxiv.org/pdf/2603.03251)
25. <span id="talon-confidence-aware-speculative-decoding-with-adaptive-token-trees"></span>[TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](https://arxiv.org/abs/2601.07353)
26. <span id="compiler-assisted-speculative-sampling-for-accelerated-llm-inference-on-heterogeneous-edge-devices"></span>[Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices](https://arxiv.org/pdf/2602.08060)
27. <span id="an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference"></span>[An Introduction to Speculative Decoding for Reducing Latency in AI Inference](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)
28. [SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths](https://arxiv.org/abs/2405.19715)
29. [Efficient Speculative Decoding for Llama at Scale](https://arxiv.org/abs/2508.08192)
30. [EAGLE-3 in llama.cpp: discussion #15902](https://github.com/ggml-org/llama.cpp/discussions/15902), [PR #18039](https://github.com/ggml-org/llama.cpp/pull/18039), [PR #18471](https://github.com/ggml-org/llama.cpp/pull/18471)
31. [DFlash](https://arxiv.org/abs/2602.06036) ([code](https://github.com/z-lab/dflash))
32. [server: fix checkpoints creation, llama.cpp PR #22929](https://github.com/ggml-org/llama.cpp/pull/22929)

## Transformer basics

- logits: raw score per vocab token, before softmax (14.2, 11.7, 8.4). greedy = argmax
- softmax: scores -> probabilities summing to 1 (14.2, 11.7, 8.4 -> 0.92, 0.075, 0.005).
  used twice: attention weights, next-token probabilities
- embedding table: [vocab_size][d_model]
- each layer = attention (tokens exchange info) + FFN (each token transforms its own vector)
- decoder-only (GPT, Llama, Qwen, Mistral, Gemma): models P(next | previous), causal mask,
  token i only sees 0..i. encoder-only sees both directions (embeddings), encoder-decoder
  is the original translation setup
- attention: every token makes q, k, v
  - score(i, j) = q_i · k_j / sqrt(d_head), future positions masked to -inf, softmax
  - output_i = Σ_j w_ij · v_j
  - "The animal didn't cross the street because it was tired": it -> animal
- RoPE: rotates q/k by position, so q·k carries relative distance. KV entries need the right positions
- SiLU(x) = x · sigmoid(x). nonlinearity, without it stacked matmuls are one linear map
- KV cache: k/v of previous positions, per layer. a new token only computes its own
- BPE: text -> subword pieces, any string (typos, code) fits a fixed vocab

```
attention = talk to previous tokens
FFN       = per-token transform
KV cache  = remembered k/v
LM head   = final vector -> vocab scores
sampler   = pick the next token
```

## How a verify round works

KV cache holds A B C D, pending token E, the drafter proposes F G H
(3 cheap sequential draft steps).

target batch = [E, F, G, H], one forward pass. Causal attention, so each row
sees exactly the prefix AR would have seen:

| row | sees | used for |
|---|---|---|
| 0 | A..E | check F |
| 1 | A..F | check G |
| 2 | A..G | check H |
| 3 | A..H | bonus |

Left to right, stop at the first mismatch (match rule, X = target's pick):
- reject at 0: X != F -> emit X. G and H assumed F, thrown away
- F, G match, X != H -> emit F G X (X = correction)
- all match -> emit F G H + I from row 3 (bonus, logits already there)

Every round = zero or more accepted drafts + exactly one target token
(correction or bonus), hence `accepted.size() - 1` drafts.

Cost: AR = 4 sequential target calls for 4 tokens. Spec, all accepted = 3 cheap
draft calls + 1 batched target call. Rejections waste part of the batch: work per
round is ~fixed, acceptance decides how many tokens it yields.

Correctness:
- greedy: accepted draft = target argmax, correction = target argmax -> same prefix
  as AR after every round -> identical output (up to float near-ties)
- ratio rule: same distribution as AR sampling, not the same tokens for the "same"
  seed, the two consume randomness differently
- CPU analogy: predict a path, execute it, retire valid work in order, flush on mispredict

### One round in spectre
```mermaid
    flowchart TD
      START(["pending_token = last prompt token<br/>(the rest of the prompt is prefilled)"]) --> LOOP
      subgraph LOOP["one speculative round"]
        P{"--ngram ?"}
        P -->|yes| NG["drafter: ngram_simple<br/>pattern = last N-1 accepted tokens + pending<br/>find its latest earlier match in the accepted history<br/>copy up to M tokens after it"]
        P -->|no| DM
        NG --> USABLE{"proposal usable?<br/>non-empty, not an echo of the last N tokens,<br/>not a loop like AAAA, ABAB, ABCABC"}
        USABLE -->|yes| TRIM
        USABLE -->|no| DM{"--draft-model ?"}
        DM -->|yes| DFT["drafter: draft model<br/>llama_decode on ctx_draft<br/>sample up to n_max tokens<br/>(keeps q per position for the ratio rule)"]
        DM -->|no| EMPTY["proposal = empty<br/>this round is AR"]
        DFT --> TRIM["cut to n_max / drop if shorter than n_min"]
        EMPTY --> TRIM
        TRIM --> BATCH["target batch =<br/>pending_token + proposal[0..k)"]
        BATCH --> TGT["verifier forward pass<br/>llama_decode(ctx_target, batch)<br/>one batched eval, k+1 logit rows"]
        TGT --> VER["verify_draft_proposals<br/>for i in 0..k-1, X = target sample at row i<br/>match rule: keep proposal[i] iff it equals X<br/>ratio rule: keep it with prob min(1, p/q)<br/>stop at the first reject"]
        VER --> KIND{what happened?}
        KIND -->|"reject at i"| COR["Correction<br/>keep proposal[0..i)<br/>emit X (match rule) or a draw<br/>from max(0, p - q) (ratio rule)"]
        KIND -->|"all k kept"| BON["Bonus<br/>keep all k drafts<br/>emit the sample at row k, free"]
        KIND -->|"k = 0"| AR["Autoregressive<br/>no drafts<br/>emit the sample at row 0"]
      end
      COR --> COMMIT
      BON --> COMMIT
      AR --> COMMIT
      COMMIT["append kept tokens to the KV mirror<br/>pending_token = last emitted token"]
      COMMIT --> RM["llama_memory_seq_rm<br/>drop target KV past the keep point"]
      RM --> EOS{"EOS or n_predict?<br/>(checked after every emitted token)"}
      EOS -->|no| LOOP
      EOS -->|yes| DONE(["finalize_run<br/>meta.json + tokens.csv"])
      NOTE["ratio rule = draft-model rounds with sampling and --verify ratio (the default)<br/>match rule = --greedy, --verify match, n-gram proposals"]
```
### Verifying three proposals
```mermaid
    sequenceDiagram
      participant D as Drafter<br/>n-gram or draft model
      participant T as Target<br/>ctx_target
      participant S as Target sampler<br/>greedy or top-k, top-p, temperature
      participant V as verify_draft_proposals
      Note over D: proposes H0 H1 H2 (not yet accepted)
      D->>T: batch = pending, H0, H1, H2
      T->>T: one llama_decode
      Note over T: row 0 predicts after pending<br/>row 1 after H0, row 2 after H1, row 3 after H2
      loop i = 0, 1, 2
        V->>S: sample(row i)
        S-->>V: X
        alt Hi kept (match rule: Hi == X, ratio rule: u < p(Hi)/q(Hi))
          V-->>V: accept Hi
        else Hi rejected
          V-->>V: Correction at i, stop
        end
      end
      opt all three kept
        V->>S: sample(row 3)
        S-->>V: bonus token
        V-->>V: Bonus: emit H0 H1 H2 + bonus
      end
      Note over V: match rule: the correction token is X<br/>ratio rule: it is redrawn from max(0, p - q) after the loop<br/>ratio rule only in draft-model rounds with sampling
```

## TL;DR

Setup: target M_p (big), drafter M_q (small, SAME tokenizer, or n-gram)

1. Prefill: target reads prompt -> KV cache -> 1st token = "pending"
2. Draft: M_q proposes d1..dγ (autoregressive, cheap), keep q at each step
3. Verify: target runs [pending, d1..dγ] in ONE pass
   -> p at every position (pos i judges d(i+1), pos γ = bonus)
   -> cost ≈ 1 token (decode is memory-bound: weights read once)
4. Accept L->R:
   - accept di w.p. min(1, p(di)/q(di))
   - 1st reject: resample from norm(max(0, p-q)), STOP
   - all accepted: +1 bonus from p at pos γ
   => 1 .. γ+1 tokens per target pass
5. Rollback: drop rejected KV entries (target + draft)
6. Repeat until EOS / limit

LOSSLESS: min(p,q) + max(0,p-q) = p
  -> output ~ p exactly; drafter affects SPEED only
  greedy: accept iff di == argmax p

SPEED: α = accept rate, c = t_draft / t_target
  E[tokens/round] = (1 - α^(γ+1)) / (1 - α)
  cost/round      ≈ 1 + γc
  speedup         ≈ ratio
  high α + low c = win; bad drafter -> SLOWER than AR

TERMS
  spec. decoding = umbrella (draft -> verify)      Leviathan et al. 2023
  spec. sampling = min(1,p/q) + residual rule      Chen et al. 2023
  spectre: both rules, --verify match | ratio
    match rule: accept iff target's sample x~p == di
      lossless, but α = Σ p·q  <=  1 - TV(p,q) = Σ min(p,q)
      same as the ratio rule at greedy

  Example:
```
  draft   | still|      p(d) = q(d) = 0.022
  target  | now|
  accepted 0/8
```

  - match rule: keep only if the target's own roll is also " still" (~2%) -> 0/8
  - ratio rule: p/q = 0.022/0.022 = 1 -> always keep

## Defense Q&A

**Is SD approximate?**
- no (ratio rule): min(p,q) + max(0,p-q) = p -> output ~ target exactly
- match rule is lossless too, just lower acceptance
- greedy parity breaks only at float near-ties -> numerics, not approximation

**Why not just run the small model?**
- different model, different text. SD keeps the 32B output and is ~2x faster

**Why does it save energy, not just time?**
- E = P * t, both drop: decode time more than halves, avg power 297 W -> 248 W
- my guess for the power drop: at n8 ~half the round is 0.5B draft steps (~4.6 ms/token, §6.2),
  which don't saturate memory bw like the 32B does
- not measured -> say "plausible"

**Greedy output != AR, bug?**
- model n8 + hybrid n8 = AR exactly. the other 7 flip at 199 or 221, top-2 p ~0.33 each
- model/hybrid at same n_max flip at same pos, same token, same p (4 decimals) -> same batch size.
  change n_max -> pos moves. a logic bug would follow the drafter, not the batch shape
- other llama.cpp version -> flips moved (164, 199, 221, 247), always near-ties (p 0.28-0.34),
  AR unchanged (new kernel only kicks in at 4+ tokens)
- older llama.cpp flipped AR itself at 164 (894 vs 1565, p 0.32 vs 0.34) -> library arithmetic
- real test = log top-2 logit margin per position (future work)

**Why exactly model n8 and hybrid n8?**
- luck of the last digits in the batched kernels, don't over-explain
- previous llama.cpp: a different set matched (the n4 ones) -> supports numerics

**Acceptance drops with n_max but speed goes up?**
- accept rate counts positions after the 1st rejection that never get checked
- per-position acceptance ~flat: 0.90 / 0.88 / 0.87 (§6.2)
- longer draft = more cheap chances per target pass

**14B/1.5B had 0.90 acceptance and was slower?**
- drafter too expensive relative to target. need high α AND cheap drafter
- 14B Q4_K_M already fast, 1.5B Q8 not much cheaper per step

**Why did the ratio rule only pay off after the code change?**
- v1: llama_sampler_sample for the token, then the whole chain again over 152k to rebuild p/q
  -> sampling twice per position, ~1-1.5 ms each, ~24% of a round at n8
- that ate the +22% tokens/round at T=0.8 (n8 tie, n4 5% slower, T=0.3 13-18% slower)
- now: chain runs once (with dist) on one candidate array, token + survivors from the same pass
- same RNG draws -> all 80 overlapping runs identical tokens, only time changed
- ratio round +0.2-2.4% vs match. at T=0.8: 11-19% faster, 10-17% less energy
- acceptance = the rule, speed = the implementation

**Draft-model speedup 2.05-2.09x -> 2.30x?**
- llama.cpp v1.1.0, PR #31533: few-row MMQ kernel for 2-24 tokens (verify-sized batches)
- Q4_K: used from 4+ tokens -> n4/n8 verify (5/9 tokens) cheaper, n2 (3) and AR (1) not
- same acceptance, cheaper round -> higher speedup

**Only one prompt?**
- yes, limitation, in threats (§6.4)
- the point is the controlled comparison + measurement method. more prompts = rerun the script
- n-gram result depends a lot on the prompt (RAG point)

**Clean GPU measurements?**
- each run waits until no other compute process is on the GPU
- GPU polled every 2 s, per-run GPU state logged
- an earlier contended run: half the throughput, double the energy

**Flash Attention?**
- ~3.6% faster on AR, changes fp order in attention -> last digits of p differ
- under sampling can flip a sample, text diverges from there
- acceptance moved a bit (0.69 -> 0.70), conclusions same

**RAG / production servers?**
- batch 1 (local, edge, one user): clear win
- large batch: idle compute already used by other requests, rejected drafts cost real work -> less gain
- RAG = best case for lookup drafting, answer copies from retrieved text (LLMA, prompt lookup, REST)

**Match rule is just worse, why have it?**
- simplest correct rule, needs no q
- llama.cpp's basic spec path used it until stochastic verify landed in 2026 (PR #27694, cited)
- both rules in one binary -> Campaign B compares only the rule: same models, same kernels

**Σ p·q <= Σ min(p,q) always?**
- yes, term by term: p <= q -> p·q <= p = min(p,q) since q <= 1. symmetric otherwise
- equality only when every term is 0 or p, q one-hot on the same token (greedy)

**What does the Lean proof show?**
- the loop keeps the approved prefix, for ANY accept rule (so both)
- no proposals -> AR round
- rejection at k -> keeps first k proposals, samples target at k
- all approved -> bonus
- bonus -> all approved (the converse)
- every proposal is either fully approved or has a first rejection, so the cases cover every input
- accepted = the longest approved prefix, with no assumptions on the input
- NOT distribution preservation (that's Thm 2.1, on paper)
- model = hand translation of the C++, not the compiled code

## Glossary, Greek and English

| Greek (thesis) | English | note |
|---|---|---|
| κερδοσκοπική αποκωδικοποίηση | speculative decoding | umbrella term |
| κερδοσκοπική δειγματοληψία | speculative sampling | Chen et al.'s name for the ratio-rule algorithm |
| μοντέλο-στόχος | target model | p |
| πρόχειρο μοντέλο / drafter | draft model | q |
| πρόταση (draft) | draft / proposal | the k guessed tokens |
| γύρος | round | one draft + one verify pass |
| επαλήθευση | verification | the batched target pass |
| κανόνας ταύτισης | match rule | keep iff target's sample equals the draft |
| κανόνας λόγου | ratio rule | min(1, p/q) + residual |
| υπολειμματική κατανομή | residual distribution | norm(max(0, p − q)) |
| αποδοχή | acceptance | per proposal (accepted / proposed) or per examined position |
| απόσταση ολικής μεταβολής | total variation distance | 1 − Σ min(p, q) |
| αυτοπαλινδρομική βάση | autoregressive baseline | AR |
| εκκρεμές token | pending token | sampled, not yet decoded |
| διόρθωση | correction | target token at the first rejection |
| bonus | bonus token | extra token when all drafts pass |
| ρυθμαπόδοση | throughput | tok/s |
| καθυστέρηση | latency | ms/token |
| κβαντισμός | quantization | Q4_K_M, Q8_0 |
| σχεδόν ισοπαλία | near-tie | top-2 tokens almost equally likely |
| υβριδική διαδρομή | hybrid path | n-gram first, then the model |
| ανάκτηση | retrieval | the R in RAG |
| παραγωγή επαυξημένη με ανάκτηση | retrieval-augmented generation | RAG (one common Greek rendering) |
