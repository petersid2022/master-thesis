---
marp: true
paginate: true
size: 16:9
---

# Optimizing Text Generation with Large Language Models via Speculative Sampling

Petros Sideris
MSc thesis, Department of Electrical and Computer Engineering, DUTH
Supervisor: Prof. Pavlos S. Efraimidis

December 2026

---

## The problem

- An LLM generates text one token at a time
- Each token needs a full forward pass of the model
- With one request at a time, that pass reads all the weights to do very little arithmetic
- So the GPU spends most of its time waiting for memory

---

## Speculative decoding

- A small, cheap **drafter** guesses the next *k* tokens
- The large **target** scores all *k* guesses in **one** forward pass
- Guesses are kept left to right until the first rejection
  - at the rejection, the target supplies the token itself (correction)
  - if none is rejected, the same pass gives one extra token (bonus)
- One pass of the target yields 1 to *k*+1 tokens
- The output follows the target's distribution exactly

---

## Two verification rules

- **Match rule**: keep a guess if it equals the target's own sample
  - all that greedy decoding needs
- **Ratio rule** (Leviathan et al., Chen et al.): keep a guess with probability min(1, p/q), otherwise sample from the residual max(0, p − q)
- Both preserve the target distribution
- They differ in how many guesses they keep when sampling is stochastic

---

## Research questions

1. With greedy decoding, is the output identical to the baseline?
2. How do the drafting strategy and *n*<sub>max</sub> affect acceptance and speed?
3. How much energy per token do they use?
4. What gets in the way when building this on llama.cpp?
5. With stochastic sampling, how much more does the ratio rule accept than the match rule?

---

## spectre

- C++ inference engine on top of `libllama`
- Four paths with the same target model:
  autoregressive baseline, draft model, n-gram lookup, hybrid (n-gram first, then draft model)
- Verification rule chosen per run: `--verify match|ratio`
- Every run writes `meta.json` and one CSV row per emitted token
- Decode energy measured with NVML

---

## The verification loop, formally verified

- One loop, shared by every drafter and both rules
- Modelled in the Lean 4 proof assistant; proven **for any accept rule**:
  - it keeps exactly the longest approved prefix, for every input
  - the round is autoregressive if and only if there were no proposals
  - a rejection at position *k* accepts exactly the first *k* proposals
  - a bonus token appears only when every proposal is accepted
- Limits: the model is a hand translation of the C++, and it says nothing about probabilities

---

## Setup

- NVIDIA RTX A6000, 48 GB
- Target: Qwen2.5-32B (Q4_K_M), drafter: Qwen2.5-0.5B (Q8_0)
- 256 generated tokens, one code prompt
- **Campaign A**: greedy, *n*<sub>max</sub> ∈ {2, 4, 8}, 3 repetitions
- **Campaign B**: T ∈ {0.3, 0.8}, *n*<sub>max</sub> ∈ {4, 8}, 15 seeds, match vs ratio rule
- llama.cpp v1.1.0

---

## RQ1: same output?

- Two configurations (draft model and hybrid, *n*<sub>max</sub> = 8) matched the baseline exactly
- The rest flipped at position 199 or 221, where the top two tokens are almost tied (p ≈ 0.33 each)
- Where it flips depends on the **batch size**, not the drafter
- Changing only the llama.cpp version moves the flips, always at near-ties
- Points to batched vs single-token arithmetic, not a logic bug
  (and the loop itself is proven correct)

---

## RQ2–3: speed and energy (campaign A)

| | tok/s | speedup | J/token |
|---|---|---|---|
| autoregressive | 30.6 | 1.00× | 9.71 |
| draft model, *n*<sub>max</sub> = 8 | 70.3 | **2.30×** | **3.54** |
| hybrid, *n*<sub>max</sub> = 8 | 68.3 | 2.23× | 3.70 |
| n-gram only, *n*<sub>max</sub> = 8 | 30.4 | 0.99× | 9.72 |

- Up to 64% less energy per token
- n-gram lookup alone is no faster than the baseline, and adds nothing as a first stage

---

## Why the cheap drafter wins

- Acceptance **falls** with *n*<sub>max</sub> (0.84 → 0.71 → 0.55), yet speed **rises**
- What decides the speedup is the drafter's cost, not its acceptance
- A preliminary 14B / 1.5B pair accepted up to 90% and was still 0–10% slower than the baseline
- A faster llama.cpp kernel for verify passes raised 2.09× to 2.30×, with the same acceptance

---

## RQ5: match rule vs ratio rule (campaign B)

- At T = 0.8 the ratio rule accepts **11–12 points more**
  - 11–19% faster and 10–17% less energy per token
- At T = 0.3 both rules perform almost the same
- The gap grows with temperature, as the theory predicts
- A first version sampled twice per position (+24% per round): same acceptance, no speed gain

---

## RQ4: llama.cpp

- Practical obstacles: KV-cache and sampler state after a partial accept, keeping correction / bonus / autoregressive tokens apart, and `llama_sampler_sample` returning only the token, not its distribution
- Contributions to llama.cpp:
  - vocabulary checks in the `speculative` example (merged)
  - ngram-cache: save the dynamic store and fix an update bug (merged)
  - several drafter types together (partly taken into a maintainer's PR)

---

## Limitations

- One GPU, one model pair, one prompt, one llama.cpp version
- Idle power is not subtracted from the energy figures
- Timings depend on the implementation, as the ratio rule's first version showed
- The Lean proofs cover the loop's structure, not the C++ binary itself

---

## Conclusions

- With a cheap drafter, speculative decoding more than halved time and energy per token
- High acceptance is not enough: the cost of drafting and verifying decides the outcome
- The ratio rule pays off at high temperature, once it samples only once per position
- The verification loop is proven correct for any accept rule

---

## Future work

- Log the top-two logit margin to confirm the near-tie explanation
- Sampling on the GPU (experimental in llama.cpp v1.1.0), for both rules
- n-gram lookup on prompts that quote a reference text (RAG-style)
- Adaptive *n*<sub>max</sub>
- A Lean proof of distribution preservation

---

# Thank you

Questions?

Thanks to Prof. Pavlos S. Efraimidis for his guidance, to the department for compute time, and to my family.

---

## Backup: why the ratio rule is exact

- Accepted directly: q(x) · min(1, p(x)/q(x)) = min(p(x), q(x))
- Through the residual: max(0, p(x) − q(x))
- Sum: min(p, q) + max(0, p − q) = p(x)

---

## Backup: why not perplexity?

- Perplexity says how plausible the text is, not which distribution it came from
- A verifier that kept every guess would output the drafter's fluent text
- A bias towards likely tokens would *lower* perplexity
- One wrong token in 256 barely moves the average; comparing sequences catches it at once
