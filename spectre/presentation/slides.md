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
- **Campaign B**: T ∈ {0.3, 0.8}, *n*<sub>max</sub> ∈ {4, 8}, 5 seeds, match vs ratio rule

---

## RQ1: same output?

- One configuration (n-gram, *n*<sub>max</sub> = 2) matched the baseline exactly
- Every other run matched up to position 164, where the top two tokens are almost tied (p ≈ 0.32 each)
- Every drafter flips to the **same** token at the **same** position
- Points to batched vs single-token arithmetic, not a logic bug
  (and the loop itself is proven correct)

---

## RQ2–3: speed and energy (campaign A)

| | tok/s | speedup | J/token |
|---|---|---|---|
| autoregressive | 30.2 | 1.00× | 9.89 |
| draft model, *n*<sub>max</sub> = 8 | 61.8 | **2.05×** | **4.13** |
| hybrid, *n*<sub>max</sub> = 8 | 60.6 | 2.01× | 4.22 |
| n-gram only, *n*<sub>max</sub> = 8 | 27.5 | 0.91× | 10.65 |

- Up to 58% less energy per token
- n-gram lookup alone is slower than the baseline, and adds nothing as a first stage

---

## Why the cheap drafter wins

- Acceptance **falls** with *n*<sub>max</sub> (0.84 → 0.68 → 0.56), yet speed **rises**
- What decides the speedup is the drafter's cost, not its acceptance
- A preliminary 14B / 1.5B pair accepted up to 90% and was still 0–10% slower than the baseline

---

## RQ5: match rule vs ratio rule (campaign B)

- At T = 0.8 the ratio rule accepts **12–16 points more**
  - at *n*<sub>max</sub> = 8: 6% faster and 17% less energy per token
- At T = 0.3 both accept almost the same
  - the ratio rule is 10–16% slower, because it rebuilds p and q at every position
- The gap grows with temperature, as the theory predicts

---

## RQ4: llama.cpp

- Practical obstacles: KV-cache and sampler state after a partial accept, keeping correction / bonus / autoregressive tokens apart, and `libllama` not exposing the sampler's distribution
- Contributions to llama.cpp:
  - vocabulary checks in the `speculative` example (merged)
  - ngram-cache: save the dynamic store and fix an update bug (merged)
  - several drafter types together (partly taken into a maintainer's PR)

---

## Limitations

- One GPU, one model pair, one prompt
- Idle power is not subtracted from the energy figures
- The ratio rule's timings include implementation overhead
- The Lean proofs cover the loop's structure, not the C++ binary itself

---

## Conclusions

- With a cheap drafter, speculative decoding halved time and energy per token
- High acceptance is not enough: the drafter's cost decides the outcome
- The ratio rule pays off at high temperature
- The verification loop is proven correct for any accept rule

---

## Future work

- Log the top-two logit margin to confirm the near-tie explanation
- A cheaper ratio rule that does not rebuild the distributions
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
