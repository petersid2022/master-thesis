-- Accepted drafts are exactly the longest prefix the verifier approves:
--  1. it stops at the first rejection
--  2. a bonus token comes only if all are accepted
--  3. autoregressive only when the proposal is empty

-- Notes:
-- `Id`: identity monad with no side effects (keeping verify_draft_proposals pure)
-- translate the function's logic into a pure Lean model (a "shallow embedding") and prove properties about that model

-- https://lean-lang.org/functional_programming_in_lean/find/?domain=Verso.Genre.Manual.section&name=abbrev-vs-def
abbrev LlamaToken  : Type := Nat
abbrev LlamaTokens : Type := List LlamaToken

inductive VerificationKind where
  | correction
  | bonus
  | draft
  | autoregressive
  deriving Repr, DecidableEq, BEq

structure VerificationState where
  target   : LlamaToken := 0
  draft    : LlamaToken := 0
  position : Option Nat := none
  deriving Repr, BEq

structure VerificationResults where
  target         : LlamaToken       := 0
  accepted       : LlamaTokens      := []
  rejected_index : Option Nat       := none
  kind           : VerificationKind := VerificationKind.autoregressive
  deriving Repr, BEq

abbrev Proposals  : Type := LlamaTokens
abbrev SamplerFn  : Type := Nat -> LlamaToken
abbrev VerifierFn : Type := VerificationState -> Bool

def verify_draft_proposals (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn) : VerificationResults :=
  verify_step proposals sampler verifier 0 []
where
  verify_step : Proposals -> SamplerFn -> VerifierFn -> Nat -> LlamaTokens -> VerificationResults
  | [], sampler, _, idx, accepted =>
    let kind := if idx == 0 then VerificationKind.autoregressive else VerificationKind.bonus
    { target := sampler idx, accepted := accepted, kind := kind }
  | proposal :: tail, sampler, verifier, idx, accepted =>
    let draft := proposal
    let target := sampler idx
    if !verifier { draft := draft, target := target, position := some idx } then
      { target := target, accepted := accepted, rejected_index := some idx, kind := VerificationKind.correction }
    else
      let accepted := accepted ++ [draft]
      verify_step tail sampler verifier (idx + 1) accepted

namespace verify_draft_proposals

theorem skip_approved_prefix_helper
  (proposals : Proposals) (accumulator : LlamaTokens) (accepted : LlamaTokens) (index : Nat)
  (rest : LlamaTokens) (sampler : SamplerFn) (verifier : VerifierFn)
  (h2 : ∀ (i : Nat) (hi : i < accepted.length), verifier { target := sampler (index + i), draft := accepted[i], position := some (index + i) } = true)
  (h1 : proposals = accepted ++ rest := by simp_all)
  :
  (verify_step proposals sampler verifier index accumulator) = (verify_step rest sampler verifier (index + accepted.length) (accumulator ++ accepted))
  := by
    subst proposals
    induction accepted generalizing index accumulator with
    | nil =>
      simp
    | cons head tail ih =>
      simp [verify_step]
      split
      · have h := h2 0 (by simp)
        simp_all
      · have h := ih (accumulator ++ [head]) (index + 1) (by
          intro i' hi'
          have h' := h2 (i' + 1) (by grind)
          have e : index + (i' + 1) = index + 1 + i' := by omega
          rw [e] at h'
          simpa using h'
        )
        rw [h]
        simp_all
        have e : index + 1 + tail.length = index + (tail.length + 1) := by omega
        rw [e]

theorem verify_step_nonzero_index_means_not_autoregressive_after_kind_helper
  (proposals : Proposals) (accepted : LlamaTokens) (index : Nat) (sampler : SamplerFn) (verifier : VerifierFn) (hypothesis : index ≠ 0) :
  (verify_step proposals sampler verifier index accepted).kind ≠ VerificationKind.autoregressive := by
    induction proposals generalizing index accepted with
    | nil =>
      simp [hypothesis, verify_step]
    | cons head tail ih =>
      simp [verify_step]
      split
      · simp
      · exact ih (accepted ++ [head]) (index + 1) (by omega)

-- 1st claim: no proposals → the label is autoregressive
theorem autoregressive_when_zero_proposals
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn) (hypothesis : proposals = []) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.autoregressive := by
    rw [hypothesis]
    simp [verify_draft_proposals, verify_step]

-- 2nd claim: if the verifier refuses the first draft, the round stops, whatever it would have said about later drafts
theorem stops_at_first_rejection
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn)
  (h1 : proposals = proposal :: rest)
  (h2 : ∀ s : VerificationState, s.draft ≠ s.target → verifier s = false)
  (h3 : proposal ≠ sampler 0) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.correction ∧
  (verify_draft_proposals proposals sampler verifier).rejected_index = some 0 ∧
  (verify_draft_proposals proposals sampler verifier).accepted = [] ∧
  (verify_draft_proposals proposals sampler verifier).target = sampler 0 := by
    simp [h1, h2, h3, verify_draft_proposals, verify_step]

-- 3rd claim: the label is autoregressive → there were no proposals
theorem autoregressive_so_no_proposals
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn)
  (h : ∃ r : VerificationResults, verify_draft_proposals proposals sampler verifier = r ∧ r.kind = VerificationKind.autoregressive) :
  proposals = [] := by
    obtain ⟨r, hypothesis_result_is_r, hypothesis_r_kind_is_ar⟩ := h
    cases proposals with
    | nil =>
      rfl
    | cons head tail =>
      simp
      subst r
      unfold verify_draft_proposals at hypothesis_r_kind_is_ar
      unfold verify_step at hypothesis_r_kind_is_ar
      dsimp only at hypothesis_r_kind_is_ar
      split at hypothesis_r_kind_is_ar
      · simp at hypothesis_r_kind_is_ar
      · exact (verify_step_nonzero_index_means_not_autoregressive_after_kind_helper tail [head] 1 sampler verifier (by omega)) hypothesis_r_kind_is_ar

-- 4th claim: verifier approves first k proposals, rejects proposal k (correction), accepted list is first k proposals, target = sampler k
theorem rejection_at_any_index_k
  (proposals : Proposals) (accepted : LlamaTokens) (rest : LlamaTokens) (rejected : LlamaToken) (sampler : SamplerFn) (verifier : VerifierFn)
  (h1 : proposals = accepted ++ rejected :: rest)
  (h2 : ∀ (i : Nat) (hi : i < accepted.length), verifier { target := sampler i, draft := accepted[i], position := some i } = true)
  (h3 : verifier { target := sampler accepted.length, draft := rejected, position := some accepted.length } = false) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.correction ∧
  (verify_draft_proposals proposals sampler verifier).rejected_index = some accepted.length ∧
  (verify_draft_proposals proposals sampler verifier).accepted = accepted ∧
  (verify_draft_proposals proposals sampler verifier).target = sampler accepted.length := by
    unfold verify_draft_proposals
    have h2' : ∀ (i : Nat) (hi : i < accepted.length),
      verifier { target := sampler (0 + i), draft := accepted[i], position := some (0 + i) } = true := by
      intro i hi
      have e : 0 + i = i := by omega
      rw [e]
      simp_all
    have h := skip_approved_prefix_helper proposals [] accepted 0 (rejected :: rest) sampler verifier h2' h1
    rw [h]
    simp [verify_step, h3]

-- 5th claim: non-empty proposals, all approved → bonus, all accepted, no rejected index, target = sampler (proposals.length)
theorem all_approved_then_kind_is_bonus
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn)
  (h1 : ∀ (i : Nat) (hi : i < proposals.length), verifier { target := sampler i, draft := proposals[i], position := some i } = true)
  (h2 : proposals ≠ []) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.bonus ∧
  (verify_draft_proposals proposals sampler verifier).rejected_index = none ∧
  (verify_draft_proposals proposals sampler verifier).accepted = proposals ∧
  (verify_draft_proposals proposals sampler verifier).target = sampler proposals.length := by
    unfold verify_draft_proposals
    have h2' : ∀ (i : Nat) (hi : i < proposals.length),
      verifier { target := sampler (0 + i), draft := proposals[i], position := some (0 + i) } = true := by
      intro i hi
      have e : 0 + i = i := by omega
      rw [e]
      simp_all
    have h := skip_approved_prefix_helper proposals [] proposals 0 [] sampler verifier h2'
    rw [h]
    simp [verify_step, h2]

end verify_draft_proposals

#guard (verify_draft_proposals [] (fun _ => 0) (fun _ => true)).kind == VerificationKind.autoregressive
#guard (verify_draft_proposals [] (fun _ => 0) (fun _ => true)).target == 0
