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

/--
  Helper lemmas
-/

-- for any p, either every i < n is approved, or there's a k < n with all i < k approved and k rejected
theorem across_proposals_either_all_are_approved_or_first_rejection_exists_helper
  (proposals : Proposals) (index : Nat) (sampler : SamplerFn) (verifier : VerifierFn)
  :
  (
    ∀ (i : Nat) (hi : i < proposals.length), verifier { target := sampler (index + i), draft := proposals[i], position := some (index + i) } = true
  )
  ∨
  (
    ∃ (k : Nat) (hk : k < proposals.length), (∀ (i : Nat) (hi : i < k), verifier { target := sampler (index + i), draft := proposals[i], position := some (index + i) } = true)
      ∧
    (verifier { target := sampler (index + k), draft := proposals[k], position := some (index + k) } = false)
  )
  := by
    induction proposals generalizing index with
    | nil =>
      simp
    | cons head tail ih =>
      cases h : verifier { target := sampler index, draft := head, position := some index } with
      | true =>
        rcases ih (index + 1) with htail | ⟨k, hk, h_before_rejection, h_rejected⟩
        · -- head approved, tail all approved
          left
          intro i hi
          cases i with
          | zero =>
            simp [h]
          | succ k =>
            simp_all
            have e : index + (k + 1) = index + (1 + k) := by omega
            rw [e]
            have m : index + (1 + k) = index + 1 + k := by omega
            rw [m]
            exact htail k (by simpa using hi)
        · -- head approved, tail rejects first at k
          right
          refine ⟨k + 1, ?_, ?_, ?_⟩
          · -- 1. k + 1 is inside the list
            simpa using hk
          · -- 2. everything before k + 1 is approved
            intro i hi
            cases i with
            | zero =>
              simp [h]
            | succ z =>
              simp_all
              have e : index + (z + 1) = index + (1 + z) := by omega
              rw [e]
              have m : index + (1 + z) = index + 1 + z := by omega
              rw [m]
              exact h_before_rejection z (by omega)
          · -- 3. k + 1 is rejected
            simp_all
            have e : index + (k + 1) = index + (1 + k) := by omega
            rw [e]
            have m : index + (1 + k) = index + 1 + k := by omega
            rw [m]
            exact h_rejected
      | false =>
        right
        exists 0
        simp [h]

theorem skip_approved_prefix_helper
  (proposals : Proposals) (accumulator : LlamaTokens) (accepted : LlamaTokens) (index : Nat)
  (rest : LlamaTokens) (sampler : SamplerFn) (verifier : VerifierFn)
  (h1 : ∀ (i : Nat) (hi : i < accepted.length), verifier { target := sampler (index + i), draft := accepted[i], position := some (index + i) } = true)
  (h2 : proposals = accepted ++ rest := by simp_all)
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
      · have h := h1 0 (by simp)
        simp_all
      · have h := ih (accumulator ++ [head]) (index + 1) (by
          intro i' hi'
          have h' := h1 (i' + 1) (by grind)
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

/--
  Claims:
    #1  : No proposals -> label is "autoregressive".
    #2  : Rejecting draft 0 stops the round immediately, ignoring later drafts.
    #3  : Label "autoregressive" -> there were no proposals.
    #4  : Approving first k and rejecting k -> accepts [0..k-1], samples target from sampler[k].
    #5<-: Non-empty proposals all approved -> bonus, all accepted, no rejected index, target = sampler[len].
    #5->: Bonus -> all proposals were approved.
    #6  : Accepted is always the longest contiguous approved prefix (no assumptions).
-/

theorem first_claim_autoregressive_when_zero_proposals
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn) (hypothesis : proposals = []) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.autoregressive := by
    rw [hypothesis]
    simp [verify_draft_proposals, verify_step]

theorem second_claim_stops_at_first_rejection
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn)
  (h1 : proposals = proposal :: rest)
  (h2 : ∀ s : VerificationState, s.draft ≠ s.target → verifier s = false)
  (h3 : proposal ≠ sampler 0) :
  (verify_draft_proposals proposals sampler verifier).kind = VerificationKind.correction ∧
  (verify_draft_proposals proposals sampler verifier).rejected_index = some 0 ∧
  (verify_draft_proposals proposals sampler verifier).accepted = [] ∧
  (verify_draft_proposals proposals sampler verifier).target = sampler 0 := by
    simp [h1, h2, h3, verify_draft_proposals, verify_step]

theorem third_claim_autoregressive_so_no_proposals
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
      · exact
      (verify_step_nonzero_index_means_not_autoregressive_after_kind_helper tail [head] 1 sampler verifier (by omega)) hypothesis_r_kind_is_ar

theorem fourth_claim_rejection_at_any_index_k
  (proposals : Proposals) (accepted : LlamaTokens) (rest : LlamaTokens) (rejected : LlamaToken)
  (sampler : SamplerFn) (verifier : VerifierFn)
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

theorem fifth_claim_all_approved_then_kind_is_bonus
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

theorem fifth_claim_kind_is_bonus_then_all_proposals_are_accepted
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn)
  (hypothesis : ∃ r : VerificationResults, verify_draft_proposals proposals sampler verifier = r ∧ r.kind = VerificationKind.bonus) :
  (∀ (i : Nat) (hi : i < proposals.length), verifier { target := sampler (i), draft := proposals[i], position := some (i) } = true) := by
    cases h : across_proposals_either_all_are_approved_or_first_rejection_exists_helper proposals 0 sampler verifier with
    | inl h_accepted_all =>
      intro i hi
      simpa using h_accepted_all i hi
    | inr h_accepted_up_until_k =>
      rcases across_proposals_either_all_are_approved_or_first_rejection_exists_helper proposals 0 sampler verifier with h_all | ⟨k, hk, h_before_rejection, h_rejected_at_k⟩
      · -- all approved
        intro i hi
        simpa using h_all i hi
      · -- first rejection at k: impossible, the kind would be correction
        exfalso
        obtain ⟨result, h_result, h_result_kind⟩ := hypothesis
        -- cut the list in three: before k, the rejected draft, after it
        have h_split : proposals = proposals.take k ++ proposals[k] :: proposals.drop (k + 1) := by
          simp
        -- the 'before' part has length k
        have h_len : (proposals.take k).length = k := by
          simp
          omega
        have h4 := fourth_claim_rejection_at_any_index_k proposals (proposals.take k) (proposals.drop (k + 1)) proposals[k] sampler verifier h_split
          (by
            intro i hi
            rw [h_len] at hi
            simpa using h_before_rejection i hi
          )
          (by
            rw [h_len]
            simpa using h_rejected_at_k
          )
        rw [h_result, h_result_kind] at h4
        exact absurd h4.1 (by decide)

theorem sixth_claim_accepted_is_longest_approved_prefix
  (proposals : Proposals) (sampler : SamplerFn) (verifier : VerifierFn) :
  (∃ (k : Nat) (hk : k ≤ proposals.length),
  (verify_draft_proposals proposals sampler verifier).accepted = proposals.take k ∧
  (∀ (i : Nat) (hi : i < k), verifier { target := sampler (i), draft := proposals[i], position := some (i) } = true) ∧
  (∀ (h_next : k < proposals.length), verifier { target := sampler (k), draft := proposals[k], position := some (k) } = false)) := by
    rcases across_proposals_either_all_are_approved_or_first_rejection_exists_helper proposals 0 sampler verifier with h_all | ⟨k, hk, h_before_rejection, h_rejected_at_k⟩
    · -- all approved: k is the whole length
      refine ⟨proposals.length, Nat.le_refl _, ?_, ?_, ?_⟩
      · -- accepted = take length
        cases proposals with
        | nil =>
          simp [verify_draft_proposals, verify_step]
        | cons head tail =>
          have h_all' : ∀ (i : Nat) (hi : i < (head :: tail).length),
            verifier { target := sampler (i), draft := (head :: tail)[i], position := some (i) } = true := by
            intro i hi
            simpa using h_all i hi
          have h5 := fifth_claim_all_approved_then_kind_is_bonus (head :: tail) sampler verifier h_all' (by simp)
          simpa using h5.2.2.1
      · -- all i < length approved
        intro i hi
        simpa using h_all i hi
      · -- next draft is rejected
        intro h
        omega
    · -- first rejection at k
      have h_split : proposals = proposals.take k ++ proposals[k] :: proposals.drop (k + 1) := by
          simp

      have h_len : (proposals.take k).length = k := by
        simp
        omega

      have h4 := fourth_claim_rejection_at_any_index_k proposals (proposals.take k) (proposals.drop (k + 1)) proposals[k] sampler verifier h_split
        (by
          intro i hi
          rw [h_len] at hi
          simpa using h_before_rejection i hi
        )
        (by
          rw [h_len]
          simpa using h_rejected_at_k
        )

      refine ⟨k, by omega, ?_, ?_, ?_⟩
      · exact h4.2.2.1 -- accepted = take k
      · -- all i < k approved
        intro i hi
        simpa using h_before_rejection i hi
      · -- draft k rejected
        intro _
        simpa using h_rejected_at_k

end verify_draft_proposals

#guard (verify_draft_proposals [] (fun _ => 0) (fun _ => true)).kind == VerificationKind.autoregressive
#guard (verify_draft_proposals [] (fun _ => 0) (fun _ => true)).target == 0
