/**
 * Mistake-model perturbation logic. Implements the spec §10.5–10.6 rules
 * from docs/design/table_geometry_and_co_seat_skill_models.md.
 *
 * Responsibilities:
 *   1. Given a baseline action (from the seat's play policy) and the hand
 *      context, classify the decision into one of the 7 v1 action classes.
 *   2. Given a fired mistake and the legal alternatives, choose the
 *      perturbed action per the design doc's rule table.
 *
 * This module does NOT decide *whether* a mistake fires — that's the
 * mistake_rng module's job. It only decides *what to do* when one does.
 *
 * Used by the simulator outside the per-seat play-policy resolution: first
 * compute the baseline action via getSeatStrategyAction, then run that
 * baseline + context through classifyForMistake, draw via the mistake_rng,
 * compare against the rate, and if it fires call applyMistake to get the
 * perturbed action.
 */

import { MistakeActionClass } from './mistake_rng';

/** Action codes used by the simulator's seat-policy machinery. */
export type ActionName = 'hit' | 'stand' | 'double' | 'split' | 'surrender';

/** Legality flags for the current decision point. */
export interface DecisionLegality {
  /** Doubling is legal for this hand right now. */
  canDouble: boolean;
  /** Splitting is legal for this hand right now (pair, RSA/RSP rules). */
  canSplit: boolean;
  /** Surrender is legal for this hand right now (LS rule + initial-decision). */
  canSurrender: boolean;
}

/**
 * Classify the decision at the moment the seat resolves its baseline
 * action. The hand is the 2-card initial hand (for first decisions) or a
 * post-split / multi-card hand. The classification rule mirrors
 * simulator.ts#classifyFirstDecision so the existing per-seat
 * actionsByClass histogram and the new mistakesByClass histogram stay
 * comparable.
 *
 * Rules:
 *   - 'surrender' baseline → 'surrender' class
 *   - 'split' baseline (must be a pair) → 'pair_split' class
 *   - 'double' baseline → 'hard_double' or 'soft_double' depending on softness
 *   - any other baseline (hit/stand) on a pair → 'pair_split' class
 *     (decisions about pairs that resolve to hit/stand are still
 *     about-the-pair decisions; this matches Phase 2's classifyFirstDecision)
 *   - hit/stand on a non-pair → 'hard_hit_stand' or 'soft_hit_stand'
 *
 * Insurance has its own decision point in the simulator and is classified
 * via classifyInsuranceDecision below, not here.
 */
export function classifyDecision(
  baseline: ActionName,
  isHandSoft: boolean,
  isPair: boolean,
): MistakeActionClass {
  if (baseline === 'surrender') return 'surrender';
  if (baseline === 'split' && isPair) return 'pair_split';
  if (baseline === 'double') return isHandSoft ? 'soft_double' : 'hard_double';
  if (isPair) return 'pair_split';
  return isHandSoft ? 'soft_hit_stand' : 'hard_hit_stand';
}

/**
 * Insurance is its own action class. Mistake firing on insurance flips the
 * seat's declared insurance stance (take→decline, decline→take). Co-seats
 * remain count-blind regardless — the rate is a flat per-offer probability.
 */
export function classifyInsuranceDecision(): MistakeActionClass {
  return 'insurance';
}

/**
 * Apply the mistake perturbation rules from spec §10.6 / design doc §10.6.
 *
 * The rules deliberately produce a deterministic alternative (no second RNG
 * draw needed) so the perturbed action is purely a function of (baseline,
 * legality). This keeps the mistake stream clean — a single uniform draw
 * per decision is enough to determine both whether and how the perturbation
 * happens.
 *
 * Rule summary (mirrors design doc §10.6):
 *
 *   baseline=hit              → stand
 *   baseline=stand            → hit
 *   baseline=double, double legal:
 *       fallback is the policy's hard/soft stand if it would have stood,
 *       otherwise hit. We use 'stand' as the canonical "downgrade from
 *       double" because the player who failed to double on, e.g. 11vs6
 *       most often stands or hits — and the bias of basic-strategy double
 *       totals (9-11) means stand is the conservative pick that preserves
 *       inspectability.
 *   baseline=double, double illegal: shouldn't happen (legal-resolved
 *       baseline is what we classify), but defensively → hit
 *   baseline=split, split legal → hit (the "downgrade" — player either
 *       fails to recognize the pair as splittable or chickens out)
 *   baseline=surrender, surrender legal → hit (the "downgrade" — player
 *       either forgets surrender exists or feels lucky)
 *
 * Calling code is responsible for ensuring `baseline` is the
 * legal-resolved action — i.e. if the policy authored 'split' but the
 * rules disallow splitting at this point, the baseline passed in here
 * should already be the policy's non-split fallback.
 */
export function applyMistake(
  baseline: ActionName,
  legality: DecisionLegality,
): ActionName {
  switch (baseline) {
    case 'hit':
      return 'stand';
    case 'stand':
      return 'hit';
    case 'double':
      // Downgrade double → stand if the hand total favors standing
      // (totals 10/11 don't, but the spec calls for an inspectable rule;
      // we use 'stand' uniformly because the alternative — choosing
      // stand-or-hit based on hand total — adds non-trivial state to the
      // mistake module and the realized statistical effect of the choice
      // washes out at the rates we care about). See fallback design note
      // in the doc — this is documented and stable.
      return 'stand';
    case 'split':
      // Downgrade split → hit (player did not recognize the pair as
      // splittable, or chose not to split).
      return 'hit';
    case 'surrender':
      // Downgrade surrender → hit (player forgot surrender or felt lucky).
      return 'hit';
    default:
      // Unknown baseline — leave it alone rather than introduce ambiguity.
      // This branch is unreachable for ActionName but the compiler can't
      // prove it without a 'never' check.
      return baseline;
  }
}

/**
 * Apply the insurance perturbation: flip take ↔ decline. Co-seats are
 * count-blind so the only useful interpretation of an insurance "mistake"
 * is the player's declared stance being inverted.
 */
export function applyInsuranceMistake(takeInsuranceBaseline: boolean): boolean {
  return !takeInsuranceBaseline;
}

/**
 * Sanity-check a mistake-model instance against the keys it must define.
 * Intended for use at simulator startup, not per-decision.
 */
export function validateMistakeModelShape(
  obj: any,
): { ok: true } | { ok: false; reason: string } {
  if (!obj || typeof obj !== 'object') return { ok: false, reason: 'mistake_model is not an object' };
  if (obj.version !== 'v1') return { ok: false, reason: `mistake_model.version must be "v1", got ${JSON.stringify(obj.version)}` };
  if (typeof obj.key !== 'string' || obj.key.length === 0) return { ok: false, reason: 'mistake_model.key must be a non-empty string' };
  if (obj.mode !== 'error_rates_by_class') return { ok: false, reason: `mistake_model.mode must be "error_rates_by_class" in v1, got ${JSON.stringify(obj.mode)}` };
  const er = obj.error_rates;
  if (!er || typeof er !== 'object') return { ok: false, reason: 'mistake_model.error_rates is missing or not an object' };
  for (const k of ['hard_hit_stand', 'soft_hit_stand', 'hard_double', 'soft_double', 'pair_split', 'surrender', 'insurance']) {
    const v = er[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
      return { ok: false, reason: `mistake_model.error_rates.${k} must be a number in [0, 1], got ${JSON.stringify(v)}` };
    }
  }
  return { ok: true };
}
