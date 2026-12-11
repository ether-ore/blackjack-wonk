/**
 * Unit tests for mistake_model.ts. Covers classification + perturbation +
 * validateMistakeModelShape. Cross-checked against simulator.ts's existing
 * classifyFirstDecision so the two stay coherent.
 */

import { strict as assert } from 'node:assert';
import { test } from 'node:test';

import {
  ActionName,
  classifyDecision,
  classifyInsuranceDecision,
  applyMistake,
  applyInsuranceMistake,
  validateMistakeModelShape,
  DecisionLegality,
} from './mistake_model';

const ALL_LEGAL: DecisionLegality = { canDouble: true, canSplit: true, canSurrender: true };

// ---------- classifyDecision ----------

test('classifyDecision: surrender baseline → surrender class', () => {
  assert.equal(classifyDecision('surrender', false, false), 'surrender');
});

test('classifyDecision: split baseline on a pair → pair_split', () => {
  assert.equal(classifyDecision('split', false, true), 'pair_split');
});

test('classifyDecision: hard double → hard_double', () => {
  assert.equal(classifyDecision('double', false, false), 'hard_double');
});

test('classifyDecision: soft double → soft_double', () => {
  assert.equal(classifyDecision('double', true, false), 'soft_double');
});

test('classifyDecision: hit/stand on a pair → pair_split', () => {
  // Pair of 5s where policy says hit (because basic strategy on 10 vs T treats
  // it as a 10 hit). Phase 2's classifyFirstDecision puts that in the
  // pair_split bucket because the decision is about the pair.
  assert.equal(classifyDecision('hit', false, true), 'pair_split');
  assert.equal(classifyDecision('stand', false, true), 'pair_split');
});

test('classifyDecision: hit/stand on a non-pair, hard total → hard_hit_stand', () => {
  assert.equal(classifyDecision('hit', false, false), 'hard_hit_stand');
  assert.equal(classifyDecision('stand', false, false), 'hard_hit_stand');
});

test('classifyDecision: hit/stand on a soft non-pair → soft_hit_stand', () => {
  assert.equal(classifyDecision('hit', true, false), 'soft_hit_stand');
  assert.equal(classifyDecision('stand', true, false), 'soft_hit_stand');
});

test('classifyInsuranceDecision: always insurance', () => {
  assert.equal(classifyInsuranceDecision(), 'insurance');
});

// ---------- applyMistake ----------

test('applyMistake: hit → stand', () => {
  assert.equal(applyMistake('hit', ALL_LEGAL), 'stand');
});

test('applyMistake: stand → hit', () => {
  assert.equal(applyMistake('stand', ALL_LEGAL), 'hit');
});

test('applyMistake: double → stand', () => {
  assert.equal(applyMistake('double', ALL_LEGAL), 'stand');
});

test('applyMistake: split → hit', () => {
  assert.equal(applyMistake('split', ALL_LEGAL), 'hit');
});

test('applyMistake: surrender → hit', () => {
  assert.equal(applyMistake('surrender', ALL_LEGAL), 'hit');
});

test('applyMistake: idempotent across legality changes (deterministic fallback)', () => {
  // The fallback rules don't depend on legality flags in v1 — the spec
  // says calling code should pass the legal-resolved baseline. Verify
  // this stays true by sweeping flag permutations.
  for (const canDouble of [true, false]) {
    for (const canSplit of [true, false]) {
      for (const canSurrender of [true, false]) {
        const legality = { canDouble, canSplit, canSurrender };
        assert.equal(applyMistake('hit', legality), 'stand');
        assert.equal(applyMistake('stand', legality), 'hit');
        assert.equal(applyMistake('double', legality), 'stand');
        assert.equal(applyMistake('split', legality), 'hit');
        assert.equal(applyMistake('surrender', legality), 'hit');
      }
    }
  }
});

test('applyInsuranceMistake: take ↔ decline', () => {
  assert.equal(applyInsuranceMistake(true), false);
  assert.equal(applyInsuranceMistake(false), true);
});

// ---------- validateMistakeModelShape ----------

test('validateMistakeModelShape: accepts a well-formed v1 instance', () => {
  const inst = {
    version: 'v1',
    key: 'casual_co_seat_v1',
    mode: 'error_rates_by_class',
    error_rates: {
      hard_hit_stand: 0.01,
      soft_hit_stand: 0.04,
      hard_double: 0.02,
      soft_double: 0.06,
      pair_split: 0.03,
      surrender: 0.05,
      insurance: 0.08,
    },
  };
  const result = validateMistakeModelShape(inst);
  assert.equal((result as any).ok, true);
});

test('validateMistakeModelShape: rejects wrong version', () => {
  const inst = { version: 'v2', key: 'foo', mode: 'error_rates_by_class', error_rates: {} };
  const result = validateMistakeModelShape(inst);
  assert.equal((result as any).ok, false);
});

test('validateMistakeModelShape: rejects missing class key', () => {
  const inst = {
    version: 'v1',
    key: 'foo',
    mode: 'error_rates_by_class',
    error_rates: { hard_hit_stand: 0.01 }, // missing the other 6
  };
  const result = validateMistakeModelShape(inst);
  assert.equal((result as any).ok, false);
});

test('validateMistakeModelShape: rejects out-of-range rate', () => {
  const inst = {
    version: 'v1',
    key: 'foo',
    mode: 'error_rates_by_class',
    error_rates: {
      hard_hit_stand: 1.5, // > 1
      soft_hit_stand: 0,
      hard_double: 0,
      soft_double: 0,
      pair_split: 0,
      surrender: 0,
      insurance: 0,
    },
  };
  const result = validateMistakeModelShape(inst);
  assert.equal((result as any).ok, false);
  assert.match((result as any).reason, /hard_hit_stand/);
});

test('validateMistakeModelShape: rejects non-numeric rate', () => {
  const inst = {
    version: 'v1',
    key: 'foo',
    mode: 'error_rates_by_class',
    error_rates: {
      hard_hit_stand: '0.01', // string instead of number
      soft_hit_stand: 0,
      hard_double: 0,
      soft_double: 0,
      pair_split: 0,
      surrender: 0,
      insurance: 0,
    },
  };
  const result = validateMistakeModelShape(inst);
  assert.equal((result as any).ok, false);
});
