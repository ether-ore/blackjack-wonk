/**
 * Unit tests for the mistake-RNG module. Covers:
 *   - keying-tuple serialization layout matches spec §2
 *   - deriveDecisionSeed is deterministic for identical inputs
 *   - changing each tuple field yields a different draw (no field is dead)
 *   - drawMistakeUniform falls in [0, 1)
 *   - mistakeFires honors edge rates (0 → never, 1 → always)
 *
 * Run with:
 *   cd src/typescript/simulator_lite && npm run build
 *   node --test dist/mistake_rng.test.js
 */

import { strict as assert } from 'node:assert';
import { test } from 'node:test';

import {
  drawMistakeUniform,
  deriveDecisionSeed,
  serializeKeyingTuple,
  mistakeFires,
  MISTAKE_ACTION_CLASSES,
  MISTAKE_RNG_HASH,
  MistakeKeyingTuple,
} from './mistake_rng';

const baseTuple = (): MistakeKeyingTuple => ({
  manifest_seed: 12345n,
  shoe_prng_variant: 'xoshiro256ss',
  binary_deck_partition: 0,
  round_index: 100,
  seat_number: 2,
  hand_index_within_seat: 0,
  decision_index_in_hand: 0,
  mistake_model_key: 'casual_co_seat_v1',
});

test('MISTAKE_ACTION_CLASSES has all 7 v1 classes', () => {
  assert.equal(MISTAKE_ACTION_CLASSES.length, 7);
  assert.deepEqual(
    [...MISTAKE_ACTION_CLASSES].sort(),
    [
      'hard_double',
      'hard_hit_stand',
      'insurance',
      'pair_split',
      'soft_double',
      'soft_hit_stand',
      'surrender',
    ],
  );
});

test('MISTAKE_RNG_HASH is "blake3"', () => {
  assert.equal(MISTAKE_RNG_HASH, 'blake3');
});

test('serializeKeyingTuple produces the spec §2 byte layout', () => {
  const t = baseTuple();
  const bytes = serializeKeyingTuple(t);

  // Walk through the layout:
  // u64_be(12345)                       = 8 bytes
  // u8(12) "xoshiro256ss"               = 1 + 12 = 13 bytes
  // u32_be(0)                           = 4 bytes
  // u64_be(100)                         = 8 bytes
  // u8(2)                               = 1
  // u8(0)                               = 1
  // u8(0)                               = 1
  // u8(17) "casual_co_seat_v1"          = 1 + 17 = 18 bytes
  // total: 8 + 13 + 4 + 8 + 1 + 1 + 1 + 18 = 54 bytes
  assert.equal(bytes.length, 54);

  // u64_be(12345) = 0x00 00 00 00 00 00 30 39
  assert.deepEqual(Array.from(bytes.slice(0, 8)), [0, 0, 0, 0, 0, 0, 0x30, 0x39]);

  // length byte for the variant string
  assert.equal(bytes[8], 12);

  // tail of the buffer: length 17 then "casual_co_seat_v1"
  const tail = bytes.slice(8 + 13 + 4 + 8 + 3);
  assert.equal(tail[0], 17);
  assert.equal(new TextDecoder().decode(tail.slice(1)), 'casual_co_seat_v1');
});

test('deriveDecisionSeed is deterministic for identical inputs', () => {
  const t = baseTuple();
  const a = deriveDecisionSeed(t);
  const b = deriveDecisionSeed({ ...t });
  assert.equal(a, b);
});

test('drawMistakeUniform returns a value in [0, 1)', () => {
  // Sweep many tuples; every draw must be in [0, 1).
  for (let r = 0; r < 1000; r++) {
    const t = { ...baseTuple(), round_index: r };
    const u = drawMistakeUniform(t);
    assert.ok(u >= 0 && u < 1, `draw out of range: ${u} for round_index=${r}`);
  }
});

test('changing manifest_seed changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), manifest_seed: 12346n });
  assert.notEqual(a, b);
});

test('changing shoe_prng_variant changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), shoe_prng_variant: 'mulberry32' });
  assert.notEqual(a, b);
});

test('changing binary_deck_partition changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), binary_deck_partition: 1 });
  assert.notEqual(a, b);
});

test('changing round_index changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), round_index: 101 });
  assert.notEqual(a, b);
});

test('changing seat_number changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), seat_number: 3 });
  assert.notEqual(a, b);
});

test('changing hand_index_within_seat changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), hand_index_within_seat: 1 });
  assert.notEqual(a, b);
});

test('changing decision_index_in_hand changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), decision_index_in_hand: 1 });
  assert.notEqual(a, b);
});

test('changing mistake_model_key changes the draw', () => {
  const a = drawMistakeUniform(baseTuple());
  const b = drawMistakeUniform({ ...baseTuple(), mistake_model_key: 'weak_co_seat_v1' });
  assert.notEqual(a, b);
});

test('mistakeFires(rate=0) is always false', () => {
  for (let r = 0; r < 100; r++) {
    const t = { ...baseTuple(), round_index: r };
    assert.equal(mistakeFires(t, 0), false);
  }
});

test('mistakeFires(rate=1) is always true', () => {
  for (let r = 0; r < 100; r++) {
    const t = { ...baseTuple(), round_index: r };
    assert.equal(mistakeFires(t, 1), true);
  }
});

test('mistakeFires(rate=0.05) realizes near 5% over 100k draws', () => {
  const target = 0.05;
  const N = 100_000;
  let fires = 0;
  for (let r = 0; r < N; r++) {
    const t = { ...baseTuple(), round_index: r };
    if (mistakeFires(t, target)) fires++;
  }
  const realized = fires / N;
  // Expect ~5% with stdev sqrt(p(1-p)/N) ≈ 0.000689; 4σ ≈ 0.00276.
  const tolerance = 4 * Math.sqrt((target * (1 - target)) / N);
  assert.ok(
    Math.abs(realized - target) < tolerance,
    `realized ${realized} too far from target ${target} (tol ${tolerance})`,
  );
});

test('two different tuples differing in seat_number produce uncorrelated draws', () => {
  // Sample 10k decisions for seat 2 and seat 3 and verify their pairwise
  // correlation is near zero. Mistake-RNG correctness depends on this.
  const N = 10_000;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let r = 0; r < N; r++) {
    const t2 = { ...baseTuple(), round_index: r, seat_number: 2 };
    const t3 = { ...baseTuple(), round_index: r, seat_number: 3 };
    xs.push(drawMistakeUniform(t2));
    ys.push(drawMistakeUniform(t3));
  }
  const meanX = xs.reduce((s, v) => s + v, 0) / N;
  const meanY = ys.reduce((s, v) => s + v, 0) / N;
  let cov = 0, vx = 0, vy = 0;
  for (let i = 0; i < N; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const rho = cov / Math.sqrt(vx * vy);
  // 4σ of correlation under H0 at N=10k is ~0.04.
  assert.ok(Math.abs(rho) < 0.04, `seat-2/3 correlation ${rho} too high`);
});
