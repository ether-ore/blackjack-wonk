/**
 * Unit tests for blackjack simulator index.ts utility functions
 * Tests core utility functions for card handling, counting, and betting logic
 *
 * Ported from tests/typescript/index.test.ts (Jest) to node:test.
 * Run with:
 *   cd src/typescript/simulator_lite && npm run build
 *   node --test dist/utils.test.js
 */

import { describe, test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';

import {
  isTenValued,
  toCountTag,
  buildShoe,
  decksRemaining,
  quantizeDecksRemaining,
  trueCount,
  calculateBucket,
  calculateBucketWithMode,
  deviationPairRankMatches,
  isSplittablePair,
  isAuthoredBetPolicy,
  Card,
  Bucketing,
  AuthoredBetPolicy,
  TcBucketRoundingMode
} from './utils';

// Jest toBeCloseTo(expected, precision) equivalent:
// passes when |actual - expected| < 0.5 * 10^-precision
function assertCloseTo(actual: number, expected: number, precision: number): void {
  assert.ok(
    Math.abs(actual - expected) < 0.5 * Math.pow(10, -precision),
    `expected ${actual} to be close to ${expected} (precision ${precision})`
  );
}

// Minimal stand-in for jest.fn().mockReturnValue(v): a constant-return
// function that records whether it was called.
function constantRng(value: number): (() => number) & { callCount: number } {
  const fn = (() => {
    fn.callCount++;
    return value;
  }) as (() => number) & { callCount: number };
  fn.callCount = 0;
  return fn;
}

// Minimal stand-in for jest.fn().mockReturnValueOnce(...) chains: returns
// the queued values in order, then undefined (matching Jest's behavior).
function sequenceRng(values: number[]): (() => number) & { callCount: number } {
  const queue = values.slice();
  const fn = (() => {
    fn.callCount++;
    return queue.shift() as number; // undefined after exhaustion, as with jest.fn()
  }) as (() => number) & { callCount: number };
  fn.callCount = 0;
  return fn;
}

describe('Blackjack Simulator Utilities', () => {

  describe('Card Utilities', () => {
    describe('isTenValued', () => {
      test('should identify ten-valued cards correctly', () => {
        assert.equal(isTenValued('T'), true);
        assert.equal(isTenValued('J'), true);
        assert.equal(isTenValued('Q'), true);
        assert.equal(isTenValued('K'), true);
      });

      test('should not identify non-ten cards as ten-valued', () => {
        assert.equal(isTenValued('A'), false);
        assert.equal(isTenValued('2'), false);
        assert.equal(isTenValued('9'), false);
        assert.equal(isTenValued('8'), false);
      });

      test('should handle edge cases', () => {
        assert.equal(isTenValued(''), false);
        assert.equal(isTenValued('10'), false); // Should be 'T'
      });
    });

    describe('toCountTag', () => {
      test('should convert face cards to T', () => {
        assert.equal(toCountTag('J'), 'T');
        assert.equal(toCountTag('Q'), 'T');
        assert.equal(toCountTag('K'), 'T');
        assert.equal(toCountTag('T'), 'T');
      });

      test('should preserve non-face cards', () => {
        assert.equal(toCountTag('A'), 'A');
        assert.equal(toCountTag('2'), '2');
        assert.equal(toCountTag('3'), '3');
        assert.equal(toCountTag('9'), '9');
      });

      test('should handle edge cases', () => {
        assert.equal(toCountTag('10'), '10'); // Not a valid input, but should pass through
      });
    });

    describe('buildShoe', () => {
      test('should build correct number of cards for single deck', () => {
        const mockRng = constantRng(0.5);
        const shoe = buildShoe(1, mockRng);

        assert.equal(shoe.length, 52);
      });

      test('should build correct number of cards for multiple decks', () => {
        const mockRng = constantRng(0.5);
        const shoe = buildShoe(6, mockRng);

        assert.equal(shoe.length, 312); // 6 * 52
      });

      test('should include correct card values', () => {
        const mockRng = constantRng(0.5);
        const shoe = buildShoe(1, mockRng);

        // Count specific cards
        const aces = shoe.filter(card => card.r === 'A');
        const tens = shoe.filter(card => card.r === 'T');
        const jacks = shoe.filter(card => card.r === 'J');

        assert.equal(aces.length, 4);
        assert.equal(tens.length, 4);
        assert.equal(jacks.length, 4);

        // Check values
        assert.equal(aces[0].v, 11);
        assert.equal(tens[0].v, 10);
        assert.equal(jacks[0].v, 10);
      });

      test('should include all ranks', () => {
        const mockRng = constantRng(0.5);
        const shoe = buildShoe(1, mockRng);

        const ranks = [...new Set(shoe.map(card => card.r))];
        // Jest expect.arrayContaining equivalent: every expected rank is present
        for (const r of ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']) {
          assert.ok(ranks.includes(r), `expected ranks to contain ${r}`);
        }
      });

      test('should shuffle cards when RNG provided', () => {
        const deterministicRng = sequenceRng([0.8, 0.2, 0.6]);

        const shoe = buildShoe(1, deterministicRng);

        assert.ok(deterministicRng.callCount > 0); // toHaveBeenCalled
        assert.equal(shoe.length, 52);
      });
    });
  });

  describe('Counting Utilities', () => {
    let testShoe: Card[];

    beforeEach(() => {
      // Create a predictable test shoe
      testShoe = [
        { r: 'A', v: 11 }, { r: 'K', v: 10 }, { r: '9', v: 9 }, { r: '8', v: 8 },
        { r: '7', v: 7 }, { r: '6', v: 6 }, { r: '5', v: 5 }, { r: '4', v: 4 },
        { r: '3', v: 3 }, { r: '2', v: 2 }
      ];
    });

    describe('decksRemaining', () => {
      test('should calculate remaining decks correctly', () => {
        const shoe = new Array(312).fill({ r: 'A', v: 11 }); // 6 decks worth

        assertCloseTo(decksRemaining(shoe, 0, 6), 6, 2);
        assertCloseTo(decksRemaining(shoe, 52, 6), 5, 2);
        assertCloseTo(decksRemaining(shoe, 156, 6), 3, 2);
      });

      test('should handle edge case when no cards remain', () => {
        const shoe: Card[] = [];

        assert.equal(decksRemaining(shoe, 0, 6), 0.0001); // Minimum value
      });

      test('should handle case when ptr equals shoe length', () => {
        const shoe = [{ r: 'A', v: 11 }];

        assert.equal(decksRemaining(shoe, 1, 1), 0.0001);
      });

      test('should support cards_dealt divisor basis', () => {
        const shoe = new Array(312).fill({ r: 'A', v: 11 }); // 6 decks worth

        assertCloseTo(decksRemaining(shoe, 0, 6, 'cards_dealt'), 6, 2);
        assertCloseTo(decksRemaining(shoe, 52, 6, 'cards_dealt'), 5, 2);
        assertCloseTo(decksRemaining(shoe, 156, 6, 'cards_dealt'), 3, 2);
      });
    });

    describe('quantizeDecksRemaining', () => {
      test('should quantize to full decks', () => {
        assert.equal(quantizeDecksRemaining(5.49, 'full_deck'), 5);
        assert.equal(quantizeDecksRemaining(5.5, 'full_deck'), 6);
      });

      test('should quantize to half decks', () => {
        assert.equal(quantizeDecksRemaining(5.24, 'half_deck'), 5);
        assert.equal(quantizeDecksRemaining(5.26, 'half_deck'), 5.5);
      });

      test('should quantize to quarter decks', () => {
        assert.equal(quantizeDecksRemaining(3.12, 'quarter_deck'), 3);
        assert.equal(quantizeDecksRemaining(3.13, 'quarter_deck'), 3.25);
      });

      test('should keep continuous mode unchanged', () => {
        assertCloseTo(quantizeDecksRemaining(2.375, 'continuous'), 2.375, 6);
      });
    });

    describe('deviationPairRankMatches', () => {
      test('should match ten-value pairs for pair_rank T', () => {
        assert.equal(deviationPairRankMatches('T', true, 'T'), true);
        assert.equal(deviationPairRankMatches('T', true, 'J'), true);
        assert.equal(deviationPairRankMatches('T', true, 'Q'), true);
        assert.equal(deviationPairRankMatches('T', true, 'K'), true);
      });

      test('should reject non-pairs for pair_rank T', () => {
        assert.equal(deviationPairRankMatches('T', false, 'T'), false); // T/J style non-pair hand
      });

      test('should match non-ten pair ranks exactly', () => {
        assert.equal(deviationPairRankMatches('A', true, 'A'), true);
        assert.equal(deviationPairRankMatches('8', true, '8'), true);
        assert.equal(deviationPairRankMatches('8', true, '7'), false);
      });

      test('should pass when no pair rank is specified', () => {
        assert.equal(deviationPairRankMatches(undefined, true, 'A'), true);
      });
    });

    describe('isSplittablePair', () => {
      test('should treat any two ten-valued cards as splittable', () => {
        assert.equal(isSplittablePair([{ r: 'K' }, { r: 'Q' }]), true);
        assert.equal(isSplittablePair([{ r: 'T' }, { r: 'J' }]), true);
        assert.equal(isSplittablePair([{ r: 'T' }, { r: 'T' }]), true);
      });

      test('should treat same-rank pairs as splittable', () => {
        assert.equal(isSplittablePair([{ r: '8' }, { r: '8' }]), true);
        assert.equal(isSplittablePair([{ r: 'A' }, { r: 'A' }]), true);
      });

      test('should reject unequal-value hands', () => {
        assert.equal(isSplittablePair([{ r: 'T' }, { r: '5' }]), false);
        assert.equal(isSplittablePair([{ r: 'A' }, { r: 'K' }]), false);
      });

      test('should reject hands that are not exactly two cards', () => {
        assert.equal(isSplittablePair([{ r: 'K' }]), false);
        assert.equal(isSplittablePair([{ r: 'K' }, { r: 'Q' }, { r: 'J' }]), false);
      });
    });

    describe('trueCount', () => {
      test('should calculate true count correctly', () => {
        const shoe = new Array(104).fill({ r: 'A', v: 11 }); // 2 decks worth

        assertCloseTo(trueCount(6, shoe, 0, 2), 3, 1); // 6 / 2 = 3
        assertCloseTo(trueCount(4, shoe, 52, 2), 4, 1); // 4 / 1 = 4
      });

      test('should handle zero running count', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 });

        assert.equal(trueCount(0, shoe, 0, 1), 0);
      });

      test('should handle negative running count', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 });

        assertCloseTo(trueCount(-4, shoe, 0, 1), -4, 1);
      });

      test('should support cards_dealt divisor basis', () => {
        const shoe = new Array(312).fill({ r: 'A', v: 11 }); // 6 decks

        assertCloseTo(trueCount(6, shoe, 52, 6, 'cards_dealt'), 1.2, 1); // 6 / 5
        assertCloseTo(trueCount(6, shoe, 156, 6, 'cards_dealt'), 2, 1); // 6 / 3
      });

      test('should avoid division by zero', () => {
        const shoe: Card[] = [];

        assertCloseTo(trueCount(6, shoe, 0, 1), 6 / 0.0001, 0);
      });
    });

    describe('calculateBucket', () => {
      const tcBucketing: Bucketing = {
        name: 'TC',
        range: { min: -10, max: 10 }
      };

      const rcBucketing: Bucketing = {
        name: 'RC',
        range: { min: -20, max: 20 }
      };

      test('should calculate TC bucket correctly', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 }); // 1 deck

        assert.equal(calculateBucket(4, shoe, 0, 1, tcBucketing), 4);
        assert.equal(calculateBucket(8, shoe, 26, 1, tcBucketing), 10); // Clamped to max
      });

      test('should calculate RC bucket correctly', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 });

        assert.equal(calculateBucket(5, shoe, 0, 1, rcBucketing), 5);
        assert.equal(calculateBucket(-15, shoe, 0, 1, rcBucketing), -15);
      });

      test('should clamp values to bucket range', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 });

        // Test upper bound clamping
        assert.equal(calculateBucket(15, shoe, 0, 1, tcBucketing), 10);

        // Test lower bound clamping
        assert.equal(calculateBucket(-15, shoe, 0, 1, tcBucketing), -10);
      });

      test('should handle boundary values', () => {
        const shoe = new Array(52).fill({ r: 'A', v: 11 });

        assert.equal(calculateBucket(10, shoe, 0, 1, tcBucketing), 10);
        assert.equal(calculateBucket(-10, shoe, 0, 1, tcBucketing), -10);
      });

      test('should support configurable TC rounding modes', () => {
        const shoe = new Array(104).fill({ r: 'A', v: 11 }); // 2 decks
        const roundingAway: TcBucketRoundingMode = 'away_from_zero';
        const roundingNearest: TcBucketRoundingMode = 'nearest';

        // rc=-3, decksRemaining=2 => raw TC = -1.5
        assert.equal(calculateBucketWithMode(-3, shoe, 0, 2, tcBucketing, roundingAway), -2);
        assert.equal(calculateBucketWithMode(-3, shoe, 0, 2, tcBucketing, roundingNearest), -1);
      });
    });
  });

  describe('Betting Policy Utilities', () => {
    describe('isAuthoredBetPolicy', () => {
      test('should identify authored bet policy correctly', () => {
        const authoredPolicy: AuthoredBetPolicy = {
          version: 'v1',
          mode: 'flat',
          name: 'Test Policy',
          key: 'test_key',
          table_limits: { min_units: 1, max_units: 100 },
          on_push: 'no_change'
        };

        assert.equal(isAuthoredBetPolicy(authoredPolicy), true);
      });

      test('should reject count-based bet policy', () => {
        const countPolicy = {
          '-10..-1': 1,
          '0..2': 2,
          '3..5': 4
        };

        assert.equal(isAuthoredBetPolicy(countPolicy), false);
      });

      test('should reject invalid objects', () => {
        assert.equal(isAuthoredBetPolicy(null), false);
        assert.equal(isAuthoredBetPolicy(undefined), false);
        assert.equal(isAuthoredBetPolicy({}), false);
        assert.equal(isAuthoredBetPolicy({ version: 'v2' }), false);
        assert.equal(isAuthoredBetPolicy('string'), false);
        assert.equal(isAuthoredBetPolicy(123), false);
      });

      test('should handle partial authored policy objects', () => {
        const partialPolicy = {
          version: 'v1',
          mode: 'progression'
          // Missing other required fields
        };

        assert.equal(isAuthoredBetPolicy(partialPolicy), true); // Only checks version field
      });
    });
  });

  describe('Integration Tests', () => {
    test('should work together for realistic scenarios', () => {
      // Create a 6-deck shoe
      const mockRng = () => 0.5; // Deterministic for testing
      const shoe = buildShoe(6, mockRng);

      assert.equal(shoe.length, 312);

      // Test counting progression
      const bucketing: Bucketing = {
        name: 'TC',
        range: { min: -10, max: 10 }
      };

      let runningCount = 0;
      let ptr = 0;

      // Process a few cards
      for (let i = 0; i < 10; i++) {
        const card = shoe[ptr++];

        // Simple Hi-Lo count
        if (['A', 'T', 'J', 'Q', 'K'].includes(card.r)) {
          runningCount--;
        } else if (['2', '3', '4', '5', '6'].includes(card.r)) {
          runningCount++;
        }
      }

      const tc = trueCount(runningCount, shoe, ptr, 6);
      const bucket = calculateBucket(runningCount, shoe, ptr, 6, bucketing);

      assert.equal(typeof tc, 'number');
      assert.equal(typeof bucket, 'number');
      assert.ok(bucket >= -10);
      assert.ok(bucket <= 10);
    });

    test('should handle edge cases in combination', () => {
      // Empty shoe scenario
      const emptyShoe: Card[] = [];
      const bucketing: Bucketing = {
        name: 'TC',
        range: { min: -10, max: 10 }
      };

      assert.doesNotThrow(() => {
        const tc = trueCount(5, emptyShoe, 0, 1);
        const bucket = calculateBucket(5, emptyShoe, 0, 1, bucketing);
        void tc;
        void bucket;
      });
    });
  });

  describe('Type Safety', () => {
    test('should maintain type safety for Card objects', () => {
      const card: Card = { r: 'A', v: 11 };

      assert.equal(card.r, 'A');
      assert.equal(card.v, 11);
      assert.equal(typeof card.r, 'string');
      assert.equal(typeof card.v, 'number');
    });

    test('should maintain type safety for Bucketing objects', () => {
      const bucketing: Bucketing = {
        name: 'TC',
        range: { min: -10, max: 10 }
      };

      assert.ok(['RC', 'TC'].includes(bucketing.name)); // toContain
      assert.equal(typeof bucketing.range.min, 'number');
      assert.equal(typeof bucketing.range.max, 'number');
    });
  });
});
