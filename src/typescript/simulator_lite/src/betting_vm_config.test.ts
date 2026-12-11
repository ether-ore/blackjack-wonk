/**
 * Unit tests for BettingVM class
 * Tests the runtime execution engine for Betting VM (BVM) objects
 *
 * Ported from tests/typescript/betting_vm.test.ts (Jest) to node:test.
 * (Named betting_vm_config.test.ts to avoid colliding with the existing
 * src/betting_vm.test.ts node:test suite.)
 *
 * Run with:
 *   cd src/typescript/simulator_lite && npm run build
 *   node --test dist/betting_vm_config.test.js
 */

import { describe, test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';

import { BettingVM, BVMContext } from './betting_vm';

describe('BettingVM', () => {

  describe('Constructor and Initialization', () => {
    test('should initialize with flat betting policy', () => {
      const flatBVM = {
        kind: 'flat',
        flat: { units: 5 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(flatBVM);
      assert.notEqual(vm, undefined); // toBeDefined
    });

    test('should initialize with progression policy', () => {
      const progressionBVM = {
        kind: 'progression',
        progression: {
          state: { sequence: [1, 3, 2, 6], step: 0 }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(progressionBVM);
      assert.notEqual(vm, undefined);
    });

    test('should initialize with state machine policy', () => {
      const stateMachineBVM = {
        kind: 'state_machine',
        state_machine: { initial: 'start' },
        defaults: { base_units: 2 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(stateMachineBVM);
      assert.notEqual(vm, undefined);
    });

    test('should initialize with bucket spread policy', () => {
      const bucketBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          buckets: [
            { min: null, max: 0, units: 1 },
            { min: 1, max: 2, units: 2 },
            { min: 3, max: null, units: 4 }
          ],
          out_of_range: { below: 1, above: 4 }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(bucketBVM);
      assert.notEqual(vm, undefined);
    });
  });

  describe('Flat Betting', () => {
    test('should return correct flat betting units', () => {
      const flatBVM = {
        kind: 'flat',
        flat: { units: 5 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(flatBVM);
      const context: BVMContext = {};

      assert.equal(vm.getNextBetUnits(context), 5);
    });

    test('should clamp flat betting units to table limits', () => {
      const flatBVM = {
        kind: 'flat',
        flat: { units: 150 }, // Exceeds max
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(flatBVM);
      const context: BVMContext = {};

      assert.equal(vm.getNextBetUnits(context), 100);
    });

    test('should clamp flat betting units to minimum', () => {
      const flatBVM = {
        kind: 'flat',
        flat: { units: 0.5 }, // Below min
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(flatBVM);
      const context: BVMContext = {};

      assert.equal(vm.getNextBetUnits(context), 1);
    });
  });

  describe('Bucket Spread Betting', () => {
    let bucketBVM: any;

    beforeEach(() => {
      bucketBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          buckets: [
            { min: null, max: 0, units: 1 },
            { min: 1, max: 2, units: 2 },
            { min: 3, max: 4, units: 4 },
            { min: 5, max: null, units: 8 }
          ],
          out_of_range: { below: 1, above: 8 }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };
    });

    test('should return correct units for true count in bucket range', () => {
      const vm = new BettingVM(bucketBVM);

      // TC = -1 (first bucket)
      assert.equal(vm.getNextBetUnits({ true_count: -1 }), 1);

      // TC = 1 (second bucket)
      assert.equal(vm.getNextBetUnits({ true_count: 1 }), 2);

      // TC = 3 (third bucket)
      assert.equal(vm.getNextBetUnits({ true_count: 3 }), 4);

      // TC = 6 (fourth bucket)
      assert.equal(vm.getNextBetUnits({ true_count: 6 }), 8);
    });

    test('should handle boundary conditions correctly', () => {
      const vm = new BettingVM(bucketBVM);

      // Exact boundary values
      assert.equal(vm.getNextBetUnits({ true_count: 0 }), 1);
      assert.equal(vm.getNextBetUnits({ true_count: 2 }), 2);
      assert.equal(vm.getNextBetUnits({ true_count: 4 }), 4);
    });

    test('should return min units when input variable is missing', () => {
      const vm = new BettingVM(bucketBVM);

      // No true_count in context
      assert.equal(vm.getNextBetUnits({}), 1);

      // undefined true_count
      assert.equal(vm.getNextBetUnits({ true_count: undefined }), 1);
    });

    test('should use running_count when specified as input variable', () => {
      bucketBVM.bucket_spread.input_var = 'running_count';
      const vm = new BettingVM(bucketBVM);

      assert.equal(vm.getNextBetUnits({ running_count: 2 }), 2);
    });
  });

  describe('Kelly Betting', () => {
    test('should handle Kelly betting mode', () => {
      const kellyBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          kelly_mode: true,
          kelly_params: {
            fractional_kelly: 0.5,
            edge_per_tc: 0.005,
            edge_slope: 0.005,
            base_variance: 1.3,
            variance_tc_multiplier: 0.02
          },
          buckets: [{ min: null, max: null, units: 1 }]
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(kellyBVM);
      const context: BVMContext = {
        true_count: 3,
        bankroll: 10000,
        unit_size: 25
      };

      const units = vm.getNextBetUnits(context);
      assert.equal(typeof units, 'number');
      assert.ok(units >= 1);
      assert.ok(units <= 100);
    });

    test('should fall back to minimum units for invalid Kelly context', () => {
      const kellyBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          kelly_mode: true,
          kelly_params: {
            fractional_kelly: 0.5,
            edge_per_tc: 0.005,
            edge_slope: 0.005
          },
          buckets: [{ min: null, max: null, units: 1 }]
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(kellyBVM);

      // Missing required context - should fall back
      assert.equal(vm.getNextBetUnits({}), 1);

      // Missing bankroll/unit_size - may calculate something but should be reasonable
      const units = vm.getNextBetUnits({ true_count: 2 });
      assert.ok(units >= 1);
      assert.ok(units <= 100);
    });

    test('should size Kelly bets from bankroll_scale rather than live bankroll', () => {
      const kellyBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          kelly_mode: true,
          kelly_params: {
            fractional_kelly: 1,
            edge_table: {
              '4': 0.1
            },
            base_variance: 1,
            variance_tc_multiplier: 0
          },
          buckets: [{ min: null, max: null, units: 1 }]
        },
        table_limits: { min_units: 0, max_units: 100 }
      };

      const vm = new BettingVM(kellyBVM);
      const context: BVMContext = {
        true_count: 4,
        bankroll: 0,
        unit_size: 25
      };

      const units = vm.getNextBetUnits(context);
      assert.equal(units, 100);
    });

    test('should scale wagers when fraction is below 1.0', () => {
      const makeKellyBVM = (fraction: number) => ({
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          kelly_mode: true,
          kelly_params: {
            fraction,
            fractional_kelly: fraction,
            edge_table: {
              '3': 0.1
            },
            base_variance: 1.0,
            variance_tc_multiplier: 0
          },
          buckets: [{ min: null, max: null, units: 1 }]
        },
        table_limits: { min_units: 1, max_units: 1000 }
      });

      const fullKellyVm = new BettingVM(makeKellyBVM(1.0));
      const halfKellyVm = new BettingVM(makeKellyBVM(0.5));

      const context: BVMContext = {
        true_count: 3,
        bankroll: 1000,
        unit_size: 25
      };

      const fullUnits = fullKellyVm.getNextBetUnits(context);
      const halfUnits = halfKellyVm.getNextBetUnits(context);

      assert.ok(fullUnits > halfUnits);
      assert.equal(halfUnits, Math.round(fullUnits / 2));
    });

    test('should scale wagers when edge slope changes', () => {
      const makeKellyBVM = (edgeSlope: number) => ({
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          kelly_mode: true,
          kelly_params: {
            fraction: 1.0,
            fractional_kelly: 1.0,
            edge_per_tc: edgeSlope,
            edge_slope: edgeSlope,
            edge_cap: 0.5,
            bankroll_scale: 1200,
            base_variance: 1.0,
            variance_tc_multiplier: 0
          },
          buckets: [{ min: null, max: null, units: 1 }]
        },
        table_limits: { min_units: 1, max_units: 10000 }
      });

      const shallowConfig = makeKellyBVM(0.01);
      const steepConfig = makeKellyBVM(0.02);

      const shallowSlopeVm = new BettingVM(shallowConfig);
      const steepSlopeVm = new BettingVM(steepConfig);

      const context: BVMContext = {
        true_count: 3,
        bankroll: 120000,
        unit_size: 25
      };

      const computeExpectedUnits = (config: any) => {
        const params = config.bucket_spread.kelly_params;
        const edgeSlope =
          typeof params.edge_per_tc === 'number'
            ? params.edge_per_tc
            : typeof params.edge_slope === 'number'
              ? params.edge_slope
              : 0.005;
        const edgeCap = typeof params.edge_cap === 'number' ? params.edge_cap : 0.025;
        const countValue = context.true_count ?? 0;
        const edge = Math.min(Math.max(0, countValue * edgeSlope), edgeCap);
        const varianceBase =
          typeof params.variance_base === 'number'
            ? params.variance_base
            : typeof params.base_variance === 'number'
              ? params.base_variance
              : 1.3;
        const varianceTcMultiplier =
          typeof params.variance_tc_multiplier === 'number'
            ? params.variance_tc_multiplier
            : 0.02;
        const variance = Math.max(1.0, Math.min(3.0, varianceBase + Math.max(0, countValue) * varianceTcMultiplier));
        const fraction =
          typeof params.fraction === 'number'
            ? params.fraction
            : typeof params.fractional_kelly === 'number'
              ? params.fractional_kelly
              : 1.0;
        const bankrollScale =
          typeof params.bankroll_scale === 'number'
            ? params.bankroll_scale
            : 10000;
        const rawUnits = bankrollScale * (edge / variance) * fraction;
        return Math.round(rawUnits);
      };

      const shallowUnits = shallowSlopeVm.getNextBetUnits(context);
      const steepUnits = steepSlopeVm.getNextBetUnits(context);

      assert.equal(shallowUnits, computeExpectedUnits(shallowConfig));
      assert.equal(steepUnits, computeExpectedUnits(steepConfig));
      assert.ok(steepUnits > shallowUnits);
    });
  });

  describe('Progression Betting', () => {
    test('should handle progression betting', () => {
      const progressionBVM = {
        kind: 'progression',
        progression: {
          state: { current_step: 0, base_units: 1 },
          pre_round: [],
          transitions: {
            on_win: [{ advance_step: { by: 1 } }],
            on_loss: [{ reset: { vars: ['current_step'] } }]
          }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(progressionBVM);

      // Should start with first step
      const units = vm.getNextBetUnits({});
      assert.equal(typeof units, 'number');
      assert.ok(units >= 1);
    });

    test('should advance progression on win', () => {
      const progressionBVM = {
        kind: 'progression',
        progression: {
          state: { current_step: 0, base_units: 1 },
          pre_round: [],
          transitions: {
            on_win: [{ advance_step: { by: 1 } }],
            on_loss: [{ reset: { vars: ['current_step'] } }]
          }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(progressionBVM);

      // Initial bet
      const initialUnits = vm.getNextBetUnits({});
      assert.ok(initialUnits >= 1);

      // Process win - should advance to next step
      vm.processOutcome('win', initialUnits);
      const nextUnits = vm.getNextBetUnits({});
      assert.ok(nextUnits >= initialUnits);
    });

    test('should reset progression on loss', () => {
      const progressionBVM = {
        kind: 'progression',
        progression: {
          state: { current_step: 2, base_units: 1 }, // Start at step 2
          pre_round: [],
          transitions: {
            on_win: [{ advance_step: { by: 1 } }],
            on_loss: [{ reset: { vars: ['current_step'] } }]
          }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(progressionBVM);

      // Should be at step 2 (higher than base)
      const beforeLoss = vm.getNextBetUnits({});
      assert.ok(beforeLoss > 1);

      // Process loss - should reset to step 0
      vm.processOutcome('loss', beforeLoss);
      const afterLoss = vm.getNextBetUnits({});
      assert.ok(afterLoss <= beforeLoss);
    });
  });

  describe('State Machine Betting', () => {
    test('should handle state machine betting', () => {
      const stateMachineBVM = {
        kind: 'state_machine',
        state_machine: {
          initial: 'base',
          states: {
            base: { bet_units: { literal: 1 } },
            double: { bet_units: { literal: 2 } }
          },
          transitions: {
            base: { win: 'double', loss: 'base' },
            double: { win: 'double', loss: 'base' }
          }
        },
        defaults: { base_units: 1 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(stateMachineBVM);

      // Should start in initial state
      assert.equal(vm.getNextBetUnits({}), 1);
    });

    test('should transition states based on outcomes', () => {
      const stateMachineBVM = {
        kind: 'state_machine',
        state_machine: {
          initial: 'base',
          states: {
            base: {
              bet_units: { literal: 1 },
              transitions: { win: 'double', loss: 'base' }
            },
            double: {
              bet_units: { literal: 2 },
              transitions: { win: 'double', loss: 'base' }
            }
          }
        },
        defaults: { base_units: 1 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(stateMachineBVM);

      // Initial state
      assert.equal(vm.getNextBetUnits({}), 1);

      // Win - transition to double
      vm.processOutcome('win', 1);
      assert.equal(vm.getNextBetUnits({}), 2);

      // Loss - transition back to base
      vm.processOutcome('loss', 2);
      assert.equal(vm.getNextBetUnits({}), 1);
    });
  });

  describe('Edge Cases and Error Handling', () => {
    test('should handle unknown BVM kind', () => {
      const unknownBVM = {
        kind: 'unknown',
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(unknownBVM);

      // Should fallback to min units
      assert.equal(vm.getNextBetUnits({}), 1);
    });

    test('should handle missing table limits gracefully', () => {
      const nolimitsBVM = {
        kind: 'flat',
        flat: { units: 5 },
        table_limits: undefined // Missing table_limits
      };

      const vm = new BettingVM(nolimitsBVM);

      // Should not throw, but may not work correctly
      try {
        const units = vm.getNextBetUnits({});
        // If it doesn't throw, just verify it's a number
        assert.equal(typeof units, 'number');
      } catch (error) {
        // It's acceptable for this to throw with missing limits
        assert.notEqual(error, undefined); // toBeDefined
      }
    });

    test('should handle processOutcome for non-stateful policies', () => {
      const flatBVM = {
        kind: 'flat',
        flat: { units: 5 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(flatBVM);

      // Should not throw for flat betting
      assert.doesNotThrow(() => vm.processOutcome('win', 5));
      assert.doesNotThrow(() => vm.processOutcome('loss', 5));
      assert.doesNotThrow(() => vm.processOutcome('push', 5));
    });

    test('should handle invalid bucket configurations', () => {
      const invalidBucketBVM = {
        kind: 'bucket_spread',
        bucket_spread: {
          input_var: 'true_count',
          buckets: [], // Empty buckets
          out_of_range: { below: 1, above: 1 }
        },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(invalidBucketBVM);

      // Should handle gracefully
      assert.doesNotThrow(() => vm.getNextBetUnits({ true_count: 2 }));
    });
  });

  describe('Expression Evaluation', () => {
    test('should handle literal expressions', () => {
      // This would require exposing the expression evaluation methods
      // or testing them through the BVM policies that use expressions

      const bvm = {
        kind: 'flat',
        flat: { units: 5 },
        table_limits: { min_units: 1, max_units: 100 }
      };

      const vm = new BettingVM(bvm);
      assert.notEqual(vm, undefined);
    });
  });
});
