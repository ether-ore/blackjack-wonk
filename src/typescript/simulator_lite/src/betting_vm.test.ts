import test from 'node:test';
import assert from 'node:assert/strict';

import { BettingVM } from './betting_vm';

test('state-machine formulas can use previous_bet and table caps', () => {
  const vm = new BettingVM({
    kind: 'state_machine',
    table_limits: { min_units: 1, max_units: 100 },
    state_machine: {
      initial: 'BETTING',
      states: {
        BETTING: {
          bet_units: {
            formula: {
              expression: 'if(count <= 1, 1, min(previous_bet * 2 / betting_unit_size, progression_cap_units))',
            },
          },
          transitions: { win: 'BETTING', loss: 'BETTING', push: 'BETTING' },
        },
      },
    },
  });

  const baseContext = {
    running_count: 0,
    true_count: 0,
    count: 0,
    unit_size: 5,
    betting_unit_size: 5,
    table_min_units: 1,
    table_max_units: 100,
  };

  assert.equal(vm.getNextBetUnits(baseContext), 1);

  vm.processOutcome('win', 1);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 2, count: 2 }), 2);

  vm.processOutcome('loss', 2);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 3, count: 3 }), 4);

  vm.processOutcome('win', 60);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 4, count: 4 }), 100);

  vm.processOutcome('push', 100);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 1, count: 1 }), 1);
});

test('state-machine formulas can use a policy-local progression cap', () => {
  const vm = new BettingVM({
    kind: 'state_machine',
    table_limits: { min_units: 1, max_units: 100 },
    defaults: { base_units: 1, unit_cap: 32 },
    state_machine: {
      initial: 'BETTING',
      states: {
        BETTING: {
          bet_units: {
            formula: {
              expression: 'if(count <= 1, 1, min(previous_bet * 2 / betting_unit_size, progression_cap_units))',
            },
          },
          transitions: { win: 'BETTING', loss: 'BETTING', push: 'BETTING' },
        },
      },
    },
  });

  const baseContext = {
    running_count: 0,
    true_count: 0,
    count: 0,
    unit_size: 5,
    betting_unit_size: 5,
    table_min_units: 1,
    table_max_units: 100,
  };

  assert.equal(vm.getNextBetUnits(baseContext), 1);
  vm.processOutcome('win', 1);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 2, count: 2 }), 2);
  vm.processOutcome('win', 2);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 3, count: 3 }), 4);
  vm.processOutcome('win', 4);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 4, count: 4 }), 8);
  vm.processOutcome('win', 8);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 5, count: 5 }), 16);
  vm.processOutcome('win', 16);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 6, count: 6 }), 32);
  vm.processOutcome('win', 32);
  assert.equal(vm.getNextBetUnits({ ...baseContext, running_count: 7, count: 7 }), 32);
});

test('state-machine formulas can use tracked total loss generically', () => {
  const vm = new BettingVM({
    kind: 'state_machine',
    table_limits: { min_units: 1, max_units: 100 },
    defaults: { base_units: 1 },
    state_machine: {
      initial: 'W1',
      states: {
        W1: {
          bet_units: { literal: 10 },
          transitions: { win: 'W1', loss: 'W5', push: 'W1' },
        },
        W5: {
          bet_units: {
            formula: {
              expression: 'total_loss * 0.40 / betting_unit_size',
            },
          },
          transitions: { win: 'W1', loss: 'W1', push: 'W1' },
        },
      },
    },
  });

  const context = {
    running_count: 0,
    true_count: 0,
    count: 0,
    unit_size: 5,
    betting_unit_size: 5,
    table_min_units: 1,
    table_max_units: 100,
  };

  assert.equal(vm.getNextBetUnits(context), 10);
  vm.processOutcome('loss', 10);
  assert.equal(vm.getNextBetUnits(context), 4);
});

test('bucket spread uses bucket_count semantics for non-kelly count spreads', () => {
  const vm = new BettingVM({
    kind: 'bucket_spread',
    table_limits: { min_units: 1, max_units: 100 },
    bucket_spread: {
      input_var: 'true_count',
      buckets: [
        { min: 0, max: 0, units: 1 },
        { min: 1, max: 1, units: 6 },
        { min: 2, max: 2, units: 12 },
        { min: 3, max: null, units: 16 },
      ],
      out_of_range: { below: 1, above: 16 },
    },
  });

  const context = {
    true_count: 0.95,
    bucket_count: 1,
    table_min_units: 1,
    table_max_units: 100,
  };

  assert.equal(vm.getNextBetUnits(context), 6);
});

test('bucket spread gaps do not route to out_of_range above', () => {
  const vm = new BettingVM({
    kind: 'bucket_spread',
    table_limits: { min_units: 1, max_units: 100 },
    bucket_spread: {
      input_var: 'true_count',
      buckets: [
        { min: 0, max: 0.9, units: 1 },
        { min: 1, max: 1.9, units: 6 },
        { min: 2, max: 2.9, units: 12 },
        { min: 3, max: null, units: 16 },
      ],
      out_of_range: { below: 1, above: 16 },
    },
  });

  const units = vm.getNextBetUnits({
    true_count: 0.95,
    table_min_units: 1,
    table_max_units: 100,
  });

  assert.equal(units, 1);
  assert.equal(vm.getLastTrace()?.unmatched, true);
});
