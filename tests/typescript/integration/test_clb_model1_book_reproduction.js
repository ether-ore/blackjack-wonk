/**
 * CLB Model 1 — book-reproduction acceptance test (unified-research-engine).
 *
 * Drives the transpiled clb_model1 Betting VM through the exact worked example
 * from Frits Dunki-Jacobs, Betting on Blackjack, Chapter 9 (the W4-loss scenario
 * on pp. 7976-7979), and asserts the bet amounts, the running current-loss
 * balance, and the state transitions match the book to the unit.
 *
 * This is a BVM-level test (no manifest / simulator needed) so it isolates the
 * state machine, the net_adjust running-balance accounting, the nearest-whole-
 * unit 40-CLB recovery bet, and the per-state play-permission gate.
 *
 * Requires the TypeScript build (npm run build in src/typescript/simulator_lite)
 * and a working configurator (PYTHONPATH=src/python) to transpile the policy.
 *
 * Run: node tests/typescript/integration/test_clb_model1_book_reproduction.js
 */

const { execSync } = require('child_process');
const path = require('path');
const assert = require('assert');

const repoRoot = path.resolve(__dirname, '../../..');
const distBettingVm = path.join(repoRoot, 'src/typescript/simulator_lite/dist/betting_vm.js');

// Transpile the policy with the real configurator so the test tracks the policy
// file, not a hand-copied fixture.
const transpileCmd =
  'cd ' + JSON.stringify(repoRoot) + ' && PYTHONPATH=src/python python3 -c ' +
  JSON.stringify(
    'import json;' +
    'from configurator.transpilers.betting_to_bvm import transpile_betting_policy_to_bvm;' +
    "print(json.dumps(transpile_betting_policy_to_bvm(json.load(open('data/rules/betting/policy/clb_model1.v1.json')))))"
  );
const bvm = JSON.parse(execSync(transpileCmd, { encoding: 'utf-8', maxBuffer: 16 * 1024 * 1024 }));

const { BettingVM } = require(distBettingVm);
const vm = new BettingVM(bvm, { betting_unit_size: 1, table_min_units: 1, table_max_units: 100 });
const ctx = { betting_unit_size: 1, unit_size: 1, table_min_units: 1, table_max_units: 100 };

// One scripted round: take the bet, assert it, feed a flat-bet outcome (win = +bet,
// loss = -bet net), then assert the resulting state.
function play(outcome, expectBet, expectStateAfter, label) {
  const stBefore = vm.getState();
  const bet = vm.getNextBetUnits(ctx);
  assert.ok(Math.abs(bet - expectBet) < 1e-9,
    `${label}: bet ${bet} != expected ${expectBet} (from state ${stBefore.current_state})`);
  const net = outcome === 'win' ? bet : (outcome === 'loss' ? -bet : 0);
  vm.processOutcome(outcome, bet, net);
  const stAfter = vm.getState();
  assert.strictEqual(stAfter.current_state, expectStateAfter,
    `${label}: state after = ${stAfter.current_state} != expected ${expectStateAfter}`);
  return { balAfter: stAfter.total_loss_units || 0 };
}

// The book's W4-loss scenario, in engine units (base = 1u; the book is dollars
// at a $5 table, so its $8/$10/$22/$46 ladder is 1/2/4.4/9.2u here, and its
// $91 balance / $36 CLB bet are 18.6u / 7u under nearest-whole-unit rounding).
play('win',  1,   'W2', 'W1 win');
play('win',  1,   'W3', 'W2 win');
play('win',  1.6, 'W4', 'W3 win');
play('loss', 1,   'L2', 'W4 LOSE -> L2');            // balance 1
play('loss', 2,   'L3', 'L2 LOSE -> L3');            // balance 3
play('loss', 4.4, 'L4', 'L3 LOSE -> L4');            // balance 7.4
play('loss', 9.2, 'L5', 'L4 LOSE -> L5 (exit zone)');// balance 16.6
play('loss', 1,   'L5', 'L5 LOSE#1 (protection)');   // balance 17.6
play('loss', 1,   'L5', 'L5 LOSE#2 (protection)');   // balance 18.6
play('win',  1,   'W5', 'L5 TRIGGER win -> W5');     // balance 17.6; next bet = round(0.40*18.6)=7
const afterRecovery = play('win', 7, 'W2', 'W5 40-CLB win -> W2 (recovery)'); // balance 17.6 - 7 = 10.6

// Recovery returns to W2 (prose-authoritative, not W1) and reduces the deficit
// by the won 40-CLB stake, not to zero.
assert.ok(Math.abs(afterRecovery.balAfter - 10.6) < 1e-9,
  `balance after recovery = ${afterRecovery.balAfter} != expected 10.6`);

// Stage 3 (W8/W9/W10) must be unreachable in the faithful base model: W6/W7 win
// transitions to W2, never W8.
const states = bvm.state_machine.states;
for (const s of ['W5', 'W6', 'W7']) {
  assert.strictEqual(states[s].transitions.win, 'W2',
    `${s} win should transition to W2 (Stage 3 declined), got ${states[s].transitions.win}`);
}

// The play-permission gate must suppress double/split exactly on the high-exposure
// bets (L3, L4, W5, W6, W7) and nowhere else.
const gatedOff = ['L3', 'L4', 'W5', 'W6', 'W7'];
const gatedOn = ['W1', 'W2', 'W3', 'W4', 'L1', 'L2', 'L5', 'L6', 'L7', 'W8', 'W9', 'W10'];
for (const s of gatedOff) {
  const p = states[s].play_permissions;
  assert.ok(p && p.allow_double === false && p.allow_split === false,
    `${s} should forbid double and split`);
}
for (const s of gatedOn) {
  assert.ok(!states[s].play_permissions,
    `${s} should have no play_permissions (all actions allowed)`);
}

console.log('PASS: CLB Model 1 book-reproduction (bets, running balance, transitions, Stage-3 decline, play gate).');
