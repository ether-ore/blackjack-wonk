// Ported from tests/typescript/lite_bankroll.test.ts (Jest) as part of the
// 2026-08-10 test-runner consolidation onto node:test. Runs from dist/, so
// __dirname-relative paths point at the compiled tree.
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

describe('Lite simulator bankroll handling', () => {
  const simEntry = path.resolve(__dirname, 'index.js');
  const resultsDir = path.resolve(__dirname, '../../../../data/results');

  function createManifest() {
    return {
      manifest_version: '2025-09-authoring',
      generated_at: '2025-01-01T00:00:00Z',
      manifest_id: 'bankroll_limit_test',
      environment: {
        ruleset: {
          decks: 6,
          dealer_hits_soft_17: false,
          double_on_any_two: true,
          double_after_split: true,
          resplit_aces: false,
          max_splits: 3,
          surrender_allowed: true,
          dealer_peek_mode: 'A_or_T',
          penetration_pct: 0.75,
        },
        random_source: { type: 'prng', seed: 12345, shuffle_prng_variant: 'xoshiro256ss' },
        table: {
          total_players: 1,
          player_seat: 1,
          seat_profiles: [{ seat: 1, role: 'primary' }],
        },
      },
      counting: {
        system: 'No Count',
        key: 'nocount',
        balanced: true,
        uses_true_count: false,
        card_values: {
          A: 0,
          K: 0,
          Q: 0,
          J: 0,
          T: 0,
          '9': 0,
          '8': 0,
          '7': 0,
          '6': 0,
          '5': 0,
          '4': 0,
          '3': 0,
          '2': 0,
        },
        key_count_by_decks: {},
        starting_count: 0,
        bucketing: { name: 'RC', range: { min: 0, max: 0 } },
      },
      betting: { unit_size: 1.0, table_min_units: 1, table_max_units: 100 },
      payouts: { blackjack: 1.5, normal: 1.0, insurance: 2.0 },
      policies: {
        play_policy: {
          'H|5|D|2|C|0|F|base': 'H',
          'H|6|D|2|C|0|F|base': 'H',
          'H|7|D|2|C|0|F|base': 'H',
          'H|8|D|2|C|0|F|base': 'H',
          'H|9|D|2|C|0|F|base': 'H',
          'H|10|D|2|C|0|F|base': 'S',
          'H|11|D|2|C|0|F|base': 'H',
          'H|12|D|2|C|0|F|base': 'H',
          'H|13|D|2|C|0|F|base': 'S',
          'H|14|D|2|C|0|F|base': 'S',
          'H|15|D|2|C|0|F|base': 'S',
          'H|16|D|2|C|0|F|base': 'S',
          'H|17|D|2|C|0|F|base': 'S',
          'H|18|D|2|C|0|F|base': 'S',
          'H|19|D|2|C|0|F|base': 'S',
          'H|20|D|2|C|0|F|base': 'S',
          'H|21|D|2|C|0|F|base': 'S',
        },
        bet_policy: {
          version: 'v1',
          mode: 'flat',
          name: 'Flat Betting',
          key: 'flat_betting',
          base_units: 6,
          table_limits: { min_units: 1, max_units: 100 },
        },
      },
      bucketing: { name: 'RC', range: { min: 0, max: 0 } },
      sim_hash: 'test',
    };
  }

  function runSimulation(rounds: number, bankroll: number) {
    fs.mkdirSync(resultsDir, { recursive: true });
    const workDir = fs.mkdtempSync(path.join(resultsDir, 'test_lite_bankroll_'));
    const manifestPath = path.join(workDir, 'manifest.json');
    const outPath = path.join(workDir, 'result.json');
    fs.writeFileSync(manifestPath, JSON.stringify(createManifest(), null, 2));

    try {
      execFileSync(
        'node',
        [
          simEntry,
          '--manifest',
          manifestPath,
          '--rounds',
          String(rounds),
          '--bankroll',
          String(bankroll),
          '--out',
          outPath,
        ],
        { stdio: 'ignore' }
      );

      const raw = fs.readFileSync(outPath, 'utf8');
      return JSON.parse(raw);
    } finally {
      fs.rmSync(workDir, { recursive: true, force: true });
    }
  }

  test('bets are limited by remaining bankroll after losses', () => {
    // D3 (v5 SPEC, 2026-07-13): a short stack bets min(desired, floor(balance)),
    // not the table minimum. With flat 6u on a 10u roll, ruin produces clamped
    // bets strictly between the table min (1) and the desired bet (6) — values
    // the pre-D3 drop-to-table-min behavior could never emit.
    const result = runSimulation(20, 10);

    assert.ok(result.round_summary.rounds < 20);
    const hist: Record<string, number> = result.betting.bet_units_histogram;
    const betSizes = Object.keys(hist).map(Number);
    assert.equal(Math.max(...betSizes), 6);
    assert.equal(betSizes.some((b) => b > 1 && b < 6), true);
    assert.ok((result.run.terminationReason ?? '').includes('insufficient_bankroll'));
    assert.equal(result.summary.bankroll.ruined, true);
    assert.equal(result.summary.bankroll.ruin_round, result.round_summary.rounds);
    assert.ok(result.summary.bankroll.final < 1);
  });
});
