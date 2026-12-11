// Ported from tests/typescript/first_decision_map.test.ts (Jest) as part of
// the 2026-08-10 test-runner consolidation onto node:test. Runs from dist/,
// so __dirname-relative paths point at the compiled tree.
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const ACTIONS: Array<'hit' | 'stand' | 'double' | 'split' | 'surrender'> = [
  'hit',
  'stand',
  'double',
  'split',
  'surrender',
];

function sumActionCounts(record: Record<string, number>): number {
  return ACTIONS.reduce((acc, action) => acc + (record[action] || 0), 0);
}

describe('Lite simulator first-decision telemetry map', () => {
  const simEntry = path.resolve(__dirname, 'index.js');
  const resultsDir = path.resolve(__dirname, '../../../../data/results');

  function createManifest() {
    return {
      manifest_version: '2025-09-authoring',
      generated_at: '2025-01-01T00:00:00Z',
      manifest_id: 'first_decision_map_test',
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
          base_units: 1,
          table_limits: { min_units: 1, max_units: 100 },
        },
      },
      bucketing: { name: 'RC', range: { min: 0, max: 0 } },
      sim_hash: 'test',
    };
  }

  function runSimulation(rounds: number) {
    fs.mkdirSync(resultsDir, { recursive: true });
    const workDir = fs.mkdtempSync(path.join(resultsDir, 'test_first_decision_map_'));
    const manifestPath = path.join(workDir, 'manifest.json');
    const outPath = path.join(workDir, 'result.json');
    fs.writeFileSync(manifestPath, JSON.stringify(createManifest(), null, 2));

    const args = [
      simEntry,
      '--manifest',
      manifestPath,
      '--rounds',
      String(rounds),
      '--out',
      outPath,
    ];

    try {
      execFileSync('node', args, { stdio: 'ignore' });
      const raw = fs.readFileSync(outPath, 'utf8');
      return JSON.parse(raw);
    } finally {
      fs.rmSync(workDir, { recursive: true, force: true });
    }
  }

  test('records separate first-decision telemetry alongside all actions', () => {
    const result = runSimulation(200);

    const roundLevel = result.round_level;
    const roundsTotal: number = roundLevel.rounds_total;

    const allMap: Record<string, Record<string, number>> = result.actions_by_state_upcard;
    const firstMap: Record<string, Record<string, number>> = result.actions_by_state_upcard_first;
    const sourceMap: Record<string, Record<string, number>> = result.actions_by_state_upcard_first_sources;

    assert.notEqual(allMap, undefined);
    assert.notEqual(firstMap, undefined);
    assert.notEqual(sourceMap, undefined);

    const totalFirst = Object.values(firstMap).reduce((acc, record) => acc + sumActionCounts(record), 0);
    const noDecisionCount = Object.values(sourceMap).reduce((acc, record) => acc + (record.no_decision || 0), 0);
    assert.equal(totalFirst + noDecisionCount, roundsTotal);

    const totalAll = Object.values(allMap).reduce((acc, record) => acc + sumActionCounts(record), 0);
    assert.ok(totalAll >= totalFirst);

    const sourceTotal = Object.values(sourceMap).reduce((acc, record) => {
      return acc + (record.policy || 0) + (record.ds_fallback || 0) + (record.generic_fallback || 0) + (record.no_decision || 0);
    }, 0);
    assert.equal(sourceTotal, roundsTotal);

    const hasAllOnlyState = Object.keys(allMap).some((state) => {
      const allCount = sumActionCounts(allMap[state]);
      const firstCount = firstMap[state] ? sumActionCounts(firstMap[state]) : 0;
      return allCount > firstCount;
    });
    assert.equal(hasAllOnlyState, true);
  });
});
