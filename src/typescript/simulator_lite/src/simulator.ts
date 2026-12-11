// simulators/lite/src/index.ts
//
// Lite Blackjack simulator (manifest-faithful, compat-first).
// - Honors environment.ruleset booleans from the manifest.
// - Uses counting.card_values and bucketing (RC/TC).
// - Implements splits (RSA/max_splits), DAS, surrender, insurance, peek modes.
// - Bets via betting.policy_vm when present; otherwise falls back to policies.bet_policy.
// - Outputs a JSON summary + diagnostics (downgrades/ignored/effective/counters).
//
// CLI:
//   node dist/index.js --manifest path/to/manifest.json --rounds 100000 [--out run.json] [--compat]
//                       [--bankroll N] [--bankroll-goal N] [--bankroll-stop-loss N]
// node simulators / lite / dist / index.js \
// --manifest manifests / manifest_6D_S17_DOA_DAS_RSA_LS_peek=A_or_T_KO_ko_1_to_12_seed12345.json \
// --rounds 5000000 \
// --bankroll 12000 \
// --out run.json
//
// Notes:
// - If betting_strategy is present (no adapter here), we ignore it (compat-first) and record a downgrade.
// - If hit_split_aces/double_after_split_aces/surrender_after_split_allowed appear, we honor them.
// - ENHC is recognized but not modeled; if true, we record a downgrade (US-centric Lite path).

import * as fs from 'fs';
import * as path from 'path';
import { createHash } from 'crypto';
import { BettingVM, BetTraceInfo } from './betting_vm';
import { Parser as ExprParser } from 'expr-eval';
import { buildShufflePrng, mulberry32, serializePrngState, type PrngStateSnapshot, type SerializedPrngState, type ShufflePrngVariant } from './prng';
import { deviationPairRankMatches, isSplittablePair, quantizeDecksRemaining } from './utils';
import {
  drawMistakeUniform,
  drawMistakeUniformFast,
  buildSeatMistakeContext,
  initMistakeRng,
  MISTAKE_RNG_HASH,
  type MistakeKeyingTuple,
  type MistakeActionClass,
  type MistakeModel,
  type SeatMistakeContext,
} from './mistake_rng';
import {
  classifyDecision as classifyMistakeDecision,
  classifyInsuranceDecision,
  applyMistake,
  applyInsuranceMistake,
  validateMistakeModelShape,
  type ActionName as MistakeActionName,
  type DecisionLegality,
} from './mistake_model';

// ---------- Types ----------
type Bucketing = { name: 'RC' | 'TC'; range: { min: number; max: number } };
type RandomSource =
  | { type: 'prng'; seed?: number; shuffle_prng_variant?: ShufflePrngVariant }
  | { type: 'preshuffled_binary'; offset?: number };

type Ruleset = {
  decks: number;
  dealer_hits_soft_17: boolean;          // S17/H17
  double_on_any_two: boolean;            // DOA vs D10 (if false, only 10/11)
  double_after_split: boolean;           // DAS generic
  resplit_aces: boolean;                 // RSA
  max_splits: number;                    // per original hand (e.g., 4 => up to 5 hands)
  surrender_allowed: boolean;            // LS on original
  dealer_peek_mode: 'A_only' | 'A_or_T' | 'none';
  penetration_pct?: number;              // deck penetration (0,1]; optional for backward compatibility
  burn_cards?: number;                   // face-down cards removed at start of each shoe (optional, default 0)

  // Rare flags (optional; default false if absent)
  hit_split_aces?: boolean;              // RHSA/HSA
  double_after_split_aces?: boolean;     // allow double on split aces
  surrender_after_split_allowed?: boolean;

  // Recognized but not modeled in Lite (we’ll log downgrade if enabled)
  enhc?: boolean;
  enhc_bb_plus_one?: boolean;
};

type SeatRole = 'primary' | 'co_seat';
type SeatProfile = {
  seat: number;
  role: SeatRole;
  // Phase 2 (April 2026): per-seat play policy embedded by the configurator
  // for non-primary co-seats. play_policy_key is the seat-style identifier
  // (authored or aliased); play_policy is the resolved decision map keyed by
  // the standard "H|16|D|T|C|2|F|base" format consumed by buildNumericPolicyIndex;
  // play_policy_meta carries identity (key, name, count_blind:true). primary
  // seats never carry these fields per the v2 schema.
  play_policy_key?: string;
  play_policy?: Record<string, string>;
  play_policy_meta?: { key?: string; name?: string; count_blind: boolean; source?: string; description?: string };
};
type Table = {
  total_players: number;     // 1..7
  player_seat: number;       // 1..total_players; primary occupies this seat (counted from first base)
  seat_profiles: SeatProfile[];  // dense list of seats 1..total_players, exactly one with role=primary at player_seat
};

type CountingCfg = {
  system: string;
  key?: string;
  balanced?: boolean;
  uses_true_count?: boolean;
  card_values: Record<string, number>; // tags for A,2..T
  key_count_by_decks?: Record<string, number>;
  starting_count?: number;
  bucketing: Bucketing;
  insurance?: {
    rule: string;
    threshold: number | null;
  };
  validation?: {
    ev_monotonicity?: {
      mode: 'strict' | 'depth_stratified';
      note?: string;
    };
  };
  tc_divisor_mode?: 'full_deck' | 'half_deck' | 'quarter_deck' | 'continuous';
  tc_divisor_basis?: 'cards_remaining' | 'cards_dealt';
  tc_bucket_rounding_mode?: 'away_from_zero' | 'nearest';
  // v2 fields (optional - only present for custom counting systems)
  card_trackers?: Record<string, { ranks: string[] }>;
  tc_formula?: {
    type: 'predefined' | 'expression';
    predefined?: 'standard' | 'floored' | 'irc_adjusted' | 'high_surplus';
    expression?: string;
    javascript?: string;  // Transpiled JavaScript code for fast execution
    irc_mode?: 'subtract' | 'ratio';
  };
  insurance_tc_formula?: {
    type: 'predefined' | 'expression';
    predefined?: 'standard' | 'floored' | 'irc_adjusted' | 'high_surplus';
    expression?: string;
    javascript?: string;  // Transpiled JavaScript code for fast execution
    irc_mode?: 'subtract' | 'ratio';
  };
  uses_custom_tc_formula?: boolean; // Performance flag
  has_card_trackers?: boolean;       // Performance flag
};

type BettingCfg = {
  unit_size: number;
  table_min_units: number;
  table_max_units: number;
  policy_vm?: any;        // BVM object
  policy_source?: { key: string; path: string; spread_definition?: any };
};

type Payouts = {
  blackjack: number; // e.g., 1.5
  normal: number;    // 1.0
  insurance: number; // 2.0
};

type Card = { r: string; v: number; s: string }; // r=rank-tag; v=blackjack value; s=suit

// ========== WONGING (ENTRY POLICY) ==========
// Entry policy (table entry/exit based on count) with shadow-hand simulation for sit-out rounds.
// Shadow players use basic strategy to advance the shoe while the counter is off-table.
// See: docs/concepts/wonging_status.md
type WongingShadowCfg = {
  player_count: number;
  strategy: 'basic_strategy';
  max_observed_rounds?: number;
};
type EntryGatePredicate = {
  // Live-count predicates (re-evaluated every round). Hi-Lo idiom
  // uses tc_ge/tc_le; ace-ten front idiom uses rc_le/rc_ge because
  // the count only rises through a shoe.
  tc_ge?: number;
  rc_ge?: number;
  tc_le?: number;
  rc_le?: number;
  // Checkpoint predicates (read the per-shoe RC snapshot at the
  // indicated card count). Locks the decision: once the snapshot is
  // taken, the predicate's truth value is fixed for the rest of
  // the shoe. False before the snapshot's depth is reached.
  // Required to express BBII H17 ace-ten exactly (decide once at
  // card 104, lock for rest of shoe).
  checkpoint_rc_78_ge?: number;
  checkpoint_rc_78_le?: number;
  checkpoint_rc_104_ge?: number;
  checkpoint_rc_104_le?: number;
  checkpoint_rc_156_ge?: number;
  checkpoint_rc_156_le?: number;
  checkpoint_rc_208_ge?: number;
  checkpoint_rc_208_le?: number;
};

type EntryPolicy = {
  version: string;
  key: string;
  name: string;
  enter: EntryGatePredicate;
  exit: EntryGatePredicate;
  when_out: 'sit_out' | 'flat_min' | 'reshuffle';
  shadow?: WongingShadowCfg;
  recheck_each_round: boolean;
  // Default per-shoe wonging state. 'out' (default) = Hi-Lo idiom:
  // the player isn't at the table until the enter condition fires.
  // 'in' = BBII idiom: the player is at the table from card 1 of
  // every shoe and only leaves if the exit condition fires
  // (typically a checkpoint_rc_<N>_ge predicate that locks once
  // depth N is reached).
  initial_state?: 'out' | 'in';
};
// ======================================================

type Policies = {
  play_policy: Record<string, string>;           // flat map keys like "H|12|D|T|C|+0|F|base" or "P|A|..."
  bet_policy?: Record<string, number> | AuthoredBetPolicy;  // count-based ranges OR authored policy object
  betting_strategy?: any;                        // (ignored in Lite; downgrade)
  insurance_policy?: Record<string, string>;     // compact policy derived from counting
  entry_policy?: EntryPolicy;                    // Wonging - table entry/exit based on count
  deviations?: any;                              // deviation rules supported
  deviation_stack?: any[];                       // multiple deviation packs supported
  errors?: any[];                                // basic-strategy ERROR packs (always-wrong primary plays; see basic_strategy_error_pricing_SPEC.md). Semantically errors, not deviations. May not co-exist with deviations/deviation_stack.
};

// Authored bet policy types
type AuthoredBetPolicy = {
  version: 'v1';
  mode: 'flat' | 'progression' | 'state_machine';
  name: string;
  key: string;
  table_limits: {
    min_units: number;
    max_units: number;
  };
  on_push: 'no_change' | 'no_advance' | 'reset';
  
  // Mode-specific fields
  base_units?: number; // flat
  steps_units?: number[]; // progression
  advance_on?: 'win' | 'loss'; // progression
  reset_on_loss?: boolean; // progression
  reset_on_series_complete?: boolean; // progression
  rules?: { // state_machine
    initial_state: string;
    states: Record<string, {
      units?: number;
      bet_multiplier?: number | string;
      on_win?: string;
      on_loss?: string;
    }>;
    special_calculations?: Record<string, { formula: string }>;
    track_total_loss?: boolean;
    reset_loss_on_win?: boolean;
  };
};

type Manifest = {
  manifest_version: string;
  generated_at?: string;
  environment: {
    ruleset: Ruleset;
    random_source: RandomSource;
    table: Table;
  };
  forced_state?: {
    enabled: boolean;
    count_min: number;
    count_max: number;
    count_name?: 'RC' | 'TC' | 'RC_per_deck' | 'bucket';
    decks_remaining_min?: number;
    decks_remaining_max?: number;
    accepted_hands_target?: number;
    max_rounds?: number;
    sample_time?: 'bet_decision';
  };
  counting: CountingCfg;
  betting: BettingCfg;
  payouts: Payouts;
  policies: Policies;
  bucketing: Bucketing;
  sim_hash: string;
  manifest_id?: string;
  meta?: any;
  presim?: {
    hand_value_table?: number[][]; // Flat array: [total, soft (1/0)] indexed by (r1*13 + r2)
    card_tag_array?: number[];     // Flat array: tag value indexed by (rank*4 + suit)
  };
};

type CompiledDeviationProgram = {
  enabled: boolean;
  packs: CompiledPackRuntimeView[];
  requiresHandBitmask: boolean;
  requiresRankCounts: boolean;
  sourcePackCount: number;
  sourceRuleCount: number;
  stateKeyedEntryCount: number;
  stateScopedExactCompositionEntryCount: number;
  exactCompositionKeyedEntryCount: number;
  wildcardRuleCount: number;
  compileMs: number;
};

type CompiledPackRuntimeView = {
  packKey: string;
  priority: number;
  isError: boolean;   // true = basic-strategy error pack (attribute to error counters, not deviation counters)
  stateKeyedRules: Map<number, CompiledDeviationRule[]>;
  stateScopedExactCompositionKeyedRules: Map<number, Map<string, CompiledDeviationRule[]>>;
  exactCompositionKeyedRules: Map<string, CompiledDeviationRule[]>;
  wildcardRules: CompiledDeviationRule[];
};

type HandOrigin = 'original_only' | 'any';

type CompiledDeviationRule = {
  ruleOrder: number;
  action: string;
  counterKey: string;
  requiresResidualMatch: boolean;
  handOrigin?: HandOrigin;   // 'original_only' => rule fires only when isAfterSplit===false (errors.v1 hand_origin)
  excludePairs?: boolean;    // true => do NOT expand a hard-total rule onto its equivalent pair state (errors.v1 pair_scope: exclude_pairs)
  playerKind?: 'H' | 'S';
  total?: number;
  pairRank?: string;
  dealerUp?: string;
  bucketMin?: number;
  bucketMax?: number;
  exactCardCount?: number;
  minCardCount?: number;
  maxCardCount?: number;
  containsAnyMask?: number;
  containsAllMask?: number;
  exactRankCounts?: number[];
};

type CompiledDeviationEvalContext = {
  stateKey: number;
  exactCompositionKey?: string;
  rankCountsKey?: string;
  hand: Card[];
  total?: number;
  soft?: boolean;
  isPair?: boolean;
  firstCardRank?: string;
  bucket: number;
  dealerUp: string;
  cardCount: number;
  isAfterSplit: boolean;
  handBitmask?: number;
  rankCounts?: number[];
};

// ---------- CLI helpers ----------
// Batch-host support (docs/design/batch_session_host_SPEC.md): when this
// module runs inside a worker_threads Worker spawned by batch_host.js, CLI
// args arrive via workerData.argv (an argv-shaped array). In every other
// context — main thread, or the child processes spawned by index.js, or
// index.js's own eval-Workers (which pass no workerData and never load this
// module) — workerData.argv is absent and this resolves to process.argv
// unchanged.
const CLI_ARGV: string[] = (() => {
  try {
    const wt = require('worker_threads');
    if (!wt.isMainThread && wt.workerData && Array.isArray(wt.workerData.argv)) {
      return wt.workerData.argv as string[];
    }
  } catch { /* worker_threads unavailable — plain main-thread run */ }
  return process.argv;
})();

function arg(flag: string, fallback?: string) {
  const ix = CLI_ARGV.indexOf(flag);
  return ix >= 0 ? CLI_ARGV[ix + 1] : fallback;
}
function envFlag(name: string): boolean {
  const v = process.env[name];
  if (!v) return false;
  const normalized = v.trim().toLowerCase();
  return normalized === '1' || normalized === 'true' || normalized === 'yes' || normalized === 'on';
}
function envNumber(name: string, fallback: number): number {
  const v = process.env[name];
  if (!v) return fallback;
  const parsed = Number(v);
  return Number.isFinite(parsed) ? parsed : fallback;
}
function envString(name: string, fallback?: string): string | undefined {
  const v = process.env[name];
  if (v === undefined) return fallback;
  const trimmed = v.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}
function cliBoolean(flag: string): boolean | null {
  const ix = CLI_ARGV.indexOf(flag);
  if (ix < 0) return null;
  const next = CLI_ARGV[ix + 1];
  if (!next || next.startsWith('--')) return true;
  const normalized = next.trim().toLowerCase();
  if (normalized === 'true' || normalized === '1' || normalized === 'yes' || normalized === 'on') return true;
  if (normalized === 'false' || normalized === '0' || normalized === 'no' || normalized === 'off') return false;
  return true;
}
function parseBooleanInput(value: unknown): boolean | null {
  if (value === undefined || value === null) return null;
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return value !== 0;
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase();
    if (['true', '1', 'yes', 'on'].includes(normalized)) return true;
    if (['false', '0', 'no', 'off'].includes(normalized)) return false;
  }
  return null;
}
function parseIntegerListArg(value: string | undefined): number[] {
  if (!value) return [];
  const unique = new Set<number>();
  for (const rawPart of value.split(',')) {
    const trimmed = rawPart.trim();
    if (!trimmed) continue;
    const parsed = Number(trimmed);
    if (!Number.isInteger(parsed) || parsed <= 0) {
      fail(`Invalid integer list value "${trimmed}" in --checkpoint-rounds`);
    }
    unique.add(parsed);
  }
  return Array.from(unique).sort((a, b) => a - b);
}
function parseNonNegativeIntegerListEnv(value: string | undefined, name: string): number[] {
  if (!value) return [];
  const unique = new Set<number>();
  for (const rawPart of value.split(',')) {
    const trimmed = rawPart.trim();
    if (!trimmed) continue;
    const parsed = Number(trimmed);
    if (!Number.isInteger(parsed) || parsed < 0) {
      fail(`Invalid non-negative integer list value "${trimmed}" in ${name}`);
    }
    unique.add(parsed);
  }
  return Array.from(unique).sort((a, b) => a - b);
}
function splitEnvList(value: string): string[] {
  const separator = value.includes(';') ? ';' : ',';
  return value.split(separator);
}
function parseStringListEnv(value: string | undefined, envName: string): string[] | null {
  if (!value || !value.trim()) return null;
  const unique = new Set<string>();
  for (const rawPart of splitEnvList(value)) {
    const trimmed = rawPart.trim();
    if (!trimmed) continue;
    unique.add(trimmed);
  }
  if (unique.size === 0) {
    fail(`Invalid empty list supplied in ${envName}`);
  }
  return Array.from(unique.values()).sort();
}
type FocusedStateTraceTarget = { bucket: number; dremSlot: number; initialStateKey: string };
function parseFocusedStateTraceTargetsEnv(value: string | undefined): FocusedStateTraceTarget[] | null {
  if (!value || !value.trim()) return null;
  const unique = new Map<string, FocusedStateTraceTarget>();
  for (const rawPart of splitEnvList(value)) {
    const trimmed = rawPart.trim();
    if (!trimmed) continue;
    const pieces = trimmed.split(':').map(piece => piece.trim());
    if (pieces.length < 3) {
      fail(`Invalid BJW_FOCUSED_STATE_TRACE_TARGETS entry "${trimmed}". Expected bucket:dremSlot:state`);
    }
    const bucket = Number(pieces[0]);
    const dremSlot = Number(pieces[1]);
    const initialStateKey = pieces.slice(2).join(':');
    if (!Number.isInteger(bucket) || !Number.isFinite(dremSlot) || dremSlot <= 0 || !initialStateKey) {
      fail(`Invalid BJW_FOCUSED_STATE_TRACE_TARGETS entry "${trimmed}". Expected integer bucket, positive dremSlot, and state key`);
    }
    unique.set(`${bucket}|${dremSlot}|${initialStateKey}`, { bucket, dremSlot, initialStateKey });
  }
  if (unique.size === 0) {
    fail('BJW_FOCUSED_STATE_TRACE_TARGETS was set but contained no valid targets');
  }
  return Array.from(unique.values()).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : a.initialStateKey.localeCompare(b.initialStateKey)
  ));
}
function fail(msg: string): never {
  console.error(JSON.stringify({ error: msg }, null, 2));
  process.exit(1);
}

// Only run CLI logic if this file is executed directly (not imported).
// BJW_BATCH_RELOAD=1 is set exclusively by batch_host.js --mode reload,
// which re-requires this module per session (fresh module state after a
// require-cache purge) and needs the CLI block to run despite not being
// the main module. Absent everywhere else.
if (require.main === module || process.env.BJW_BATCH_RELOAD === '1') {
  // Optimization-1: wrap the CLI execution in an async IIFE so we can
  // synchronously await initMistakeRng() (hash-wasm BLAKE3 module compile)
  // before entering the CPU-bound round loop. A tight loop never lets
  // microtasks complete, so the lazy-init pattern would never pull WASM
  // into the hot path. The IIFE runs once at process startup. Its promise
  // is captured so batch_host.js --mode reload can await completion after
  // a fresh require (exported as `done` at the end of this block).
  const __simulationDone = (async () => {
  await initMistakeRng();
  const simulationStartMs = Date.now();
  const manifestPath = arg('--manifest');
  const roundsStr = arg('--rounds', '100000');
  const outPath = arg('--out');
  const csvPath = arg('--csv'); // New: CSV output path
  const compatMode = CLI_ARGV.includes('--compat');
  const simulationMode = arg('--mode', 'normal');
  // Accuracy telemetry is now always enabled (no longer optional)
  const enableAccuracyTelemetry = true;
  // Diagnostic telemetry: 14 extra per-round histograms for residual analysis.
  // Off by default (~2M rounds/sec). Pass --enable-diagnostics to enable (~900k rounds/sec).
  const enableDiagnosticTelemetry = CLI_ARGV.includes('--enable-diagnostics');
  // Reporting-only EV telemetry keyed by rounded, unclamped true count at the bet decision.
  // This must not affect betting, play-policy lookup, or the clamped evByBucket field.
  const enableRawTcEvTelemetry = CLI_ARGV.includes('--enable-raw-tc-ev');
  // Filtered composition telemetry for hot (raw TC, d_rem) cells implicated in the 10B->20B collapse.
  // Reporting-only: no betting/play-policy behavior changes.
  const enableHotCellCompositionTelemetry = CLI_ARGV.includes('--enable-hot-cell-composition');
  // Deterministic per-round digest for prefix audits. Reporting-only and intentionally gated.
  const enableRoundAuditTelemetry = CLI_ARGV.includes('--enable-round-audit');
  // v7d (2026-07-28): per-round dealer terminal outcome x TC bucket x upcard
  // class. Telemetry-only: read-only taps on existing round state, no PRNG
  // consumption, no cross-round state. Gate-off cost is one predicted branch.
  const enableDealerOutcomeTelemetry = CLI_ARGV.includes('--enable-dealer-outcome-telemetry');
  // Legacy variable-betting telemetry is off by default.
  // Pass --enable-legacy-variance-telemetry to preserve raw covariance inputs for offline analysis.
  const enableLegacyVarianceTelemetry = CLI_ARGV.includes('--enable-legacy-variance-telemetry');
  const enableFirstDecisionMapCli = cliBoolean('--enable-first-decision-map');
  const enableFirstDecisionMapEnv = parseBooleanInput(process.env.ENABLE_FIRST_DECISION_MAP);
  const debugShoes = CLI_ARGV.includes('--debug-shoes') || envFlag('DEBUG_SHOES');
  const checkpointRoundsArg = arg('--checkpoint-rounds');
  const accuracyEpsilon = envNumber('EPSILON', 0.002);
  const accuracyMinRoundsPerBin = Math.floor(envNumber('MIN_ROUNDS_PER_BIN', 50000));
  const accuracyRegionMinBin = Math.floor(envNumber('REGION_MIN_BIN', 2));
  const wongingOtherPlayersArg = arg('--wonging-other-players');
  const wongingMaxObservedArg = arg('--wonging-max-observed-rounds');

  type ActionName = 'hit' | 'stand' | 'double' | 'split' | 'surrender';
  type ActionTapRecord = { hit: number; stand: number; double: number; split: number; surrender: number };
  type ActionTapRecordWithNoDecision = ActionTapRecord & { no_decision: number };
  type ActionSourceName = 'policy' | 'ds_fallback' | 'generic_fallback' | 'no_decision';
  type ActionSourceTapRecord = { policy: number; ds_fallback: number; generic_fallback: number; no_decision: number };
  const actionsByStateUpcardAll: Record<string, ActionTapRecord> = {};
  const actionsByStateUpcardFirst: Record<string, ActionTapRecord> = {};
  const actionsByStateUpcardFirstSources: Record<string, ActionSourceTapRecord> = {};

  type HistogramDimensionName = 'RC' | 'RC_per_deck' | 'TC';
  type HistogramDimension = {
    name: HistogramDimensionName;
    counts: Map<number, number>;
    min: number;
    max: number;
    step: number;
    rounding: 'none' | 'nearest_away_from_zero_0.5' | 'nearest' | 'floor';
  };
  const countHistogramDimensions: HistogramDimension[] = [];
  const histogramDimensionsByName = new Map<HistogramDimensionName, HistogramDimension>();
  const stateCountHistogram: Record<string, Record<string, Record<string, number>>> = {};
  const rawTcHistogram = new Map<number, number>();
  const roundedTcUnclampedHistogram = new Map<number, number>();
  const decisionBucketHistogram = new Map<number, number>();
  const cardsDealtHistogram = new Map<number, number>();
  const cardsSeenHistogram = new Map<number, number>();
  const cardsRemainingHistogram = new Map<number, number>();
  const decksRemainingHistogram = new Map<number, number>();
  const decksRemainingContinuousHistogram = new Map<number, number>();
  const decksRemainingFromRemainingQuantizedHistogram = new Map<number, number>();
  const decksRemainingFromDealtQuantizedHistogram = new Map<number, number>();
  const tcRawContinuousHistogram = new Map<number, number>();
  const tcRawFromRemainingQuantizedHistogram = new Map<number, number>();
  const tcRawFromDealtQuantizedHistogram = new Map<number, number>();
  const depthPctHistogram = new Map<number, number>();
  const RAW_TC_BIN_STEP = 0.25;
  const CARD_COUNT_BIN_STEP = 1;
  const DECKS_REMAINING_BIN_STEP = 0.25;
  const DEPTH_PCT_BIN_STEP = 1;
  let decisionSnapshotSamples = 0;

  const dealerUpcardHistogram: Record<string, number> = {
    A: 0,
    '2': 0,
    '3': 0,
    '4': 0,
    '5': 0,
    '6': 0,
    '7': 0,
    '8': 0,
    '9': 0,
    T: 0,
  };

  // Track dealer upcard distribution when player has a pair
  const dealerUpcardWhenPairHistogram: Record<string, number> = {
    A: 0,
    '2': 0,
    '3': 0,
    '4': 0,
    '5': 0,
    '6': 0,
    '7': 0,
    '8': 0,
    '9': 0,
    T: 0,
  };

  type Welford = { count: number; mean: number; m2: number };
  const handOutcomeWelford: Welford = { count: 0, mean: 0, m2: 0 };
  // Insurance-inclusive per-hand accumulator (BJA Ch.10 SD basis: per hand,
  // insurance included). Same observations as handOutcomeWelford except the
  // round's insurance net is folded into the round's first hand result.
  const handWithInsuranceWelford: Welford = { count: 0, mean: 0, m2: 0 };
  const roundOutcomeWelford: Welford = { count: 0, mean: 0, m2: 0 };

  // Raw telemetry for BJW's legacy variable-betting variance analysis.
  // This is intentionally raw-only and emitted only when explicitly enabled.
  let ch10_sum_b = 0;      // Σ bet_i
  let ch10_sum_w = 0;      // Σ outcome_i (per unit)
  let ch10_sum_b2 = 0;     // Σ bet_i²
  let ch10_sum_w2 = 0;     // Σ outcome_i²
  let ch10_sum_bw = 0;     // Σ (bet_i × outcome_i)
  let ch10_count = 0;      // Total hands tracked

  // Round-level raw telemetry for the same legacy variance analysis.
  let ch10_round_sum_b = 0;      // Σ initial_bet_round
  let ch10_round_sum_w = 0;      // Σ round_outcome_per_unit
  let ch10_round_sum_b2 = 0;     // Σ initial_bet_round²
  let ch10_round_sum_w2 = 0;     // Σ round_outcome_per_unit²
  let ch10_round_sum_bw = 0;     // Σ (initial_bet_round × round_outcome_per_unit)
  let ch10_round_count = 0;      // Total rounds tracked

  type MonotonicityBin = { sum: number; rounds: number };
  const monotonicityBins = new Map<number, MonotonicityBin>();
  let monotonicityDimension: HistogramDimension | null = null;

  type ShoeAggregation = {
    shoe_index: number;
    rc_start: number;
    rc_end: number;
    rc_sum: number;
    rc_samples: number;
    rounds: number;
    pairs: number;
    naturals_player: number;
    naturals_dealer: number;
    splits: number;
    penetration_pct: number;
    terminated_early: boolean;
    termination_reason?: string;
  };
  const shoeSummaries: Array<{
    shoe_index: number;
    rounds: number;
    rc_start: number;
    rc_end: number;
    avg_rc: number;
    pairs: number;
    naturals_player: number;
    naturals_dealer: number;
    splits: number;
    penetration_pct: number;
    terminated_early: boolean;
    termination_reason?: string;
  }> = [];
  let currentShoeStats: ShoeAggregation | null = null;
  let shoeIndexCounter = 0;
  let shoesTerminatedEarly = 0;
  const shoesTerminatedEarlyReasons: Record<string, number> = {};

  const betTraceCounts = {
    policy_mode: '',
    bucket_matches: {} as Record<string, number>,
    unmatched_rules: 0,
  };
  const betTraceSamples: Array<{
    round_id: number;
    policy: string;
    mapping_key: string;
    dimension: string;
    value: number;
    bucket_label: string;
    bet_units: number;
    rule_path: string;
  }> = [];
  const MAX_BET_TRACE_SAMPLES = 1000;
  let latestBetTrace: BetTraceInfo | null = null;

  // Bankroll support parameters
  const startingBankrollStr = arg('--bankroll');
  const bankrollGoalStr = arg('--bankroll-goal');
  const bankrollStopLossStr = arg('--bankroll-stop-loss');

if (!manifestPath) fail('Provide --manifest path/to/manifest.json');
const rounds = Math.max(1, parseInt(roundsStr!, 10) || 100000);
const progressIntervalRounds = Math.max(0, Math.floor(envNumber('SIM_PROGRESS_INTERVAL_ROUNDS', 1000000)));

// Parse bankroll parameters (in units)
const startingBankroll = startingBankrollStr ? parseFloat(startingBankrollStr) : null;
const bankrollGoal = bankrollGoalStr ? parseFloat(bankrollGoalStr) : null;
const bankrollStopLoss = bankrollStopLossStr ? parseFloat(bankrollStopLossStr) : null;

// Validate bankroll parameters
if (startingBankroll !== null && startingBankroll <= 0) {
  fail('--bankroll must be positive');
}
if (bankrollGoal !== null && bankrollGoal <= 0) {
  fail('--bankroll-goal must be positive');
}
if (bankrollStopLoss !== null && bankrollStopLoss < 0) {
  fail('--bankroll-stop-loss must be non-negative');
}

// ---------- Load Manifest ----------
const raw = fs.readFileSync(path.resolve(manifestPath), 'utf-8');
const manifest: Manifest = JSON.parse(raw);

// Sanity (shape already validated by configurator; we just guard nulls)
if (!manifest.environment?.ruleset) fail('Manifest missing environment.ruleset');
if (!manifest.counting?.card_values) fail('Manifest counting.card_values required');
if (!manifest.policies?.play_policy) fail('Manifest missing policies.play_policy');
if (!manifest.betting) fail('Manifest missing betting');
if (!manifest.payouts) fail('Manifest missing payouts');

// v2: environment.table is required and the legacy ruleset.shadow_players_to_right
// field is dropped. Enforce defensively even though the configurator validates.
if (!manifest.environment.table) {
  fail('Manifest missing environment.table (v2 required). Regenerate the manifest with the current configurator.');
}
if ((manifest.environment.ruleset as any).shadow_players_to_right !== undefined) {
  fail('environment.ruleset.shadow_players_to_right is removed in v2. Regenerate the manifest with --total-players and --player-seat.');
}
const tableCfg: Table = manifest.environment.table;

// Per-seat baseline telemetry, accumulated across all rounds in this run.
// Phase 1 / Chunk 7: handsPlayed counts hands resolved at this seat (each split
// adds one to the seat's count). cardsConsumed counts cards drawn into the
// seat's hands (initial 2 per hand + hits + double + post-split). roundsActive
// counts rounds the seat received an initial deal in the main round-robin
// (wonging sit-out rounds are excluded). For Phase 1, all occupied seats with
// total_players>1 are active every round, so seat[*].roundsActive == round_summary.rounds
// for non-wonging tables; the field is emitted to keep the schema general.
// (Multi-seat wonging arrived in v8.1 — sit_out — and 2026-09-14 — reshuffle;
// on those tables co-seats stay active on the primary's sat-out rounds.)
// Phase 2 (April 2026): per-seat first-decision histograms keyed by action class.
// Each hand resolution at a seat increments exactly one bucket: the class of the
// FIRST eligible decision on that hand. A pair-of-8s vs T counts as `pair_split`
// regardless of whether the seat actually splits (it's the decision class, not
// the action taken). Insurance is included for schema symmetry with Phase 3 but
// stays 0 for count-blind seats. action_class_keys lists the canonical bucket
// names; new buckets must extend both this list and the SeatActionClass type
// alias below.
const ACTION_CLASS_KEYS = [
  'hard_hit_stand',
  'soft_hit_stand',
  'hard_double',
  'soft_double',
  'pair_split',
  'surrender',
  'insurance',
] as const;
type SeatActionClass = typeof ACTION_CLASS_KEYS[number];

type SeatTelemetry = {
  seat: number;
  role: 'primary' | 'co_seat';
  policyKey: string | null;
  // Phase 3: per-seat mistake model identity (or null for co-seats with no
  // mistake model assigned and for the primary).
  mistakeModelKey: string | null;
  handsPlayed: number;
  cardsConsumed: number;
  roundsActive: number;
  actionsByClass: Record<SeatActionClass, number>;
  // Phase 3: per-seat baseline action histogram (the action the seat WOULD
  // have taken absent any mistake perturbation). actionsByClass continues
  // to record what was ACTUALLY taken. mistakesByClass counts perturbations.
  baselineActionsByClass: Record<SeatActionClass, number>;
  mistakesByClass: Record<SeatActionClass, number>;
};
function emptyActionsByClass(): Record<SeatActionClass, number> {
  const obj: Partial<Record<SeatActionClass, number>> = {};
  for (const k of ACTION_CLASS_KEYS) obj[k] = 0;
  return obj as Record<SeatActionClass, number>;
}
const seatTelemetry: Map<number, SeatTelemetry> = new Map();
for (const p of tableCfg.seat_profiles as any[]) {
  seatTelemetry.set(p.seat, {
    seat: p.seat,
    role: p.role,
    policyKey: (p.role === 'co_seat' && typeof p.play_policy_key === 'string') ? p.play_policy_key : null,
    mistakeModelKey: (p.role === 'co_seat' && typeof p.mistake_model_key === 'string') ? p.mistake_model_key : null,
    handsPlayed: 0,
    cardsConsumed: 0,
    roundsActive: 0,
    actionsByClass: emptyActionsByClass(),
    baselineActionsByClass: emptyActionsByClass(),
    mistakesByClass: emptyActionsByClass(),
  });
}
function getSeatTelemetry(seat: number): SeatTelemetry {
  return seatTelemetry.get(seat)!;
}

// Phase 2: classify a first-decision context into one of the seven action
// classes. Called once per hand at the seat (and per resolved sub-hand after
// splits). The hand passed in is the 2-card initial hand (or post-split hand);
// the action is the resolved decision the seat will take from getSeatStrategyAction.
function classifyFirstDecision(hand: Card[], action: ActionName, isPair: boolean): SeatActionClass {
  if (action === 'surrender') return 'surrender';
  if (action === 'split' && isPair) return 'pair_split';
  // For doubles, the soft/hard distinction is driven by the hand totals
  const { soft } = handTotal(hand);
  if (action === 'double') return soft ? 'soft_double' : 'hard_double';
  // Pair decisions where the actor's policy says hit/stand instead of split
  // still belong to the pair_split bucket because the decision is about a pair.
  if (isPair) return 'pair_split';
  return soft ? 'soft_hit_stand' : 'hard_hit_stand';
}
function bumpSeatAction(seat: number, cls: SeatActionClass): void {
  const t = seatTelemetry.get(seat);
  if (t) t.actionsByClass[cls] += 1;
}

// Phase 3: per-seat baseline + mistake histograms. The baseline records the
// action the seat WOULD have taken absent the mistake model; mistakesByClass
// counts how many of those decisions were perturbed. Together they let the
// reporter recompute realizedErrorRateByClass = mistakes / baseline per class.
function bumpSeatBaselineAction(seat: number, cls: SeatActionClass): void {
  const t = seatTelemetry.get(seat);
  if (t) t.baselineActionsByClass[cls] += 1;
}
function bumpSeatMistake(seat: number, cls: SeatActionClass): void {
  const t = seatTelemetry.get(seat);
  if (t) t.mistakesByClass[cls] += 1;
}

// ---------- Phase 3: Mistake Decision Wrapper ----------
// Per-round / per-hand / per-decision counters. resetMistakeRoundState() is
// called once per round (before any seat acts); resetMistakeHandState() per
// new hand within a seat (including post-split sub-hands); the
// decision_index_in_hand counter increments on every wrapMistakeDecision
// call within the same (round, seat, hand).
//
// These are global because the simulator's hand-iteration is single-threaded
// within a process; multi-worker parallelism is achieved by separate
// processes, each with its own state. The keying tuple's
// binary_deck_partition disambiguates workers.
let mistakeRoundIndex = 0; // local to this worker (partition)
const mistakeHandIndexBySeat: Map<number, number> = new Map();
const mistakeDecisionIndexBySeatHand: Map<string, number> = new Map();
function resetMistakeRoundState(): void {
  mistakeHandIndexBySeat.clear();
  mistakeDecisionIndexBySeatHand.clear();
}
function nextMistakeHandIndex(seat: number): number {
  const cur = mistakeHandIndexBySeat.get(seat) ?? -1;
  const next = cur + 1;
  mistakeHandIndexBySeat.set(seat, next);
  return next;
}
function nextMistakeDecisionIndex(seat: number, handIdx: number): number {
  const k = `${seat}|${handIdx}`;
  const cur = mistakeDecisionIndexBySeatHand.get(k) ?? -1;
  const next = cur + 1;
  mistakeDecisionIndexBySeatHand.set(k, next);
  return next;
}

/**
 * Build the keying tuple for a decision at a known position. Caller is
 * responsible for incrementing hand_index and decision_index counters
 * before calling — the helpers above do that.
 */
function buildMistakeTuple(
  seat: number,
  handIndex: number,
  decisionIndex: number,
  modelKey: string,
): MistakeKeyingTuple {
  return {
    manifest_seed: mistakeManifestSeed,
    shoe_prng_variant: mistakeShoePrngVariant,
    binary_deck_partition: mistakeBinaryDeckPartition,
    round_index: mistakeRoundIndex,
    seat_number: seat,
    hand_index_within_seat: handIndex,
    decision_index_in_hand: decisionIndex,
    mistake_model_key: modelKey,
  };
}

/**
 * Wrap a play decision with mistake perturbation. Returns the action the
 * seat actually takes (which equals baseline if no perturbation fires or
 * the seat has no mistake model attached).
 *
 * Bumps baselineActionsByClass unconditionally. If a mistake fires, also
 * bumps mistakesByClass for the same class. actionsByClass continues to
 * record the realized action (caller's responsibility, via the existing
 * bumpSeatAction call sites).
 *
 * Pure aside from the histogram updates — does not advance the shoe PRNG.
 */
function wrapMistakeDecision(
  seat: number,
  baseline: ActionName,
  isHandSoft: boolean,
  isPair: boolean,
  legality: DecisionLegality,
  handIndex: number,
  decisionIndex: number,
): ActionName {
  const cls = classifyMistakeDecision(baseline as MistakeActionName, isHandSoft, isPair);
  bumpSeatBaselineAction(seat, cls);
  const model = seatMistakeModels.get(seat);
  if (!model) return baseline;
  const rate = model.error_rates[cls as MistakeActionClass];
  if (rate <= 0) return baseline;
  // Optimization-4: use the per-seat pre-encoded keying-tuple prefix —
  // overwrite only round_index + hand_index + decision_index in-place
  // and hash, instead of re-serializing all 8 fields per call.
  const ctx = seatMistakeContexts.get(seat);
  let draw: number;
  if (ctx) {
    draw = drawMistakeUniformFast(ctx, mistakeRoundIndex, handIndex, decisionIndex);
  } else {
    // Fallback to the full-serialize path. Only fires if seat context
    // wasn't built at startup (shouldn't happen in production).
    const tuple = buildMistakeTuple(seat, handIndex, decisionIndex, model.key);
    draw = drawMistakeUniform(tuple);
  }
  if (draw >= rate) return baseline;
  bumpSeatMistake(seat, cls);
  return applyMistake(baseline as MistakeActionName, legality) as ActionName;
}

/**
 * Wrap an insurance offer with mistake perturbation. Returns the seat's
 * effective insurance choice (true=take, false=decline). The baseline is
 * what the seat's policy declares; the mistake flips it.
 *
 * Insurance gets its own (seat, hand, decision) keying tuple — by
 * convention the offer occupies hand_index=0, decision_index=0 of the
 * round (the offer fires before any hit/stand decisions). Subsequent
 * play decisions start at decision_index=1.
 */
function wrapInsuranceMistake(seat: number, takeBaseline: boolean): boolean {
  const cls = classifyInsuranceDecision();
  bumpSeatBaselineAction(seat, cls);
  const model = seatMistakeModels.get(seat);
  if (!model) return takeBaseline;
  const rate = model.error_rates.insurance;
  if (rate <= 0) return takeBaseline;
  // Insurance lives at (handIndex=0, decisionIndex=0) of the round per the
  // spec note; the play loop's first decision uses decisionIndex=1.
  // Optimization-4: pre-encoded prefix.
  const ctx = seatMistakeContexts.get(seat);
  let draw: number;
  if (ctx) {
    draw = drawMistakeUniformFast(ctx, mistakeRoundIndex, 0, 0);
  } else {
    const tuple = buildMistakeTuple(seat, 0, 0, model.key);
    draw = drawMistakeUniform(tuple);
  }
  if (draw >= rate) return takeBaseline;
  bumpSeatMistake(seat, cls);
  return applyInsuranceMistake(takeBaseline);
}

/**
 * Phase 3: process the insurance offer for every co-seat that has a
 * mistake model attached. Co-seats are count-blind and v1 hardcodes
 * "decline" as their baseline insurance stance; the mistake model can
 * flip that to "take." We record the baseline and (if it fired) the
 * mistake into the per-seat histograms but DO NOT credit/debit any
 * insurance side-bet P&L: insurance does not draw cards, so the co-seat's
 * insurance choice has zero card-flow effect on the primary, and v1
 * doesn't model co-seat P&L. This still gives the convergence campaign
 * a directly-observable realized insurance-error rate per seat.
 *
 * Called once per round, immediately after the dealer upcard is dealt,
 * gated on dealerUp.r === 'A'. Caller is responsible for ensuring the
 * gate; this helper iterates the configured co-seats and bumps the
 * histograms for each one with a mistake model.
 */
function processCoSeatInsuranceOffers(nonPrimary: NonPrimarySeat[]): void {
  for (const np of nonPrimary) {
    // Co-seats default to declining insurance (count-blind baseline).
    // The wrapper records the baseline class and, if a mistake fires,
    // bumps mistakesByClass.insurance. The returned boolean is
    // discarded in v1 because no co-seat P&L is modeled.
    wrapInsuranceMistake(np.seat, /*takeBaseline=*/ false);
  }
}

// Bump per-seat telemetry once per round, after all seats have finished playing
// (or, in the early-return case where dealer/player has a natural, after the
// initial deal). Primary contribution comes from the round-local primary state;
// non-primary contributions come from the seat actors' hand trees.
function bumpSeatTelemetryForRound(
  primaryHandsCount: number,
  primaryCardsConsumed: number,
  nonPrimary: NonPrimarySeat[],
): void {
  const primary = seatTelemetry.get(tableCfg.player_seat);
  if (primary) {
    primary.handsPlayed += primaryHandsCount;
    primary.cardsConsumed += primaryCardsConsumed;
    // roundsActive counts rounds the seat actually played. Observer
    // rounds pass zero primary hands (the wong sits out) and must not
    // count the absent primary as active; every played-round caller
    // passes >=1 primary hand (Codex P2, 2026-07-31).
    if (primaryHandsCount > 0) {
      primary.roundsActive += 1;
    }
  }
  for (const np of nonPrimary) {
    const t = seatTelemetry.get(np.seat);
    if (!t) continue;
    t.handsPlayed += np.hands.length;
    let cards = 0;
    for (const h of np.hands) cards += h.cards.length;
    t.cardsConsumed += cards;
    t.roundsActive += 1;
  }
}
{
  const tp = tableCfg.total_players;
  const ps = tableCfg.player_seat;
  if (typeof tp !== 'number' || !Number.isInteger(tp) || tp < 1 || tp > 7) {
    fail(`environment.table.total_players must be int in 1..7 (got ${tp}).`);
  }
  if (typeof ps !== 'number' || !Number.isInteger(ps) || ps < 1 || ps > tp) {
    fail(`environment.table.player_seat must be int in 1..total_players (got player_seat=${ps}, total_players=${tp}).`);
  }
  const profiles = tableCfg.seat_profiles;
  if (!Array.isArray(profiles) || profiles.length !== tp) {
    fail(`environment.table.seat_profiles length (${profiles ? profiles.length : 'missing'}) must equal total_players (${tp}).`);
  }
  const seatsSeen = new Set<number>();
  let primaryCount = 0;
  let primarySeat: number | null = null;
  for (const p of profiles) {
    if (!p || typeof p.seat !== 'number') fail('environment.table.seat_profiles[*] must have a numeric seat.');
    if (p.role !== 'primary' && p.role !== 'co_seat') fail(`environment.table.seat_profiles[*].role must be 'primary' or 'co_seat' (got '${p.role}').`);
    if (seatsSeen.has(p.seat)) fail(`environment.table.seat_profiles lists seat ${p.seat} more than once.`);
    seatsSeen.add(p.seat);
    if (p.role === 'primary') { primaryCount++; primarySeat = p.seat; }
  }
  for (let s = 1; s <= tp; s++) {
    if (!seatsSeen.has(s)) fail(`environment.table.seat_profiles missing seat ${s} (must densely cover 1..${tp}).`);
  }
  if (primaryCount !== 1) fail(`environment.table.seat_profiles must contain exactly one role=primary (found ${primaryCount}).`);
  if (primarySeat !== ps) fail(`environment.table primary seat (${primarySeat}) must equal player_seat (${ps}).`);
  // Chunk 6 lifts the player_seat=1 restriction. All seat positions 1..total_players
  // are now supported. Seats to the left of the primary deal and act before the
  // primary's turn; seats to the right act after.
}

// Phase 2: per-seat numeric policy indices, populated once from the manifest's
// environment.table.seat_profiles[*].play_policy at startup. Declared here
// (before buildSeatPolicyIndices is called) so the const initializers exist
// when the function body runs. Function declarations themselves are hoisted,
// so buildSeatPolicyIndices and buildNumericPolicyIndex (defined further down
// in the file) can be called from here without forward-reference errors.
const seatPolicyIndices: Map<number, Map<number, string>> = new Map();
const seatPolicyKeys: Map<number, string> = new Map();
// Phase 3: per-seat mistake-model index. Maps seat number → resolved
// MistakeModel instance (the same object embedded in the manifest at config
// time). Co-seats with no mistake_model entry are absent from this map and
// are treated as zero-rate by the decision wrapper (no perturbation).
const seatMistakeModels: Map<number, import('./mistake_rng').MistakeModel> = new Map();
// Optimization-4: per-seat pre-encoded keying-tuple prefix. 5 of the 8
// fields are constant per (seat, model_key); we encode them once at
// startup and only overwrite the 10 varying bytes per decision. Built
// once seatMistakeModels is populated AND mistakeManifestSeed/etc are
// computed (those depend on the random_source block, which is parsed
// after this map is created — so we defer the build to right after the
// keying constants are available).
const seatMistakeContexts: Map<number, SeatMistakeContext> = new Map();
buildSeatPolicyIndices(tableCfg);
buildSeatMistakeModels(tableCfg);

const rules = manifest.environment.ruleset;
const counting = manifest.counting;
  const bucketing = manifest.bucketing || counting.bucketing;
  const bettingCfg = manifest.betting;
  const payouts = manifest.payouts;
  const pol = manifest.policies;

  // Optional forced-state sampling (opt-in)
  const forcedStateCfg = manifest.forced_state;
  const forcedStateEnabled = !!forcedStateCfg?.enabled;
  const forcedStateCountName: 'RC' | 'TC' | 'RC_per_deck' | 'bucket' =
    (forcedStateCfg?.count_name as any) || (bucketing.name as any) || 'bucket';
  const forcedStateCountMin = forcedStateCfg?.count_min;
  const forcedStateCountMax = forcedStateCfg?.count_max;
  const forcedStateDecksRemainingMin = forcedStateCfg?.decks_remaining_min ?? 0;
  const forcedStateDecksRemainingMax = forcedStateCfg?.decks_remaining_max ?? rules.decks;
  const forcedStateAcceptedHandsTarget = forcedStateCfg?.accepted_hands_target ?? 100000000;
  const forcedStateMaxRounds = forcedStateCfg?.max_rounds ?? 10000000000;
  const forcedStateSampleTime = forcedStateCfg?.sample_time ?? 'bet_decision';

  if (forcedStateEnabled) {
    if (forcedStateCountMin === undefined || forcedStateCountMax === undefined) {
      fail('forced_state enabled but count_min/count_max missing');
    }
    if (forcedStateCountMin > forcedStateCountMax) {
      fail('forced_state count_min cannot exceed count_max');
    }
    if (forcedStateDecksRemainingMin < 0 || forcedStateDecksRemainingMax < 0 || forcedStateDecksRemainingMin > forcedStateDecksRemainingMax) {
      fail('forced_state decks_remaining range invalid');
    }
  }

  // PreSim optimizations: Load lookup tables if available
  const handValueTable = manifest.presim?.hand_value_table || null;
  const cardTagArray = manifest.presim?.card_tag_array || null;

  const enableFirstDecisionMapMeta = parseBooleanInput(manifest.meta?.enable_first_decision_map);
  const enableFirstDecisionMap = (enableFirstDecisionMapCli ?? enableFirstDecisionMapEnv ?? enableFirstDecisionMapMeta ?? true) && enableAccuracyTelemetry;

  const requestedTcBucketRoundingMode = (counting as any).tc_bucket_rounding_mode;
  const tcHistogramRounding: 'nearest_away_from_zero_0.5' | 'nearest' | 'floor' =
    requestedTcBucketRoundingMode === 'nearest' ? 'nearest'
    : requestedTcBucketRoundingMode === 'floor' ? 'floor'
    : 'nearest_away_from_zero_0.5';

  if (enableAccuracyTelemetry) {
    createHistogramDimension('RC', 1, 'none');
    createHistogramDimension('RC_per_deck', 1, 'nearest_away_from_zero_0.5');
    if (counting.uses_true_count || bucketing.name === 'TC') {
      createHistogramDimension('TC', 1, tcHistogramRounding);
    }
    const preferredDimension: HistogramDimensionName = counting.uses_true_count || bucketing.name === 'TC'
      ? (histogramDimensionsByName.has('TC') ? 'TC' : 'RC')
      : (histogramDimensionsByName.has('RC_per_deck') ? 'RC_per_deck' : 'RC');
    monotonicityDimension = histogramDimensionsByName.get(preferredDimension) || null;
  }

  const betTraceMappingKey = bettingCfg.policy_source?.key
    || (pol.bet_policy && isAuthoredBetPolicy(pol.bet_policy) ? pol.bet_policy.key
      : pol.bet_policy && !isAuthoredBetPolicy(pol.bet_policy) ? 'count_spread'
        : bettingCfg.policy_vm ? 'bvm' : 'table_min');

// ---------- Compat & effective settings ----------
const downgrades: string[] = [];
const ignored_settings: string[] = [];
const warnings: string[] = [];

type TcDivisorMode = 'full_deck' | 'half_deck' | 'quarter_deck' | 'continuous';
type TcDivisorBasis = 'cards_remaining' | 'cards_dealt';
type TcBucketRoundingMode = 'away_from_zero' | 'nearest' | 'floor';
const tcDivisorMode: TcDivisorMode = (() => {
  const raw = (counting as any).tc_divisor_mode;
  if (raw === undefined || raw === null || raw === '') {
    return 'half_deck';
  }
  if (raw === 'full_deck' || raw === 'half_deck' || raw === 'quarter_deck' || raw === 'continuous') {
    return raw;
  }
  warnings.push(
    `Unknown counting.tc_divisor_mode '${String(raw)}'; defaulting to 'half_deck'.`
  );
  return 'half_deck';
})();
const tcDivisorBasis: TcDivisorBasis = (() => {
  const raw = (counting as any).tc_divisor_basis;
  if (raw === undefined || raw === null || raw === '') {
    return 'cards_remaining';
  }
  if (raw === 'cards_remaining' || raw === 'cards_dealt') {
    return raw;
  }
  warnings.push(
    `Unknown counting.tc_divisor_basis '${String(raw)}'; defaulting to 'cards_remaining'.`
  );
  return 'cards_remaining';
})();
const tcBucketRoundingMode: TcBucketRoundingMode = (() => {
  const raw = (counting as any).tc_bucket_rounding_mode;
  if (raw === undefined || raw === null || raw === '') {
    return 'away_from_zero';
  }
  if (raw === 'away_from_zero' || raw === 'nearest' || raw === 'floor') {
    return raw;
  }
  warnings.push(
    `Unknown counting.tc_bucket_rounding_mode '${String(raw)}'; defaulting to 'away_from_zero'.`
  );
  return 'away_from_zero';
})();

// ---------- Binary Deck State ----------
// If using preshuffled_binary mode, these track the file and position
let binaryDeckFd: number | null = null;
let binaryDeckPath: string | null = null;
let binaryDeckShoeIndex = 0;  // Current shoe number
let binaryDeckShoeStride = 1; // Shoe stride for parallel workers (1 for single-threaded, N for N workers)
const BYTES_PER_CARD = 2;  // rank (1 byte) + suit (1 byte)

// Debug trace for binary deck validation
let debugTraceFd: number | null = null;
const DEBUG_TRACE_ENABLED = process.env.DEBUG_BINARY_TRACE === '1';
let currentWorkerIndex = envNumber('WORKER_INDEX', 0);

// Hand-by-hand debug logging for finding discrepancies
let handLogFd: number | null = null;
const DEBUG_HANDS_ENABLED = process.env.DEBUG_HANDS === '1';
let handCounter = 0; // Global hand counter across all rounds

let effectiveRandom:
  | { type: 'prng'; seed: number; shuffle_prng_variant: ShufflePrngVariant }
  | { type: 'preshuffled_binary'; offset: number; worker: number; total_workers: number }
  = { type: 'prng', seed: 12345, shuffle_prng_variant: 'xoshiro256ss' };
const ignoredEnvShuffleVariant = envString('BJW_SHUFFLE_PRNG_VARIANT', '');
if (ignoredEnvShuffleVariant) {
  warnings.push(
    'BJW_SHUFFLE_PRNG_VARIANT is ignored; use manifest.environment.random_source.shuffle_prng_variant instead.'
  );
}
if (manifest.environment.random_source?.type === 'prng') {
  const manifestSeed = manifest.environment.random_source.seed ?? 12345;
  const manifestShufflePrngVariant = manifest.environment.random_source.shuffle_prng_variant;
  if (manifestShufflePrngVariant !== 'mulberry32' && manifestShufflePrngVariant !== 'xoshiro256ss') {
    console.error(
      'Error: PRNG manifests must declare environment.random_source.shuffle_prng_variant '
      + 'as "mulberry32" or "xoshiro256ss". Regenerate the manifest with an explicit shuffle PRNG.'
    );
    process.exit(1);
  }
  // Allow PRNG_SEED_OVERRIDE env var for parallel execution (each worker gets different seed)
  const s = envNumber('PRNG_SEED_OVERRIDE', manifestSeed);
  effectiveRandom = { type: 'prng', seed: s, shuffle_prng_variant: manifestShufflePrngVariant };
} else if (manifest.environment.random_source?.type === 'preshuffled_binary') {
  // Binary deck mode - read cards from pre-shuffled binary file
  const manifestOffset = manifest.environment.random_source.offset || 0;

  // For parallel execution: leapfrog pattern where each worker reads every Nth shoe
  // Worker 0: shoes 0, N, 2N, 3N...
  // Worker 1: shoes 1, N+1, 2N+1, 3N+1...
  // Worker i: shoes i, N+i, 2N+i, 3N+i...
  const workerIndex = envNumber('WORKER_INDEX', 0);
  const totalWorkers = envNumber('TOTAL_WORKERS', 1);
  currentWorkerIndex = workerIndex;

  binaryDeckShoeIndex = manifestOffset + workerIndex;
  binaryDeckShoeStride = totalWorkers;
  effectiveRandom = {
    type: 'preshuffled_binary',
    offset: manifestOffset,
    worker: workerIndex,
    total_workers: totalWorkers
  };

  // Construct binary deck path: prefer the repo-root production decks
  // (gitignored, multi-GB local files), fall back to the committed
  // 1,000-shoe fixture shipped with the simulator — a byte-identical
  // prefix of the production 6D deck, so low-index shoes match either way.
  binaryDeckPath = path.join(__dirname, '../../../../data/decks', `binary_${rules.decks}D.bin`);
  if (!fs.existsSync(binaryDeckPath)) {
    binaryDeckPath = path.join(__dirname, '../data/decks', `binary_${rules.decks}D.bin`);
  }

  // Verify file exists
  if (!fs.existsSync(binaryDeckPath)) {
    console.error(`❌ Binary deck file not found: ${binaryDeckPath}`);
    console.error(`Generate it with: python3 scripts/generate_binary_decks.py --decks ${rules.decks} --shoes 30000000`);
    process.exit(1);
  }

  // Open file for reading
  binaryDeckFd = fs.openSync(binaryDeckPath, 'r');

  console.log(`[INFO] Binary deck mode enabled`);
  console.log(`[INFO] File: ${binaryDeckPath}`);
  console.log(`[INFO] Worker ${workerIndex} of ${totalWorkers} - Starting at shoe ${binaryDeckShoeIndex}, stride ${binaryDeckShoeStride}`);

  // Open debug trace file if enabled
  if (DEBUG_TRACE_ENABLED) {
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').replace('T', '_').split('Z')[0];
    const traceFile = `/tmp/binary_trace_${timestamp}_worker${workerIndex}.txt`;
    debugTraceFd = fs.openSync(traceFile, 'w');
    fs.writeSync(debugTraceFd, `Worker ${workerIndex} of ${totalWorkers}\n`);
    fs.writeSync(debugTraceFd, `Starting shoe: ${binaryDeckShoeIndex}, Stride: ${binaryDeckShoeStride}\n\n`);
    console.log(`[DEBUG] Trace file: ${traceFile}`);
  }

  if (DEBUG_HANDS_ENABLED) {
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').replace('T', '_').split('Z')[0];
    const handLogFile = `/tmp/hand_log_${timestamp}_worker${workerIndex}.txt`;
    handLogFd = fs.openSync(handLogFile, 'w');
    fs.writeSync(handLogFd, `Hand-by-hand log - Worker ${workerIndex} of ${totalWorkers}\n`);
    fs.writeSync(handLogFd, `Format: handNum,shoeId,roundInShoe,playerCards,playerTotal,dealerCards,dealerTotal,outcome,wager,netResult\n\n`);
    console.log(`[DEBUG] Hand log file: ${handLogFile}`);
  }
} else {
  console.error(
    'Error: Unsupported environment.random_source.type. '
    + 'Expected "prng" or "preshuffled_binary".'
  );
  process.exit(1);
}

// ---------- Phase 3: Mistake-RNG Keying ----------
// Derived once at startup; reused on every per-decision keying-tuple
// construction. The values must match across workers in a parallel run for
// binary-deck additivity to hold:
//   - mistakeManifestSeed: the AUTHORED manifest seed (NOT the
//     PRNG_SEED_OVERRIDE); same across all workers. In PRNG mode that is
//     environment.random_source.seed; in binary-deck mode there is no
//     authored "seed" so we fold in environment.random_source.offset
//     (also identical across workers in that mode).
//   - mistakeShoePrngVariant: a stable string identifier of the shoe-PRNG
//     family. For binary-deck mode we use 'preshuffled_binary' as the
//     variant tag.
//   - mistakeBinaryDeckPartition: the worker leapfrog index in binary-deck
//     mode; in PRNG mode workers play disjoint round slices (their seeds
//     differ), so the partition is the worker index too.
const mistakeManifestSeed: bigint = (manifest.environment.random_source?.type === 'prng')
  ? BigInt(manifest.environment.random_source.seed ?? 12345)
  : BigInt((manifest.environment.random_source as any)?.offset ?? 0);
const mistakeShoePrngVariant: string = (manifest.environment.random_source?.type === 'prng')
  ? (manifest.environment.random_source.shuffle_prng_variant ?? 'xoshiro256ss')
  : 'preshuffled_binary';
const mistakeBinaryDeckPartition: number = currentWorkerIndex >>> 0;

// Optimization-4: build per-seat keying-tuple prefix once now that the
// manifest_seed / variant / partition are known. Per decision the wrapper
// only overwrites round_index + hand_index + decision_index inside the
// pre-encoded buffer.
for (const [seatNum, model] of seatMistakeModels) {
  seatMistakeContexts.set(
    seatNum,
    buildSeatMistakeContext(
      mistakeManifestSeed,
      mistakeShoePrngVariant,
      mistakeBinaryDeckPartition,
      seatNum,
      model.key,
    ),
  );
}

// ENHC not modeled here (US-centric)
if (rules.enhc) {
  downgrades.push('ruleset.enhc: recognized but not modeled in Lite (US mode)');
}
if (rules.enhc_bb_plus_one) {
  downgrades.push('ruleset.enhc_bb_plus_one: recognized but not modeled in Lite (US mode)');
}

// Entry/deviations not applied in this Lite cut (but we’ll keep hooks later)
if (pol.betting_strategy) {
  downgrades.push('policies.betting_strategy present → ignored in Lite (using bet_policy or flat min)');
  ignored_settings.push('policies.betting_strategy');
}
// Entry policy (wonging) is now supported!
// Deviations are now supported (single pack or deviation_stack)!
let deviationsKey: string | null = null;
let deviationStackKeys: string[] | null = null;
if ((pol as any).deviation_stack) {
  const stack: any[] = (pol as any).deviation_stack;
  // Canonical stack ID: keys in priority-ascending order joined with '+'
  const sorted = [...stack].sort((a: any, b: any) => (a.priority || 0) - (b.priority || 0));
  deviationStackKeys = sorted.map((p: any) => p.key || 'unknown');
  deviationsKey = deviationStackKeys.join('+');
  const totalRules = stack.reduce((n: number, p: any) => n + (p.rules?.length || 0), 0);
  console.log(`ℹ️  Using deviation_stack: [${deviationStackKeys.join(', ')}] (${totalRules} rules total)`);
} else if (pol.deviations) {
  deviationsKey = pol.deviations.key || null;
  console.log(`ℹ️  Using deviations: ${deviationsKey || 'unknown'} (${pol.deviations.rules?.length || 0} rules)`);
}

// Penetration: get from manifest ruleset (fraction 0-1) or default to 75% (0.75)
const DEFAULT_PENETRATION_PCT = 75;
const rawPenetration: number =
  // If you later add to manifest.meta or ruleset, pick it up here
  (manifest as any).environment?.ruleset?.penetration_pct ??
  (manifest as any).rules?.penetration_pct ??
  (DEFAULT_PENETRATION_PCT / 100); // convert default to fraction

// Warn if using fallback
if (!manifest.environment?.ruleset?.penetration_pct) {
  warnings.push(`manifest missing penetration_pct; using ${DEFAULT_PENETRATION_PCT}% as fallback`);
}

// Handle both fraction (0-1) and percentage (0-100) formats for backward compatibility
let penetration_pct: number;
if (rawPenetration <= 1) {
  // Treat as fraction (new format)
  penetration_pct = rawPenetration * 100; // convert to percentage for logging
} else {
  // Treat as percentage (legacy format)
  penetration_pct = rawPenetration;
}

if (penetration_pct <= 0 || penetration_pct > 100) {
  warnings.push(`penetration_pct out of valid range (0,100]: ${penetration_pct}`);
}

// For cut card calculation, convert back to fraction
const penetrationFraction = penetration_pct / 100;

// Burn cards: optional face-down cards removed from each newly shuffled shoe.
// Burned cards reduce shoe depth but are not exposed, so they must NOT affect RC/tracker counts.
const rawBurnCards = (manifest as any).environment?.ruleset?.burn_cards;
let burnCards = 0;
if (rawBurnCards !== undefined) {
  if (!Number.isInteger(rawBurnCards) || rawBurnCards < 0) {
    fail(`ruleset.burn_cards must be an integer >= 0 (received: ${rawBurnCards})`);
  }
  burnCards = Number(rawBurnCards);
}
const maxBurnCardsForShoe = Math.max(0, rules.decks * 52 - 1);
if (burnCards > maxBurnCardsForShoe) {
  fail(`ruleset.burn_cards too large for ${rules.decks} decks (max ${maxBurnCardsForShoe}, received ${burnCards})`);
}
if (burnCards > 0 && process && process.stdout && process.stdout.write) {
  process.stdout.write(`[INFO] Burn cards per shoe: ${burnCards}\n`);
}

// ---------- PRNG ----------
// PRNG introspection: the closure exposes __state() and __calls() so diagnostic code
// can checkpoint PRNG state at round boundaries. Used by --prng-checkpoint-rounds audit
// to verify the "1B is prefix of 20B" hypothesis at same seed + worker count.
const rnd = buildShufflePrng(
  effectiveRandom.type === 'prng' ? effectiveRandom.shuffle_prng_variant : 'mulberry32',
  effectiveRandom.type === 'prng' ? effectiveRandom.seed : 12345
);
let currentShoeShufflePrngStateBefore: PrngStateSnapshot | null = null;
let currentShoeShufflePrngCallsBefore: number | null = null;
let currentShoeShufflePrngStateAfter: PrngStateSnapshot | null = null;
let currentShoeShufflePrngCallsAfter: number | null = null;

function serializePrngStateIfPresent(state: PrngStateSnapshot | null): SerializedPrngState | null {
  return state === null ? null : serializePrngState(state);
}

// ---------- Shoe / Cards ----------
const RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T'];
const SUITS = ['S', 'H', 'D', 'C']; // suitless sim, but we can keep for future

// Build N decks; simple shuffle
// function buildShoe(decks: number): Card[] {
//   const cards: Card[] = [];
//   for (let d = 0; d < decks; d++) {
//     for (const r of ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']) {
//       const rankTag = r === 'J' || r === 'Q' || r === 'K' ? 'T' : r;
//       const v = rankTag === 'A' ? 11 : rankTag === 'T' ? 10 : parseInt(rankTag, 10);
//       for (let i = 0; i < 4; i++) cards.push({ r: rankTag, v });
//     }
//   }
//   // Knuth shuffle
//   for (let i = cards.length - 1; i > 0; i--) {
//     const j = Math.floor(rnd() * (i + 1));
//     [cards[i], cards[j]] = [cards[j], cards[i]];
//   }
//   return cards;
// }

function isTenValued(r: string): boolean {
  return r === 'T' || r === 'J' || r === 'Q' || r === 'K';
}

function toCountTag(r: string): 'A' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | 'T' {
  return isTenValued(r) ? 'T' : (r as any);
}

// Convert numeric rank (0-12) and suit (0-3) to card representation
function numericRankToCard(rankNum: number, suitNum: number): Card {
  // rankNum: 0=A, 1-9=2-10, 10=J, 11=Q, 12=K
  // suitNum: 0=Spades, 1=Hearts, 2=Diamonds, 3=Clubs
  const rankChars = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K'];
  const suitChars = ['S', 'H', 'D', 'C'];
  const r = rankChars[rankNum];
  const s = suitChars[suitNum];
  const v = (r === 'A') ? 11
    : (r === 'T' || r === 'J' || r === 'Q' || r === 'K') ? 10
      : parseInt(r, 10);
  return { r, v, s };
}

// Load a shoe from binary deck file
function loadShoeFromBinary(decks: number): Card[] {
  if (binaryDeckFd === null) {
    throw new Error('Binary deck file not open');
  }

  const cardsPerShoe = decks * 52;
  const bytesPerShoe = cardsPerShoe * BYTES_PER_CARD;
  const buffer = Buffer.allocUnsafe(bytesPerShoe);

  // Calculate file offset for current shoe
  const fileOffset = binaryDeckShoeIndex * bytesPerShoe;

  // DEBUG: Log which shoe we're loading (only first 20 shoes to avoid spam)
  if (binaryDeckShoeIndex < 20) {
    console.log(`[DEBUG] Loading shoe ${binaryDeckShoeIndex} (stride=${binaryDeckShoeStride})`);
  }

  // Read entire shoe at once
  const bytesRead = fs.readSync(binaryDeckFd, buffer, 0, bytesPerShoe, fileOffset);
  if (bytesRead !== bytesPerShoe) {
    throw new Error(`Binary deck read failed: expected ${bytesPerShoe} bytes, got ${bytesRead} at offset ${fileOffset}`);
  }

  // Decode cards
  const shoe: Card[] = [];
  for (let i = 0; i < bytesPerShoe; i += BYTES_PER_CARD) {
    const rankNum = buffer[i];
    const suitNum = buffer[i + 1];
    shoe.push(numericRankToCard(rankNum, suitNum));
  }

  // Log shoe load to trace file (ALL 312 cards for full verification)
  if (DEBUG_TRACE_ENABLED && debugTraceFd !== null) {
    const allCards = shoe.map(c => c.r).join(',');
    fs.writeSync(debugTraceFd, `Shoe ${binaryDeckShoeIndex}: ALL ${shoe.length} cards: ${allCards}\n`);
  }

  // Move to next shoe for next reshuffle
  // In parallel mode, leapfrog to next shoe (increment by stride)
  binaryDeckShoeIndex += binaryDeckShoeStride;

  return shoe;
}

function buildShoe(decks: number, rngFunc?: () => number): Card[] {
  // If binary deck mode, load from file
  if (binaryDeckFd !== null) {
    currentShoeShufflePrngStateBefore = null;
    currentShoeShufflePrngCallsBefore = null;
    currentShoeShufflePrngStateAfter = null;
    currentShoeShufflePrngCallsAfter = null;
    return loadShoeFromBinary(decks);
  }

  // Otherwise use PRNG (existing code)
  const cards: Card[] = [];
  const suits = ['S', 'H', 'D', 'C']; // Spades, Hearts, Diamonds, Clubs
  for (let d = 0; d < decks; d++) {
    for (const r of ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']) {
      const v = (r === 'A') ? 11
        : (r === 'T' || r === 'J' || r === 'Q' || r === 'K') ? 10
          : parseInt(r, 10);
      for (const s of suits) {
        cards.push({ r, v, s });
      }
    }
  }

  // shuffle using provided rng or global rnd
  const shuffleRng = rngFunc || rnd;
  const shuffleRngWithMeta = shuffleRng as (() => number) & {
    __state?: () => number;
    __calls?: () => number;
  };
  currentShoeShufflePrngStateBefore = typeof shuffleRngWithMeta.__state === 'function' ? shuffleRngWithMeta.__state() : null;
  currentShoeShufflePrngCallsBefore = typeof shuffleRngWithMeta.__calls === 'function' ? shuffleRngWithMeta.__calls() : null;
  for (let i = cards.length - 1; i > 0; i--) {
    const j = Math.floor(shuffleRng() * (i + 1));
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  currentShoeShufflePrngStateAfter = typeof shuffleRngWithMeta.__state === 'function' ? shuffleRngWithMeta.__state() : null;
  currentShoeShufflePrngCallsAfter = typeof shuffleRngWithMeta.__calls === 'function' ? shuffleRngWithMeta.__calls() : null;
  return cards;
}

// ---------- Counting / Bucketing ----------
let RC = 0; // Will be initialized from manifest starting_count
let checkpointRc78: number | null = null;
let checkpointRc104: number | null = null;
let checkpointRc156: number | null = null;
let checkpointRc208: number | null = null;
// Hole-card checkpoint repair (Codex P2 review 4839985807, 2026-08-02):
// the dealer hole card advances shoePtr while hidden, so a checkpoint
// that freezes while it is pending excludes its tag. Book semantics
// count EXPOSED cards: repair the snapshot when the hole is revealed,
// never if it stays hidden.
let pendingHoleTag: number | null = null;
let checkpointsFrozenWhileHolePending: number[] = [];

function resetCheckpointSnapshots() {
  checkpointRc78 = null;
  checkpointRc104 = null;
  checkpointRc156 = null;
  checkpointRc208 = null;
  pendingHoleTag = null;
  checkpointsFrozenWhileHolePending = [];
}

// Initialize Running Count from manifest starting_count (strategy/betting agnostic)
function getInitialRunningCount(): number {
  // Use the starting_count from the manifest (calculated by configurator)
  return counting.starting_count ?? 0;
}

RC = getInitialRunningCount();
resetCheckpointSnapshots();
if (enableAccuracyTelemetry && debugShoes) {
  currentShoeStats = startNewShoeStats(RC);
}

// ---------- v2 Custom Counting System Support ----------
// Extract performance flags ONCE at initialization (zero overhead for v1 systems)
const usesCustomTC = counting.uses_custom_tc_formula || false;
const hasCardTrackers = counting.has_card_trackers || false;

// ---------- OPTIMIZED Card Tracker System (Bitmask-based) ----------
// Instead of slow Map lookups, use pre-compiled bitmasks for O(1) updates
const RANK_TO_INDEX: Record<string, number> = {
  '2': 0, '3': 1, '4': 2, '5': 3, '6': 4, '7': 5, '8': 6, '9': 7,
  'T': 8, 'J': 9, 'Q': 10, 'K': 11, 'A': 12
};

interface TrackerDefinition {
  name: string;
  index: number;  // Position in trackerCounts array
}

const trackerDefs: TrackerDefinition[] = [];
const rankTrackerMask: number[] = new Array(13).fill(0);  // Bitmask for each rank
const trackerCounts: number[] = [];  // Fast integer counters
const trackerNameToIndex: Record<string, number> = {};  // For TC formula access

if (hasCardTrackers && counting.card_trackers) {
  let trackerIndex = 0;

  for (const [name, def] of Object.entries(counting.card_trackers)) {
    trackerDefs.push({ name, index: trackerIndex });
    trackerNameToIndex[name] = trackerIndex;

    // Build bitmask: each tracker gets a bit position
    const mask = 1 << trackerIndex;
    for (const rank of def.ranks) {
      const rankIdx = RANK_TO_INDEX[rank];
      rankTrackerMask[rankIdx] |= mask;  // Set bit for this tracker
    }

    trackerCounts.push(0);  // Initialize counter
    trackerIndex++;
  }

  if (process && process.stdout && process.stdout.write) {
    process.stdout.write(`[INFO] Compiled ${trackerDefs.length} card trackers into bitmask lookup\n`);
  }
}

// Legacy cardTrackers object for backward compatibility (maps to trackerCounts)
const cardTrackers: Record<string, number> = new Proxy({} as Record<string, number>, {
  get(target, prop: string) {
    const idx = trackerNameToIndex[prop];
    return idx !== undefined ? trackerCounts[idx] : 0;
  }
});

// Pre-compile custom TC formula into optimized function (one-time cost at startup)
type TCFunction = (rc: number, shoe: Card[], ptr: number, decksTotal: number) => number;
let customTCFunction: TCFunction | null = null;
let customInsuranceTCFunction: TCFunction | null = null;

if (usesCustomTC && counting.tc_formula) {
  const formula = counting.tc_formula;

  if (formula.type === 'expression') {
    // Check if transpiled JavaScript is available (fast path)
    if (formula.javascript) {
      // Use transpiled JavaScript for maximum performance
      try {
        // Create function from transpiled code
        // Code expects a 'vars' object in scope
        const tcFunc = new Function('vars', formula.javascript) as (vars: Record<string, number>) => number;

        customTCFunction = (rc: number, shoe: Card[], ptr: number, decksTotal: number) => {
          const dr = decksRemaining(shoe, ptr, decksTotal);
          const decksPlayed = decksTotal - dr;
          const vars: Record<string, number> = {
            running_count: rc,
            decks_played: decksPlayed,
            decks_remaining: dr,
            total_decks: decksTotal,
            cards_dealt: ptr,
            checkpoint_rc_78: checkpointRc78 ?? rc,
            checkpoint_rc_104: checkpointRc104 ?? rc,
            checkpoint_rc_156: checkpointRc156 ?? rc,
            checkpoint_rc_208: checkpointRc208 ?? rc,
          };

          // Add card tracker values explicitly (can't spread Proxy object)
          for (const trackerName of Object.keys(trackerNameToIndex)) {
            vars[trackerName] = trackerCounts[trackerNameToIndex[trackerName]];
          }

          return tcFunc(vars);
        };

        if (process && process.stdout && process.stdout.write) {
          process.stdout.write(`[INFO] Using transpiled TC JavaScript (fast path)\n`);
        }
      } catch (err) {
        console.error(`[ERROR] Failed to execute transpiled JavaScript: ${formula.javascript}`);
        console.error(err);
        process.exit(1);
      }
    } else if (formula.expression) {
      // Fall back to expression parser (slow path)
      try {
        const parser = new ExprParser();
        const compiled = parser.parse(formula.expression);

        customTCFunction = (rc: number, shoe: Card[], ptr: number, decksTotal: number) => {
          const dr = decksRemaining(shoe, ptr, decksTotal);
          const decksPlayed = decksTotal - dr;
          const vars: Record<string, number> = {
            running_count: rc,
            decks_played: decksPlayed,
            decks_remaining: dr,
            total_decks: decksTotal,
            cards_dealt: ptr,
            checkpoint_rc_78: checkpointRc78 ?? rc,
            checkpoint_rc_104: checkpointRc104 ?? rc,
            checkpoint_rc_156: checkpointRc156 ?? rc,
            checkpoint_rc_208: checkpointRc208 ?? rc,
          };

          // Add card tracker values explicitly (can't spread Proxy object)
          for (const trackerName of Object.keys(trackerNameToIndex)) {
            vars[trackerName] = trackerCounts[trackerNameToIndex[trackerName]];
          }

          return compiled.evaluate(vars);
        };

        if (process && process.stdout && process.stdout.write) {
          process.stdout.write(`[WARN] Using expression parser (slow path) - consider regenerating manifest with --force\n`);
        }
      } catch (err) {
        console.error(`[ERROR] Failed to compile TC expression: ${formula.expression}`);
        console.error(err);
        process.exit(1);
      }
    }
  }
}

if (counting.insurance_tc_formula) {
  const formula = counting.insurance_tc_formula;

  if (formula.type === 'expression') {
    if (formula.javascript) {
      try {
        const tcFunc = new Function('vars', formula.javascript) as (vars: Record<string, number>) => number;

        customInsuranceTCFunction = (rc: number, shoe: Card[], ptr: number, decksTotal: number) => {
          const dr = decksRemaining(shoe, ptr, decksTotal);
          const decksPlayed = decksTotal - dr;
          const vars: Record<string, number> = {
            running_count: rc,
            decks_played: decksPlayed,
            decks_remaining: dr,
            total_decks: decksTotal,
            cards_dealt: ptr,
            checkpoint_rc_78: checkpointRc78 ?? rc,
            checkpoint_rc_104: checkpointRc104 ?? rc,
            checkpoint_rc_156: checkpointRc156 ?? rc,
            checkpoint_rc_208: checkpointRc208 ?? rc,
          };

          for (const trackerName of Object.keys(trackerNameToIndex)) {
            vars[trackerName] = trackerCounts[trackerNameToIndex[trackerName]];
          }

          return tcFunc(vars);
        };
      } catch (err) {
        console.error(`[ERROR] Failed to execute insurance TC JavaScript: ${formula.javascript}`);
        console.error(err);
        process.exit(1);
      }
    } else if (formula.expression) {
      try {
        const parser = new ExprParser();
        const compiled = parser.parse(formula.expression);

        customInsuranceTCFunction = (rc: number, shoe: Card[], ptr: number, decksTotal: number) => {
          const dr = decksRemaining(shoe, ptr, decksTotal);
          const decksPlayed = decksTotal - dr;
          const vars: Record<string, number> = {
            running_count: rc,
            decks_played: decksPlayed,
            decks_remaining: dr,
            total_decks: decksTotal,
            cards_dealt: ptr,
            checkpoint_rc_78: checkpointRc78 ?? rc,
            checkpoint_rc_104: checkpointRc104 ?? rc,
            checkpoint_rc_156: checkpointRc156 ?? rc,
            checkpoint_rc_208: checkpointRc208 ?? rc,
          };

          for (const trackerName of Object.keys(trackerNameToIndex)) {
            vars[trackerName] = trackerCounts[trackerNameToIndex[trackerName]];
          }

          return compiled.evaluate(vars);
        };
      } catch (err) {
        console.error(`[ERROR] Failed to compile insurance TC expression: ${formula.expression}`);
        console.error(err);
        process.exit(1);
      }
    }
  }
}

// ---------- Authored Bet Policy State ----------
let authoredBetPolicyState = {
  progressionIndex: 0,        // for progression mode
  stateMachineCurrent: '',    // for state_machine mode  
  totalLoss: 0,              // for CLB/state_machine with loss tracking
  lastOutcome: 'neutral' as 'win' | 'loss' | 'push' | 'neutral'  // track last round result
};

// ---------- BVM (Betting VM) Instance ----------
let bettingVM: BettingVM | null = null;

// Betting telemetry
const betUnitsHistogram: Record<number, number> = {};
let totalBetUnits = 0;
let totalRoundsPlayed = 0;

// Kelly-specific telemetry
let betsAtCap = 0;
let betsAtMin = 0;
const modelEdgeByTC: Record<number, { totalEdge: number; count: number }> = {};
const realizedEVByTC: Record<number, { totalEV: number; count: number }> = {};
let isKellyMode = false;
let kellyFractionUsed = 0;

// Wonging (entry policy) state and telemetry
const entryPolicy: EntryPolicy | null = pol.entry_policy || null;
let wongingOtherPlayersOverride: number | null = null;
let wongingMaxObservedOverride: number | null = null;

if (wongingOtherPlayersArg !== undefined) {
  const parsed = Number(wongingOtherPlayersArg);
  if (!Number.isFinite(parsed) || parsed < 1 || parsed > 5) {
    fail('Invalid --wonging-other-players (must be 1-5).');
  }
  wongingOtherPlayersOverride = Math.floor(parsed);
} else {
  const envVal = envNumber('WONGING_OTHER_PLAYERS', 0);
  if (envVal) {
    if (envVal < 1 || envVal > 5) {
      fail('Invalid WONGING_OTHER_PLAYERS (must be 1-5).');
    }
    wongingOtherPlayersOverride = Math.floor(envVal);
  }
}

if (wongingMaxObservedArg !== undefined) {
  const parsed = Number(wongingMaxObservedArg);
  if (!Number.isFinite(parsed) || parsed < 1) {
    fail('Invalid --wonging-max-observed-rounds (must be >= 1).');
  }
  wongingMaxObservedOverride = Math.floor(parsed);
} else {
  const envVal = envNumber('WONGING_MAX_OBSERVED_ROUNDS', 0);
  if (envVal) {
    if (envVal < 1) {
      fail('Invalid WONGING_MAX_OBSERVED_ROUNDS (must be >= 1).');
    }
    wongingMaxObservedOverride = Math.floor(envVal);
  }
}

if ((wongingOtherPlayersOverride !== null || wongingMaxObservedOverride !== null) && !entryPolicy) {
  warnings.push('Wonging overrides provided but no entry_policy present; overrides ignored.');
}

// v8.1 (2026-07-30): persistent-table wonging. With total_players > 1 the
// manifest.v2 co-seats ARE the other players — they play real rounds from
// the real shoe whether the wong is seated (existing multi-seat round path,
// unchanged) or observing (simulateObserverRound: same seats, same deal
// order, primary's seat dealt nothing — as in a real casino). The legacy
// shadow machinery applies only to total_players=1 and is ignored here.
const persistentTableWonging = !!(entryPolicy && tableCfg.total_players > 1);
if (persistentTableWonging) {
  if (entryPolicy.when_out !== 'sit_out' && entryPolicy.when_out !== 'reshuffle') {
    fail('entry_policy with total_players > 1 supports only when_out = sit_out ' +
         `or reshuffle (got '${entryPolicy.when_out}').`);
  }
  if (entryPolicy.shadow) {
    warnings.push('entry_policy.shadow is ignored with total_players > 1: the ' +
                  'manifest.v2 co-seats are the observed players (persistent-table wonging).');
  }
  if (wongingOtherPlayersOverride !== null) {
    fail('--wonging-other-players is a shadow-mode override; with total_players > 1 ' +
         'the table population comes from environment.table.seat_profiles.');
  }
}
// The observed table: every manifest.v2 co-seat, in seat order. Built once;
// used by simulateObserverRound for every sit-out round.
const observerSeats: { seat: number; role: 'co_seat' }[] = persistentTableWonging
  ? (tableCfg.seat_profiles as any[])
      .filter((p: any) => p.role === 'co_seat')
      .map((p: any) => ({ seat: p.seat as number, role: 'co_seat' as const }))
      .sort((a, b) => a.seat - b.seat)
  : [];

if (entryPolicy && entryPolicy.recheck_each_round === false) {
  fail('entry_policy.recheck_each_round=false is not supported. Set recheck_each_round=true.');
}

if (entryPolicy && entryPolicy.when_out !== 'sit_out' && !persistentTableWonging &&
  (wongingOtherPlayersOverride !== null || wongingMaxObservedOverride !== null)) {
  // Heads-up only: the shadow-mode overrides have nowhere to apply when
  // when_out is not sit_out. At a multi-seat table the observed-rounds cap
  // is honored for every when_out (the cap check keys on
  // persistentTableWonging, not on when_out).
  warnings.push('Wonging overrides ignored because entry_policy.when_out is not sit_out.');
}

if (entryPolicy && entryPolicy.when_out === 'sit_out' && !persistentTableWonging) {
  if (!entryPolicy.shadow) {
    fail('entry_policy.shadow is required when when_out = sit_out.');
  }
  if (!entryPolicy.shadow.player_count || entryPolicy.shadow.player_count < 1 || entryPolicy.shadow.player_count > 5) {
    fail('entry_policy.shadow.player_count must be in range 1-5.');
  }
  if (entryPolicy.shadow.strategy !== 'basic_strategy') {
    fail('entry_policy.shadow.strategy must be basic_strategy.');
  }
  if (wongingOtherPlayersOverride !== null) {
    entryPolicy.shadow.player_count = wongingOtherPlayersOverride;
  }
  if (wongingMaxObservedOverride !== null) {
    entryPolicy.shadow.max_observed_rounds = wongingMaxObservedOverride;
  }
}
let wongingActive = false;  // true when player is at the table (in the game)
// Multi-seat when_out=reshuffle (2026-09-14, owner-approved): once the exit
// gate fires, the player refuses to re-enter until the NEXT natural shuffle —
// the co-seats keep the table going and the primary observes (counts every
// exposed card) while locked out. The observed count during the lockout is
// decision-irrelevant by construction: it resets at the shuffle before the
// enter gate is consulted again. Heads-up reshuffle is untouched (it never
// sets this flag; it still terminates the shoe early as before).
let wongingLockedOutUntilShuffle = false;

/**
 * Reset wongingActive at the start of each shoe based on the entry
 * policy's `initial_state`. Default 'out' (matches Hi-Lo and ace-ten
 * front-count idioms with rc_le 42 / rc_ge 43 semantics — the player
 * is out until the enter condition fires). 'in' is required for BBII-
 * style rules: the player is at the table from card 1 betting 1u,
 * and only LEAVES post-checkpoint if the exit condition fires.
 *
 * Called from every shoe-boundary site (mid-round-shuffle recovery,
 * cut-card reshuffle in playOneRound preflight, simulation init).
 */
function resetWongingActiveForNewShoe() {
  if (entryPolicy?.initial_state === 'in') {
    wongingActive = true;
  } else {
    wongingActive = false;
  }
  // Every shoe boundary lifts the multi-seat reshuffle lockout: the walk-away
  // player returns for the fresh shoe (his enter gate is then evaluated on
  // the reset count like any other round).
  wongingLockedOutUntilShuffle = false;
}
// Initialize for shoe #1 based on the loaded policy's initial_state.
// Subsequent shoes go through the per-shoe reset hook in draw() and
// the cut-card reshuffle path in playOneRound.
resetWongingActiveForNewShoe();
let wongingRoundsSatOut = 0;  // count of rounds where player sat out
let wongingRoundsPlayed = 0;  // count of rounds where player actually played
let wongingTotalRounds = 0;   // total rounds processed (played + sat out)

function countTag(card: Card): number {
  // Fast path: Use precomputed array for all cards
  // Array lookup is much faster than object property lookup
  // Handles Red Seven automatically (red vs black 7s have different indices)
  if (cardTagArray) {
    const idx = rankToTableIndex(card.r) * 4 + suitToIndex(card.s);
    return cardTagArray[idx];
  }

  // Slow path: Object lookup (fallback for old manifests)
  const rankTag = toCountTag(card.r);

  // Handle Red Seven special case: check for "7_red" in card_values
  if (card.r === '7' && counting.card_values['7_red'] !== undefined) {
    // Red 7s are Hearts (H) or Diamonds (D)
    const isRed = (card.s === 'H' || card.s === 'D');
    if (isRed) {
      return Number(counting.card_values['7_red'] ?? 0);
    } else {
      // Black 7s (Spades or Clubs)
      return Number(counting.card_values['7'] ?? 0);
    }
  }

  // All other cards use standard tag lookup
  return Number(counting.card_values[rankTag] ?? 0);
}
function decksRemaining(shoe: Card[], ptr: number, decks: number): number {
  const cardsLeft = shoe.length - ptr;
  const cardsDealt = shoe.length - cardsLeft;
  if (tcDivisorBasis === 'cards_dealt') {
    // Convert from dealt-space back to remaining-space before TC division.
    // This keeps the divisor as "decks remaining" and prevents inverted TC behavior.
    const dealtDecks = cardsDealt / 52;
    const roundedDealtDecks = quantizeDecksRemaining(dealtDecks, tcDivisorMode);
    const remainingFromDealt = Math.max(0, decks - roundedDealtDecks);
    return Math.max(0.0001, remainingFromDealt);
  }

  const remainingDecks = cardsLeft / 52;
  const roundedRemainingDecks = quantizeDecksRemaining(remainingDecks, tcDivisorMode);
  return Math.max(0.0001, roundedRemainingDecks);
}

function trueCount(rc: number, shoe: Card[], ptr: number, decksTotal: number): number {
  const dr = decksRemaining(shoe, ptr, decksTotal);
  return rc / (dr || 0.0001);
}

// ---------- v2 Card Tracker Updates (OPTIMIZED Bitmask-based) ----------
// Updates card tracker counters when a card is dealt (only called if hasCardTrackers === true)
// Uses pre-compiled bitmasks for ~12-25x faster updates than Map-based approach
function updateCardTrackers(card: Card): void {
  const rankIdx = RANK_TO_INDEX[card.r];
  if (rankIdx === undefined) return;

  let mask = rankTrackerMask[rankIdx];
  if (mask === 0) return;  // No trackers for this rank

  // Unrolled loop: Only increment counters that have their bit set
  // This is ~12-25x faster than Map lookups + array iteration
  for (let i = 0; mask; i++, mask >>= 1) {
    if (mask & 1) {
      trackerCounts[i]++;
    }
  }
}

// v2 custom TC function - deleted, logic moved to pre-compiled customTCFunction at initialization

// Wonging helper functions.
//
// The entry-policy schema allows four predicate forms in each of
// `enter` and `exit` blocks: tc_ge / rc_ge (count >= threshold) and
// tc_le / rc_le (count <= threshold). Schema's oneOf restricts each
// block to exactly one form; we evaluate whichever is set. Both
// directions exist on both blocks because rules vary:
//
//   Hi-Lo wonging:    enter tc_ge 1, exit tc_le 0
//   Ace-Ten Front:    enter rc_le 42, exit rc_ge 43 (count only RISES,
//                     so "low count" means "good shoe to play")
function shouldEnterTable(rc: number, tc: number): boolean {
  if (!entryPolicy) return false;
  return evaluateEntryGate(entryPolicy.enter, rc, tc);
}

/**
 * Shared evaluator for both `enter` and `exit` predicate dicts.
 * Schema's oneOf restricts each block to exactly one set field, so
 * we just walk the kinds in order and return the first match.
 *
 * Checkpoint kinds (`checkpoint_rc_<N>_le/_ge`) read the per-shoe
 * snapshots from the module-scope vars (checkpointRc78 etc.). The
 * snapshots are non-null only after their respective depths;
 * before that, the predicate returns false (the gate doesn't fire),
 * which is what gives BBII its "no decision before card 104" behavior.
 */
function evaluateEntryGate(
  pred: any,
  rc: number,
  tc: number,
): boolean {
  if (pred.tc_ge !== undefined) return tc >= pred.tc_ge;
  if (pred.rc_ge !== undefined) return rc >= pred.rc_ge;
  if (pred.tc_le !== undefined) return tc <= pred.tc_le;
  if (pred.rc_le !== undefined) return rc <= pred.rc_le;
  if (pred.checkpoint_rc_78_ge  !== undefined) return checkpointRc78  !== null && checkpointRc78  >= pred.checkpoint_rc_78_ge;
  if (pred.checkpoint_rc_78_le  !== undefined) return checkpointRc78  !== null && checkpointRc78  <= pred.checkpoint_rc_78_le;
  if (pred.checkpoint_rc_104_ge !== undefined) return checkpointRc104 !== null && checkpointRc104 >= pred.checkpoint_rc_104_ge;
  if (pred.checkpoint_rc_104_le !== undefined) return checkpointRc104 !== null && checkpointRc104 <= pred.checkpoint_rc_104_le;
  if (pred.checkpoint_rc_156_ge !== undefined) return checkpointRc156 !== null && checkpointRc156 >= pred.checkpoint_rc_156_ge;
  if (pred.checkpoint_rc_156_le !== undefined) return checkpointRc156 !== null && checkpointRc156 <= pred.checkpoint_rc_156_le;
  if (pred.checkpoint_rc_208_ge !== undefined) return checkpointRc208 !== null && checkpointRc208 >= pred.checkpoint_rc_208_ge;
  if (pred.checkpoint_rc_208_le !== undefined) return checkpointRc208 !== null && checkpointRc208 <= pred.checkpoint_rc_208_le;
  return false;
}

/**
 * Render an entry-policy enter/exit predicate dict (which carries
 * exactly one of tc_ge / tc_le / rc_ge / rc_le by schema's oneOf)
 * as a human-readable string for the result file's wonging
 * telemetry. Without this, the old hardcoded "TC >= …" / "RC <= …"
 * branches printed `undefined` for policies using the new rise-
 * triggered exit (rc_ge) or fall-triggered enter (rc_le) idioms
 * we added for ace-ten.
 */
function describeEntryPredicate(p: any): string {
  if (p.tc_ge !== undefined) return `TC >= ${p.tc_ge}`;
  if (p.rc_ge !== undefined) return `RC >= ${p.rc_ge}`;
  if (p.tc_le !== undefined) return `TC <= ${p.tc_le}`;
  if (p.rc_le !== undefined) return `RC <= ${p.rc_le}`;
  if (p.checkpoint_rc_78_ge  !== undefined) return `checkpoint_rc_78  >= ${p.checkpoint_rc_78_ge}`;
  if (p.checkpoint_rc_78_le  !== undefined) return `checkpoint_rc_78  <= ${p.checkpoint_rc_78_le}`;
  if (p.checkpoint_rc_104_ge !== undefined) return `checkpoint_rc_104 >= ${p.checkpoint_rc_104_ge}`;
  if (p.checkpoint_rc_104_le !== undefined) return `checkpoint_rc_104 <= ${p.checkpoint_rc_104_le}`;
  if (p.checkpoint_rc_156_ge !== undefined) return `checkpoint_rc_156 >= ${p.checkpoint_rc_156_ge}`;
  if (p.checkpoint_rc_156_le !== undefined) return `checkpoint_rc_156 <= ${p.checkpoint_rc_156_le}`;
  if (p.checkpoint_rc_208_ge !== undefined) return `checkpoint_rc_208 >= ${p.checkpoint_rc_208_ge}`;
  if (p.checkpoint_rc_208_le !== undefined) return `checkpoint_rc_208 <= ${p.checkpoint_rc_208_le}`;
  return '(unset)';
}

function shouldExitTable(rc: number, tc: number): boolean {
  if (!entryPolicy) return false;
  return evaluateEntryGate(entryPolicy.exit, rc, tc);
}

type ShadowHandNode = {
  cards: Card[];
  fromSplit: boolean;
  originalWasAA: boolean;
  splitDepth: number;
};

// A non-primary seat at the table, paired with the player hand-tree it accumulates
// during the round. The seat number is preserved to enable per-seat telemetry
// (Phase 1 Chunk 7) and per-seat policy/mistake routing (Phases 2/3). Each seat
// carries a hand-tree because splits resolve into multiple ShadowHandNode entries.
type NonPrimarySeat = {
  seat: number;
  role: 'co_seat';
  hands: ShadowHandNode[];
};
// Phase 2 note: per-seat play policy lookups go through seatPolicyIndices
// keyed by seat number; the NonPrimarySeat actor itself stays minimal.
// getSeatStrategyAction(hand, dealerUp, np.seat) handles the indirection. The
// Map declarations themselves live earlier in the file (near tableCfg) so they
// exist before the startup buildSeatPolicyIndices(tableCfg) call.
function buildSeatPolicyIndices(t: Table): void {
  seatPolicyIndices.clear();
  seatPolicyKeys.clear();
  for (const prof of t.seat_profiles) {
    if (prof.role !== 'co_seat') continue;
    if (!prof.play_policy || typeof prof.play_policy !== 'object') continue;
    seatPolicyIndices.set(prof.seat, buildNumericPolicyIndex(prof.play_policy));
    if (typeof prof.play_policy_key === 'string' && prof.play_policy_key) {
      seatPolicyKeys.set(prof.seat, prof.play_policy_key);
    }
  }
}

// Phase 3: index per-seat mistake models from the manifest's
// environment.table.seat_profiles. Validates shape at startup so any
// schema-but-not-content corruption surfaces before the first round.
// Co-seats without a mistake model are absent from the map; the decision
// wrapper checks .has(seat) and short-circuits on miss with no RNG cost.
function buildSeatMistakeModels(t: Table): void {
  seatMistakeModels.clear();
  for (const prof of t.seat_profiles as any[]) {
    if (prof.role !== 'co_seat') continue;
    const mm = prof.mistake_model;
    if (!mm) continue;
    const v = validateMistakeModelShape(mm);
    if (!v.ok) {
      throw new Error(
        `seat ${prof.seat} mistake_model failed validation: ${v.reason}`
      );
    }
    seatMistakeModels.set(prof.seat, mm as MistakeModel);
  }
}

function buildShadowInitialNodes(initialHands: Card[][]): ShadowHandNode[][] {
  return initialHands.map(cards => ([
    { cards, fromSplit: false, originalWasAA: isPair(cards) && cards[0].r === 'A', splitDepth: 0 }
  ]));
}

// Build the non-primary seat list from environment.table, in the canonical seat
// order (i.e. seat numbers 1..total_players, excluding player_seat). For Chunk 5
// the deal/play helpers below iterate this list in order; that is bit-identical
// to the legacy right-only first-base path when player_seat=1 (the only case
// permitted by the manifest validator until Chunk 6). Phase 2 will assign
// per-seat play policies; Phase 3 will assign per-seat mistake models.
function buildNonPrimarySeats(t: Table): { seat: number; role: 'co_seat' }[] {
  const out: { seat: number; role: 'co_seat' }[] = [];
  for (let s = 1; s <= t.total_players; s++) {
    if (s !== t.player_seat) {
      out.push({ seat: s, role: 'co_seat' });
    }
  }
  return out;
}

// Deal the primary hand and each non-primary seat's initial cards in canonical
// seat order. Cards are dealt to seats 1..total_players in seat order on the
// first pass, dealer upcard, seats 1..total_players on the second pass, dealer
// hole. For player_seat=1 the draw sequence matches the legacy right-only
// first-base path bit-for-bit. For player_seat>1, seats to the left of the
// primary receive their cards before the primary's second card, which is what
// changes the running count at the primary's decision time.
// Returns parallel arrays so the caller can correlate seat number to hand state.
function dealMainAndNonPrimaryInitialHandsInSeatOrder(
  table: Table,
  nonPrimarySeats: { seat: number; role: 'co_seat' }[],
): {
  playerHand: Card[];
  nonPrimary: NonPrimarySeat[];
  dealerUpcard: Card;
  dealerHoleCard: Card;
} {
  const playerHand: Card[] = [];
  const nonPrimary: NonPrimarySeat[] = nonPrimarySeats.map(s => ({
    seat: s.seat,
    role: 'co_seat' as const,
    hands: [{ cards: [], fromSplit: false, originalWasAA: false, splitDepth: 0 }],
  }));
  // Quick lookup so the seat-ordered loop can route each card to the right hand.
  const nonPrimaryBySeat: Map<number, NonPrimarySeat> = new Map();
  for (const np of nonPrimary) nonPrimaryBySeat.set(np.seat, np);

  // First pass: seat 1..total_players in order, one card each. Primary is at
  // table.player_seat; everyone else is a co_seat in nonPrimary.
  for (let seat = 1; seat <= table.total_players; seat++) {
    if (seat === table.player_seat) {
      playerHand.push(draw());
    } else {
      const np = nonPrimaryBySeat.get(seat)!;
      np.hands[0].cards.push(draw());
    }
  }
  const dealerUpcard = draw();
  // Second pass: same seat order, second card.
  for (let seat = 1; seat <= table.total_players; seat++) {
    if (seat === table.player_seat) {
      playerHand.push(draw());
    } else {
      const np = nonPrimaryBySeat.get(seat)!;
      np.hands[0].cards.push(draw());
      // Originally-was-AA detection happens after the second card lands.
      np.hands[0].originalWasAA = isPair(np.hands[0].cards) && np.hands[0].cards[0].r === 'A';
    }
  }
  const dealerHoleCard = drawHiddenCard();
  return { playerHand, nonPrimary, dealerUpcard, dealerHoleCard };
}

// Wonging path: deal a standalone non-primary table round (no primary at the table).
// Used when the primary is sitting out. Bit-identical to legacy
// dealShadowOnlyInitialHandsRoundRobin for the same input length.
function dealNonPrimaryOnlyInitialHandsInSeatOrder(nonPrimarySeats: { seat: number; role: 'co_seat' }[]): {
  nonPrimary: NonPrimarySeat[];
  dealerUpcard: Card;
  dealerHoleCard: Card;
} {
  const nonPrimary: NonPrimarySeat[] = nonPrimarySeats.map(s => ({
    seat: s.seat,
    role: 'co_seat' as const,
    hands: [{ cards: [draw()], fromSplit: false, originalWasAA: false, splitDepth: 0 }],
  }));
  const dealerUpcard = draw();
  for (const np of nonPrimary) {
    np.hands[0].cards.push(draw());
    np.hands[0].originalWasAA = isPair(np.hands[0].cards) && np.hands[0].cards[0].r === 'A';
  }
  const dealerHoleCard = drawHiddenCard();
  return { nonPrimary, dealerUpcard, dealerHoleCard };
}

// Phase 2: look up the action a non-primary seat takes for a given hand and
// dealer upcard, using the seat's embedded play_policy if present (built into
// seatPolicyIndices at startup). Falls back to getBasicStrategyAction (the
// global primary policy) when the seat has no embedded policy — that path
// preserves Phase 1 bit-identity for older v2 manifests that don't yet carry
// per-seat policies.
function getSeatStrategyAction(
  hand: Card[],
  dealerUp: Card,
  seatNumber: number,
): ActionName {
  const idx = seatPolicyIndices.get(seatNumber);
  if (!idx) {
    return getBasicStrategyAction(hand, dealerUp);
  }
  const bucket = 0;
  let raw: string | undefined;
  if (hand.length >= 3 && !isPair(hand)) {
    const compositionNumKey = encodeHandState(hand, dealerUp, bucket, true);
    raw = idx.get(compositionNumKey);
  }
  if (!raw) {
    const numKey = encodeHandState(hand, dealerUp, bucket, false);
    raw = idx.get(numKey);
  }
  if (!raw) {
    // Same fallback as getBasicStrategyAction — keeps the seat sensible even
    // if its policy is missing a state.
    const { total, soft } = handTotal(hand);
    if (hand.length === 2 && total >= 9 && total <= 11) return 'double';
    if (!soft && total >= 17) return 'stand';
    if (soft && total >= 19) return 'stand';
    return 'hit';
  }
  const act = raw.trim().toUpperCase().replace(/^D\s*[/\-]\s*S$/, 'DS');
  switch (act) {
    case 'H': return 'hit';
    case 'S': return 'stand';
    case 'D': return 'double';
    case 'DS': return 'double';
    case 'P': return 'split';
    case 'R': return 'surrender';
    case 'RH': return 'surrender';
    case 'SU': return 'surrender';
    default: return 'hit';
  }
}

// Play each non-primary seat's hand against the shared dealer upcard using
// the seat's embedded play_policy (Phase 2) or built-in basic strategy as
// fallback (Phase 1 / heads-up paths). Consumes additional cards from the
// shoe (hits, doubles, splits) which update the running count via draw().
// Does NOT draw the dealer's hole card, play the dealer, or model insurance
// for non-primary seats. Phase 3 will add per-seat mistake-model perturbation
// outside this lookup.
function playNonPrimaryHandsAgainstSharedDealer(nonPrimary: NonPrimarySeat[], dealerUp: Card): void {
  for (const np of nonPrimary) {
    const playerHands = np.hands;
    // Phase 3: each new hand at this seat (including post-split sub-hands)
    // increments the seat's hand_index_within_seat counter, and each
    // decision within that hand increments decision_index_in_hand. handIdx
    // for THIS hand is captured at the point the hand starts (before any
    // decision); subsequent splits push new hands which get a new handIdx
    // when they enter the loop.
    for (let idx = 0; idx < playerHands.length; idx++) {
      let node = playerHands[idx];
      let actedFirst = false;
      // Phase 3: decision-index counter for this hand. The insurance
      // wrapper (if it fired) used (handIdx=0, decisionIdx=0); play
      // decisions start at decisionIdx=1.
      const handIdx = nextMistakeHandIndex(np.seat);
      // Seed the per-hand decision counter so the first wrap call returns 1.
      mistakeDecisionIndexBySeatHand.set(`${np.seat}|${handIdx}`, 0);

      while (true) {
        const { total, soft } = handTotal(node.cards);

        if (!actedFirst) {
          const firstActionRaw = getSeatStrategyAction(node.cards, dealerUp, np.seat);
          // Phase 3: wrap with mistake perturbation. The wrapper bumps the
          // baseline + (if firing) the mistake histogram; we then bump the
          // realized actionsByClass with the perturbed action, preserving
          // Phase 2's actionsByClass semantics ("what was actually done").
          const decIdx = nextMistakeDecisionIndex(np.seat, handIdx);
          const firstAction = wrapMistakeDecision(
            np.seat,
            firstActionRaw,
            soft,
            isPair(node.cards),
            { canDouble: canDouble(node.cards, node.fromSplit), canSplit: isPair(node.cards), canSurrender: canSurrender(node.fromSplit) },
            handIdx,
            decIdx,
          );
          // Phase 2: classify and record this hand's first decision class for
          // per-seat actionsByClass telemetry. Each split sub-hand also gets a
          // first-decision class because the post-split node enters this loop
          // afresh (actedFirst resets per iteration of the outer for-idx loop).
          bumpSeatAction(np.seat, classifyFirstDecision(node.cards, firstAction, isPair(node.cards)));
          if (firstAction === 'surrender' && canSurrender(node.fromSplit)) {
            // Early surrender ends the hand; no further cards
            (node as any)._surrender = true;
            break;
          }
          actedFirst = true;
          // If the first decision resolved the hand (stand, or busted via
          // an unusual fallback), don't loop into a second decision. Most
          // commonly this falls through to the next iteration and the
          // action loop below.
        }

        // If split Aces and no RHSA, auto-stand after one draw
        if (node.originalWasAA && node.fromSplit && !rules.hit_split_aces) break;

        if (total >= 21) break;

        const actionRaw = getSeatStrategyAction(node.cards, dealerUp, np.seat);
        const decIdx = nextMistakeDecisionIndex(np.seat, handIdx);
        const action = wrapMistakeDecision(
          np.seat,
          actionRaw,
          soft,
          isPair(node.cards),
          { canDouble: canDouble(node.cards, node.fromSplit), canSplit: isPair(node.cards), canSurrender: canSurrender(node.fromSplit) },
          handIdx,
          decIdx,
        );
        if (action === 'split' && isPair(node.cards)) {
          const rank = node.cards[0].r;
          const isAA = rank === 'A';
          const canRSA = (isAA && node.fromSplit) ? !!rules.resplit_aces : true;
          const currentSplits = playerHands.length - 1;
          if (currentSplits < rules.max_splits && node.splitDepth < rules.max_splits && canRSA) {
            const newDepth = node.splitDepth + 1;
            const left: Card[] = [node.cards[0], draw()];
            const right: Card[] = [node.cards[1], draw()];
            playerHands[idx] = { cards: left, fromSplit: true, originalWasAA: isAA, splitDepth: newDepth };
            playerHands.push({ cards: right, fromSplit: true, originalWasAA: isAA, splitDepth: newDepth });
            node = playerHands[idx];
            continue;
          }
        }

        if (action === 'double' && canDouble(node.cards, node.fromSplit)) {
          hitCard(node.cards, shoe);
          break;
        }

        if (action === 'hit') {
          hitCard(node.cards, shoe);
          continue;
        }

        if (action === 'stand') {
          break;
        }

        // Fallback: stand on 17+, otherwise hit
        if (!soft && total >= 17) break;
        hitCard(node.cards, shoe);
      }
    }
  }
}

// v8.1: gated per-round card-accounting assertions for the observer path
// (SPEC gate G3). Zero cost when off (predicted branch on a startup const).
const enableObserverAccountingChecks = CLI_ARGV.includes('--enable-observer-accounting-checks');
// Primary-natural co-seat play-out (Option A, user-approved 2026-08-01;
// docs/design/multiseat_primary_natural_semantics_DECISION.md): when ON,
// a primary natural without a dealer natural no longer short-circuits the
// round — co-seats finish their hands and the dealer draws, as at a real
// table. Default OFF preserves bit-identity with every committed
// multi-seat campaign (Phase-1 semantics).
const enableFullCoseatPlayout = CLI_ARGV.includes('--full-coseat-playout');
// Round-net distribution capture (task #81, 2026-08-02): per-round
// main-bet net outcomes at 0.1u resolution, for the discrete-bet ROR
// Monte Carlo. Off by default; zero overhead when off.
const enableRoundNetHistogram = CLI_ARGV.includes('--emit-round-net-histogram');
const roundNetHistogram: Record<string, number> = {};

// Per-round net STREAM capture (Work Queue B5): the ordered sequence of per-round
// net outcomes, written to a separate binary sidecar file (not the JSON result,
// which would balloon at 100M+ rounds). Each round's net is stored as a
// little-endian Int16 at 0.5u resolution (net*2), exact for 3:2 / doubles /
// splits / surrender. A post-processor reads the stream to build a true
// hands-resolution ruin curve and to apply any daily win/loss limit in software
// (the limit only truncates days; it does not change the per-round increments).
// Off by default; zero overhead and bit-identical output when the flag is absent.
// Single-worker only (stream order is meaningful), enforced in index.ts.
const roundNetStreamPath = arg('--emit-round-net-stream');
const enableRoundNetStream = !!roundNetStreamPath;
let roundNetStreamFd = -1;
let roundNetStreamBuf: Int16Array | null = null;
let roundNetStreamBufFill = 0;
let roundNetStreamCount = 0;
const ROUND_NET_STREAM_BUF_ROUNDS = 1 << 20;  // 1,048,576 rounds per flush (2 MB)
function flushRoundNetStream(): void {
  if (roundNetStreamFd < 0 || !roundNetStreamBuf || roundNetStreamBufFill === 0) return;
  // Write only the filled prefix as raw bytes.
  const bytes = Buffer.from(roundNetStreamBuf.buffer, 0, roundNetStreamBufFill * 2);
  fs.writeSync(roundNetStreamFd, bytes);
  roundNetStreamBufFill = 0;
}
function recordRoundNetStream(roundNet: number): void {
  const scaled = Math.round(roundNet * 2);
  if (Math.abs(scaled - roundNet * 2) > 1e-6) {
    throw new Error(
      `[round-net-stream] outcome ${roundNet} is not on the 0.5u grid — this ` +
      `manifest's payouts are incompatible with --emit-round-net-stream.`);
  }
  if (scaled < -32768 || scaled > 32767) {
    throw new Error(`[round-net-stream] net ${roundNet} (scaled ${scaled}) exceeds Int16 range.`);
  }
  if (!roundNetStreamBuf) roundNetStreamBuf = new Int16Array(ROUND_NET_STREAM_BUF_ROUNDS);
  roundNetStreamBuf[roundNetStreamBufFill++] = scaled;
  roundNetStreamCount++;
  if (roundNetStreamBufFill >= ROUND_NET_STREAM_BUF_ROUNDS) flushRoundNetStream();
}
if (enableRoundNetStream) {
  roundNetStreamFd = fs.openSync(roundNetStreamPath!, 'w');
}

// Post-outcome EV capture (Work Queue B4): attributes each round's net and bet
// to the PREVIOUS round's outcome (win / loss / push), so a consumer can ask
// "what is the return on a round that follows a loss, vs one that follows a win."
// This isolates the faint shoe-composition correlation the progression pages
// describe (the deck state after a loss differs slightly from after a win) and,
// more broadly, lets the debunking pages SHOW that the prior round carries no
// predictive signal rather than merely asserting it. Off by default; zero
// overhead and bit-identical output when the flag is absent. The buckets hold
// only RECORDED rounds, and the first round of each worker (no predecessor) is
// counted under prev_outcome = "none".
const enablePostOutcomeEv = CLI_ARGV.includes('--emit-post-outcome-ev');
type PostOutcomeAgg = { rounds: number; sumNet: number; sumNetSq: number; sumBet: number };
function newPostOutcomeAgg(): PostOutcomeAgg { return { rounds: 0, sumNet: 0, sumNetSq: 0, sumBet: 0 }; }
const postOutcomeByPrev: Record<'win' | 'loss' | 'push' | 'none', PostOutcomeAgg> = {
  win: newPostOutcomeAgg(), loss: newPostOutcomeAgg(), push: newPostOutcomeAgg(), none: newPostOutcomeAgg(),
};
// The outcome of the immediately preceding recorded round (per worker); 'none'
// until the first recorded round closes.
let prevRoundOutcomeForPostEv: 'win' | 'loss' | 'push' | 'none' = 'none';
function recordPostOutcomeEv(roundNet: number, roundBetUnits: number): void {
  // Attribute THIS round's net and bet to the PREVIOUS round's outcome bucket.
  const agg = postOutcomeByPrev[prevRoundOutcomeForPostEv];
  agg.rounds += 1;
  agg.sumNet += roundNet;
  agg.sumNetSq += roundNet * roundNet;
  agg.sumBet += roundBetUnits;
  // This round becomes the predecessor for the next one.
  prevRoundOutcomeForPostEv = roundNet > 0 ? 'win' : (roundNet < 0 ? 'loss' : 'push');
}

// ---- v9.1 Exposure observer (SPEC section 4) ----
// Passive observer count (typically Hi-Lo) maintained on the same
// exposed-card stream the played count sees (incl. the hole card at
// reveal); feeds O(1) Exposure Index accumulators. Count-blind: zero
// effect on play, betting, or card flow.
const enableObserverTelemetry = CLI_ARGV.includes('--enable-observer-count-telemetry');
const observerSpec: any = (manifest as any).observer_count || null;
if (enableObserverTelemetry && !observerSpec) {
  console.error('[FATAL] --enable-observer-count-telemetry requires a manifest carrying observer_count (build with --observer_count <key>)');
  process.exit(1);
}
const observerActive = enableObserverTelemetry && !!observerSpec;
const obsStartingCount: number = observerActive ? Number(observerSpec.starting_count ?? 0) : 0;
let obsRC = obsStartingCount;
function obsTag(card: Card): number {
  return Number(observerSpec.card_values[toCountTag(card.r)] ?? 0);
}
const obsMinUnits: number = Number((manifest as any).betting?.table_limits?.min_units ?? 1);
const obsCutCards: number = Math.max(1, Math.floor(
  rules.decks * 52 * (penetration_pct > 1 ? penetration_pct / 100 : penetration_pct)));
const expObs = {
  n: 0, sum_bet: 0, sum_bet2: 0, sum_tc: 0, sum_tc2: 0, sum_bet_tc: 0,
  depth_bins: [{ n: 0, sum_bet: 0 }, { n: 0, sum_bet: 0 }, { n: 0, sum_bet: 0 }],
  insured_rounds: 0, insured_rounds_bet_ge_2min: 0,
  rounds_observer_rc_neq_played_rc: 0,
};
function bumpRoundNetHistogram(roundNet: number): void {
  const scaled = roundNet * 10;
  const key = Math.round(scaled);
  // Grid guard (Codex P2, 2026-08-02): a payout off the 0.1u grid
  // (e.g. 4:3 blackjack — manifest.v2 allows arbitrary payout
  // numbers) must never be silently rounded into the histogram; the
  // MC consumer depends on exact increments. Hard-fail loudly.
  if (Math.abs(scaled - key) > 1e-6) {
    throw new Error(
      `[round-net-histogram] outcome ${roundNet} is not on the 0.1u ` +
      `grid — this manifest's payouts are incompatible with ` +
      `--emit-round-net-histogram; remove the flag or use a finer ` +
      `capture.`);
  }
  const k = String(key);
  roundNetHistogram[k] = (roundNetHistogram[k] || 0) + 1;
}
if (enableFullCoseatPlayout) {
  console.error('[full-coseat-playout] primary-natural rounds play out co-seats and dealer ENABLED');
}
// Loud activation line so gate receipts can PROVE the assertions ran —
// the original G3 was vacuous because index.js never forwarded the flag
// (Codex P1, 2026-07-31).
if (enableObserverAccountingChecks) {
  console.error('[observer-accounting] per-round card-accounting assertions ENABLED');
}
let observerRoundsSimulated = 0;
// Entry-policy rounds that exited via when_out='reshuffle' WITHOUT
// dealing a card. Dealt rounds = total − these exits; counting exits
// directly (rather than summing played+observer+shadow) also covers
// forced-state runs where a round deals cards but is rejected and so
// never reaches actualRoundsPlayed (Codex P2 ×2, 2026-07-31).
let wongingReshuffleExits = 0;
// Multi-seat walk-away events (when_out='reshuffle' at total_players>1,
// 2026-09-14): exit-gate firings that locked the primary out until the
// next natural shuffle. Unlike reshuffle_exits these rounds ALL deal
// (the observed table keeps playing), so they never enter the
// rounds_dealt subtraction.
let wongingWalkawayLockouts = 0;
// Cap-termination attempts (dealt nothing; counted by the forced-state
// outer loop before playOneRound detects the cap).
let wongingCapExitAttempts = 0;

// v8.1 persistent-table wonging: one observed round at the REAL table.
// The manifest.v2 co-seats play a normal round from the real shoe in real
// casino deal order; the wong's seat receives no cards (absent players are
// simply skipped by the deal). Every card an observer would see updates the
// count via draw()/revealCard — including the dealer's hole card, which is
// exposed at round end exactly as the engine's played-round path exposes it
// (revealDealerHoleCard before settlement). NOTE: the LEGACY shadow path
// never counts the revealed hole card — a documented inaccuracy of that
// path, preserved there for bit-identity, corrected here.
// Co-seat insurance is a hard decline throughout the series (v4 audit) and
// consumes no cards, so it has no observer-visible effect and is skipped.
function simulateObserverRound(observerSeats: { seat: number; role: 'co_seat' }[]): void {
  const shoePtrBefore = shoePtr;
  const {
    nonPrimary,
    dealerUpcard: dealerUp,
    dealerHoleCard,
  } = dealNonPrimaryOnlyInitialHandsInSeatOrder(observerSeats);
  const dealer: Card[] = [dealerUp, dealerHoleCard];

  // Insurance offers happen whenever the Ace shows, before the peek —
  // mirror the played-round path (Phase 3) so continuously-active
  // co-seat insurance telemetry covers sit-out rounds too (Codex P2,
  // 2026-07-31). Telemetry-only: no cards, no P&L.
  if (dealerUp.r === 'A') {
    processCoSeatInsuranceOffers(nonPrimary);
  }

  let dealerNatural = false;
  if (rules.dealer_peek_mode === 'A_or_T') {
    if (dealerUp.r === 'A' || isTenValued(dealerUp.r)) {
      dealerNatural = isBlackjack(dealer);
    }
  } else if (rules.dealer_peek_mode === 'A_only') {
    if (dealerUp.r === 'A') {
      dealerNatural = isBlackjack(dealer);
    }
  }

  if (!dealerNatural) {
    playNonPrimaryHandsAgainstSharedDealer(nonPrimary, dealerUp);
  }
  // Hole card is exposed at round end in both cases (natural reveal, or the
  // dealer playing out face-up) — the observer counts it.
  revealDealerHole(dealerHoleCard);
  if (!dealerNatural) {
    dealerPlays(dealer, shoe);
  }

  // Per-seat telemetry: seats played a real round; the primary played none.
  bumpSeatTelemetryForRound(0, 0, nonPrimary);
  observerRoundsSimulated++;
  // Observer rounds are table rounds for the mistake-RNG keying tuple:
  // without this, every consecutive observed round AND the next played
  // round would share (round_index, 0, 0) and draw identical insurance
  // mistakes (Codex P2 follow-through, 2026-07-31). No-op numerically
  // unless a co-seat carries a mistake_model in a wonging run — a
  // combination with no published results.
  mistakeRoundIndex++;

  if (enableObserverAccountingChecks) {
    let seatCards = 0;
    for (const np of nonPrimary) {
      for (const h of np.hands) seatCards += h.cards.length;
    }
    const consumed = shoePtr - shoePtrBefore;
    const expected = seatCards + dealer.length;
    if (consumed !== expected) {
      fail(`[observer-accounting] round ${observerRoundsSimulated}: shoe consumed ` +
           `${consumed} cards but seats+dealer hold ${expected} ` +
           `(${seatCards} seat + ${dealer.length} dealer).`);
    }
  }
}

function simulateShadowRound(shadowCfg: WongingShadowCfg): void {
  // Simulate a full standalone round of other players at the table while we sit out wonging.
  // Draws non-primary hands and dealer cards in real table order:
  // first card to each non-primary seat, dealer upcard, second card to each non-primary seat,
  // then the dealer hole card hidden from the count.
  // Wonging contexts always have total_players=1 from environment.table (validated at startup)
  // so we synthesize a non-primary seat list of length shadowCfg.player_count using sequential
  // logical seat numbers; this preserves the bit-identical draw sequence vs. the legacy path.
  const wongingNonPrimarySeats: { seat: number; role: 'co_seat' }[] = [];
  for (let i = 0; i < shadowCfg.player_count; i++) {
    wongingNonPrimarySeats.push({ seat: i + 1, role: 'co_seat' });
  }
  const {
    nonPrimary,
    dealerUpcard: dealerUp,
    dealerHoleCard,
  } = dealNonPrimaryOnlyInitialHandsInSeatOrder(wongingNonPrimarySeats);
  const dealer: Card[] = [dealerUp, dealerHoleCard];

  // Check for dealer natural using peek rules
  let dealerNatural = false;
  if (rules.dealer_peek_mode === 'A_or_T') {
    if (dealerUp.r === 'A' || isTenValued(dealerUp.r)) {
      dealerNatural = isBlackjack(dealer);
    }
  } else if (rules.dealer_peek_mode === 'A_only') {
    if (dealerUp.r === 'A') {
      dealerNatural = isBlackjack(dealer);
    }
  }

  // If dealer has a natural, no player actions occur
  if (dealerNatural) {
    return;
  }

  playNonPrimaryHandsAgainstSharedDealer(nonPrimary, dealerUp);

  // Dealer completes hand
  dealerPlays(dealer, shoe);
}

function roundAwayFromZero(value: number): number {
  // REVERTED to standard rounding for Test 5 (Test 2 already running with floor())
  return value >= 0 ? Math.floor(value + 0.5) : Math.ceil(value - 0.5);
}

function roundTcBucketValue(value: number): number {
  if (tcBucketRoundingMode === 'nearest') {
    return Math.round(value);
  }
  if (tcBucketRoundingMode === 'floor') {
    return Math.floor(value);
  }
  return roundAwayFromZero(value);
}

function calculateBucket(rc: number, shoe: Card[], ptr: number, decks: number, bucketing: Bucketing): number {
  const name = bucketing.name;
  let raw = name === 'TC'
    ? roundTcBucketValue(customTCFunction ? customTCFunction(rc, shoe, ptr, decks) : trueCount(rc, shoe, ptr, decks))
    : rc;

  // Apply depth adjustment to RC binning if present (align with betting decision variable)
  // This ensures EV bins use the same adjusted RC that betting tier matching uses
  // Only affects systems with depth_adjustment (e.g., TKO warmline)
  if (name === 'RC' && bettingVM) {
    const depthAdj = bettingVM.getDepthAdjustment();
    if (depthAdj) {
      const decksPlayed = ptr / 52;
      const adjustment = depthAdj.base + (depthAdj.multiplier * decksPlayed);
      raw = Math.round(raw - adjustment);  // Round to integer for bucket indexing
    }
  }

  // clamp to declared range
  const bmin = bucketing.range.min;
  const bmax = bucketing.range.max;
  return Math.max(bmin, Math.min(bmax, raw));
}

function currentBucket(): number {
  return calculateBucket(RC, shoe, shoePtr, rules.decks, bucketing);
}

function currentInsuranceBucket(): number {
  if (!counting.insurance_tc_formula || !customInsuranceTCFunction) {
    return currentBucket();
  }
  const raw = customInsuranceTCFunction(RC, shoe, shoePtr, rules.decks);
  const rounded = roundTcBucketValue(raw);
  const bmin = bucketing.range.min;
  const bmax = bucketing.range.max;
  return Math.max(bmin, Math.min(bmax, rounded));
}

function forcedStateMatches(startRC: number, startTC: number, startRCPerDeck: number, startBucket: number, decksRemainingAtStart: number): boolean {
  if (!forcedStateEnabled) return true;
  let countValue: number;
  switch (forcedStateCountName) {
    case 'RC':
      countValue = Math.round(startRC);
      break;
    case 'TC':
      countValue = roundTcBucketValue(startTC);
      break;
    case 'RC_per_deck':
      countValue = roundAwayFromZero(startRCPerDeck);
      break;
    case 'bucket':
    default:
      countValue = startBucket;
      break;
  }
  if (forcedStateCountMin === undefined || forcedStateCountMax === undefined) return false;
  if (countValue < forcedStateCountMin || countValue > forcedStateCountMax) return false;
  if (decksRemainingAtStart < forcedStateDecksRemainingMin || decksRemainingAtStart > forcedStateDecksRemainingMax) return false;
  return true;
}

// ---------- Betting ----------

// Check if bet_policy is authored format (has version field) vs count-based format
function isAuthoredBetPolicy(policy: any): policy is AuthoredBetPolicy {
  return policy && typeof policy === 'object' && policy.version === 'v1';
}

function unitsFromCountBasedBetPolicy(bucketVal: number): number | null {
  if (!pol.bet_policy || isAuthoredBetPolicy(pol.bet_policy)) return null;

  // bet_policy keys like "-1000000..-1": units
  let chosen: number | null = null;
  let chosenRange: { lo: number; hi: number } | null = null;
  for (const k of Object.keys(pol.bet_policy)) {
    const [loStr, hiStr] = k.split('..');
    const lo = parseInt(loStr, 10);
    const hi = parseInt(hiStr, 10);
    if (bucketVal >= lo && bucketVal <= hi) {
      chosen = pol.bet_policy[k];
      chosenRange = { lo, hi };
      break;
    }
  }
  if (chosen === null) {
    throw new Error(`Count-based bet policy unmatched for bucket ${bucketVal}`);
  }
  latestBetTrace = {
    policy: 'count_spread',
    units: chosen,
    unmatched: false,
    dimension: bucketing.name === 'TC' ? 'TC' : 'RC',
    value: bucketVal,
    bucketLabel: chosenRange ? `[${chosenRange.lo}, ${chosenRange.hi}]` : 'unknown',
    rulePath: chosenRange ? `match:${rangeDescriptor(chosenRange.lo, chosenRange.hi)}→${chosen}u` : 'unknown',
  };
  return chosen;
}

function initializeAuthoredBetPolicyState(policy: AuthoredBetPolicy) {
  if (policy.mode === 'progression') {
    authoredBetPolicyState.progressionIndex = 0;
  } else if (policy.mode === 'state_machine' && policy.rules) {
    authoredBetPolicyState.stateMachineCurrent = policy.rules.initial_state;
    if (policy.rules.track_total_loss) {
      authoredBetPolicyState.totalLoss = 0;
    }
  }
}

function unitsFromAuthoredBetPolicy(): number {
  if (!pol.bet_policy || !isAuthoredBetPolicy(pol.bet_policy)) {
    return bettingCfg.table_min_units;
  }

  const policy = pol.bet_policy;
  let units = bettingCfg.table_min_units;

  if (policy.mode === 'flat') {
    units = policy.base_units || 1;
    
  } else if (policy.mode === 'progression' && policy.steps_units) {
    const stepIndex = Math.max(0, Math.min(authoredBetPolicyState.progressionIndex, policy.steps_units.length - 1));
    units = policy.steps_units[stepIndex];
    
  } else if (policy.mode === 'state_machine' && policy.rules) {
    const currentState = policy.rules.states[authoredBetPolicyState.stateMachineCurrent];
    if (currentState) {
      if (currentState.units) {
        units = currentState.units;
      } else if (currentState.bet_multiplier) {
        // Handle special calculations like CLB
        if (typeof currentState.bet_multiplier === 'string') {
          const calcKey = currentState.bet_multiplier;
          if (policy.rules.special_calculations && policy.rules.special_calculations[calcKey]) {
            const formula = policy.rules.special_calculations[calcKey].formula;
            if (formula === 'total_loss * 0.40 / betting_unit_size') {
              // CLB calculation: 40% of total loss as units
              units = Math.max(1, Math.floor(authoredBetPolicyState.totalLoss * 0.40));
            } else {
              // Default to base unit if we don't understand the formula
              units = 1;
            }
          } else {
            units = 1;
          }
        } else {
          units = Math.floor(currentState.bet_multiplier);
        }
      }
    }
  }

  // Enforce table limits
  const limits = policy.table_limits;
  const finalUnits = Math.max(limits.min_units, Math.min(limits.max_units, units));

  latestBetTrace = {
    policy: `authored_${policy.mode}`,
    units: finalUnits,
    unmatched: false,
    dimension: bucketing.name === 'TC' ? 'TC' : 'RC',
    value: 0,
    bucketLabel: policy.mode,
    rulePath: `authored:${policy.mode}`,
  };

  return finalUnits;
}

// Kelly telemetry tracking
function trackKellyTelemetry(units: number, countValue: number) {
  // Track bets at cap/min
  if (units === bettingCfg.table_max_units) {
    betsAtCap++;
  }
  if (units === bettingCfg.table_min_units) {
    betsAtMin++;
  }
  
  // Track model edge by count bucket (works for both TC and RC)
  const countBucket = Math.floor(countValue);
  if (!modelEdgeByTC[countBucket]) {
    modelEdgeByTC[countBucket] = { totalEdge: 0, count: 0 };
  }
  
  // Calculate model edge for this count value (for telemetry)
  let modelEdge = 0;
  if (bettingVM) {
    const bucketSpread = (bettingVM as any).bvm?.bucket_spread;
    if (bucketSpread?.kelly_params) {
      const kellyParams = bucketSpread.kelly_params;
      if (kellyParams.edge_table) {
        modelEdge = getEdgeFromTable(countValue, kellyParams.edge_table);
      } else {
        const edgeSlope =
          typeof kellyParams.edge_per_tc === 'number'
            ? kellyParams.edge_per_tc
            : typeof kellyParams.edge_slope === 'number'
              ? kellyParams.edge_slope
              : 0.005;
        const edgeCap = kellyParams.edge_cap || 0.025;
        modelEdge = Math.min(Math.max(0, countValue * edgeSlope), edgeCap);
      }
    }
  }
  
  modelEdgeByTC[countBucket].totalEdge += modelEdge;
  modelEdgeByTC[countBucket].count++;
}

function trackRealizedEV(countValue: number, evUnits: number) {
  // Track realized EV by count bucket (works for both TC and RC)
  const countBucket = Math.floor(countValue);
  if (!realizedEVByTC[countBucket]) {
    realizedEVByTC[countBucket] = { totalEV: 0, count: 0 };
  }
  realizedEVByTC[countBucket].totalEV += evUnits;
  realizedEVByTC[countBucket].count++;
}

function getEdgeFromTable(countValue: number, edgeTable: Record<string, number>): number {
  // Replicate the logic from betting_vm.ts
  const countIdx = countValue >= 0 ? Math.floor(countValue) : Math.ceil(countValue);
  const countKey = countIdx.toString();
  
  if (edgeTable.hasOwnProperty(countKey)) {
    return edgeTable[countKey];
  }
  
  const keys = Object.keys(edgeTable).map(k => parseInt(k)).sort((a, b) => a - b);
  
  if (keys.length === 0) {
    return 0;
  }
  
  if (countIdx <= keys[0]) {
    return edgeTable[keys[0].toString()];
  }
  if (countIdx >= keys[keys.length - 1]) {
    return edgeTable[keys[keys.length - 1].toString()];
  }
  
  for (let i = keys.length - 1; i >= 0; i--) {
    if (keys[i] <= countIdx) {
      return edgeTable[keys[i].toString()];
    }
  }
  
  return edgeTable[keys[0].toString()];
}

// Main betting function - handles both count-based and authored policies
function unitsFromBetPolicy(bucketVal: number): number | null {
  latestBetTrace = null;
  // First try BVM if available
  if (bettingVM) {
    const bankrollUnits = bankrollEnabled ? Math.max(0, getCurrentBalance()) : 10000;
    const decksPlayed = shoePtr / 52;
    const liveTrueCount = customTCFunction ? customTCFunction(RC, shoe, shoePtr, rules.decks) : trueCount(RC, shoe, shoePtr, rules.decks);
    const liveDecksRemaining = decksRemaining(shoe, shoePtr, rules.decks);
    const unitSize = bettingCfg.unit_size || 1;
    const context: any = {
      count: counting.uses_true_count ? liveTrueCount : RC,
      true_count: liveTrueCount,
      running_count: RC,
      cards_dealt: shoePtr,
      decks_played: decksPlayed,
      decks_remaining: liveDecksRemaining,
      total_decks: rules.decks,
      bankroll: bankrollUnits,
      unit_size: unitSize,
      betting_unit_size: unitSize,
      table_min_units: bettingCfg.table_min_units,
      table_max_units: bettingCfg.table_max_units,
      bucket_count: bucketVal,
    };
    // Plumb the per-shoe checkpoint snapshots into the bet-decision
    // context so checkpoint_rc_<N>_{le,ge} predicates can fire. The
    // snapshots are non-null only after their respective depths;
    // assigning undefined for nulls makes the BVM evaluator's
    // `typeof ... === 'number'` guard return false pre-checkpoint
    // (the tier doesn't match). Same vars are also fed into
    // tc_formula via customTCFunction at lines ~1611+.
    if (checkpointRc78 !== null)  context.checkpoint_rc_78  = checkpointRc78;
    if (checkpointRc104 !== null) context.checkpoint_rc_104 = checkpointRc104;
    if (checkpointRc156 !== null) context.checkpoint_rc_156 = checkpointRc156;
    if (checkpointRc208 !== null) context.checkpoint_rc_208 = checkpointRc208;
    const units = bettingVM.getNextBetUnits(context);
    latestBetTrace = bettingVM.getLastTrace();
    if (latestBetTrace?.unmatched) {
      throw new Error(`BVM bet policy unmatched for bucket ${bucketVal}`);
    }

    // Track Kelly telemetry if this is a Kelly policy
    if (isKellyMode && bettingVM) {
      // Use the same count value that Kelly calculation uses (respects input_var)
      const inputVar = bettingVM.getKellyInputVar();
      const countValue = inputVar && context[inputVar as keyof typeof context] !== undefined 
        ? context[inputVar as keyof typeof context] as number 
        : 0;
      trackKellyTelemetry(units, countValue);
    }
    
    return units;
  }

  // Fallback to legacy behavior for compatibility
  if (!pol.bet_policy) return null;
  
  if (isAuthoredBetPolicy(pol.bet_policy)) {
    return unitsFromAuthoredBetPolicy();
  } else {
    return unitsFromCountBasedBetPolicy(bucketVal);
  }
}

// Update bet policy state after a round completes
function updateAuthoredBetPolicyState(outcome: 'win' | 'loss' | 'push', roundBetUnits: number, roundNetUnits?: number) {
  // First try BVM if available
  if (bettingVM) {
    // Pass the bet-policy roundNet (insurance excluded; insurance is settled
    // separately) so formulas like the exact-net paroli can press by it.
    bettingVM.processOutcome(outcome, roundBetUnits, roundNetUnits);
    return;
  }

  // Fallback to legacy behavior
  if (!pol.bet_policy || !isAuthoredBetPolicy(pol.bet_policy)) return;
  
  const policy = pol.bet_policy;
  authoredBetPolicyState.lastOutcome = outcome;
  
  if (policy.mode === 'progression' && policy.steps_units) {
    if (outcome === 'push') {
      // Handle push according to policy
      if (policy.on_push === 'no_advance') {
        // Stay at current step - do nothing
      } else if (policy.on_push === 'reset') {
        authoredBetPolicyState.progressionIndex = 0;
      }
      // 'no_change' means treat like neither win nor loss
    } else if (outcome === 'win' && policy.advance_on === 'win') {
      authoredBetPolicyState.progressionIndex++;
      if (authoredBetPolicyState.progressionIndex >= policy.steps_units.length) {
        if (policy.reset_on_series_complete) {
          authoredBetPolicyState.progressionIndex = 0;
        } else {
          authoredBetPolicyState.progressionIndex = policy.steps_units.length - 1;
        }
      }
    } else if (outcome === 'loss' && policy.advance_on === 'loss') {
      authoredBetPolicyState.progressionIndex++;
      if (authoredBetPolicyState.progressionIndex >= policy.steps_units.length) {
        if (policy.reset_on_series_complete) {
          authoredBetPolicyState.progressionIndex = 0;
        } else {
          authoredBetPolicyState.progressionIndex = policy.steps_units.length - 1;
        }
      }
    } else if (outcome === 'loss' && policy.reset_on_loss) {
      authoredBetPolicyState.progressionIndex = 0;
    }
    
  } else if (policy.mode === 'state_machine' && policy.rules) {
    const currentState = policy.rules.states[authoredBetPolicyState.stateMachineCurrent];
    if (currentState) {
      // Update total loss tracking
      if (policy.rules.track_total_loss && outcome === 'loss') {
        authoredBetPolicyState.totalLoss += roundBetUnits;
      } else if (policy.rules.reset_loss_on_win && outcome === 'win') {
        authoredBetPolicyState.totalLoss = 0;
      }
      
      // Transition to next state
      if (outcome === 'win' && currentState.on_win) {
        authoredBetPolicyState.stateMachineCurrent = currentState.on_win;
      } else if (outcome === 'loss' && currentState.on_loss) {
        authoredBetPolicyState.stateMachineCurrent = currentState.on_loss;
      }
      // Push handling would be done at policy level, but most state machines treat it as no change
    }
  }
}

// ---------- Policy Lookup ----------
function upNorm(u: string): string {
  return (u === '10' || u === 'J' || u === 'Q' || u === 'K' || u === 'T') ? 'T' : u;
}
function isPair(hand: Card[]): boolean {
  return hand.length === 2 && hand[0].r === hand[1].r;
}
function normalizeRank(rank: string): string {
  // Normalize J/Q/K to T, keep others as-is
  return (rank === 'J' || rank === 'Q' || rank === 'K') ? 'T' : rank;
}

const NORMALIZED_RANK_ORDER = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T'] as const;
const NORMALIZED_DEALER_UPS = NORMALIZED_RANK_ORDER;

// PreSim: Convert rank to table index (0-12 for A,2,3,4,5,6,7,8,9,T,J,Q,K)
function rankToTableIndex(rank: string): number {
  switch (rank) {
    case 'A': return 0;
    case '2': return 1;
    case '3': return 2;
    case '4': return 3;
    case '5': return 4;
    case '6': return 5;
    case '7': return 6;
    case '8': return 7;
    case '9': return 8;
    case 'T': return 9;
    case 'J': return 10;
    case 'Q': return 11;
    case 'K': return 12;
    default: return 9; // Fallback to T
  }
}

// PreSim: Convert suit to index (0-3 for S,H,D,C)
function suitToIndex(suit: string): number {
  switch (suit) {
    case 'S': return 0; // Spades
    case 'H': return 1; // Hearts
    case 'D': return 2; // Diamonds
    case 'C': return 3; // Clubs
    default: return 0;  // Fallback to Spades
  }
}

// ---------- Numeric Policy Encoding (Performance Optimization) ----------
// Encodes policy lookups as integers to eliminate string concatenation overhead
// Encoding: [flags:3][bucket:8][dealer:4][value:5][type:2] = 22 bits total
// type: 0=hard, 1=soft, 2=pair
// value: hand total (2-21) or pair rank (0-9)
// dealer: normalized dealer upcard (0-9 for A,2,3,4,5,6,7,8,9,T)
// bucket: count bucket (-128 to +127)
// flags: bit 0=composition-dependent lookup

function rankToNumber(rank: string): number {
  // Maps normalized ranks to 0-9: A=0, 2=1, 3=2, ..., 9=8, T=9
  switch (rank) {
    case 'A': return 0;
    case '2': return 1;
    case '3': return 2;
    case '4': return 3;
    case '5': return 4;
    case '6': return 5;
    case '7': return 6;
    case '8': return 7;
    case '9': return 8;
    case 'T': return 9;
    default: return 9; // Fallback to T
  }
}

function numberToRank(num: number): string {
  const ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T'];
  return ranks[num] || 'T';
}

function encodeHandStateFromParts(
  handType: 'H' | 'S' | 'P',
  handValue: number | string,
  dealerUp: string,
  bucket: number,
  compositionDependent: boolean = false
): number {
  const flags = compositionDependent ? 1 : 0;
  const dealerNum = rankToNumber(upNorm(dealerUp));

  if (handType === 'P') {
    const rankNum = rankToNumber(normalizeRank(String(handValue)));
    return (flags << 19) | ((bucket & 0xFF) << 11) | (dealerNum << 7) | (rankNum << 2) | 2;
  }

  const total = typeof handValue === 'number' ? handValue : parseInt(String(handValue), 10);
  const type = handType === 'S' ? 1 : 0;
  return (flags << 19) | ((bucket & 0xFF) << 11) | (dealerNum << 7) | (total << 2) | type;
}

function encodeHandState(hand: Card[], dealerUp: Card, bucket: number, compositionDependent: boolean = false): number {
  if (isPair(hand)) {
    return encodeHandStateFromParts('P', normalizeRank(hand[0].r), dealerUp.r, bucket, compositionDependent);
  }

  const { total, soft } = handTotal(hand);
  return encodeHandStateFromParts(soft ? 'S' : 'H', total, dealerUp.r, bucket, compositionDependent);
}

function buildRankPresenceMaskFromRanks(ranks: string[]): number {
  let mask = 0;
  for (const rank of ranks) {
    mask |= (1 << rankToNumber(normalizeRank(rank)));
  }
  return mask;
}

function buildRankPresenceMask(hand: Card[]): number {
  let mask = 0;
  for (const card of hand) {
    mask |= (1 << rankToNumber(normalizeRank(card.r)));
  }
  return mask;
}

function buildRankCountsFromRanks(ranks: string[]): number[] {
  const counts = new Array<number>(NORMALIZED_RANK_ORDER.length).fill(0);
  for (const rank of ranks) {
    counts[rankToNumber(normalizeRank(rank))]++;
  }
  return counts;
}

function buildRankCountsFromHand(hand: Card[]): number[] {
  const counts = new Array<number>(NORMALIZED_RANK_ORDER.length).fill(0);
  for (const card of hand) {
    counts[rankToNumber(normalizeRank(card.r))]++;
  }
  return counts;
}

function rankCountsEqual(left: number[], right: number[]): boolean {
  if (left.length !== right.length) return false;
  for (let i = 0; i < left.length; i++) {
    if (left[i] !== right[i]) return false;
  }
  return true;
}

function buildRankCountsLookupKey(rankCounts: number[]): string {
  return rankCounts.join(',');
}

function buildExactCompositionLookupKey(rankCounts: number[], dealerUp: string, bucket: number): string {
  return `${bucket}|${upNorm(dealerUp)}|${buildRankCountsLookupKey(rankCounts)}`;
}

function expandRanksFromCounts(rankCounts: number[]): string[] {
  const ranks: string[] = [];
  for (let i = 0; i < rankCounts.length; i++) {
    for (let count = 0; count < rankCounts[i]; count++) {
      ranks.push(numberToRank(i));
    }
  }
  return ranks;
}

function resolveDeviationBucketBounds(
  when: any,
  range: { min: number; max: number }
): { min: number; max: number } | null {
  const lowerBounds = [when?.rc_ge, when?.tc_ge].filter((value: unknown) => value !== undefined) as number[];
  const upperBounds = [when?.rc_le, when?.tc_le].filter((value: unknown) => value !== undefined) as number[];
  const min = Math.max(range.min, ...(lowerBounds.length > 0 ? lowerBounds : [range.min]));
  const max = Math.min(range.max, ...(upperBounds.length > 0 ? upperBounds : [range.max]));
  return min <= max ? { min, max } : null;
}

function expandDeviationBuckets(when: any, range: { min: number; max: number }): number[] {
  const bounds = resolveDeviationBucketBounds(when, range);
  if (!bounds) return [];
  const buckets: number[] = [];
  for (let bucket = bounds.min; bucket <= bounds.max; bucket++) {
    buckets.push(bucket);
  }
  return buckets;
}

// Build numeric index from string-based play policy (called once at startup)
function buildNumericPolicyIndex(stringPolicy: Record<string, string>): Map<number, string> {
  const index = new Map<number, string>();

  for (const [key, action] of Object.entries(stringPolicy)) {
    // Parse keys like "H|16|D|T|C|2|F|base" or "P|A|D|T|C|2|F|base"
    const parts = key.split('|');
    if (parts.length < 8) continue; // Skip malformed keys

    const handType = parts[0]; // 'H', 'S', 'P'
    const handValue = parts[1]; // '16' or 'A' (for pairs)
    const dealerUp = parts[3]; // 'T', 'A', '2'...
    const bucket = parseInt(parts[5], 10);

    // Check if this is a composition-dependent key (has "cards:" field)
    const isCompositionDependent = key.includes('cards:');

    const numKey = encodeHandStateFromParts(handType as 'H' | 'S' | 'P', handValue, dealerUp, bucket, isCompositionDependent);

    index.set(numKey, action);
  }

  return index;
}

// Global numeric policy index (initialized at startup)
let numericPolicyIndex: Map<number, string> | null = null;
function ranksMatch(hand: Card[]): boolean {
  // For split logic and initial pair detection, require exact rank match
  return hand.length === 2 && hand[0].r === hand[1].r;
}

// ---------- Theoretical Pair Rate Calculation ----------
function theoreticalPairRate(decks: number): number {
  // Formula: Pr(pair in d-deck) = 13 * C(4d, 2) / C(52d, 2)
  // Where C(n,k) is binomial coefficient n choose k
  const cardsPerRank = 4 * decks;
  const totalCards = 52 * decks;
  
  // C(4d, 2) = (4d * (4d-1)) / 2
  const pairsPerRank = (cardsPerRank * (cardsPerRank - 1)) / 2;
  
  // C(52d, 2) = (52d * (52d-1)) / 2  
  const totalPairs = (totalCards * (totalCards - 1)) / 2;
  
  // 13 ranks can form pairs
  return (13 * pairsPerRank) / totalPairs;
}

function handTotal(hand: Card[]): { total: number; soft: boolean } {
  // Fast path: Use precomputed table for 2-card hands (~90% of hands)
  // Array lookup is much faster than object property lookup
  if (hand.length === 2 && handValueTable) {
    const idx = rankToTableIndex(hand[0].r) * 13 + rankToTableIndex(hand[1].r);
    const entry = handValueTable[idx];
    if (entry) {
      return { total: entry[0], soft: entry[1] === 1 };
    }
  }

  // Slow path: Calculate for 3+ card hands or when table unavailable
  let sum = 0, aces = 0;
  for (const c of hand) {
    if (c.r === 'A') { sum += 11; aces++; }
    else if (isTenValued(c.r)) { sum += 10; }
    else { sum += parseInt(c.r, 10); }
  }
  while (sum > 21 && aces > 0) { sum -= 10; aces--; }
  return { total: sum, soft: aces > 0 };
}
function playKeyFor(hand: Card[], dealerUp: Card, bucket: number): string {
  if (isPair(hand)) {
    const rank = normalizeRank(hand[0].r);   // ← normalize here
    const up = upNorm(dealerUp.r);
    return `P|${rank}|D|${up}|C|${bucket}|F|base`;
  } else {
    const { total, soft } = handTotal(hand);
    const kind = soft ? 'S' : 'H';
    const up = upNorm(dealerUp.r);
    return `${kind}|${total}|D|${up}|C|${bucket}|F|base`;
  }
}
// Resolve the primary's BASELINE play (perfect basic strategy for the loaded
// policy) for a hand, WITHOUT consulting any deviation/error override. This is
// exactly the fall-through path of policyAction when no override fires; it is
// factored out so error telemetry (M3) can ask "what would basic strategy have
// done here?" to detect whether a forced error actually changed the play.
// recordFallback=false suppresses the policy_fallbacks counter so a comparison
// call never perturbs telemetry (only the live decision path counts).
function baselinePolicyAction(
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  canSplitNow: boolean,
  recordFallback: boolean,
  precomputedBaseStateKey?: number,
): string {
  let raw: string | undefined;

  // Check for composition-dependent override (e.g., "H|16|D|T|cards:3")
  // Only attempt this for non-pair hands with 3+ cards
  if (hand.length >= 3 && !isPair(hand)) {
    const compositionNumKey = encodeHandState(hand, dealerUp, bucket, true);
    raw = numericPolicyIndex ? numericPolicyIndex.get(compositionNumKey) : undefined;
  }

  // Use numeric encoding for fast lookup (eliminates string concatenation overhead)
  if (!raw) {
    const numKey = precomputedBaseStateKey ?? encodeHandState(hand, dealerUp, bucket, false);
    raw = numericPolicyIndex ? numericPolicyIndex.get(numKey) : undefined;
  }

    if (!raw) {
    if (recordFallback && recordRoundMetrics) {
      counters.policy_fallbacks++;
      if (counters.policy_fallback_examples.length < 10) {
        // Build string key only for logging (rarely executed)
        const key = playKeyFor(hand, dealerUp, bucket);
        counters.policy_fallback_examples.push(key);
      }
    }
    // super-basic fallback: stand 17+, else hit; double 9/10/11 vs small upcards if allowed
    const { total, soft } = handTotal(hand);
    if (hand.length === 2 && total >= 9 && total <= 11) return 'D';
    if (!soft && total >= 17) return 'S';
    if (soft && total >= 19) return 'S';
    return 'H';
  }
  // normalize: trim/uppercase and unify DS variants like "D/S", "d / s", etc.
  const act = raw.trim().toUpperCase().replace(/^D\s*[/\-]\s*S$/, 'DS');
  if (act === 'P' && !canSplitNow) {
    // The chart calls for a split the runtime will refuse (split cap, RSA,
    // bankroll). Play the hand as its total instead: re-consult the chart at
    // the equivalent total-row state. If the chart has no such row (e.g. soft
    // 12 from A,A), return the raw 'P' and let the runtime fallback handle it
    // as before.
    const { total, soft } = handTotal(hand);
    const totalKey = encodeHandStateFromParts(soft ? 'S' : 'H', total, dealerUp.r, bucket);
    const totalRaw = numericPolicyIndex ? numericPolicyIndex.get(totalKey) : undefined;
    if (totalRaw) {
      return totalRaw.trim().toUpperCase().replace(/^D\s*[/\-]\s*S$/, 'DS');
    }
  }
  return act;
}

function policyAction(hand: Card[], dealerUp: Card, bucket: number, isAfterSplit: boolean, canSplitNow: boolean): string {
  const precomputedBaseStateKey = compiledDeviationProgram ? encodeHandState(hand, dealerUp, bucket, false) : undefined;

  // Check for deviations / errors first (the forced-action override).
  const deviationAction = checkDeviations(hand, dealerUp, bucket, isAfterSplit, canSplitNow, precomputedBaseStateKey);
  if (deviationAction) {
    return deviationAction;
  }

  const act = baselinePolicyAction(hand, dealerUp, bucket, canSplitNow, true, precomputedBaseStateKey);
  return act;

}

/**
 * Look up basic strategy action (TC=0, no deviations) for telemetry.
 * This is used to correctly record basic_strategy_action in decision telemetry.
 */
function getBasicStrategyAction(hand: Card[], dealerUp: Card): ActionName {
  // Force bucket=0 for TC=0 (basic strategy)
  const bucket = 0;

  // Skip deviation check - go straight to composition/base policy lookup
  let raw: string | undefined;
  if (hand.length >= 3 && !isPair(hand)) {
    const compositionNumKey = encodeHandState(hand, dealerUp, bucket, true);
    raw = numericPolicyIndex ? numericPolicyIndex.get(compositionNumKey) : undefined;
  }
  if (!raw) {
    const numKey = encodeHandState(hand, dealerUp, bucket, false);
    raw = numericPolicyIndex ? numericPolicyIndex.get(numKey) : undefined;
  }

  if (!raw) {
    // Fallback to simple basic strategy
    const { total, soft } = handTotal(hand);
    if (hand.length === 2 && total >= 9 && total <= 11) return 'double';
    if (!soft && total >= 17) return 'stand';
    if (soft && total >= 19) return 'stand';
    return 'hit';
  }

  // Normalize action to full name
  const act = raw.trim().toUpperCase().replace(/^D\s*[/\-]\s*S$/, 'DS');

  // Convert single-letter codes to full action names for telemetry
  switch (act) {
    case 'H': return 'hit';
    case 'S': return 'stand';
    case 'D': return 'double';
    case 'DS': return 'double'; // Double if allowed, otherwise stand
    case 'P': return 'split';
    case 'R': return 'surrender';
    case 'RH': return 'surrender'; // Surrender if allowed, otherwise hit
    default: return 'hit'; // Safest fallback
  }
}

// ---------- Deviation Checking ----------
let compiledDeviationProgram: CompiledDeviationProgram | null = null;
let compiledDeviationFallbackReason: string | null = null;

function getDeviationSourceStack(): any[] {
  // Base stack: real deviation packs (count-aware index plays).
  let stack: any[] = [];
  if (pol.deviation_stack) {
    stack = [...pol.deviation_stack];
  } else if (pol.deviations?.rules) {
    stack = [pol.deviations];
  }

  // Basic-strategy ERROR packs (always-wrong primary plays) ride the SAME
  // override mechanism under the covers, so they are merged into this one
  // source stack and flow into both the compiled program and the raw
  // fallback. Each is tagged __isError so the telemetry sites (checkCompiled/
  // checkDeviationsRaw) attribute them to the error counters, never the
  // deviation counters (semantic firewall). Co-presence with real deviations
  // is forbidden by the configurator (SPEC §11, "No Mixing"); the tag keeps
  // the two attributable even if that guard is ever bypassed.
  if (Array.isArray(pol.errors) && pol.errors.length > 0) {
    for (const pack of pol.errors) {
      if (!pack || !Array.isArray(pack.rules)) continue;
      stack.push({ ...pack, __isError: true });
    }
  }

  return stack;
}

function addCompiledRuleToMap<K>(map: Map<K, CompiledDeviationRule[]>, key: K, rule: CompiledDeviationRule): void {
  const existing = map.get(key);
  if (existing) {
    existing.push(rule);
    return;
  }
  map.set(key, [rule]);
}

function addCompiledRuleToNestedMap<K1, K2>(
  map: Map<K1, Map<K2, CompiledDeviationRule[]>>,
  outerKey: K1,
  innerKey: K2,
  rule: CompiledDeviationRule
): void {
  const innerMap = map.get(outerKey);
  if (innerMap) {
    addCompiledRuleToMap(innerMap, innerKey, rule);
    return;
  }

  const next = new Map<K2, CompiledDeviationRule[]>();
  next.set(innerKey, [rule]);
  map.set(outerKey, next);
}

// Normalize an errors.v1 hand_origin value. 'include_post_split' is a
// documented alias for 'any' (SPEC §5); anything unrecognized or absent means
// no origin filter ('any'). Returns undefined for 'any' so the compiled rule
// stays free of a no-op predicate.
function normalizeHandOrigin(raw: any): HandOrigin | undefined {
  if (raw === 'original_only') return 'original_only';
  return undefined; // 'any', 'include_post_split', unset => no filter
}

function compileDeviationRule(packKey: string, rule: any, ruleOrder: number, packHandOrigin?: any, packPairScope?: any): CompiledDeviationRule | null {
  if (!rule || typeof rule !== 'object' || !rule.when || typeof rule.do !== 'string') {
    return null;
  }

  const when = rule.when;
  const compiled: CompiledDeviationRule = {
    ruleOrder,
    action: normalizeActionCode(rule.do),
    counterKey: `${packKey}/${generateDeviationKey(rule)}`,
    requiresResidualMatch: false,
  };

  // hand_origin: rule-level wins over pack-level; 'original_only' => the rule
  // fires only on a hand not formed by a split. Requires residual matching so
  // the predicate is actually consulted at match time.
  const handOrigin = normalizeHandOrigin(when.hand_origin ?? packHandOrigin);
  if (handOrigin) {
    compiled.handOrigin = handOrigin;
    compiled.requiresResidualMatch = true;
  }

  // pair_scope: 'exclude_pairs' => a hard-total rule must NOT fire on its
  // equivalent pair state (e.g. a hard-16 error must not touch 8,8). Rule-level
  // wins over pack-level. Consumed at state-key build time (below).
  if ((when.pair_scope ?? packPairScope) === 'exclude_pairs') {
    compiled.excludePairs = true;
  }

  if (when.player_kind !== undefined) {
    if (when.player_kind !== 'H' && when.player_kind !== 'S') {
      return null;
    }
    compiled.playerKind = when.player_kind;
  }

  if (when.total !== undefined) {
    if (!Number.isFinite(when.total)) {
      return null;
    }
    compiled.total = when.total;
  }

  if (when.pair_rank !== undefined) {
    compiled.pairRank = normalizeRank(String(when.pair_rank));
  }

  if (when.dealer_up !== undefined) {
    compiled.dealerUp = upNorm(String(when.dealer_up));
  }

  const bucketBounds = resolveDeviationBucketBounds(when, bucketing.range);
  if (!bucketBounds) {
    return {
      ...compiled,
      bucketMin: 1,
      bucketMax: 0,
    };
  }
  compiled.bucketMin = bucketBounds.min;
  compiled.bucketMax = bucketBounds.max;

  if (when.hand_card_count !== undefined) {
    compiled.exactCardCount = Number(when.hand_card_count);
  }
  if (when.hand_card_count_ge !== undefined) {
    compiled.minCardCount = Number(when.hand_card_count_ge);
  }
  if (when.hand_card_count_le !== undefined) {
    compiled.maxCardCount = Number(when.hand_card_count_le);
  }

  if (when.hand_contains_any !== undefined) {
    if (!Array.isArray(when.hand_contains_any)) return null;
    compiled.containsAnyMask = buildRankPresenceMaskFromRanks(when.hand_contains_any);
  }
  if (when.hand_contains_all !== undefined) {
    if (!Array.isArray(when.hand_contains_all)) return null;
    compiled.containsAllMask = buildRankPresenceMaskFromRanks(when.hand_contains_all);
  }
  if (when.hand_is_exactly !== undefined) {
    if (!Array.isArray(when.hand_is_exactly)) return null;
    compiled.exactRankCounts = buildRankCountsFromRanks(when.hand_is_exactly);
  }

  // OR-accumulate: a prior `true` (set by the hand_origin: original_only block
  // above) must survive. A plain assignment here would silently discard the
  // origin predicate, so original_only would never gate post-split hands.
  compiled.requiresResidualMatch =
    compiled.requiresResidualMatch ||
    compiled.exactCardCount !== undefined ||
    compiled.minCardCount !== undefined ||
    compiled.maxCardCount !== undefined ||
    compiled.containsAnyMask !== undefined ||
    compiled.containsAllMask !== undefined ||
    compiled.exactRankCounts !== undefined;

  return compiled;
}

function matchingPairRanksForStateRule(playerKind: 'H' | 'S', total: number): string[] {
  const matchingRanks: string[] = [];
  for (const rank of NORMALIZED_RANK_ORDER) {
    const pairHand: Card[] = [
      { r: rank, v: rank === 'A' ? 11 : (rank === 'T' ? 10 : parseInt(rank, 10)), s: 'S' },
      { r: rank, v: rank === 'A' ? 11 : (rank === 'T' ? 10 : parseInt(rank, 10)), s: 'H' },
    ];
    const pairTotals = handTotal(pairHand);
    const kind = pairTotals.soft ? 'S' : 'H';
    if (kind === playerKind && pairTotals.total === total) {
      matchingRanks.push(rank);
    }
  }
  return matchingRanks;
}

function deriveStateDescriptorFromExactRanks(
  rankCounts: number[]
): { handType: 'H' | 'S' | 'P'; handValue: number | string } | null {
  const ranks = expandRanksFromCounts(rankCounts);
  if (ranks.length === 0) return null;
  if (ranks.length === 2 && ranks[0] === ranks[1]) {
    return { handType: 'P', handValue: ranks[0] };
  }
  const syntheticHand: Card[] = ranks.map((rank, index) => ({
    r: rank,
    v: rank === 'A' ? 11 : (rank === 'T' ? 10 : parseInt(rank, 10)),
    s: SUITS[index % SUITS.length],
  }));
  const totals = handTotal(syntheticHand);
  return { handType: totals.soft ? 'S' : 'H', handValue: totals.total };
}

function buildDeviationStateKeys(
  rule: CompiledDeviationRule,
  dealerUp: string,
  bucket: number,
  expandEquivalentPairs: boolean = true
): number[] {
  if (rule.pairRank) {
    return [encodeHandStateFromParts('P', rule.pairRank, dealerUp, bucket, false)];
  }
  if (rule.playerKind && rule.total !== undefined) {
    const keys = [encodeHandStateFromParts(rule.playerKind, rule.total, dealerUp, bucket, false)];
    if (expandEquivalentPairs) {
      for (const pairRank of matchingPairRanksForStateRule(rule.playerKind, rule.total)) {
        keys.push(encodeHandStateFromParts('P', pairRank, dealerUp, bucket, false));
      }
    }
    return keys;
  }
  if (rule.exactRankCounts) {
    const derived = deriveStateDescriptorFromExactRanks(rule.exactRankCounts);
    if (!derived) return [];
    return [encodeHandStateFromParts(derived.handType, derived.handValue, dealerUp, bucket, false)];
  }
  return [];
}

function compileDeviationProgram(): CompiledDeviationProgram | null {
  if (envFlag('DISABLE_DEVIATION_PRECOMPILER')) {
    compiledDeviationFallbackReason = 'disabled_by_env';
    return null;
  }

  const compileStart = Date.now();
  const rawStack = getDeviationSourceStack();

  if (rawStack.length === 0) {
    return {
      enabled: false,
      packs: [],
      requiresHandBitmask: false,
      requiresRankCounts: false,
      sourcePackCount: 0,
      sourceRuleCount: 0,
      stateKeyedEntryCount: 0,
      stateScopedExactCompositionEntryCount: 0,
      exactCompositionKeyedEntryCount: 0,
      wildcardRuleCount: 0,
      compileMs: 0,
    };
  }

  const sortedStack = rawStack.slice().sort((a: any, b: any) => (a.priority || 0) - (b.priority || 0));
  const packs: CompiledPackRuntimeView[] = [];
  let requiresHandBitmask = false;
  let requiresRankCounts = false;
  let sourceRuleCount = 0;
  let stateKeyedEntryCount = 0;
  let stateScopedExactCompositionEntryCount = 0;
  let exactCompositionKeyedEntryCount = 0;
  let wildcardRuleCount = 0;

  for (const pack of sortedStack) {
    const compiledPack: CompiledPackRuntimeView = {
      packKey: pack.key || 'unknown',
      priority: pack.priority || 0,
      isError: pack.__isError === true,
      stateKeyedRules: new Map<number, CompiledDeviationRule[]>(),
      stateScopedExactCompositionKeyedRules: new Map<number, Map<string, CompiledDeviationRule[]>>(),
      exactCompositionKeyedRules: new Map<string, CompiledDeviationRule[]>(),
      wildcardRules: [],
    };

    const rules = Array.isArray(pack.rules) ? pack.rules : [];
    for (let ruleOrder = 0; ruleOrder < rules.length; ruleOrder++) {
      const rule = rules[ruleOrder];
      sourceRuleCount++;
      const compiledRule = compileDeviationRule(compiledPack.packKey, rule, ruleOrder, pack.hand_origin, pack.pair_scope);
      if (!compiledRule) {
        compiledDeviationFallbackReason = `unsupported_rule:${compiledPack.packKey}:${ruleOrder}`;
        return null;
      }

      if (compiledRule.bucketMin !== undefined && compiledRule.bucketMax !== undefined && compiledRule.bucketMin > compiledRule.bucketMax) {
        continue;
      }

      if (compiledRule.containsAnyMask !== undefined || compiledRule.containsAllMask !== undefined) {
        requiresHandBitmask = true;
      }
      if (compiledRule.exactRankCounts !== undefined) {
        requiresRankCounts = true;
      }

      const bucketValues = expandDeviationBuckets(rule.when, bucketing.range);
      const dealerValues = compiledRule.dealerUp ? [compiledRule.dealerUp] : [...NORMALIZED_DEALER_UPS];

      if (compiledRule.exactRankCounts) {
        const exactRankCountsKey = buildRankCountsLookupKey(compiledRule.exactRankCounts);
        for (const bucketValue of bucketValues) {
          for (const dealerValue of dealerValues) {
            const derivedStateKeys = buildDeviationStateKeys(compiledRule, dealerValue, bucketValue, false);
            if (derivedStateKeys.length > 0) {
              for (const stateKey of derivedStateKeys) {
                addCompiledRuleToNestedMap(
                  compiledPack.stateScopedExactCompositionKeyedRules,
                  stateKey,
                  exactRankCountsKey,
                  compiledRule
                );
                stateScopedExactCompositionEntryCount++;
              }
              continue;
            }
            const exactKey = buildExactCompositionLookupKey(compiledRule.exactRankCounts, dealerValue, bucketValue);
            addCompiledRuleToMap(compiledPack.exactCompositionKeyedRules, exactKey, compiledRule);
            exactCompositionKeyedEntryCount++;
          }
        }
        continue;
      }

      const canBuildStateKeys = compiledRule.pairRank !== undefined || (compiledRule.playerKind !== undefined && compiledRule.total !== undefined);
      if (canBuildStateKeys) {
        // pair_scope: exclude_pairs suppresses the equivalent-pair expansion so
        // a hard-total error (e.g. stand hard 16) never fires on the pair (8,8).
        const expandPairs = !compiledRule.excludePairs;
        for (const bucketValue of bucketValues) {
          for (const dealerValue of dealerValues) {
            for (const stateKey of buildDeviationStateKeys(compiledRule, dealerValue, bucketValue, expandPairs)) {
              addCompiledRuleToMap(compiledPack.stateKeyedRules, stateKey, compiledRule);
              stateKeyedEntryCount++;
            }
          }
        }
        continue;
      }

      compiledPack.wildcardRules.push(compiledRule);
      wildcardRuleCount++;
    }

    packs.push(compiledPack);
  }

  return {
    enabled: true,
    packs,
    requiresHandBitmask,
    requiresRankCounts,
    sourcePackCount: sortedStack.length,
    sourceRuleCount,
    stateKeyedEntryCount,
    stateScopedExactCompositionEntryCount,
    exactCompositionKeyedEntryCount,
    wildcardRuleCount,
    compileMs: Date.now() - compileStart,
  };
}

function buildCompiledDeviationEvalContext(
  stateKey: number,
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  isAfterSplit: boolean,
): CompiledDeviationEvalContext {
  return {
    stateKey,
    hand,
    bucket,
    dealerUp: upNorm(dealerUp.r),
    cardCount: hand.length,
    isAfterSplit,
  };
}

function ensureCompiledHandState(ctx: CompiledDeviationEvalContext): void {
  if (ctx.total !== undefined && ctx.soft !== undefined && ctx.isPair !== undefined && ctx.firstCardRank !== undefined) {
    return;
  }

  const { total, soft } = handTotal(ctx.hand);
  ctx.total = total;
  ctx.soft = soft;
  // Ten-aware (mixed K-Q etc. count as a pair for deviation matching); only
  // observable on the wildcard path today, where pair rules never land.
  ctx.isPair = isSplittablePair(ctx.hand);
  ctx.firstCardRank = ctx.hand[0].r;
}

function ensureCompiledHandBitmask(ctx: CompiledDeviationEvalContext): number {
  if (ctx.handBitmask === undefined) {
    ctx.handBitmask = buildRankPresenceMask(ctx.hand);
  }
  return ctx.handBitmask;
}

function ensureCompiledRankCounts(ctx: CompiledDeviationEvalContext): number[] {
  if (!ctx.rankCounts) {
    ctx.rankCounts = buildRankCountsFromHand(ctx.hand);
  }
  return ctx.rankCounts;
}

function ensureCompiledRankCountsKey(ctx: CompiledDeviationEvalContext): string {
  if (!ctx.rankCountsKey) {
    ctx.rankCountsKey = buildRankCountsLookupKey(ensureCompiledRankCounts(ctx));
  }
  return ctx.rankCountsKey;
}

function ensureCompiledExactCompositionKey(ctx: CompiledDeviationEvalContext): string {
  if (!ctx.exactCompositionKey) {
    ctx.exactCompositionKey = `${ctx.bucket}|${ctx.dealerUp}|${ensureCompiledRankCountsKey(ctx)}`;
  }
  return ctx.exactCompositionKey;
}

function matchesCompiledDeviationRule(rule: CompiledDeviationRule, ctx: CompiledDeviationEvalContext): boolean {
  ensureCompiledHandState(ctx);

  if (!deviationPairRankMatches(rule.pairRank, ctx.isPair!, ctx.firstCardRank!)) {
    return false;
  }

  if (rule.playerKind) {
    const expectedSoft = rule.playerKind === 'S';
    if (ctx.soft !== expectedSoft) return false;
  }

  if (rule.total !== undefined && ctx.total !== rule.total) return false;
  if (rule.dealerUp && ctx.dealerUp !== rule.dealerUp) return false;
  if (rule.bucketMin !== undefined && ctx.bucket < rule.bucketMin) return false;
  if (rule.bucketMax !== undefined && ctx.bucket > rule.bucketMax) return false;
  if (rule.exactCardCount !== undefined && ctx.cardCount !== rule.exactCardCount) return false;
  if (rule.minCardCount !== undefined && ctx.cardCount < rule.minCardCount) return false;
  if (rule.maxCardCount !== undefined && ctx.cardCount > rule.maxCardCount) return false;

  if (rule.containsAnyMask !== undefined) {
    if ((ensureCompiledHandBitmask(ctx) & rule.containsAnyMask) === 0) return false;
  }
  if (rule.containsAllMask !== undefined) {
    if ((ensureCompiledHandBitmask(ctx) & rule.containsAllMask) !== rule.containsAllMask) return false;
  }
  if (rule.exactRankCounts !== undefined) {
    if (!rankCountsEqual(ensureCompiledRankCounts(ctx), rule.exactRankCounts)) return false;
  }

  // hand_origin: 'original_only' fires only on a hand not formed by a split.
  if (rule.handOrigin === 'original_only' && ctx.isAfterSplit) return false;

  return true;
}

function matchesCompiledResidualRule(rule: CompiledDeviationRule, ctx: CompiledDeviationEvalContext): boolean {
  if (rule.exactCardCount !== undefined && ctx.cardCount !== rule.exactCardCount) return false;
  if (rule.minCardCount !== undefined && ctx.cardCount < rule.minCardCount) return false;
  if (rule.maxCardCount !== undefined && ctx.cardCount > rule.maxCardCount) return false;

  if (rule.containsAnyMask !== undefined) {
    if ((ensureCompiledHandBitmask(ctx) & rule.containsAnyMask) === 0) return false;
  }
  if (rule.containsAllMask !== undefined) {
    if ((ensureCompiledHandBitmask(ctx) & rule.containsAllMask) !== rule.containsAllMask) return false;
  }
  if (rule.exactRankCounts !== undefined) {
    if (!rankCountsEqual(ensureCompiledRankCounts(ctx), rule.exactRankCounts)) return false;
  }

  // hand_origin: 'original_only' fires only on a hand not formed by a split.
  if (rule.handOrigin === 'original_only' && ctx.isAfterSplit) return false;

  return true;
}

// ---- Error vs deviation telemetry accounting (M3, SPEC §8.1) --------------
// Normalize a raw action code to the action that would ACTUALLY execute, given
// runtime legality. Mirrors the engine: 'DH' => double if canDouble else hit;
// 'DS' => double if canDouble else stand; a bare 'D' that reaches here is
// already legal (double); H/S/P/SU execute as themselves. Used only to compare
// a forced error's executed play against basic strategy's, so no-ops don't
// count as errors.
function executedActionForm(action: string, hand: Card[], isAfterSplit: boolean): string {
  const can = canDouble(hand, isAfterSplit);
  if (action === 'DH') return can ? 'D' : 'H';
  if (action === 'DS') return can ? 'D' : 'S';
  return action;
}

// A matched override's action was found illegal in context and skipped. Route
// to the error or deviation skip counter depending on the pack's nature.
function recordOverrideSkippedIllegal(isError: boolean): void {
  if (!recordRoundMetrics) return;
  if (isError) {
    counters.errors_skipped_illegal++;
  } else {
    counters.deviations_skipped_illegal++;
  }
}

// A matched override won (legal, will execute). Account for it. Deviations
// always count (existing behavior). Errors count ONLY when the forced action
// actually CHANGES the executed play vs perfect basic strategy (three-way rule:
// legal-and-differs => errors_applied; legal-and-equal => NEITHER, a no-op).
// The illegal case never reaches here (filtered earlier via the skip counter).
function recordOverrideApplied(
  isError: boolean,
  matchKey: string,
  errorKey: string | null,
  forcedAction: string,
  hand: Card[],
  dealerUp: Card,
  isAfterSplit: boolean,
  canSplitNow: boolean,
): void {
  if (!recordRoundMetrics) return;
  if (!isError) {
    counters.deviations_applied++;
    counters.deviation_counters[matchKey] = (counters.deviation_counters[matchKey] || 0) + 1;
    return;
  }
  // Error pack: compare the forced action's executed form to the baseline's.
  // Baseline is resolved at bucket 0 (basic strategy, no count), with fallback
  // counting suppressed so this comparison never perturbs telemetry.
  const baselineAction = baselinePolicyAction(hand, dealerUp, 0, canSplitNow, false);
  const forcedExec = executedActionForm(forcedAction, hand, isAfterSplit);
  const baselineExec = executedActionForm(baselineAction, hand, isAfterSplit);
  if (forcedExec === baselineExec) {
    return; // legal no-op: the "error" matches basic strategy here; not an error
  }
  // error_counters is keyed by the ERROR key (the pack key, e.g.
  // 'stand_hard16_vT'), not the compound rule key, per SPEC §8.1.
  const key = errorKey || matchKey;
  counters.errors_applied++;
  counters.error_counters[key] = (counters.error_counters[key] || 0) + 1;
}

function checkCompiledDeviations(
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  isAfterSplit: boolean,
  canSplitNow: boolean,
  program: CompiledDeviationProgram,
  precomputedStateKey?: number
): string | null {
  if (!program.enabled) return null;

  const stateKey = precomputedStateKey ?? encodeHandState(hand, dealerUp, bucket, false);
  // Mixed ten-valued pairs (e.g. K-Q) encode as hard totals, but pair_rank:"T"
  // rules are registered only under the P|T state key. Look up both keys so
  // split-tens indices reach mixed pairs (same-rank pairs already encode P|T).
  const mixedTenPairStateKey = (hand.length === 2 && hand[0].r !== hand[1].r &&
    isTenValued(hand[0].r) && isTenValued(hand[1].r))
    ? encodeHandStateFromParts('P', 'T', dealerUp.r, bucket, false)
    : undefined;
  let ctx: CompiledDeviationEvalContext | null = null;
  const getCtx = (): CompiledDeviationEvalContext => {
    if (!ctx) {
      ctx = buildCompiledDeviationEvalContext(stateKey, hand, dealerUp, bucket, isAfterSplit);
    }
    return ctx;
  };
  let lastMatch: string | null = null;
  let lastMatchKey: string | null = null;
  let lastMatchIsError = false;
  let lastMatchPackKey: string | null = null;

  for (const pack of program.packs) {
    const stateCandidates = pack.stateKeyedRules.get(stateKey);
    const stateScopedExactCandidatesByKey = pack.stateScopedExactCompositionKeyedRules.get(stateKey);
    const mixedPairStateCandidates = mixedTenPairStateKey !== undefined
      ? pack.stateKeyedRules.get(mixedTenPairStateKey)
      : undefined;
    const mixedPairScopedByKey = mixedTenPairStateKey !== undefined
      ? pack.stateScopedExactCompositionKeyedRules.get(mixedTenPairStateKey)
      : undefined;

    if (
      stateCandidates &&
      !stateScopedExactCandidatesByKey &&
      !mixedPairStateCandidates &&
      !mixedPairScopedByKey &&
      pack.exactCompositionKeyedRules.size === 0 &&
      pack.wildcardRules.length === 0
    ) {
      for (const rule of stateCandidates) {
        if (rule.requiresResidualMatch && !matchesCompiledResidualRule(rule, getCtx())) {
          continue;
        }
        if (!isDeviationActionLegal(rule.action, hand, isAfterSplit, canSplitNow)) {
          recordOverrideSkippedIllegal(pack.isError);
          continue;
        }
        lastMatch = rule.action;
        lastMatchKey = rule.counterKey;
        lastMatchIsError = pack.isError;
        lastMatchPackKey = pack.packKey;
        break;
      }
      continue;
    }

    if (
      !stateCandidates &&
      stateScopedExactCandidatesByKey &&
      !mixedPairStateCandidates &&
      !mixedPairScopedByKey &&
      pack.exactCompositionKeyedRules.size === 0 &&
      pack.wildcardRules.length === 0
    ) {
      const exactStateCandidates = stateScopedExactCandidatesByKey.get(ensureCompiledRankCountsKey(getCtx()));
      if (!exactStateCandidates) {
        continue;
      }

      for (const rule of exactStateCandidates) {
        if (rule.requiresResidualMatch && !matchesCompiledResidualRule(rule, getCtx())) {
          continue;
        }
        if (!isDeviationActionLegal(rule.action, hand, isAfterSplit, canSplitNow)) {
          recordOverrideSkippedIllegal(pack.isError);
          continue;
        }
        lastMatch = rule.action;
        lastMatchKey = rule.counterKey;
        lastMatchIsError = pack.isError;
        lastMatchPackKey = pack.packKey;
        break;
      }
      continue;
    }

    const candidates: CompiledDeviationRule[] = [];
    if (stateCandidates) {
      candidates.push(...stateCandidates);
    }
    if (mixedPairStateCandidates) {
      candidates.push(...mixedPairStateCandidates);
    }
    if (stateScopedExactCandidatesByKey) {
      const exactStateCandidates = stateScopedExactCandidatesByKey.get(ensureCompiledRankCountsKey(getCtx()));
      if (exactStateCandidates) {
        candidates.push(...exactStateCandidates);
      }
    }
    if (mixedPairScopedByKey) {
      const exactPairCandidates = mixedPairScopedByKey.get(ensureCompiledRankCountsKey(getCtx()));
      if (exactPairCandidates) {
        candidates.push(...exactPairCandidates);
      }
    }
    if (pack.exactCompositionKeyedRules.size > 0) {
      const exactCandidates = pack.exactCompositionKeyedRules.get(ensureCompiledExactCompositionKey(getCtx()));
      if (exactCandidates) {
        candidates.push(...exactCandidates);
      }
    }
    if (pack.wildcardRules.length > 0) {
      candidates.push(...pack.wildcardRules);
    }

    if (candidates.length === 0) {
      continue;
    }

    if (mixedTenPairStateKey !== undefined && candidates.length > 1) {
      // Hard-total rules are registered under both the hard key and the
      // equivalent pair key; drop identity duplicates before ordering.
      const seen = new Set<CompiledDeviationRule>();
      const unique = candidates.filter((rule) => !seen.has(rule) && (seen.add(rule), true));
      candidates.length = 0;
      candidates.push(...unique);
    }

    if (candidates.length > 1) {
      candidates.sort((left, right) => left.ruleOrder - right.ruleOrder);
    }

    for (const rule of candidates) {
      const matches = pack.wildcardRules.includes(rule)
        ? matchesCompiledDeviationRule(rule, getCtx())
        : matchesCompiledResidualRule(rule, getCtx());
      if (!matches) {
        continue;
      }
      if (!isDeviationActionLegal(rule.action, hand, isAfterSplit, canSplitNow)) {
        recordOverrideSkippedIllegal(pack.isError);
        continue;
      }
      lastMatch = rule.action;
      lastMatchKey = rule.counterKey;
      lastMatchIsError = pack.isError;
      lastMatchPackKey = pack.packKey;
      break;
    }
  }

  if (lastMatch !== null) {
    recordOverrideApplied(lastMatchIsError, lastMatchKey!, lastMatchPackKey, lastMatch, hand, dealerUp, isAfterSplit, canSplitNow);
  }

  return lastMatch;
}

function checkDeviationsRaw(hand: Card[], dealerUp: Card, bucket: number, isAfterSplit: boolean, canSplitNow: boolean): string | null {
  const rawStack = getDeviationSourceStack();
  if (rawStack.length === 0) return null;

  const stack = rawStack.slice().sort((a: any, b: any) => (a.priority || 0) - (b.priority || 0));

  const { total, soft } = handTotal(hand);
  const isPairHand = isSplittablePair(hand);
  const dealerUpStr = upNorm(dealerUp.r);

  let lastMatch: string | null = null;
  let lastMatchKey: string | null = null;
  let lastMatchIsError = false;
  let lastMatchPackKey: string | null = null;

  for (const pack of stack) {
    for (const rule of (pack.rules || [])) {
      if (matchesDeviationRule(rule, hand, total, soft, isPairHand, dealerUpStr, bucket)) {
        // hand_origin: 'original_only' (rule-level over pack-level) fires only
        // on a hand not formed by a split. Mirrors the compiled matcher so the
        // two paths are behaviorally identical.
        const handOrigin = normalizeHandOrigin(rule.when?.hand_origin ?? pack.hand_origin);
        if (handOrigin === 'original_only' && isAfterSplit) {
          continue;
        }
        const action = normalizeActionCode(rule.do);
        if (!isDeviationActionLegal(action, hand, isAfterSplit, canSplitNow)) {
          recordOverrideSkippedIllegal(pack.__isError === true);
          continue;
        }
        lastMatch = action;
        lastMatchKey = `${pack.key || 'unknown'}/${generateDeviationKey(rule)}`;
        lastMatchIsError = pack.__isError === true;
        lastMatchPackKey = pack.key || null;
        break;
      }
    }
  }

  if (lastMatch !== null) {
    recordOverrideApplied(lastMatchIsError, lastMatchKey!, lastMatchPackKey, lastMatch, hand, dealerUp, isAfterSplit, canSplitNow);
  }

  return lastMatch;
}

function checkDeviations(
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  isAfterSplit: boolean,
  canSplitNow: boolean,
  precomputedStateKey?: number
): string | null {
  if (compiledDeviationProgram) {
    return checkCompiledDeviations(hand, dealerUp, bucket, isAfterSplit, canSplitNow, compiledDeviationProgram, precomputedStateKey);
  }
  return checkDeviationsRaw(hand, dealerUp, bucket, isAfterSplit, canSplitNow);
}

function matchesDeviationRule(rule: any, hand: Card[], total: number, soft: boolean, isPairHand: boolean, dealerUpStr: string, bucket: number): boolean {
  const when = rule.when;
  
  // Check pair rule
  if (!deviationPairRankMatches(when.pair_rank, isPairHand, hand[0].r)) {
    return false;
  }
  
  // Check player hand type
  if (when.player_kind) {
    const expectedSoft = when.player_kind === 'S';
    if (soft !== expectedSoft) return false;
  }
  
  // Check total
  if (when.total !== undefined && total !== when.total) return false;
  
  // Check dealer upcard  
  if (when.dealer_up && dealerUpStr !== when.dealer_up) return false;
  
  // Check count threshold (RC or TC) — both _ge and _le enforced
  if (when.rc_ge !== undefined && bucket < when.rc_ge) return false;
  if (when.rc_le !== undefined && bucket > when.rc_le) return false;
  if (when.tc_ge !== undefined && bucket < when.tc_ge) return false;
  if (when.tc_le !== undefined && bucket > when.tc_le) return false;

  // Check composition conditions (set/multiset semantics, rank-normalized)
  if (when.hand_contains_any) {
    const handRanks = hand.map((c: Card) => normalizeRank(c.r));
    if (!when.hand_contains_any.some((r: string) => handRanks.includes(normalizeRank(r)))) return false;
  }
  if (when.hand_contains_all) {
    const handRanks = hand.map((c: Card) => normalizeRank(c.r));
    if (!when.hand_contains_all.every((r: string) => handRanks.includes(normalizeRank(r)))) return false;
  }
  if (when.hand_is_exactly) {
    const handSorted = hand.map((c: Card) => normalizeRank(c.r)).sort().join(',');
    const ruleSorted = [...when.hand_is_exactly].map((r: string) => normalizeRank(r)).sort().join(',');
    if (handSorted !== ruleSorted) return false;
  }
  if (when.hand_card_count !== undefined && hand.length !== when.hand_card_count) return false;
  if (when.hand_card_count_ge !== undefined && hand.length < when.hand_card_count_ge) return false;
  if (when.hand_card_count_le !== undefined && hand.length > when.hand_card_count_le) return false;

  return true;
}

function generateDeviationKey(rule: any): string {
  const when = rule.when;
  const parts: string[] = [];
  
  if (when.pair_rank) {
    parts.push(`P${when.pair_rank}`);
  } else if (when.player_kind && when.total) {
    parts.push(`${when.player_kind}${when.total}`);
  }
  
  if (when.dealer_up) {
    parts.push(`v${when.dealer_up}`);
  }
  
  if (when.rc_ge !== undefined) {
    parts.push(`RC${when.rc_ge >= 0 ? '+' : ''}${when.rc_ge}`);
  }
  if (when.tc_ge !== undefined) {
    parts.push(`TC${when.tc_ge >= 0 ? '+' : ''}${when.tc_ge}`);
  }
  
  return parts.join('_');
}

// ---------- Insurance ----------
function shouldTakeInsurance(dealerUp: Card, bucket: number): boolean {
  if (!pol.insurance_policy) return false;
  if (dealerUp.r !== 'A') return false;
  // Adopt simple forms produced by configurator:
  // keys like: "dealer_upcard:A:RC>=3" / "dealer_upcard:A:TC>=3" / "ALWAYS" / "NEVER"
  const keys = Object.keys(pol.insurance_policy);
  for (const k of keys) {
    if (!k.startsWith('dealer_upcard:A:')) continue;
    const rule = k.slice('dealer_upcard:A:'.length);
    if (rule === 'ALWAYS') return true;
    if (rule === 'NEVER') return false;
    if (rule.startsWith('RC>=')) {
      const thr = parseInt(rule.split('>=')[1], 10);
      return bucket >= thr;
    }
    if (rule.startsWith('TC>=')) {
      const thr = parseInt(rule.split('>=')[1], 10);
      return bucket >= thr;
    }
  }
  return false;
}

// ---------- Dealer play ----------
function dealerPlays(dealer: Card[], shoe: Card[]): void {
  // H17/S17 with standard soft logic
  while (true) {
    const { total, soft } = handTotal(dealer);
    if (total > 21) return; // bust
    if (total > 17) return; // 18+ stands always
    if (total < 17) {
      hitCard(dealer, shoe);
      continue;
    }
    // exactly 17
    if (total === 17) {
      if (soft && rules.dealer_hits_soft_17) {
        hitCard(dealer, shoe);
        continue;
      } else {
        return;
      }
    }
  }
}

// ---------- Dealing / shoe pointer & counting ----------
let shoe: Card[] = buildShoe(rules.decks);
let shoePtr = 0;
let burnCardsAppliedInCurrentShoe = 0;
let remainingAceCount = 0;
let remainingTenCount = 0;
let remainingLowCount = 0;
let remainingNeutralCount = 0;
let remainingRankCounts = emptyNormalizedRankHistogram();
const cutCard = Math.max(1, Math.floor(shoe.length * penetrationFraction));
if (burnCards >= cutCard) {
  fail(`ruleset.burn_cards (${burnCards}) must be less than cut card (${cutCard}) to allow at least one round per shoe`);
}
function adjustRemainingCompositionCounts(card: Card, delta: number): void {
  if (!enableHotCellCompositionTelemetry) return;
  const rankTag = toCountTag(card.r);
  remainingRankCounts[rankTag] = (remainingRankCounts[rankTag] || 0) + delta;
  switch (rankTag) {
    case 'A':
      remainingAceCount += delta;
      break;
    case 'T':
      remainingTenCount += delta;
      break;
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
      remainingLowCount += delta;
      break;
    case '7':
    case '8':
    case '9':
      remainingNeutralCount += delta;
      break;
  }
}
function resetRemainingCompositionCountsForCurrentShoe(): void {
  if (!enableHotCellCompositionTelemetry) return;
  remainingAceCount = 0;
  remainingTenCount = 0;
  remainingLowCount = 0;
  remainingNeutralCount = 0;
  remainingRankCounts = emptyNormalizedRankHistogram();
  for (const card of shoe) {
    adjustRemainingCompositionCounts(card, 1);
  }
}
resetRemainingCompositionCountsForCurrentShoe();

function normalizeActionCode(raw: string): string {
  return raw.trim().toUpperCase().replace(/^D\s*[/\-]\s*S$/, 'DS');
}

function isDeviationActionLegal(action: string, hand: Card[], isAfterSplit: boolean, canSplitNow: boolean): boolean {
  if (action === 'D') {
    return canDouble(hand, isAfterSplit);
  }

  if (action === 'P') {
    // Pair shape is validated here; split capacity (split cap, RSA, bankroll)
    // arrives from the caller's runtime gate. A matched 'P' with no capacity
    // must be skipped so later candidates (the hand's equivalent hard-total
    // rules) can apply, instead of the raw 'P' falling through to the generic
    // hit/stand fallback.
    // Ten-aware: any two ten-valued cards are a legal split (standard rule).
    return isSplittablePair(hand) && canSplitNow;
  }

  if (action === 'SU' || action === 'R') {
    // Surrender exists only as the first action on the initial two cards. A
    // 3+ card hand must skip an SU deviation rule so later candidates (e.g.
    // an I18 stand listed after a surrender-layer rule) can apply, instead
    // of the raw 'SU' falling through to the generic hit/stand fallback.
    return hand.length === 2 && canSurrender(isAfterSplit);
  }

  // H, S, DS, DH and unknown actions remain runtime-resolved.
  return true;
}
function applyBurnCardsToCurrentShoe(): void {
  if (burnCards <= 0) {
    burnCardsAppliedInCurrentShoe = 0;
    return;
  }
  const maxBurn = Math.max(0, shoe.length - 1);
  const burnThisShoe = Math.min(burnCards, maxBurn);
  burnCardsAppliedInCurrentShoe = burnThisShoe;
  if (enableHotCellCompositionTelemetry) {
    for (let i = 0; i < burnThisShoe; i++) {
      adjustRemainingCompositionCounts(shoe[i], -1);
    }
  }
  shoePtr = burnThisShoe;
}
applyBurnCardsToCurrentShoe();
if (process && process.stdout && process.stdout.write) {
  process.stdout.write(`[INFO] Penetration: ${penetration_pct.toFixed(1)}%, cut at card ${cutCard}/${shoe.length}\n`);
}

function normalizedRankHistogramFromShoeSuffix(startIndex: number): Record<string, number> {
  const histogram = emptyNormalizedRankHistogram();
  for (let i = startIndex; i < shoe.length; i++) {
    histogram[toCountTag(shoe[i].r)] += 1;
  }
  return histogram;
}

function normalizedRankPrefixKeyFromShoeSuffix(startIndex: number, limit: number): string {
  const tokens: string[] = [];
  const end = Math.min(shoe.length, startIndex + Math.max(0, limit));
  for (let i = startIndex; i < end; i++) {
    tokens.push(normalizeRank(shoe[i].r));
  }
  return tokens.join(',');
}

function emptyTopOfShoeProbeBucket() {
  return {
    observations: 0,
    shortSuffixSkipped: 0,
    cacheVsShoeMismatchRows: 0,
    position0Ranks: emptyNormalizedRankHistogram(),
    position1Ranks: emptyNormalizedRankHistogram(),
    orderedPairHistogram: {} as Record<string, number>,
    expectedRankSums: emptyNormalizedRankHistogram(),
  };
}

function expectedSingleDrawDistributionFromCounts(rankCounts: Record<string, number>): Record<string, number> {
  const total = Object.values(rankCounts).reduce((sum, count) => sum + count, 0);
  if (total <= 0) return {};
  const distribution: Record<string, number> = {};
  for (const [rank, count] of Object.entries(rankCounts)) {
    if (count > 0) distribution[rank] = count / total;
  }
  return distribution;
}

function accumulateTopOfShoeProbeBucket(
  bucket: ReturnType<typeof emptyTopOfShoeProbeBucket>,
  suffixHistogram: Record<string, number>,
  topRank: string,
  nextRank: string | null,
  cacheVsShoeMismatch = false,
): void {
  if (!nextRank) {
    bucket.shortSuffixSkipped++;
    return;
  }
  bucket.observations++;
  if (cacheVsShoeMismatch) bucket.cacheVsShoeMismatchRows++;
  bucket.position0Ranks[topRank] = (bucket.position0Ranks[topRank] || 0) + 1;
  bucket.position1Ranks[nextRank] = (bucket.position1Ranks[nextRank] || 0) + 1;
  const orderedPairKey = `${topRank},${nextRank}`;
  bucket.orderedPairHistogram[orderedPairKey] = (bucket.orderedPairHistogram[orderedPairKey] || 0) + 1;
  for (const [rank, probability] of Object.entries(expectedSingleDrawDistributionFromCounts(suffixHistogram))) {
    bucket.expectedRankSums[rank] = (bucket.expectedRankSums[rank] || 0) + probability;
  }
}

function recordFreshShoeTopProbeForCurrentShoe(): void {
  if (!enableFreshShoeTopProbe) return;
  const firstIndex = shoePtr;
  const secondIndex = shoePtr + 1;
  if (secondIndex >= shoe.length) {
    freshShoeTopProbe.shortShoesSkipped++;
    return;
  }
  const firstRank = toCountTag(shoe[firstIndex].r);
  const secondRank = toCountTag(shoe[secondIndex].r);
  freshShoeTopProbe.shoesObserved++;
  freshShoeTopProbe.postBurnPosition0Ranks[firstRank] += 1;
  freshShoeTopProbe.postBurnPosition1Ranks[secondRank] += 1;
  const pairKey = `${firstRank},${secondRank}`;
  freshShoeTopProbe.orderedPairHistogram[pairKey] = (freshShoeTopProbe.orderedPairHistogram[pairKey] || 0) + 1;
}

function recordMatchedDepthFixedProbeForCurrentShoe(): void {
  if (!enableMatchedDepthTopProbe) return;
  for (const position of matchedDepthFixedPositions) {
    const probeBucket = matchedDepthTopProbe.fixedPositionBuckets[String(position)];
    if (!probeBucket) continue;
    const firstIndex = burnCardsAppliedInCurrentShoe + position;
    const secondIndex = firstIndex + 1;
    if (secondIndex >= shoe.length) {
      probeBucket.shortSuffixSkipped++;
      continue;
    }
    const suffixHistogram = normalizedRankHistogramFromShoeSuffix(firstIndex);
    const topRank = toCountTag(shoe[firstIndex].r);
    const nextRank = toCountTag(shoe[secondIndex].r);
    accumulateTopOfShoeProbeBucket(probeBucket, suffixHistogram, topRank, nextRank, false);
  }
}

function recordMatchedDepthSplitSiteProbe(
  side: 'left' | 'right',
  preDrawShoePtr: number,
  preDrawRemainingByRank: Record<string, number>,
  preDrawUndealtByRank: Record<string, number>,
  drawCard: Card,
): void {
  if (!enableMatchedDepthTopProbe) return;
  if (preDrawShoePtr < matchedDepthSplitPtrMin || preDrawShoePtr > matchedDepthSplitPtrMax) return;
  const probeBucket = side === 'left'
    ? matchedDepthTopProbe.leftSplitSiteBucket
    : matchedDepthTopProbe.rightSplitSiteBucket;
  const nextCard = shoe[preDrawShoePtr + 1] ?? null;
  const topRank = toCountTag(drawCard.r);
  const nextRank = nextCard ? toCountTag(nextCard.r) : null;
  const cacheVsShoeMismatch = enableHotCellCompositionTelemetry
    ? JSON.stringify(preDrawRemainingByRank) !== JSON.stringify(preDrawUndealtByRank)
    : false;
  accumulateTopOfShoeProbeBucket(probeBucket, preDrawUndealtByRank, topRank, nextRank, cacheVsShoeMismatch);
}

// ---------- Shoe boundary tracking (for Addition Principle validation) ----------
let currentShoeId = 0; // Increments with each reshuffle
let roundStartShoeId = 0; // Shoe ID at start of current round
let roundsInCurrentShoe = 0; // Rounds played from current shoe (resets on reshuffle)
let shoesConsumed = 1; // Counts shoes entered, including the initial shoe
function draw(): Card {
  // CRITICAL: Cut card check removed from here - now done in preflight before round starts
  // This prevents mid-round reshuffles that violate the Addition Principle
  // Only guard against shoe exhaustion (should never happen with proper preflight)
  if (shoePtr >= shoe.length) {
    // This should NEVER happen if preflight check is working
    // But if it does, it's a mid-round shuffle - track it as a bug
    console.error(`[BUG] Shoe exhausted mid-round at card ${shoePtr}/${shoe.length} - this should never happen!`);
    counters.mid_round_shuffles++;

    if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
      finalizeCurrentShoe(shoePtr, RC, shoe.length);
    }
    shoe = buildShoe(rules.decks);
    shoePtr = 0;
    RC = getInitialRunningCount(); obsRC = obsStartingCount;
    resetCheckpointSnapshots();
    resetWongingActiveForNewShoe();
    resetRemainingCompositionCountsForCurrentShoe();
    applyBurnCardsToCurrentShoe();
    recordFreshShoeTopProbeForCurrentShoe();
    recordMatchedDepthFixedProbeForCurrentShoe();
    currentShoeId++;
    shoesConsumed++;
    roundsInCurrentShoe = 0;

    // Reset card trackers on reshuffle (v2 - OPTIMIZED array reset)
    if (hasCardTrackers) {
      for (let i = 0; i < trackerCounts.length; i++) {
        trackerCounts[i] = 0;
      }
    }

    if (enableAccuracyTelemetry && debugShoes) {
      currentShoeStats = startNewShoeStats(RC);
    }
  }
  const c = shoe[shoePtr++];
  adjustRemainingCompositionCounts(c, -1);
  revealCard(c);
  syncCheckpointSnapshots();
  return c;
}

function drawHiddenCard(): Card {
  if (shoePtr >= shoe.length) {
    return draw();
  }
  // A prior hole card that was never revealed stays uncounted (the
  // observer never saw it) — drop any stale repair state.
  pendingHoleTag = null;
  checkpointsFrozenWhileHolePending = [];
  const c = shoe[shoePtr++];
  adjustRemainingCompositionCounts(c, -1);
  pendingHoleTag = countTag(c);
  syncCheckpointSnapshots();
  return c;
}

function revealDealerHole(card: Card): void {
  revealCard(card);
  if (pendingHoleTag !== null) {
    for (const n of checkpointsFrozenWhileHolePending) {
      if (n === 78 && checkpointRc78 !== null) checkpointRc78 += pendingHoleTag;
      else if (n === 104 && checkpointRc104 !== null) checkpointRc104 += pendingHoleTag;
      else if (n === 156 && checkpointRc156 !== null) checkpointRc156 += pendingHoleTag;
      else if (n === 208 && checkpointRc208 !== null) checkpointRc208 += pendingHoleTag;
    }
    checkpointsFrozenWhileHolePending = [];
    pendingHoleTag = null;
  }
}

function revealCard(card: Card): void {
  RC += countTag(card); // count every exposed card (including suit for Red Seven)
  if (observerActive) obsRC += obsTag(card);

  // Update card trackers (v2 - OPTIMIZED bitmask-based, ~12-25x faster than old Map approach)
  if (hasCardTrackers) {
    updateCardTrackers(card);
  }
}

function syncCheckpointSnapshots() {
  const cardsDealt = shoePtr;
  if (checkpointRc78 === null && cardsDealt >= 78) {
    checkpointRc78 = RC;
    if (pendingHoleTag !== null) checkpointsFrozenWhileHolePending.push(78);
  }
  if (checkpointRc104 === null && cardsDealt >= 104) {
    checkpointRc104 = RC;
    if (pendingHoleTag !== null) checkpointsFrozenWhileHolePending.push(104);
  }
  if (checkpointRc156 === null && cardsDealt >= 156) {
    checkpointRc156 = RC;
    if (pendingHoleTag !== null) checkpointsFrozenWhileHolePending.push(156);
  }
  if (checkpointRc208 === null && cardsDealt >= 208) {
    checkpointRc208 = RC;
    if (pendingHoleTag !== null) checkpointsFrozenWhileHolePending.push(208);
  }
}

function logHand(shoeId: number, roundInShoe: number, playerCards: Card[], dealerCards: Card[], outcome: string, wager: number, netResult: number) {
  if (!DEBUG_HANDS_ENABLED || handLogFd === null) return;

  handCounter++;
  const playerCardsStr = playerCards.map(c => c.r).join(',');
  const dealerCardsStr = dealerCards.map(c => c.r).join(',');
  const playerTotal = handTotal(playerCards).total;
  const dealerTotal = handTotal(dealerCards).total;

  // Use binary deck shoe index if available (for proper cross-worker comparison)
  const actualShoeId = (effectiveRandom.type === 'preshuffled_binary') ? binaryDeckShoeIndex - binaryDeckShoeStride : shoeId;

  const line = `${handCounter},${actualShoeId},${roundInShoe},${playerCardsStr},${playerTotal},${dealerCardsStr},${dealerTotal},${outcome},${wager},${netResult}\n`;
  fs.writeSync(handLogFd, line);
}

function hitCard(hand: Card[], shoeArr: Card[]) {
  const c = draw();
  hand.push(c);
}

// ---------- Metrics ----------
const counters = {
  policy_fallbacks: 0,
  policy_fallback_examples: [] as string[],
  split_hands: 0, // number of hands created by splits
  split_events: 0, // number of split decisions (new)
  das_hands: 0,
  // Unified-research-engine (2026-11): times a per-state play-permission gate
  // suppressed a double / split the policy would otherwise have taken (e.g. CLB
  // Model 1 on its high-exposure bets). Stays 0 for every policy without a
  // play_permissions block (the historical behaviour).
  play_blocked_double: 0,
  play_blocked_split: 0,
  surrendered: 0,
  insured: 0,
  blackjacks: 0,
  // --- Insurance instrumentation (separate from regular hand betting) ---
  insurance_offered: 0,      // upcard A (offer occurred)
  insurance_taken: 0,        // player actually took it
  insurance_wins: 0,         // dealer had BJ when insured
  insurance_bet_units: 0,    // total insurance stakes (units)
  insurance_payout_units: 0, // total payouts returned on insurance (units)
  insurance_net_units: 0,    // corrected formula: 1.5 * payout - bet (units) - set at summary
  insurance_snapshot_violations: 0, // number of times insurance snapshot validation failed
  // --- Deviation instrumentation ---
  deviations_applied: 0,     // total number of deviation applications
  deviations_skipped_illegal: 0, // matched deviations ignored because action is illegal under current rules/state
  deviation_counters: {} as Record<string, number>, // individual deviation tracking
  // --- Basic-strategy ERROR telemetry (separate from deviations; firewall §3).
  // Counted on EXECUTION, per decision, and only when the executed play
  // actually CHANGED vs perfect basic strategy (SPEC §8.1). "At most one" of
  // applied/skipped per matched decision; a legal no-op increments neither.
  errors_applied: 0,         // decisions where an error forced a legal action that DIFFERED from baseline
  errors_skipped_illegal: 0, // error matched but the forced action was illegal in context
  error_counters: {} as Record<string, number>, // per-error-key executed-change counts (flat map)
  // --- Addition Principle validation ---
  mid_round_shuffles: 0,     // MUST be 0 - any mid-round shuffle violates Addition Principle
};

function ensureActionRecord(map: Record<string, ActionTapRecord>, state: string): ActionTapRecord {
  if (!map[state]) {
    map[state] = { hit: 0, stand: 0, double: 0, split: 0, surrender: 0 };
  }
  return map[state];
}

function bumpAction(map: Record<string, ActionTapRecord>, state: string, action: ActionName) {
  const record = ensureActionRecord(map, state);
  record[action] += 1;
}

function ensureSourceRecord(state: string): ActionSourceTapRecord {
  if (!actionsByStateUpcardFirstSources[state]) {
    actionsByStateUpcardFirstSources[state] = { policy: 0, ds_fallback: 0, generic_fallback: 0, no_decision: 0 };
  }
  return actionsByStateUpcardFirstSources[state];
}

function bumpFirstDecisionSource(state: string, source: ActionSourceName) {
  const record = ensureSourceRecord(state);
  record[source] += 1;
}

function recordHistogramValue(dimension: HistogramDimension, raw: number): number {
  let binValue = raw;
  if (dimension.rounding === 'nearest_away_from_zero_0.5') {
    binValue = roundAwayFromZero(raw / dimension.step) * dimension.step;
  } else if (dimension.rounding === 'nearest') {
    binValue = Math.round(raw / dimension.step) * dimension.step;
  } else if (dimension.rounding === 'floor') {
    binValue = Math.floor(raw / dimension.step) * dimension.step;
  } else if (dimension.rounding === 'none' && dimension.step !== 1) {
    binValue = Math.round(raw / dimension.step) * dimension.step;
  } else if (dimension.rounding === 'none') {
    binValue = Math.round(raw);
  }
  const current = dimension.counts.get(binValue) ?? 0;
  dimension.counts.set(binValue, current + 1);
  if (dimension.counts.size === 1) {
    dimension.min = binValue;
    dimension.max = binValue;
  } else {
    dimension.min = Math.min(dimension.min, binValue);
    dimension.max = Math.max(dimension.max, binValue);
  }
  return binValue;
}

function roundToStep(value: number, step: number): number {
  if (!Number.isFinite(value)) return 0;
  if (!Number.isFinite(step) || step <= 0) return value;
  const rounded = Math.round(value / step) * step;
  return Number(rounded.toFixed(6));
}

function recordNumericHistogram(map: Map<number, number>, raw: number, step: number): number {
  const binValue = roundToStep(raw, step);
  map.set(binValue, (map.get(binValue) || 0) + 1);
  return binValue;
}

function buildNumericHistogramBuckets(map: Map<number, number>): Record<string, number> {
  const output: Record<string, number> = {};
  const sorted = Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  for (const [key, count] of sorted) {
    output[key.toString()] = count;
  }
  return output;
}

function createHistogramDimension(name: HistogramDimensionName, step: number, rounding: 'none' | 'nearest_away_from_zero_0.5' | 'nearest' | 'floor'): HistogramDimension {
  const dim: HistogramDimension = {
    name,
    counts: new Map<number, number>(),
    min: Number.POSITIVE_INFINITY,
    max: Number.NEGATIVE_INFINITY,
    step,
    rounding,
  };
  countHistogramDimensions.push(dim);
  histogramDimensionsByName.set(name, dim);
  return dim;
}

function recordHandOutcome(value: number) {
  if (!recordRoundMetrics) return;
  const delta = value - handOutcomeWelford.mean;
  handOutcomeWelford.count += 1;
  handOutcomeWelford.mean += delta / handOutcomeWelford.count;
  const delta2 = value - handOutcomeWelford.mean;
  handOutcomeWelford.m2 += delta * delta2;
}

function recordHandOutcomeWithInsurance(value: number) {
  if (!recordRoundMetrics) return;
  const delta = value - handWithInsuranceWelford.mean;
  handWithInsuranceWelford.count += 1;
  handWithInsuranceWelford.mean += delta / handWithInsuranceWelford.count;
  const delta2 = value - handWithInsuranceWelford.mean;
  handWithInsuranceWelford.m2 += delta * delta2;
}

// One with-insurance observation per resolved hand: the round's insurance
// net rides on the first hand of the round, mirroring the main accumulator's
// observation count exactly.
function recordRoundHandsWithInsurance(handResults: number[], roundInsuranceNet: number) {
  if (!recordRoundMetrics) return;
  if (handResults.length === 0) {
    if (roundInsuranceNet !== 0) recordHandOutcomeWithInsurance(roundInsuranceNet);
    return;
  }
  for (let i = 0; i < handResults.length; i++) {
    recordHandOutcomeWithInsurance(i === 0 ? handResults[i] + roundInsuranceNet : handResults[i]);
  }
}

function recordRoundOutcome(value: number, monotonicityBin: number | null) {
  if (!recordRoundMetrics) return;
  const delta = value - roundOutcomeWelford.mean;
  roundOutcomeWelford.count += 1;
  roundOutcomeWelford.mean += delta / roundOutcomeWelford.count;
  const delta2 = value - roundOutcomeWelford.mean;
  roundOutcomeWelford.m2 += delta * delta2;

  if (monotonicityBin !== null) {
    const entry = monotonicityBins.get(monotonicityBin) || { sum: 0, rounds: 0 };
    entry.sum += value;
    entry.rounds += 1;
    monotonicityBins.set(monotonicityBin, entry);
  }
}

function recordBetOutcome(bet: number, outcome: number) {
  if (!enableLegacyVarianceTelemetry || !recordRoundMetrics) return;
  if (!Number.isFinite(bet) || bet <= 0) return;
  // outcome is the total PnL (e.g., -2 for losing a 2u bet, +3 for winning a 3u bet)
  const outcomePerUnit = outcome / bet; // Normalize to per-unit outcome

  ch10_sum_b += bet;
  ch10_sum_w += outcomePerUnit;
  ch10_sum_b2 += bet * bet;
  ch10_sum_w2 += outcomePerUnit * outcomePerUnit;
  ch10_sum_bw += bet * outcomePerUnit;
  ch10_count++;
}

function recordRoundBetOutcome(initialBet: number, roundOutcome: number) {
  if (!enableLegacyVarianceTelemetry || !recordRoundMetrics) return;
  if (!Number.isFinite(initialBet) || initialBet <= 0) return;
  const roundOutcomePerUnit = roundOutcome / initialBet;

  ch10_round_sum_b += initialBet;
  ch10_round_sum_w += roundOutcomePerUnit;
  ch10_round_sum_b2 += initialBet * initialBet;
  ch10_round_sum_w2 += roundOutcomePerUnit * roundOutcomePerUnit;
  ch10_round_sum_bw += initialBet * roundOutcomePerUnit;
  ch10_round_count++;
}

function updateStreakTracking(handOutcome: 'win' | 'loss' | 'push') {
  // Pushes don't break streaks, only wins and losses
  if (handOutcome === 'win') {
    // End loss streak if active
    if (currentLossStreak > 0) {
      longestLossStreak = Math.max(longestLossStreak, currentLossStreak);
      totalLossStreaks++;
      sumLossStreakLengths += currentLossStreak;
      lossStreakHistogram[currentLossStreak] = (lossStreakHistogram[currentLossStreak] || 0) + 1;
      currentLossStreak = 0;
    }
    // Increment win streak
    currentWinStreak++;
  } else if (handOutcome === 'loss') {
    // End win streak if active
    if (currentWinStreak > 0) {
      longestWinStreak = Math.max(longestWinStreak, currentWinStreak);
      totalWinStreaks++;
      sumWinStreakLengths += currentWinStreak;
      winStreakHistogram[currentWinStreak] = (winStreakHistogram[currentWinStreak] || 0) + 1;
      currentWinStreak = 0;
    }
    // Increment loss streak
    currentLossStreak++;
  }
  // Push: do nothing, streaks continue
}

function rangeDescriptor(lo: number, hi: number): string {
  const loToken = lo < 0 ? `neg${Math.abs(lo)}` : lo.toString();
  const hiToken = hi < 0 ? `neg${Math.abs(hi)}` : hi.toString();
  return `${loToken}to${hiToken}`;
}

function buildStateKey(hand: Card[], dealerUp: Card): string {
  const up = normalizeRank(dealerUp.r);
  if (isPair(hand)) {
    const rank = normalizeRank(hand[0].r);
    return `P${rank}${rank}v${up}`;
  }
  const { total, soft } = handTotal(hand);
  if (soft) {
    const kicker = Math.max(0, total - 11);
    return `A,${kicker}v${up}`;
  }
  return `H${total}v${up}`;
}
function classifyInitialState(hand: Card[], dealerUp: Card): string {
  return buildStateKey(hand, dealerUp);
}

function startNewShoeStats(rcStart: number): ShoeAggregation {
  return {
    shoe_index: shoeIndexCounter++,
    rc_start: rcStart,
    rc_end: rcStart,
    rc_sum: 0,
    rc_samples: 0,
    rounds: 0,
    pairs: 0,
    naturals_player: 0,
    naturals_dealer: 0,
    splits: 0,
    penetration_pct: 0,
    terminated_early: false,
  };
}

  function bumpStateCountHistogram(
    stateKey: string,
    dimensionName: HistogramDimensionName,
    bin: number | null
  ): void {
    if (bin === null || bin === undefined) return;
    if (!stateCountHistogram[stateKey]) stateCountHistogram[stateKey] = {};
    const stateDims = stateCountHistogram[stateKey];
    if (!stateDims[dimensionName]) stateDims[dimensionName] = {};
    const binKey = String(bin);
    stateDims[dimensionName][binKey] = (stateDims[dimensionName][binKey] || 0) + 1;
  }

function finalizeCurrentShoe(cardsDealt: number, rcEnd: number, totalCards: number, terminatedEarly = false, terminationReason?: string) {
  if (!currentShoeStats) return;
  currentShoeStats.rc_end = rcEnd;
  currentShoeStats.terminated_early = terminatedEarly;
  if (terminatedEarly && terminationReason) {
    currentShoeStats.termination_reason = terminationReason;
  }
  const avg = currentShoeStats.rc_samples > 0 ? currentShoeStats.rc_sum / currentShoeStats.rc_samples : 0;
  const penetration = totalCards > 0 ? (cardsDealt / totalCards) * 100 : 0;
  currentShoeStats.penetration_pct = penetration;
  shoeSummaries.push({
    shoe_index: currentShoeStats.shoe_index,
    rounds: currentShoeStats.rounds,
    rc_start: currentShoeStats.rc_start,
    rc_end: currentShoeStats.rc_end,
    avg_rc: parseFloat(avg.toFixed(3)),
    pairs: currentShoeStats.pairs,
    naturals_player: currentShoeStats.naturals_player,
    naturals_dealer: currentShoeStats.naturals_dealer,
    splits: currentShoeStats.splits,
    penetration_pct: parseFloat(penetration.toFixed(2)),
    terminated_early: currentShoeStats.terminated_early,
    ...(currentShoeStats.termination_reason ? { termination_reason: currentShoeStats.termination_reason } : {}),
  });
  currentShoeStats = null;
}

function terminateShoeEarly(reason: string) {
  shoesTerminatedEarly += 1;
  shoesTerminatedEarlyReasons[reason] = (shoesTerminatedEarlyReasons[reason] || 0) + 1;

  if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
    finalizeCurrentShoe(shoePtr, RC, shoe.length, true, reason);
  }

  shoe = buildShoe(rules.decks);
  shoePtr = 0;
  RC = getInitialRunningCount(); obsRC = obsStartingCount;
  resetCheckpointSnapshots();
  // Reset wongingActive on this reshuffle path too. Without this,
  // entry policies with `initial_state: "in"` lose the in-by-default
  // semantics on `when_out: reshuffle` exits — once an exit fires,
  // wongingActive flips to false, terminateShoeEarly rebuilds the
  // shoe but leaves wongingActive at false, and the next shoe's
  // initial_state intent is silently violated. Catches BBII rules
  // that use reshuffle-on-exit (rare today but legal). Codex review
  // on PR #88 caught this gap.
  resetWongingActiveForNewShoe();
  resetRemainingCompositionCountsForCurrentShoe();
  currentShoeId++;
  shoesConsumed++;
  roundsInCurrentShoe = 0;

  if (hasCardTrackers) {
    for (let i = 0; i < trackerCounts.length; i++) {
      trackerCounts[i] = 0;
    }
  }

  if (enableAccuracyTelemetry && debugShoes) {
    currentShoeStats = startNewShoeStats(RC);
  }
}

function pushBetTraceSample(entry: {
  round_id: number;
  policy: string;
  mapping_key: string;
  dimension: string;
  value: number;
  bucket_label: string;
  bet_units: number;
  rule_path: string;
}) {
  betTraceSamples.push(entry);
  if (betTraceSamples.length > MAX_BET_TRACE_SAMPLES) {
    betTraceSamples.shift();
  }
}

function buildHistogramBuckets(dimension: HistogramDimension): Record<string, number> {
  const buckets: Record<string, number> = {};
  if (dimension.counts.size === 0 || !Number.isFinite(dimension.min) || !Number.isFinite(dimension.max)) {
    return buckets;
  }
  for (let bin = dimension.min; bin <= dimension.max; bin += dimension.step) {
    const count = dimension.counts.get(bin) ?? 0;
    buckets[bin.toString()] = count;
  }
  return buckets;
}

function recordBetTraceForRound(roundId: number, units: number, counts: { rc: number; rcPerDeck: number; tc: number; bucket: number; }) {
  if (!enableAccuracyTelemetry || !recordRoundMetrics) return;
  const trace = latestBetTrace;
  const policyMode = trace?.policy || (bettingVM ? bettingVM.getKind() : (pol.bet_policy ? 'legacy' : 'flat'));
  if (!betTraceCounts.policy_mode) {
    betTraceCounts.policy_mode = policyMode;
  }
  betTraceCounts.policy_mode = policyMode;

  if (trace?.unmatched) {
    betTraceCounts.unmatched_rules += 1;
    throw new Error(`Bet policy unmatched for value ${trace.value ?? counts.bucket}`);
  }

  const bucketKey = `${units}u`;
  betTraceCounts.bucket_matches[bucketKey] = (betTraceCounts.bucket_matches[bucketKey] || 0) + 1;

  const dimension = trace?.dimension || (bucketing.name === 'TC' ? 'TC' : 'RC');
  let value = trace?.value;
  if (value === undefined || Number.isNaN(value)) {
    if (dimension === 'TC') value = counts.tc;
    else if (dimension === 'RC_per_deck') value = counts.rcPerDeck;
    else value = counts.rc;
  }
  const bucketLabel = trace?.bucketLabel || bucketKey;
  const rulePath = trace?.rulePath || `units:${units}`;

  pushBetTraceSample({
    round_id: roundId,
    policy: policyMode,
    mapping_key: betTraceMappingKey,
    dimension,
    value,
    bucket_label: bucketLabel,
    bet_units: units,
    rule_path: rulePath,
  });
}

function buildEvMonotonicityOutput() {
  if (!enableAccuracyTelemetry || !monotonicityDimension) {
    return {
      dimension: null,
      epsilon: accuracyEpsilon,
      min_rounds_per_bin: accuracyMinRoundsPerBin,
      region_min_bin: accuracyRegionMinBin,
      ok: true,
      first_violation: null,
      ev_per_bin: {},
      rounds_per_bin: {},
    };
  }

  const evPerBin: Record<string, number> = {};
  const roundsPerBin: Record<string, number> = {};
  const dim = monotonicityDimension;
  if (dim.counts.size === 0 || !Number.isFinite(dim.min) || !Number.isFinite(dim.max)) {
    return {
      dimension: dim.name,
      epsilon: accuracyEpsilon,
      min_rounds_per_bin: accuracyMinRoundsPerBin,
      region_min_bin: accuracyRegionMinBin,
      ok: true,
      first_violation: null,
      ev_per_bin: evPerBin,
      rounds_per_bin: roundsPerBin,
    };
  }

  const bins: number[] = [];
  for (let bin = dim.min; bin <= dim.max; bin += dim.step) {
    bins.push(bin);
    const stats = monotonicityBins.get(bin) || { sum: 0, rounds: 0 };
    const ev = stats.rounds > 0 ? stats.sum / stats.rounds : 0;
    evPerBin[bin.toString()] = parseFloat(ev.toFixed(6));
    roundsPerBin[bin.toString()] = stats.rounds;
  }

  let ok = true;
  let firstViolation: { previous_bin: number; previous_ev: number; bin: number; ev: number } | null = null;
  let prevEvForCheck: number | null = null;
  let prevEvRaw: number | null = null;
  let prevBin: number | null = null;

  for (const bin of bins) {
    if (bin < accuracyRegionMinBin) continue;
    const stats = monotonicityBins.get(bin);
    if (!stats || stats.rounds < accuracyMinRoundsPerBin) {
      continue;
    }
    const ev = stats.sum / stats.rounds;
    if (prevEvForCheck !== null && ev + accuracyEpsilon < prevEvForCheck) {
      ok = false;
      firstViolation = {
        previous_bin: prevBin!,
        previous_ev: parseFloat((prevEvRaw ?? prevEvForCheck).toFixed(6)),
        bin,
        ev: parseFloat(ev.toFixed(6)),
      };
      break;
    }
    prevEvRaw = ev;
    prevEvForCheck = prevEvForCheck === null ? ev : Math.max(prevEvForCheck, ev);
    prevBin = bin;
  }

  return {
    dimension: dim.name,
    epsilon: accuracyEpsilon,
    min_rounds_per_bin: accuracyMinRoundsPerBin,
    region_min_bin: accuracyRegionMinBin,
    ok,
    first_violation: firstViolation,
    ev_per_bin: evPerBin,
    rounds_per_bin: roundsPerBin,
  };
}

// ---------- Insurance State Management ----------
// Separate tracking for insurance bets (independent of regular hand betting)
// Insurance is a side bet that's settled immediately when dealer checks for blackjack.
// Its results should not affect regular hand betting outcomes or bet policy state updates.
type InsuranceState = {
  betAmount: number;
  wasTaken: boolean;
  wasWon: boolean;
  payout: number;
  netResult: number; // payout - bet
  // Bucket tracking for COUNT×DEPTH analysis
  countBin?: string;
  depthBin?: string;
  // Per-deck bucket tracking for normalized analysis
  countPerDeckBin?: string;
};

function createInsuranceState(): InsuranceState {
  return {
    betAmount: 0,
    wasTaken: false,
    wasWon: false,
    payout: 0,
    netResult: 0,
    countBin: undefined,
    depthBin: undefined,
    countPerDeckBin: undefined
  };
}

// Settle insurance bet independently from regular hand settlement
// This ensures insurance results don't contaminate roundNet calculations used for bet policy
function settleInsuranceBet(insuranceState: InsuranceState, dealerHasBlackjack: boolean, betUnits: number): void {
  if (!recordRoundMetrics) return;
  if (!insuranceState.wasTaken) return;
  
  const bet = betUnits / 2; // Insurance is always half of main bet
  insuranceState.betAmount = bet;
  
  if (dealerHasBlackjack) {
    // Insurance wins 2:1
    insuranceState.payout = 2 * bet; // profit-only (2:1); stake is returned outside net.
    insuranceState.wasWon = true;
    insuranceState.netResult = 2 * bet; // profit-only (2:1); stake is returned outside net.
    
    // Update counters
    counters.insurance_wins++;
    counters.insurance_payout_units += insuranceState.payout;
    
    // Legacy variable updates for backward compatibility
    totalInsuranceWagered += bet;
    totalInsuranceWon += insuranceState.payout;
    insuranceBetCount++;
    insuranceWinCount++;
    
    // Update buckets if available
    if (insuranceState.countBin && insuranceState.depthBin) {
      const bucket = insuranceBuckets[insuranceState.countBin][insuranceState.depthBin];
      bucket.wins++;
      bucket.payout_units += insuranceState.payout;
    }
    
    // Update per-deck buckets if available
    if (insuranceState.countPerDeckBin && insuranceState.depthBin) {
      const bucket = insuranceBucketsPerDeck[insuranceState.countPerDeckBin][insuranceState.depthBin];
      bucket.wins++;
      bucket.payout_units += insuranceState.payout;
    }
  } else {
    // Insurance loses
    insuranceState.payout = 0;
    insuranceState.wasWon = false;
    insuranceState.netResult = -bet;
    
    // Legacy variable updates for insurance losses
    totalInsuranceWagered += bet;
    insuranceBetCount++;
  }
  
  // Common counter updates
  counters.insurance_bet_units += bet;
  // Note: insurance_net_units is calculated at summary using corrected formula
  // All insurance net reporting surfaces (counters, debug.insuranceStats, insurance_qa) 
  // now use the same centralized calculation: 1.5 * payout_units - bet_units


  // Update bucket bet units (common for wins and losses)
  if (insuranceState.countBin && insuranceState.depthBin) {
    insuranceBuckets[insuranceState.countBin][insuranceState.depthBin].bet_units += bet;
  }
  
  // Update per-deck bucket bet units (common for wins and losses)
  if (insuranceState.countPerDeckBin && insuranceState.depthBin) {
    insuranceBucketsPerDeck[insuranceState.countPerDeckBin][insuranceState.depthBin].bet_units += bet;
  }

  // Note: insurance_net_units will be calculated at summary using corrected formula

  // Two-ledger accrual: per-event insurance net (+2*bet on win, -bet on loss)
  // sums to exactly the corrected summary formula (1.5*payouts - bets).
  // Feeds getCurrentBalance() and the *_WithInsurance summary fields.
  insuranceNetUnitsAccrued += insuranceState.netResult;
}

// ---------- Insurance Bucket Tracking ----------
// COUNT×DEPTH Insurance Buckets for observability (system-agnostic)
// Tracks insurance performance by count and deck depth for tuning support

type InsuranceBucketEntry = {
  count_bin: string;
  depth_bin: string;
  opportunities: number;
  insured_events: number;
  bet_units: number;
  payout_units: number;
  wins: number;
  peff: number;
  ev_per_unit: number;
};

type InsuranceBucketMeta = {
  countLabel: string;
  countDimension: string;
  countBins: string[];
  depthBins: string[];
};

type InsuranceCalibration = {
  countLabel: string;
  countDimension: string;
  margin: number;
  depthBuckets: Array<{
    depthHi: number;
    depthLo: number;
    countMin: number | null;
  }>;
  source: string;
};

// Fixed bin ranges (no configuration needed)
const COUNT_BINS = ['-inf–0', '1–2', '3–4', '5–6', '7+'];
const DEPTH_BINS = ['(4,6]', '(2,4]', '(0,2]'];

// Per-deck count bins for normalized view
const COUNT_PER_DECK_BINS = ['-inf–0', '0–1', '1–2', '2–3', '3+'];

function getCountBin(count: number): string {
  if (count <= 0) return '-inf–0';
  if (count <= 2) return '1–2';
  if (count <= 4) return '3–4';
  if (count <= 6) return '5–6';
  return '7+';
}

function getDepthBin(decksRemaining: number): string {
  if (decksRemaining > 4) return '(4,6]';
  if (decksRemaining > 2) return '(2,4]';
  return '(0,2]';
}

function getCountBinMinValue(countBin: string): number {
  switch (countBin) {
    case '-inf–0': return Number.NEGATIVE_INFINITY;
    case '1–2': return 1;
    case '3–4': return 3;
    case '5–6': return 5;
    case '7+': return 7;
    default: return 0;
  }
}

function getCountPerDeckBin(countPerDeck: number): string {
  if (countPerDeck <= 0) return '-inf–0';
  if (countPerDeck <= 1) return '0–1';
  if (countPerDeck <= 2) return '1–2';
  if (countPerDeck <= 3) return '2–3';
  return '3+';
}

function getCountPerDeckBinMinValue(countBin: string): number {
  switch (countBin) {
    case '-inf–0': return Number.NEGATIVE_INFINITY;
    case '0–1': return 0;
    case '1–2': return 1;
    case '2–3': return 2;
    case '3+': return 3;
    default: return 0;
  }
}

// Bucket aggregation storage
const insuranceBuckets: Record<string, Record<string, {
  opportunities: number;
  insured_events: number;
  bet_units: number;
  payout_units: number;
  wins: number;
}>> = {};

// Per-deck bucket aggregation storage  
const insuranceBucketsPerDeck: Record<string, Record<string, {
  opportunities: number;
  insured_events: number;
  bet_units: number;
  payout_units: number;
  wins: number;
}>> = {};

// Initialize all bucket combinations
for (const countBin of COUNT_BINS) {
  insuranceBuckets[countBin] = {};
  for (const depthBin of DEPTH_BINS) {
    insuranceBuckets[countBin][depthBin] = {
      opportunities: 0,
      insured_events: 0,
      bet_units: 0,
      payout_units: 0,
      wins: 0
    };
  }
}

// Initialize all per-deck bucket combinations
for (const countBin of COUNT_PER_DECK_BINS) {
  insuranceBucketsPerDeck[countBin] = {};
  for (const depthBin of DEPTH_BINS) {
    insuranceBucketsPerDeck[countBin][depthBin] = {
      opportunities: 0,
      insured_events: 0,
      bet_units: 0,
      payout_units: 0,
      wins: 0
    };
  }
}

// Function to compute insurance bucket table and metadata
function computeInsuranceBucketsOutput(): {
  meta: InsuranceBucketMeta;
  buckets: InsuranceBucketEntry[];
  calibration?: InsuranceCalibration;
} {
  // Meta - use bucket name from existing counting configuration
  const meta: InsuranceBucketMeta = {
    countLabel: bucketing.name,
    countDimension: "native",
    countBins: [...COUNT_BINS],
    depthBins: [...DEPTH_BINS]
  };

  // Generate bucket table with computed stats
  const buckets: InsuranceBucketEntry[] = [];
  
  for (const countBin of COUNT_BINS) {
    for (const depthBin of DEPTH_BINS) {
      const bucket = insuranceBuckets[countBin][depthBin];
      
      // Compute derived stats
      const peff = bucket.bet_units > 0 ? (bucket.payout_units / 2) / bucket.bet_units : 0;
      const ev_per_unit = bucket.bet_units > 0 ? 
        (3 * (bucket.payout_units / 2) / bucket.bet_units) - 1 : 0;
      
      buckets.push({
        count_bin: countBin,
        depth_bin: depthBin,
        opportunities: bucket.opportunities,
        insured_events: bucket.insured_events,
        bet_units: bucket.bet_units,
        payout_units: bucket.payout_units,
        wins: bucket.wins,
        peff: parseFloat(peff.toFixed(6)),
        ev_per_unit: parseFloat(ev_per_unit.toFixed(6))
      });
    }
  }

  // Optional calibration - minimal count per depth achieving peff >= 1/3 + margin
  const calibration = computeInsuranceCalibration(meta.countLabel);

  return { meta, buckets, calibration };
}

// Function to compute per-deck insurance bucket table and metadata
function computeInsuranceBucketsPerDeckOutput(): {
  meta: InsuranceBucketMeta;
  buckets: InsuranceBucketEntry[];
} {
  // Meta - use bucket name from existing counting configuration  
  const meta: InsuranceBucketMeta = {
    countLabel: bucketing.name,
    countDimension: "per_deck",
    countBins: [...COUNT_PER_DECK_BINS],
    depthBins: [...DEPTH_BINS]
  };

  // Generate bucket table with computed stats
  const buckets: InsuranceBucketEntry[] = [];
  
  for (const countBin of COUNT_PER_DECK_BINS) {
    for (const depthBin of DEPTH_BINS) {
      const bucket = insuranceBucketsPerDeck[countBin][depthBin];
      
      // Compute derived stats
      const peff = bucket.bet_units > 0 ? (bucket.payout_units / 2) / bucket.bet_units : 0;
      const ev_per_unit = bucket.bet_units > 0 ? 
        (3 * (bucket.payout_units / 2) / bucket.bet_units) - 1 : 0;
      
      buckets.push({
        count_bin: countBin,
        depth_bin: depthBin,
        opportunities: bucket.opportunities,
        insured_events: bucket.insured_events,
        bet_units: bucket.bet_units,
        payout_units: bucket.payout_units,
        wins: bucket.wins,
        peff: parseFloat(peff.toFixed(6)),
        ev_per_unit: parseFloat(ev_per_unit.toFixed(6))
      });
    }
  }

  return { meta, buckets };
}

function computeInsuranceCalibration(countLabel: string): InsuranceCalibration | undefined {
  const margin = 0.00;
  const threshold = 1/3 + margin;
  
  const depthBuckets: Array<{
    depthHi: number;
    depthLo: number;
    countMin: number | null;
  }> = [];

  // Define depth ranges for calibration
  const depthRanges = [
    { depthHi: 6.0, depthLo: 4.0, depthBin: '(4,6]' },
    { depthHi: 4.0, depthLo: 2.0, depthBin: '(2,4]' },
    { depthHi: 2.0, depthLo: 0.0, depthBin: '(0,2]' }
  ];

  for (const range of depthRanges) {
    let countMin: number | null = null;
    
    // Check each count bin for this depth to find minimum qualifying count
    for (const countBin of COUNT_BINS) {
      const bucket = insuranceBuckets[countBin][range.depthBin];
      if (bucket.bet_units > 0) {
        const peff = (bucket.payout_units / 2) / bucket.bet_units;
        if (peff >= threshold) {
          const minValue = getCountBinMinValue(countBin);
          if (minValue !== Number.NEGATIVE_INFINITY && (countMin === null || minValue < countMin)) {
            countMin = minValue;
          }
        }
      }
    }
    
    depthBuckets.push({
      depthHi: range.depthHi,
      depthLo: range.depthLo,
      countMin
    });
  }

  return {
    countLabel,
    countDimension: "native",
    margin,
    depthBuckets,
    source: "derived_from_debug.insurance_buckets"
  };
}

// Monotone-Safe Calibration Implementation
type MonotoneSafeCalibrationEntry = {
  countDimension: "native" | "per_deck";
  margin: number;
  epsilon: number;
  min_events: number;
  min_bet_units: number;
  depth: { hi: number; lo: number };
  countMin: number | null;
  binsAllowed: string[];
};

// Check if peff values are monotonic within epsilon tolerance
function checkMonotonicity(
  buckets: Array<{ count_bin: string; peff: number; bet_units: number; insured_events: number }>,
  countBins: string[],
  minEvents: number,
  minBetUnits: number,
  eps: number
): { isMonotonic: boolean; eligibleBins: Array<{ count_bin: string; peff: number }> } {
  const eligibleBins: Array<{ count_bin: string; peff: number }> = [];
  
  // Filter to eligible bins based on criteria
  for (const bin of countBins) {
    const bucket = buckets.find(b => b.count_bin === bin);
    if (bucket && (bucket.insured_events >= minEvents || bucket.bet_units >= minBetUnits)) {
      eligibleBins.push({ count_bin: bin, peff: bucket.peff });
    }
  }
  
  // Check monotonicity: peff should be non-decreasing within epsilon tolerance
  let isMonotonic = true;
  for (let i = 1; i < eligibleBins.length; i++) {
    if (eligibleBins[i].peff < eligibleBins[i-1].peff - eps) {
      isMonotonic = false;
      break;
    }
  }
  
  return { isMonotonic, eligibleBins };
}

// Build monotone-safe calibration for both dimensions
function computeMonotoneSafeCalibration(): MonotoneSafeCalibrationEntry[] {
  const margin = 0.01;
  const eps = 0.005;
  const minEvents = 500;
  const minBetUnits = 1000;
  const threshold = 1/3 + margin;
  
  const results: MonotoneSafeCalibrationEntry[] = [];
  
  // Define depth ranges
  const depthRanges = [
    { hi: 6.0, lo: 4.0, depthBin: '(4,6]' },
    { hi: 4.0, lo: 2.0, depthBin: '(2,4]' },
    { hi: 2.0, lo: 0.0, depthBin: '(0,2]' }
  ];
  
  // Process both native and per-deck dimensions
  const dimensions = [
    {
      name: "native" as const,
      buckets: (() => {
        const buckets: Array<{ count_bin: string; depth_bin: string; peff: number; bet_units: number; insured_events: number }> = [];
        for (const countBin of COUNT_BINS) {
          for (const depthBin of DEPTH_BINS) {
            const bucket = insuranceBuckets[countBin][depthBin];
            const peff = bucket.bet_units > 0 ? (bucket.payout_units / 2) / bucket.bet_units : 0;
            buckets.push({
              count_bin: countBin,
              depth_bin: depthBin,
              peff,
              bet_units: bucket.bet_units,
              insured_events: bucket.insured_events
            });
          }
        }
        return buckets;
      })(),
      countBins: COUNT_BINS,
      getMinValue: getCountBinMinValue
    },
    {
      name: "per_deck" as const,
      buckets: (() => {
        const buckets: Array<{ count_bin: string; depth_bin: string; peff: number; bet_units: number; insured_events: number }> = [];
        for (const countBin of COUNT_PER_DECK_BINS) {
          for (const depthBin of DEPTH_BINS) {
            const bucket = insuranceBucketsPerDeck[countBin][depthBin];
            const peff = bucket.bet_units > 0 ? (bucket.payout_units / 2) / bucket.bet_units : 0;
            buckets.push({
              count_bin: countBin,
              depth_bin: depthBin,
              peff,
              bet_units: bucket.bet_units,
              insured_events: bucket.insured_events
            });
          }
        }
        return buckets;
      })(),
      countBins: COUNT_PER_DECK_BINS,
      getMinValue: getCountPerDeckBinMinValue
    }
  ];
  
  for (const dimension of dimensions) {
    for (const range of depthRanges) {
      // Get buckets for this depth
      const depthBuckets = dimension.buckets.filter(b => b.depth_bin === range.depthBin);
      
      // Check monotonicity
      const { isMonotonic, eligibleBins } = checkMonotonicity(
        depthBuckets,
        dimension.countBins,
        minEvents,
        minBetUnits,
        eps
      );
      
      let countMin: number | null = null;
      let binsAllowed: string[] = [];
      
      if (isMonotonic) {
        // Find minimal count where all higher bins meet threshold
        for (let i = 0; i < eligibleBins.length; i++) {
          const allHigherMeetThreshold = eligibleBins.slice(i).every(bin => bin.peff >= threshold);
          if (allHigherMeetThreshold && eligibleBins[i].peff >= threshold) {
            const minValue = dimension.getMinValue(eligibleBins[i].count_bin);
            if (minValue !== Number.NEGATIVE_INFINITY) {
              countMin = minValue;
              break;
            }
          }
        }
      } else {
        // Non-monotonic: create allow-list of bins that meet threshold
        binsAllowed = eligibleBins
          .filter(bin => bin.peff >= threshold)
          .map(bin => bin.count_bin);
      }
      
      results.push({
        countDimension: dimension.name,
        margin,
        epsilon: eps,
        min_events: minEvents,
        min_bet_units: minBetUnits,
        depth: { hi: range.hi, lo: range.lo },
        countMin,
        binsAllowed
      });
    }
  }
  
  return results;
}

// ---------- Insurance Monotonicity QA ----------
// Finalize-time monotonicity check for insurance buckets

// Constants for monotonicity QA
const MIN_EVENTS = 500;
const MIN_BET_UNITS = 1000;
const EPS = 0.005;

type MonotonicityViolation = {
  from_count_bin: string;
  to_count_bin: string;
  peff_from: number;
  peff_to: number;
};

type MonotonicityResult = {
  depth_bin: string;
  ok: boolean;
  epsilon: number;
  min_events: number;
  min_bet_units: number;
  eligible_bins: Array<{
    count_bin: string;
    peff: number;
  }>;
  first_violation?: MonotonicityViolation;
  violations: number;
};

function computeInsuranceMonotonicityQA(buckets: InsuranceBucketEntry[]): {
  monotonicity: MonotonicityResult[];
  warning?: string;
} {
  const results: MonotonicityResult[] = [];
  let hasAnyViolation = false;

  // Process each depth bin
  for (const depthBin of DEPTH_BINS) {
    // Filter buckets for this depth
    const depthBuckets = buckets.filter(b => b.depth_bin === depthBin);
    
    // Filter eligible bins based on thresholds
    const eligibleBuckets = depthBuckets.filter(b => 
      b.insured_events >= MIN_EVENTS || b.bet_units >= MIN_BET_UNITS
    );
    
    // Sort by count bin order (same as COUNT_BINS order)
    eligibleBuckets.sort((a, b) => {
      return COUNT_BINS.indexOf(a.count_bin) - COUNT_BINS.indexOf(b.count_bin);
    });

    const result: MonotonicityResult = {
      depth_bin: depthBin,
      ok: true,
      epsilon: EPS,
      min_events: MIN_EVENTS,
      min_bet_units: MIN_BET_UNITS,
      eligible_bins: eligibleBuckets.map(b => ({
        count_bin: b.count_bin,
        peff: b.peff
      })),
      violations: 0
    };

    // Check monotonicity if we have at least 2 eligible bins
    if (eligibleBuckets.length >= 2) {
      for (let i = 1; i < eligibleBuckets.length; i++) {
        const prevBucket = eligibleBuckets[i - 1];
        const currBucket = eligibleBuckets[i];
        
        // Check if current peff + EPS < previous peff (violation)
        if (currBucket.peff + EPS < prevBucket.peff) {
          result.ok = false;
          result.violations++;
          
          // Record first violation
          if (!result.first_violation) {
            result.first_violation = {
              from_count_bin: prevBucket.count_bin,
              to_count_bin: currBucket.count_bin,
              peff_from: prevBucket.peff,
              peff_to: currBucket.peff
            };
          }
        }
      }
    }

    if (!result.ok) {
      hasAnyViolation = true;
    }

    results.push(result);
  }

  const output: {
    monotonicity: MonotonicityResult[];
    warning?: string;
  } = { monotonicity: results };

  if (hasAnyViolation) {
    // Collect all depth bins with violations in configured bin order
    const failingDepths = results
      .filter(r => !r.ok)
      .map(r => r.depth_bin);
    
    const list = failingDepths.join(', ');
    output.warning = `Non-monotone peff in ${list}; verify snapshot timing/binning or raise thresholds.`;
  }

  return output;
}

// ---------- Round-Level Instrumentation ----------
// Round-scoped fields (reset at round start)
let did_split_this_round = false;
let split_depth_this_round = 0;
let initial_pair_flag = false;
let initial_pair_rank: string | null = null;

// Run-aggregated counters for instrumentation
let rounds_with_split = 0;
let initial_pairs_total = 0;
let split_events_without_pair = 0;
const split_depth_histogram: number[] = [0, 0, 0, 0, 0, 0]; // bins for 0,1,2,3,4,5+
const initial_pairs_by_rank: Record<string, number> = {
  'A': 0, '2': 0, '3': 0, '4': 0, '5': 0, '6': 0, '7': 0, '8': 0, '9': 0, 'T': 0
};

// ---------- CSV Logging Setup ----------
let csvFile: any = null;
let csvWriter: any = null;
if (csvPath) {
  csvFile = fs.createWriteStream(path.resolve(csvPath), { flags: 'w' });
  // Write CSV header
  csvFile.write('round,initial_pair_flag,initial_pair_rank,did_split_this_round,split_depth_this_round\n');
}

type BucketAgg = { rounds: number; sumNetUnits: number; totalBetUnits: number; handsTotal: number; sumNetUnitsSq: number };
type EvByBucketRow = {
  bucket: number;
  rounds: number;
  handsTotal: number;
  sumNetUnits: number;
  sumNetUnitsSq: number;
  totalBetUnits: number;
  evPerHandUnits: number;
  avgBetUnits: number;
  sdPerHandUnits: number;
};
function emptyBucketAgg(): BucketAgg {
  return { rounds: 0, sumNetUnits: 0, totalBetUnits: 0, handsTotal: 0, sumNetUnitsSq: 0 };
}
function bumpBucketAgg(agg: BucketAgg, roundNet: number, betUnits: number, hands: number): void {
  agg.rounds++;
  agg.sumNetUnits += roundNet;
  agg.sumNetUnitsSq += roundNet * roundNet;
  agg.totalBetUnits += betUnits;
  agg.handsTotal += hands;
}
function buildBucketAggRows(entries: Iterable<[number, BucketAgg]>): EvByBucketRow[] {
  return Array.from(entries).sort((a, b) => a[0] - b[0]).map(([b, agg]) => {
    const eph = agg.handsTotal ? agg.sumNetUnits / agg.handsTotal : 0;
    const avgBetUnits = agg.rounds ? agg.totalBetUnits / agg.rounds : 0;
    const variance = agg.handsTotal > 1
      ? (agg.sumNetUnitsSq - (agg.sumNetUnits * agg.sumNetUnits / agg.handsTotal)) / (agg.handsTotal - 1)
      : 0;
    const sdPerHandUnits = Math.sqrt(Math.max(0, variance));
    return {
      bucket: b,
      rounds: agg.rounds,
      handsTotal: agg.handsTotal,
      sumNetUnits: agg.sumNetUnits,
      sumNetUnitsSq: agg.sumNetUnitsSq,
      totalBetUnits: agg.totalBetUnits,
      evPerHandUnits: parseFloat(eph.toFixed(6)),
      avgBetUnits: parseFloat(avgBetUnits.toFixed(3)),
      sdPerHandUnits: parseFloat(sdPerHandUnits.toFixed(6))
    };
  });
}
const evByBucket: Record<number, BucketAgg> = {};
for (let b = bucketing.range.min; b <= bucketing.range.max; b++) {
  evByBucket[b] = emptyBucketAgg();
}
const rawTcEvByBucket: Map<number, BucketAgg> = new Map();
function buildEvByBucketRows(bucketAggs: Record<number, BucketAgg>): EvByBucketRow[] {
  return buildBucketAggRows(Object.keys(bucketAggs).map((k): [number, BucketAgg] => [Number(k), bucketAggs[Number(k)]]));
}
function buildRawTcEvByBucketRows(): EvByBucketRow[] {
  return buildBucketAggRows(rawTcEvByBucket.entries());
}
function bumpRawTcEvByBucket(rawTcBucket: number, roundNet: number, betUnits: number, hands: number): void {
  let agg = rawTcEvByBucket.get(rawTcBucket);
  if (!agg) {
    agg = emptyBucketAgg();
    rawTcEvByBucket.set(rawTcBucket, agg);
  }
  bumpBucketAgg(agg, roundNet, betUnits, hands);
}

type BucketDremCrossTabCell = { rounds: number; sumNetUnits: number; sumNetUnitsSq: number; totalBetUnits: number; handsTotal: number };
function emptyBucketDremCrossTabCell(): BucketDremCrossTabCell {
  return { rounds: 0, sumNetUnits: 0, sumNetUnitsSq: 0, totalBetUnits: 0, handsTotal: 0 };
}
function buildBucketDremCrossTabRows(cells: Map<string, BucketDremCrossTabCell>) {
  return Array.from(cells.entries()).map(([key, cell]) => {
    const [bucketStr, dremStr] = key.split('|');
    const bucket = Number(bucketStr);
    const dremSlot = Number(dremStr);
    const evPerHandUnits = cell.handsTotal ? cell.sumNetUnits / cell.handsTotal : 0;
    const avgBetUnits = cell.rounds ? cell.totalBetUnits / cell.rounds : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    const sdPerHandUnits = Math.sqrt(Math.max(0, variance));
    return {
      bucket,
      dremSlot: parseFloat(dremSlot.toFixed(4)),
      rounds: cell.rounds,
      handsTotal: cell.handsTotal,
      sumNetUnits: cell.sumNetUnits,
      sumNetUnitsSq: cell.sumNetUnitsSq,
      totalBetUnits: cell.totalBetUnits,
      evPerHandUnits: parseFloat(evPerHandUnits.toFixed(6)),
      avgBetUnits: parseFloat(avgBetUnits.toFixed(3)),
      sdPerHandUnits: parseFloat(sdPerHandUnits.toFixed(6)),
    };
  }).sort((a, b) => a.bucket !== b.bucket ? a.bucket - b.bucket : a.dremSlot - b.dremSlot);
}
function emptyNormalizedRankHistogram(): Record<string, number> {
  return {
    A: 0,
    '2': 0,
    '3': 0,
    '4': 0,
    '5': 0,
    '6': 0,
    '7': 0,
    '8': 0,
    '9': 0,
    T: 0,
  };
}
function emptyDealerUpcardHistogram(): Record<string, number> {
  return emptyNormalizedRankHistogram();
}
function emptyDealerFinalHistogram(): Record<string, number> {
  return {
    BJ: 0,
    bust: 0,
    '17': 0,
    '18': 0,
    '19': 0,
    '20': 0,
    '21': 0,
    no_play: 0,
  };
}
function emptyActionTapRecordWithNoDecision(): ActionTapRecordWithNoDecision {
  return { hit: 0, stand: 0, double: 0, split: 0, surrender: 0, no_decision: 0 };
}
type HotCellCompositionAgg = BucketDremCrossTabCell & {
  sumRemainingAces: number;
  sumRemainingTens: number;
  sumRemainingLow: number;
  sumRemainingNeutral: number;
  sumRemainingByRank: Record<string, number>;
  playerNaturalRounds: number;
  dealerNaturalRounds: number;
  naturalPushRounds: number;
  insuranceOfferedRounds: number;
  insuranceTakenRounds: number;
  insuranceWonRounds: number;
  insuranceNetUnits: number;
  roundsWithSplit: number;
  splitEvents: number;
  roundsWithDouble: number;
  doubledHands: number;
  roundsWithSurrender: number;
  surrenderedHands: number;
  dealerUpcardHistogram: Record<string, number>;
  firstActionHistogram: ActionTapRecordWithNoDecision;
  startRcHistogram: Record<string, number>;
  initialStateHistogram: Record<string, number>;
};
type HotCellStateOutcomeAgg = BucketDremCrossTabCell & {
  firstActionHistogram: ActionTapRecordWithNoDecision;
  startRcHistogram: Record<string, number>;
  sumRemainingByRank: Record<string, number>;
  dealerHoleHistogram: Record<string, number>;
  dealerFinalHistogram: Record<string, number>;
};
type HotStateCompositionSignatureAgg = BucketDremCrossTabCell & {
  remainingByRank: Record<string, number>;
  remainingByRankSignature: string;
  remainingByRankHash: string;
  startRcHistogram: Record<string, number>;
  dealerHoleHistogram: Record<string, number>;
  dealerFinalHistogram: Record<string, number>;
  workerHistogram: Record<string, number>;
};
type RoundAuditLastRound = {
  round: number;
  startRC: number;
  startBucket: number;
  startRawTcBucket: number;
  decksRemainingAtStart: number;
  shoePtrStart: number;
  shoePtrEnd: number;
  endRC: number;
  units: number;
  roundNet: number;
  hands: number;
  splitEvents: number;
  doubledHands: number;
  surrenderedHands: number;
  firstAction: string;
  playerInitial: string;
  shadowInitialCardsKeys: string[];
  dealerInitial: string;
  initialDealSequenceKey: string;
  dealerFinal: string;
  playerNatural: boolean;
  dealerNatural: boolean;
};
type RoundAuditCheckpoint = {
  seed: number;
  workerId: number;
  round: number;
  roundsAudited: number;
  hashA: number;
  hashB: number;
  lastRound: RoundAuditLastRound | null;
};
function emptyHotCellCompositionAgg(): HotCellCompositionAgg {
  return {
    ...emptyBucketDremCrossTabCell(),
    sumRemainingAces: 0,
    sumRemainingTens: 0,
    sumRemainingLow: 0,
    sumRemainingNeutral: 0,
    sumRemainingByRank: emptyNormalizedRankHistogram(),
    playerNaturalRounds: 0,
    dealerNaturalRounds: 0,
    naturalPushRounds: 0,
    insuranceOfferedRounds: 0,
    insuranceTakenRounds: 0,
    insuranceWonRounds: 0,
    insuranceNetUnits: 0,
    roundsWithSplit: 0,
    splitEvents: 0,
    roundsWithDouble: 0,
    doubledHands: 0,
    roundsWithSurrender: 0,
    surrenderedHands: 0,
    dealerUpcardHistogram: emptyDealerUpcardHistogram(),
    firstActionHistogram: emptyActionTapRecordWithNoDecision(),
    startRcHistogram: {},
    initialStateHistogram: {},
  };
}
function emptyHotCellStateOutcomeAgg(): HotCellStateOutcomeAgg {
  return {
    ...emptyBucketDremCrossTabCell(),
    firstActionHistogram: emptyActionTapRecordWithNoDecision(),
    startRcHistogram: {},
    sumRemainingByRank: emptyNormalizedRankHistogram(),
    dealerHoleHistogram: emptyNormalizedRankHistogram(),
    dealerFinalHistogram: emptyDealerFinalHistogram(),
  };
}
function buildRemainingByRankSignature(remainingByRank: Record<string, number>): string {
  return NORMALIZED_RANK_ORDER.map(rank => String(remainingByRank[rank] || 0)).join(',');
}
function hashRemainingByRankSignature(signature: string): string {
  return createHash('sha1').update(signature).digest('hex').slice(0, 12);
}
function emptyHotStateCompositionSignatureAgg(
  remainingByRank: Record<string, number>,
  remainingByRankSignature: string,
): HotStateCompositionSignatureAgg {
  return {
    ...emptyBucketDremCrossTabCell(),
    remainingByRank: { ...remainingByRank },
    remainingByRankSignature,
    remainingByRankHash: hashRemainingByRankSignature(remainingByRankSignature),
    startRcHistogram: {},
    dealerHoleHistogram: emptyNormalizedRankHistogram(),
    dealerFinalHistogram: emptyDealerFinalHistogram(),
    workerHistogram: {},
  };
}
function buildHotCellCompositionRows(cells: Map<string, HotCellCompositionAgg>) {
  return Array.from(cells.entries()).map(([key, cell]) => {
    const [bucketStr, dremStr] = key.split('|');
    const bucket = Number(bucketStr);
    const dremSlot = Number(dremStr);
    const evPerHandUnits = cell.handsTotal ? cell.sumNetUnits / cell.handsTotal : 0;
    const avgBetUnits = cell.rounds ? cell.totalBetUnits / cell.rounds : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    const sdPerHandUnits = Math.sqrt(Math.max(0, variance));
    return {
      bucket,
      dremSlot: parseFloat(dremSlot.toFixed(4)),
      rounds: cell.rounds,
      handsTotal: cell.handsTotal,
      sumNetUnits: cell.sumNetUnits,
      sumNetUnitsSq: cell.sumNetUnitsSq,
      totalBetUnits: cell.totalBetUnits,
      evPerHandUnits: parseFloat(evPerHandUnits.toFixed(6)),
      avgBetUnits: parseFloat(avgBetUnits.toFixed(3)),
      sdPerHandUnits: parseFloat(sdPerHandUnits.toFixed(6)),
      sumRemainingAces: cell.sumRemainingAces,
      sumRemainingTens: cell.sumRemainingTens,
      sumRemainingLow: cell.sumRemainingLow,
      sumRemainingNeutral: cell.sumRemainingNeutral,
      avgRemainingAces: parseFloat((cell.rounds > 0 ? cell.sumRemainingAces / cell.rounds : 0).toFixed(6)),
      avgRemainingTens: parseFloat((cell.rounds > 0 ? cell.sumRemainingTens / cell.rounds : 0).toFixed(6)),
      avgRemainingLow: parseFloat((cell.rounds > 0 ? cell.sumRemainingLow / cell.rounds : 0).toFixed(6)),
      avgRemainingNeutral: parseFloat((cell.rounds > 0 ? cell.sumRemainingNeutral / cell.rounds : 0).toFixed(6)),
      sumRemainingByRank: { ...cell.sumRemainingByRank },
      avgRemainingByRank: Object.fromEntries(
        Object.entries(cell.sumRemainingByRank).map(([rank, value]) => [
          rank,
          parseFloat((cell.rounds > 0 ? value / cell.rounds : 0).toFixed(6)),
        ])
      ),
      playerNaturalRounds: cell.playerNaturalRounds,
      dealerNaturalRounds: cell.dealerNaturalRounds,
      naturalPushRounds: cell.naturalPushRounds,
      insuranceOfferedRounds: cell.insuranceOfferedRounds,
      insuranceTakenRounds: cell.insuranceTakenRounds,
      insuranceWonRounds: cell.insuranceWonRounds,
      insuranceNetUnits: cell.insuranceNetUnits,
      roundsWithSplit: cell.roundsWithSplit,
      splitEvents: cell.splitEvents,
      roundsWithDouble: cell.roundsWithDouble,
      doubledHands: cell.doubledHands,
      roundsWithSurrender: cell.roundsWithSurrender,
      surrenderedHands: cell.surrenderedHands,
      dealerUpcardHistogram: { ...cell.dealerUpcardHistogram },
      firstActionHistogram: { ...cell.firstActionHistogram },
      startRcHistogram: { ...cell.startRcHistogram },
      initialStateHistogram: { ...cell.initialStateHistogram },
    };
  }).sort((a, b) => a.bucket !== b.bucket ? a.bucket - b.bucket : a.dremSlot - b.dremSlot);
}
function buildHotCellStateOutcomeRows(cells: Map<string, HotCellStateOutcomeAgg>) {
  return Array.from(cells.entries()).map(([key, cell]) => {
    const [bucketStr, dremStr, initialStateKey] = key.split('|');
    const bucket = Number(bucketStr);
    const dremSlot = Number(dremStr);
    const evPerHandUnits = cell.handsTotal ? cell.sumNetUnits / cell.handsTotal : 0;
    const avgBetUnits = cell.rounds ? cell.totalBetUnits / cell.rounds : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    const sdPerHandUnits = Math.sqrt(Math.max(0, variance));
    return {
      bucket,
      dremSlot: parseFloat(dremSlot.toFixed(4)),
      initialStateKey,
      rounds: cell.rounds,
      handsTotal: cell.handsTotal,
      sumNetUnits: cell.sumNetUnits,
      sumNetUnitsSq: cell.sumNetUnitsSq,
      totalBetUnits: cell.totalBetUnits,
      evPerHandUnits: parseFloat(evPerHandUnits.toFixed(6)),
      avgBetUnits: parseFloat(avgBetUnits.toFixed(3)),
      sdPerHandUnits: parseFloat(sdPerHandUnits.toFixed(6)),
      firstActionHistogram: { ...cell.firstActionHistogram },
      startRcHistogram: { ...cell.startRcHistogram },
      sumRemainingByRank: { ...cell.sumRemainingByRank },
      avgRemainingByRank: Object.fromEntries(
        Object.entries(cell.sumRemainingByRank).map(([rank, value]) => [
          rank,
          parseFloat((cell.rounds > 0 ? value / cell.rounds : 0).toFixed(6)),
        ])
      ),
      dealerHoleHistogram: { ...cell.dealerHoleHistogram },
      dealerFinalHistogram: { ...cell.dealerFinalHistogram },
    };
  }).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : a.initialStateKey.localeCompare(b.initialStateKey)
  ));
}
function buildHotStateCompositionSignatureRows(cells: Map<string, HotStateCompositionSignatureAgg>) {
  return Array.from(cells.entries()).map(([key, cell]) => {
    const [bucketStr, dremStr, initialStateKey] = key.split('|', 3);
    const bucket = Number(bucketStr);
    const dremSlot = Number(dremStr);
    const evPerHandUnits = cell.handsTotal ? cell.sumNetUnits / cell.handsTotal : 0;
    const avgBetUnits = cell.rounds ? cell.totalBetUnits / cell.rounds : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    const sdPerHandUnits = Math.sqrt(Math.max(0, variance));
    return {
      bucket,
      dremSlot: parseFloat(dremSlot.toFixed(4)),
      initialStateKey,
      remainingByRankSignature: cell.remainingByRankSignature,
      remainingByRankHash: cell.remainingByRankHash,
      remainingByRank: { ...cell.remainingByRank },
      rounds: cell.rounds,
      handsTotal: cell.handsTotal,
      sumNetUnits: cell.sumNetUnits,
      sumNetUnitsSq: cell.sumNetUnitsSq,
      totalBetUnits: cell.totalBetUnits,
      evPerHandUnits: parseFloat(evPerHandUnits.toFixed(6)),
      avgBetUnits: parseFloat(avgBetUnits.toFixed(3)),
      sdPerHandUnits: parseFloat(sdPerHandUnits.toFixed(6)),
      startRcHistogram: { ...cell.startRcHistogram },
      dealerHoleHistogram: { ...cell.dealerHoleHistogram },
      dealerFinalHistogram: { ...cell.dealerFinalHistogram },
      workerHistogram: { ...cell.workerHistogram },
    };
  }).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : a.initialStateKey !== b.initialStateKey ? a.initialStateKey.localeCompare(b.initialStateKey)
    : a.remainingByRankHash.localeCompare(b.remainingByRankHash)
  ));
}
type HotCellTarget = { bucket: number; dremSlot: number };
function parseHotCellTargetsEnv(value: string | undefined): HotCellTarget[] | null {
  if (!value || !value.trim()) return null;
  const unique = new Map<string, HotCellTarget>();
  for (const rawPart of value.split(',')) {
    const trimmed = rawPart.trim();
    if (!trimmed) continue;
    const pieces = trimmed.split(':').map(piece => piece.trim());
    if (pieces.length !== 2) {
      fail(`Invalid BJW_HOT_CELL_TARGETS entry "${trimmed}". Expected bucket:dremSlot`);
    }
    const bucket = Number(pieces[0]);
    const dremSlot = Number(pieces[1]);
    if (!Number.isInteger(bucket) || !Number.isFinite(dremSlot) || dremSlot <= 0) {
      fail(`Invalid BJW_HOT_CELL_TARGETS entry "${trimmed}". Expected integer bucket and positive dremSlot`);
    }
    unique.set(`${bucket}|${dremSlot}`, { bucket, dremSlot });
  }
  if (unique.size === 0) {
    fail('BJW_HOT_CELL_TARGETS was set but contained no valid targets');
  }
  return Array.from(unique.values()).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket : a.dremSlot - b.dremSlot
  ));
}
const DEFAULT_HOT_CELL_TARGETS: HotCellTarget[] = [
  { bucket: 10, dremSlot: 2.0 },
  { bucket: 10, dremSlot: 2.5 },
  { bucket: 11, dremSlot: 1.5 },
  { bucket: 12, dremSlot: 1.5 },
  { bucket: 13, dremSlot: 1.5 },
  { bucket: 14, dremSlot: 1.5 },
  { bucket: 15, dremSlot: 1.5 },
];
const DEFAULT_HOT_STATE_TRACE_TARGETS = [
  'H11vT',
  'H10vT',
  'H12vT',
  'H13vT',
  'H15vT',
  'H17vT',
  'H20vT',
  'PAAvT',
] as const;
const hotCellTargetsOverride = parseHotCellTargetsEnv(process.env.BJW_HOT_CELL_TARGETS);
const hotStateTraceTargetsOverride = parseStringListEnv(process.env.BJW_HOT_STATE_TRACE_TARGETS, 'BJW_HOT_STATE_TRACE_TARGETS');
const focusedStateTraceTargetsOverride = parseFocusedStateTraceTargetsEnv(process.env.BJW_FOCUSED_STATE_TRACE_TARGETS);
const enableHotStateCompositionSignatures = !envFlag('BJW_DISABLE_HOT_STATE_SIGNATURES');
const HOT_CELL_TARGETS: HotCellTarget[] = hotCellTargetsOverride ?? DEFAULT_HOT_CELL_TARGETS;
const HOT_STATE_TRACE_TARGETS: string[] = hotStateTraceTargetsOverride ?? [...DEFAULT_HOT_STATE_TRACE_TARGETS];
const FOCUSED_STATE_TRACE_TARGETS: FocusedStateTraceTarget[] = focusedStateTraceTargetsOverride ?? [];
const enableFreshShoeTopProbe = envFlag('BJW_ENABLE_FRESH_SHOE_TOP_PROBE');
const enableMatchedDepthTopProbe = envFlag('BJW_ENABLE_MATCHED_DEPTH_TOP_PROBE');
const matchedDepthFixedPositions = parseNonNegativeIntegerListEnv(
  process.env.BJW_MATCHED_DEPTH_FIXED_POSITIONS,
  'BJW_MATCHED_DEPTH_FIXED_POSITIONS',
);
const matchedDepthSplitPtrMin = Math.max(0, Math.trunc(envNumber('BJW_MATCHED_DEPTH_SPLIT_PTR_MIN', 0)));
const matchedDepthSplitPtrMax = Math.max(matchedDepthSplitPtrMin, Math.trunc(envNumber('BJW_MATCHED_DEPTH_SPLIT_PTR_MAX', matchedDepthSplitPtrMin)));
const hotCellTargetSource = hotCellTargetsOverride ? 'env:BJW_HOT_CELL_TARGETS' : 'default';
const hotStateTraceTargetSource = hotStateTraceTargetsOverride ? 'env:BJW_HOT_STATE_TRACE_TARGETS' : 'default';
const focusedStateTraceTargetSource = focusedStateTraceTargetsOverride ? 'env:BJW_FOCUSED_STATE_TRACE_TARGETS' : 'disabled';
const hotCellTargetKeys = new Set<string>(HOT_CELL_TARGETS.map(target => `${target.bucket}|${target.dremSlot}`));
const hotStateTraceTargetKeys = new Set<string>(HOT_STATE_TRACE_TARGETS);
const focusedStateTraceTargetKeys = new Set<string>(FOCUSED_STATE_TRACE_TARGETS.map(
  target => `${target.bucket}|${target.dremSlot}|${target.initialStateKey}`
));
function isHotCellTarget(bucket: number, dremSlot: number): boolean {
  return hotCellTargetKeys.has(`${bucket}|${dremSlot}`);
}
function isFocusedStateTraceTarget(bucket: number, dremSlot: number, initialStateKey: string | null): boolean {
  if (!initialStateKey) return false;
  return focusedStateTraceTargetKeys.has(`${bucket}|${dremSlot}|${initialStateKey}`);
}

// Per-(TC bucket, quantized d_rem slot) cross-tab. Used to investigate the parity oscillation
// in per-TC EV observed at high true counts in BJA Ch 10 probes. Key format: `${bucket}|${dremSlot}`.
// d_rem slot is the quantized decks-remaining at bet decision (already in half-deck/quarter-deck/etc.
// increments per `tc_divisor_mode`, so storing as-is preserves exact slot identity).
const tcByDremCrossTab: Map<string, BucketDremCrossTabCell> = new Map();
const rawTcByDremCrossTab: Map<string, BucketDremCrossTabCell> = new Map();
// Depth-stratified evByBucket: same buckets as evByBucket (clamped/canonical), cross-tabbed with quantized decksRemaining.
// Enables depth-conditional EV-by-bucket analysis (needed for honest pivot derivation on unbalanced counts).
// Unconditionally emitted (no telemetry flag) — small footprint relative to evByBucket.
const evByBucketByDrem: Map<string, BucketDremCrossTabCell> = new Map();
function bumpEvByBucketByDrem(bucket: number, dremSlot: number, roundNet: number, betUnits: number, hands: number) {
  const key = `${bucket}|${dremSlot}`;
  let cell = evByBucketByDrem.get(key);
  if (!cell) {
    cell = emptyBucketDremCrossTabCell();
    evByBucketByDrem.set(key, cell);
  }
  cell.rounds += 1;
  cell.sumNetUnits += roundNet;
  cell.sumNetUnitsSq += roundNet * roundNet;
  cell.totalBetUnits += betUnits;
  cell.handsTotal += hands;
}
const hotCellComposition: Map<string, HotCellCompositionAgg> = new Map();
const hotCellStateOutcome: Map<string, HotCellStateOutcomeAgg> = new Map();
const hotStateCompositionSignatures: Map<string, HotStateCompositionSignatureAgg> = new Map();
const HOT_STATE_TRACE_SAMPLE_LIMIT_PER_SEGMENT = 25;
const hotStateTraceSamples: HotStateTraceSample[] = [];
const hotStateTraceSampleCounts: Map<string, number> = new Map();
const freshShoeTopProbe = {
  shoesObserved: 0,
  shortShoesSkipped: 0,
  postBurnPosition0Ranks: emptyNormalizedRankHistogram(),
  postBurnPosition1Ranks: emptyNormalizedRankHistogram(),
  orderedPairHistogram: {} as Record<string, number>,
};
const matchedDepthTopProbe = {
  fixedPositionBuckets: Object.fromEntries(
    matchedDepthFixedPositions.map(position => [String(position), emptyTopOfShoeProbeBucket()])
  ) as Record<string, ReturnType<typeof emptyTopOfShoeProbeBucket>>,
  leftSplitSiteBucket: emptyTopOfShoeProbeBucket(),
  rightSplitSiteBucket: emptyTopOfShoeProbeBucket(),
};
recordFreshShoeTopProbeForCurrentShoe();
recordMatchedDepthFixedProbeForCurrentShoe();
const FOCUSED_STATE_TRACE_SAMPLE_LIMIT_PER_TARGET_SEGMENT_PER_WORKER = Math.max(
  1,
  Math.floor(envNumber('BJW_FOCUSED_STATE_TRACE_SAMPLE_LIMIT_PER_TARGET_SEGMENT_PER_WORKER', 250))
);
const focusedStateTraceRowsByKey: Map<string, FocusedStateTraceRow[]> = new Map();
const focusedStateTraceSeenCounts: Map<string, number> = new Map();
const focusedStateTraceSamplingRng = mulberry32(((effectiveRandom.type === 'prng' ? effectiveRandom.seed : 12345) ^ 0x5bf03635) >>> 0);
// v7d dealer-outcome telemetry: key "<bucket>|<upClass>" -> outcome -> count.
// Outcomes: bust, 17, 18, 19, 20, 21, natural. Populated only when
// --enable-dealer-outcome-telemetry; emitted as dealerOutcomeStats.
const dealerOutcomeStats: Record<string, Record<string, number>> = {};

function recordDealerOutcome(bucket: number, dealerCards: Card[], wasNatural: boolean): void {
  const up = dealerCards[0] ? upNorm(dealerCards[0].r) : '?';
  const total = handTotal(dealerCards).total;
  // In no-peek games (dealer_peek_mode 'none') the peek logic never
  // sets dealerNatural, so classify a two-card 21 as natural from the
  // cards themselves (Codex P2, 2026-08-01). Identical to wasNatural
  // in peek games — a two-card dealer 21 there IS the peeked natural.
  const isNatural = wasNatural || (dealerCards.length === 2 && total === 21);
  const outcome = isNatural ? 'natural' : (total > 21 ? 'bust' : String(total));
  const key = `${bucket}|${up}`;
  const cell = dealerOutcomeStats[key] || (dealerOutcomeStats[key] = {});
  cell[outcome] = (cell[outcome] || 0) + 1;
}

let roundAuditHashA = 0x811c9dc5;
let roundAuditHashB = 0x9e3779b9;
let roundAuditRounds = 0;
let roundAuditLastRound: RoundAuditLastRound | null = null;
const roundAuditCheckpoints: RoundAuditCheckpoint[] = [];

function roundAuditMixInt(value: number): void {
  const normalized = Number.isFinite(value) ? Math.trunc(value) : 0;
  roundAuditHashA = Math.imul(roundAuditHashA ^ normalized, 16777619) >>> 0;
  roundAuditHashB = (Math.imul(roundAuditHashB ^ normalized, 2246822519) + 3266489917) >>> 0;
}

function roundAuditMixString(value: string): void {
  roundAuditMixInt(value.length);
  for (let i = 0; i < value.length; i++) {
    roundAuditMixInt(value.charCodeAt(i));
  }
}

function cardAuditKey(card: Card): string {
  return `${card.r}${card.s}`;
}

function cardsAuditKey(cards: Card[]): string {
  return cards.map(cardAuditKey).join(',');
}

function buildInitialDealSequenceKey(
  playerInitialCards: Card[],
  shadowInitialCardsBySeat: Card[][],
  dealerInitialCards: Card[],
): string {
  const cardsInDealOrder: Card[] = [];
  if (playerInitialCards[0]) cardsInDealOrder.push(playerInitialCards[0]);
  for (const shadowCards of shadowInitialCardsBySeat) {
    if (shadowCards[0]) cardsInDealOrder.push(shadowCards[0]);
  }
  if (dealerInitialCards[0]) cardsInDealOrder.push(dealerInitialCards[0]);
  if (playerInitialCards[1]) cardsInDealOrder.push(playerInitialCards[1]);
  for (const shadowCards of shadowInitialCardsBySeat) {
    if (shadowCards[1]) cardsInDealOrder.push(shadowCards[1]);
  }
  if (dealerInitialCards[1]) cardsInDealOrder.push(dealerInitialCards[1]);
  return cardsAuditKey(cardsInDealOrder);
}

function updateRoundAuditDigest(lastRound: RoundAuditLastRound): void {
  if (!enableRoundAuditTelemetry) return;
  roundAuditRounds++;
  roundAuditLastRound = lastRound;

  roundAuditMixInt(lastRound.round);
  roundAuditMixInt(lastRound.startRC);
  roundAuditMixInt(lastRound.startBucket);
  roundAuditMixInt(lastRound.startRawTcBucket);
  roundAuditMixInt(Math.round(lastRound.decksRemainingAtStart * 10000));
  roundAuditMixInt(lastRound.shoePtrStart);
  roundAuditMixInt(lastRound.shoePtrEnd);
  roundAuditMixInt(lastRound.endRC);
  roundAuditMixInt(Math.round(lastRound.units * 10000));
  roundAuditMixInt(Math.round(lastRound.roundNet * 10000));
  roundAuditMixInt(lastRound.hands);
  roundAuditMixInt(lastRound.splitEvents);
  roundAuditMixInt(lastRound.doubledHands);
  roundAuditMixInt(lastRound.surrenderedHands);
  roundAuditMixString(lastRound.firstAction);
  roundAuditMixString(lastRound.playerInitial);
  roundAuditMixInt(lastRound.shadowInitialCardsKeys.length);
  for (const shadowInitialCardsKey of lastRound.shadowInitialCardsKeys) {
    roundAuditMixString(shadowInitialCardsKey);
  }
  roundAuditMixString(lastRound.dealerInitial);
  roundAuditMixString(lastRound.initialDealSequenceKey);
  roundAuditMixString(lastRound.dealerFinal);
  roundAuditMixInt(lastRound.playerNatural ? 1 : 0);
  roundAuditMixInt(lastRound.dealerNatural ? 1 : 0);
}

// PRNG audit checkpoints. When --enable-diagnostics is on, we record PRNG state and call-count
// at round boundaries to verify the "1B is a prefix of 20B" hypothesis at same seed + worker count.
// If state at round N matches between a short and a long run, the prefix hypothesis holds there.
// Boundaries chosen to span orders of magnitude: 1, 1K, 10K, 100K, 1M, 10M, 100M, 500M, 1B.
const PRNG_CHECKPOINT_ROUNDS: number[] = [1, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 500_000_000, 1_000_000_000];
const customCheckpointRounds = parseIntegerListArg(checkpointRoundsArg);
const sortedCustomCheckpointRounds = [...customCheckpointRounds].sort((a, b) => a - b);
const customCheckpointRoundSet = new Set<number>(customCheckpointRounds);
const prngCheckpointRoundSet = new Set<number>(enableDiagnosticTelemetry ? PRNG_CHECKPOINT_ROUNDS : []);
for (const round of customCheckpointRounds) {
  prngCheckpointRoundSet.add(round);
}
const prngCheckpoints: Array<{ seed: number; round: number; state: SerializedPrngState; calls: number }> = [];
const bucketCheckpoints: Array<{ round: number; evByBucket: EvByBucketRow[] }> = [];
const hotCellCompositionCheckpoints: Array<{ round: number; hotCellComposition: ReturnType<typeof buildHotCellCompositionRows> }> = [];
const hotCellStateOutcomeCheckpoints: Array<{ round: number; hotCellStateOutcome: ReturnType<typeof buildHotCellStateOutcomeRows> }> = [];
const hotStateCompositionSignaturesCheckpoints: Array<{ round: number; hotStateCompositionSignatures: ReturnType<typeof buildHotStateCompositionSignatureRows> }> = [];
function checkpointSegmentLabel(round: number): string {
  if (sortedCustomCheckpointRounds.length === 0) return 'all';
  let previous = 0;
  for (const checkpoint of sortedCustomCheckpointRounds) {
    if (round <= checkpoint) return `${previous}-${checkpoint}`;
    previous = checkpoint;
  }
  return `${previous}+`;
}
function maybeCaptureRoundCheckpoints(round: number): void {
  if (customCheckpointRoundSet.has(round)) {
    bucketCheckpoints.push({
      round,
      evByBucket: buildEvByBucketRows(evByBucket),
    });
    if (enableHotCellCompositionTelemetry && bucketing.name === 'TC') {
      hotCellCompositionCheckpoints.push({
        round,
        hotCellComposition: buildHotCellCompositionRows(hotCellComposition),
      });
      hotCellStateOutcomeCheckpoints.push({
        round,
        hotCellStateOutcome: buildHotCellStateOutcomeRows(hotCellStateOutcome),
      });
      if (enableHotStateCompositionSignatures) {
        hotStateCompositionSignaturesCheckpoints.push({
          round,
          hotStateCompositionSignatures: buildHotStateCompositionSignatureRows(hotStateCompositionSignatures),
        });
      }
    }
  }
  if (prngCheckpointRoundSet.has(round)) {
    prngCheckpoints.push({
      seed: effectiveRandom.type === 'prng' ? effectiveRandom.seed : 0,
      round,
      state: serializePrngState(rnd.__state()),
      calls: rnd.__calls(),
    });
  }
  if (enableRoundAuditTelemetry && customCheckpointRoundSet.has(round)) {
    roundAuditCheckpoints.push({
      seed: effectiveRandom.type === 'prng' ? effectiveRandom.seed : 0,
      workerId: currentWorkerIndex,
      round,
      roundsAudited: roundAuditRounds,
      hashA: roundAuditHashA >>> 0,
      hashB: roundAuditHashB >>> 0,
      lastRound: roundAuditLastRound ? { ...roundAuditLastRound } : null,
    });
  }
}
function bumpTcByDremCrossTab(bucket: number, dremSlot: number, roundNet: number, betUnits: number, hands: number) {
  const key = `${bucket}|${dremSlot}`;
  let cell = tcByDremCrossTab.get(key);
  if (!cell) {
    cell = emptyBucketDremCrossTabCell();
    tcByDremCrossTab.set(key, cell);
  }
  cell.rounds += 1;
  cell.sumNetUnits += roundNet;
  cell.sumNetUnitsSq += roundNet * roundNet;
  cell.totalBetUnits += betUnits;
  cell.handsTotal += hands;
}
function bumpRawTcByDremCrossTab(bucket: number, dremSlot: number, roundNet: number, betUnits: number, hands: number) {
  const key = `${bucket}|${dremSlot}`;
  let cell = rawTcByDremCrossTab.get(key);
  if (!cell) {
    cell = emptyBucketDremCrossTabCell();
    rawTcByDremCrossTab.set(key, cell);
  }
  cell.rounds += 1;
  cell.sumNetUnits += roundNet;
  cell.sumNetUnitsSq += roundNet * roundNet;
  cell.totalBetUnits += betUnits;
  cell.handsTotal += hands;
}

// ---------- Decision Telemetry for Deviation Discovery ----------
// Enabled via --mode=deviation-discovery flag
// Tracks every decision point (player hand vs dealer upcard at count) with action taken and outcome

type DecisionRecord = {
  count: number;      // How many times this action was taken
  sumEV: number;      // Sum of outcomes (in units)
  sumEVSq: number;    // Sum of squared outcomes (for variance)
};

type SituationData = {
  frequency: number;  // How many times this situation occurred
  player: {
    total: number;
    soft: boolean;
    isPair: boolean;
    pair_rank?: string;
  };
  dealer_upcard: string;
  tc_bucket: number;
  actions: Map<ActionName, DecisionRecord>;
  basic_strategy_action: ActionName;
};

const decisionTelemetry = new Map<string, SituationData>();
let totalDecisionPoints = 0;

// Feature flag from CLI --mode argument
const enableDecisionTelemetry = simulationMode === 'deviation-discovery';

// Helper functions for decision telemetry
function captureDecisionPoint(hand: Card[], dealerUp: Card, bucket: number): void {
  if (!enableDecisionTelemetry || !recordRoundMetrics) return;

  totalDecisionPoints++;

  const { total, soft } = handTotal(hand);
  const isPair = hand.length === 2 && ranksMatch(hand);
  const dealerUpStr = normalizeRank(dealerUp.r);

  // Construct situation key
  let playerKey: string;
  if (isPair) {
    playerKey = `${normalizeRank(hand[0].r)}-${normalizeRank(hand[0].r)}_P`;
  } else if (soft) {
    playerKey = `${total}_S`;
  } else {
    playerKey = `${total}_H`;
  }

  const situationKey = `${playerKey}_${dealerUpStr}_${bucket}`;

  // Get or create situation data
  let situation = decisionTelemetry.get(situationKey);
  if (!situation) {
    situation = {
      frequency: 0,
      player: {
        total,
        soft,
        isPair,
        ...(isPair && { pair_rank: normalizeRank(hand[0].r) })
      },
      dealer_upcard: dealerUpStr,
      tc_bucket: bucket,
      actions: new Map(),
      basic_strategy_action: getBasicStrategyAction(hand, dealerUp)  // Look up actual basic strategy
    };
    decisionTelemetry.set(situationKey, situation);
  }

  situation.frequency++;
}

function recordDecisionOutcome(
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  action: ActionName,
  netResult: number
): void {
  if (!enableDecisionTelemetry || !recordRoundMetrics) return;

  const { total, soft } = handTotal(hand);
  const isPair = hand.length === 2 && ranksMatch(hand);
  const dealerUpStr = normalizeRank(dealerUp.r);

  // Reconstruct situation key
  let playerKey: string;
  if (isPair) {
    playerKey = `${normalizeRank(hand[0].r)}-${normalizeRank(hand[0].r)}_P`;
  } else if (soft) {
    playerKey = `${total}_S`;
  } else {
    playerKey = `${total}_H`;
  }

  const situationKey = `${playerKey}_${dealerUpStr}_${bucket}`;

  const situation = decisionTelemetry.get(situationKey);
  if (!situation) return;  // Shouldn't happen, but defensive

  // Get or create action record
  let actionRecord = situation.actions.get(action);
  if (!actionRecord) {
    actionRecord = { count: 0, sumEV: 0, sumEVSq: 0 };
    situation.actions.set(action, actionRecord);
    // Note: basic_strategy_action is now set correctly in captureDecisionPoint()
    // using getBasicStrategyAction() - no need to guess here
  }

  // Update statistics
  actionRecord.count++;
  actionRecord.sumEV += netResult;
  actionRecord.sumEVSq += netResult * netResult;
}

// Record shadow hand outcomes (Phase 2: True deviation discovery)
function recordShadowOutcome(
  hand: Card[],
  dealerUp: Card,
  bucket: number,
  action: ActionName,
  netResult: number
): void {
  // Reuses the same logic as recordDecisionOutcome but for shadow hands
  recordDecisionOutcome(hand, dealerUp, bucket, action, netResult);
}

// EXACT DECISION VARIABLE TRACKING (Test 1: Claude AI Critique Response)
// Track EV by the EXACT value used for betting decisions (not bucketed)
// This tests if monotonicity violations are due to binning artifacts
type ExactDecisionVarAgg = { hands: number; sumNetUnits: number; sumNetUnitsSq: number; totalBetUnits: number };
const exactDecisionVarMap: Map<number, ExactDecisionVarAgg> = new Map();
let currentDecisionVar: number | null = null; // Set when bet is placed, used when recording outcomes

// Hand-level stats (legacy summary.winLossPush is hand-level)
let handWins = 0, handLosses = 0, handPushes = 0, handsTotal = 0;
let wins = 0, losses = 0, pushes = 0; // legacy (hand-level)
let doublesCount = 0, surrendersCount = 0, splitsCount = 0, blackjacksCount = 0;
let sumNetUnits = 0;
let sumNetUnitsAllRounds = 0; // bankroll tracking across all rounds (including non-recorded)
// Insurance ledger (July 2026 two-ledger fix): insurance P&L is deliberately
// kept OUT of roundNet/sumNetUnits (those are main-bet-only, matching the
// hand-only statistic definitions used by the literature and CVData). This
// accumulator carries the insurance side of the money so the bankroll
// balance and the *_WithInsurance summary fields report total money.
// Accrued inside settleInsuranceBet(), which only fires on recorded rounds.
let insuranceNetUnitsAccrued = 0;

// Round-level stats
let roundWins = 0, roundLosses = 0, roundPushes = 0;

// Streak tracking
let currentWinStreak = 0;
let currentLossStreak = 0;
let longestWinStreak = 0;
let longestLossStreak = 0;
let totalWinStreaks = 0;
let totalLossStreaks = 0;
let sumWinStreakLengths = 0;
let sumLossStreakLengths = 0;
const winStreakHistogram: Record<number, number> = {};
const lossStreakHistogram: Record<number, number> = {};

// Bankroll tracking
let bankrollEnabled = startingBankroll !== null;
let currentBankroll = startingBankroll || 0;
let bankrollStoppedReason: string | null = null;
let actualRoundsPlayed = 0;
let recordRoundMetrics = true;
let forcedStateTotalRounds = 0;

function getCurrentBalance(): number {
  // Total money: starting roll + main-bet nets + insurance nets.
  return currentBankroll + sumNetUnitsAllRounds + insuranceNetUnitsAccrued;
}

// Termination tracking
let terminationReason: string | null = null;

// Additional debugging counters  
let playerNaturalCount = 0;
let dealerNaturalCount = 0;
let naturalPushCount = 0;

// Legacy insurance tracking variables (for backward compatibility)
let totalInsuranceWagered = 0;
let totalInsuranceWon = 0;
let insuranceBetCount = 0;
let insuranceWinCount = 0;

// ---------- Split hand outcomes tracking (for validation Item #17) ----------
// Tracks outcomes of split hands by situation (e.g., P88v6, P99v3, etc.)
type SplitHandOutcome = {
  split_events: number;        // Number of times this split situation occurred
  split_hands_total: number;   // Total hands created (always 2x split_events)
  hands_doubled: number;        // Hands that doubled after split (DAS)
  hand_wins: number;            // Split hands that won
  hand_losses: number;          // Split hands that lost
  hand_pushes: number;          // Split hands that pushed
  net_units: number;            // Total profit/loss in units
};

function getOrCreateSplitOutcome(situation: string): SplitHandOutcome {
  if (!splitHandOutcomes[situation]) {
    splitHandOutcomes[situation] = {
      split_events: 0,
      split_hands_total: 0,
      hands_doubled: 0,
      hand_wins: 0,
      hand_losses: 0,
      hand_pushes: 0,
      net_units: 0,
    };
  }
  return splitHandOutcomes[situation];
}

const splitHandOutcomes: Record<string, SplitHandOutcome> = {};

// ---------- Hand/round engine ----------
function isBlackjack(hand: Card[]): boolean {
  return hand.length === 2 && handTotal(hand).total === 21;
}
function canDouble(hand: Card[], isAfterSplit: boolean): boolean {
  if (hand.length !== 2) return false;
  if (isAfterSplit) {
    // generic DAS gate:
    if (!rules.double_after_split) return false;
    // A,A special-case
    const isAA = isPair(hand) && hand[0].r === 'A';
    if (isAA && !rules.double_after_split_aces) return false;
  }
  if (rules.double_on_any_two) return true;
  const t = handTotal(hand).total;
  return t === 10 || t === 11; // D10/11 only
}
function canSurrender(isAfterSplit: boolean): boolean {
  if (!rules.surrender_allowed) return false;
  if (isAfterSplit && !rules.surrender_after_split_allowed) return false;
  return true;
}
function canHitSplitAces(currentHand: Card[], originalWasAA: boolean): boolean {
  if (!originalWasAA) return true;
  return !!rules.hit_split_aces; // otherwise one-card only
}

type HotCellRoundContext = {
  bucket: number;
  dremSlot: number;
  startRC: number;
  remainingAces: number;
  remainingTens: number;
  remainingLow: number;
  remainingNeutral: number;
  remainingByRank: Record<string, number>;
  initialStateKey: string | null;
  dealerUpTag: string | null;
  dealerHoleTag: string | null;
  dealerFinalClass: string | null;
  insuranceOffered: boolean;
  insuranceTaken: boolean;
  insuranceWon: boolean;
  insuranceNetUnits: number;
  playerNatural: boolean;
  dealerNatural: boolean;
  naturalPush: boolean;
  splitInitialDrawTrace: SplitInitialDrawTrace | null;
};
type SplitInitialDrawTrace = {
  leftPreDrawShoePtr: number;
  rightPreDrawShoePtr: number;
  leftPreDrawRemainingByRank: Record<string, number>;
  rightPreDrawRemainingByRank: Record<string, number>;
  leftPreDrawUndealtByRank: Record<string, number>;
  rightPreDrawUndealtByRank: Record<string, number>;
  leftPreDrawTopRanksKey: string;
  rightPreDrawTopRanksKey: string;
  leftDrawCardKey: string;
  rightDrawCardKey: string;
};
function createHotCellRoundContext(bucket: number, dremSlot: number, startRC: number): HotCellRoundContext {
  return {
    bucket,
    dremSlot,
    startRC,
    remainingAces: remainingAceCount,
    remainingTens: remainingTenCount,
    remainingLow: remainingLowCount,
    remainingNeutral: remainingNeutralCount,
    remainingByRank: { ...remainingRankCounts },
    initialStateKey: null,
    dealerUpTag: null,
    dealerHoleTag: null,
    dealerFinalClass: null,
    insuranceOffered: false,
    insuranceTaken: false,
    insuranceWon: false,
    insuranceNetUnits: 0,
    playerNatural: false,
    dealerNatural: false,
    naturalPush: false,
    splitInitialDrawTrace: null,
  };
}
type HotStateTraceSample = {
  segmentLabel: string;
  workerId: number;
  round: number;
  bucket: number;
  dremSlot: number;
  startRC: number;
  initialStateKey: string;
  dealerUpTag: string | null;
  dealerHoleTag: string | null;
  dealerFinalClass: string | null;
  firstAction: keyof ActionTapRecordWithNoDecision;
  roundNet: number;
  betUnits: number;
  hands: number;
  splitEvents: number;
  doubledHands: number;
  surrenderedHands: number;
  remainingByRank: Record<string, number>;
};
type FocusedStateTraceHandSummary = {
  cardsKey: string;
  total: number;
  wager: number;
  handOutcome: 'win' | 'loss' | 'push';
  outcomeLabel: string;
  fromSplit: boolean;
  doubled: boolean;
  surrendered: boolean;
};
type FocusedStateTraceRow = {
  segmentLabel: string;
  workerId: number;
  round: number;
  bucket: number;
  dremSlot: number;
  startRC: number;
  roundStartShoeId: number;
  roundsInCurrentShoeStart: number;
  isFirstRoundOfShoe: boolean;
  shoePtrStart: number;
  shoePtrEnd: number;
  cardsRemainingAtStart: number;
  cardsSeenAtStartExBurn: number;
  burnCardsAppliedInCurrentShoe: number;
  cutCardIndex: number;
  prngCallsAtRoundStart: number;
  shoeShufflePrngStateBefore: SerializedPrngState | null;
  shoeShufflePrngCallsBefore: number | null;
  shoeShufflePrngStateAfter: SerializedPrngState | null;
  shoeShufflePrngCallsAfter: number | null;
  initialStateKey: string;
  playerInitialCardsKey: string;
  playerInitialRanksKey: string;
  shadowPlayerCount: number;
  shadowInitialCardsKeys: string[];
  dealerInitialCardsKey: string;
  initialDealSequenceKey: string;
  dealerUpTag: string | null;
  dealerHoleTag: string | null;
  dealerFinalCardsKey: string;
  dealerFinalTotal: number | null;
  dealerFinalClass: string | null;
  firstAction: keyof ActionTapRecordWithNoDecision;
  roundOutcomeClass: string;
  roundNet: number;
  betUnits: number;
  roundTotalWagered: number;
  hands: number;
  splitEvents: number;
  doubledHands: number;
  surrenderedHands: number;
  playerNatural: boolean;
  dealerNatural: boolean;
  remainingByRank: Record<string, number>;
  splitInitialDrawTrace: SplitInitialDrawTrace | null;
  playerFinalHands: FocusedStateTraceHandSummary[];
};
const FOCUSED_STATE_TRACE_CLASSIFICATION_RULES = {
  decision_side: 'For a traced exact cell, classify as decision-side only if the firstAction distribution differs across checkpoint windows beyond sampling noise after conditioning on matching initial card-composition buckets (playerInitialRanksKey).',
  card_side: 'For a traced exact cell, classify as card-side only if firstAction and initial card-composition distributions stay stable across windows, but dealer/player post-action card distributions (dealerFinalCardsKey, dealerFinalClass, playerFinalHands cardsKey patterns) differ.',
  resolution_side: 'For a traced exact cell, classify as resolution-side only if decisions and all captured cards match across windows but the outcome class differs.',
  settlement_side: 'For a traced exact cell, classify as settlement-side only if decisions, captured cards, dealer final total/class, and outcome class match but roundNet differs.',
};
function classifyDealerFinalClass(dealerCards: Card[], dealerNatural: boolean, didDealerPlay: boolean): string {
  if (dealerNatural) return 'BJ';
  if (!didDealerPlay) return 'no_play';
  const total = handTotal(dealerCards).total;
  if (total > 21) return 'bust';
  return total.toString();
}
function cardsRankCompositionKey(cards: Card[]): string {
  return cards.map(card => normalizeRank(card.r)).sort().join(',');
}
function dealerFinalTotalForTrace(dealerCards: Card[], dealerFinalClass: string | null): number | null {
  if (!dealerFinalClass || dealerFinalClass === 'no_play') return null;
  if (dealerFinalClass === 'BJ') return 21;
  const total = handTotal(dealerCards).total;
  return Number.isFinite(total) ? total : null;
}
function classifyRoundOutcomeClass(
  handSummaries: FocusedStateTraceHandSummary[],
  playerNatural: boolean,
  dealerNatural: boolean
): string {
  if (playerNatural && dealerNatural) return 'push_natural';
  if (dealerNatural) return 'dealer_natural';
  if (playerNatural) return 'player_natural';
  const labels = Array.from(new Set(handSummaries.map(summary => summary.outcomeLabel))).sort();
  if (labels.length === 0) return 'no_result';
  if (labels.length === 1) return labels[0];
  return labels.join('+');
}
function recordHotCellRound(
  context: HotCellRoundContext,
  roundNet: number,
  betUnits: number,
  hands: number,
  splitEvents: number,
  doubledHands: number,
  surrenderedHands: number,
  firstAction: keyof ActionTapRecordWithNoDecision
): void {
  const key = `${context.bucket}|${context.dremSlot}`;
  let cell = hotCellComposition.get(key);
  if (!cell) {
    cell = emptyHotCellCompositionAgg();
    hotCellComposition.set(key, cell);
  }
  cell.rounds += 1;
  cell.handsTotal += hands;
  cell.sumNetUnits += roundNet;
  cell.sumNetUnitsSq += roundNet * roundNet;
  cell.totalBetUnits += betUnits;
  cell.sumRemainingAces += context.remainingAces;
  cell.sumRemainingTens += context.remainingTens;
  cell.sumRemainingLow += context.remainingLow;
  cell.sumRemainingNeutral += context.remainingNeutral;
  for (const [rank, count] of Object.entries(context.remainingByRank)) {
    cell.sumRemainingByRank[rank] = (cell.sumRemainingByRank[rank] || 0) + count;
  }
  cell.playerNaturalRounds += context.playerNatural ? 1 : 0;
  cell.dealerNaturalRounds += context.dealerNatural ? 1 : 0;
  cell.naturalPushRounds += context.naturalPush ? 1 : 0;
  cell.insuranceOfferedRounds += context.insuranceOffered ? 1 : 0;
  cell.insuranceTakenRounds += context.insuranceTaken ? 1 : 0;
  cell.insuranceWonRounds += context.insuranceWon ? 1 : 0;
  cell.insuranceNetUnits += context.insuranceNetUnits;
  cell.roundsWithSplit += splitEvents > 0 ? 1 : 0;
  cell.splitEvents += splitEvents;
  cell.roundsWithDouble += doubledHands > 0 ? 1 : 0;
  cell.doubledHands += doubledHands;
  cell.roundsWithSurrender += surrenderedHands > 0 ? 1 : 0;
  cell.surrenderedHands += surrenderedHands;
  if (context.dealerUpTag) {
    cell.dealerUpcardHistogram[context.dealerUpTag] = (cell.dealerUpcardHistogram[context.dealerUpTag] || 0) + 1;
  }
  cell.firstActionHistogram[firstAction] = (cell.firstActionHistogram[firstAction] || 0) + 1;
  const rcKey = context.startRC.toString();
  cell.startRcHistogram[rcKey] = (cell.startRcHistogram[rcKey] || 0) + 1;
  if (context.initialStateKey) {
    cell.initialStateHistogram[context.initialStateKey] = (cell.initialStateHistogram[context.initialStateKey] || 0) + 1;
  }
  if (context.initialStateKey) {
    const stateKey = `${context.bucket}|${context.dremSlot}|${context.initialStateKey}`;
    let stateCell = hotCellStateOutcome.get(stateKey);
    if (!stateCell) {
      stateCell = emptyHotCellStateOutcomeAgg();
      hotCellStateOutcome.set(stateKey, stateCell);
    }
    stateCell.rounds += 1;
    stateCell.handsTotal += hands;
    stateCell.sumNetUnits += roundNet;
    stateCell.sumNetUnitsSq += roundNet * roundNet;
    stateCell.totalBetUnits += betUnits;
    for (const [rank, count] of Object.entries(context.remainingByRank)) {
      stateCell.sumRemainingByRank[rank] = (stateCell.sumRemainingByRank[rank] || 0) + count;
    }
    stateCell.firstActionHistogram[firstAction] = (stateCell.firstActionHistogram[firstAction] || 0) + 1;
    stateCell.startRcHistogram[rcKey] = (stateCell.startRcHistogram[rcKey] || 0) + 1;
    if (context.dealerHoleTag) {
      stateCell.dealerHoleHistogram[context.dealerHoleTag] = (stateCell.dealerHoleHistogram[context.dealerHoleTag] || 0) + 1;
    }
    if (context.dealerFinalClass) {
      stateCell.dealerFinalHistogram[context.dealerFinalClass] = (stateCell.dealerFinalHistogram[context.dealerFinalClass] || 0) + 1;
    }
    if (enableHotStateCompositionSignatures && hotStateTraceTargetKeys.has(context.initialStateKey)) {
      const remainingByRankSignature = buildRemainingByRankSignature(context.remainingByRank);
      const signatureKey = `${context.bucket}|${context.dremSlot}|${context.initialStateKey}|${remainingByRankSignature}`;
      let signatureCell = hotStateCompositionSignatures.get(signatureKey);
      if (!signatureCell) {
        signatureCell = emptyHotStateCompositionSignatureAgg(context.remainingByRank, remainingByRankSignature);
        hotStateCompositionSignatures.set(signatureKey, signatureCell);
      }
      signatureCell.rounds += 1;
      signatureCell.handsTotal += hands;
      signatureCell.sumNetUnits += roundNet;
      signatureCell.sumNetUnitsSq += roundNet * roundNet;
      signatureCell.totalBetUnits += betUnits;
      signatureCell.startRcHistogram[rcKey] = (signatureCell.startRcHistogram[rcKey] || 0) + 1;
      const workerKey = String(currentWorkerIndex);
      signatureCell.workerHistogram[workerKey] = (signatureCell.workerHistogram[workerKey] || 0) + 1;
      if (context.dealerHoleTag) {
        signatureCell.dealerHoleHistogram[context.dealerHoleTag] = (signatureCell.dealerHoleHistogram[context.dealerHoleTag] || 0) + 1;
      }
      if (context.dealerFinalClass) {
        signatureCell.dealerFinalHistogram[context.dealerFinalClass] = (signatureCell.dealerFinalHistogram[context.dealerFinalClass] || 0) + 1;
      }
    }
  }
}
function maybeCaptureHotStateTraceSample(
  context: HotCellRoundContext,
  currentRound: number,
  roundNet: number,
  betUnits: number,
  hands: number,
  splitEvents: number,
  doubledHands: number,
  surrenderedHands: number,
  firstAction: keyof ActionTapRecordWithNoDecision
): void {
  if (!context.initialStateKey || !hotStateTraceTargetKeys.has(context.initialStateKey)) return;
  const segmentLabel = checkpointSegmentLabel(currentRound);
  const sampleKey = `${segmentLabel}|${context.bucket}|${context.dremSlot}|${context.initialStateKey}`;
  const seen = hotStateTraceSampleCounts.get(sampleKey) || 0;
  if (seen >= HOT_STATE_TRACE_SAMPLE_LIMIT_PER_SEGMENT) return;
  hotStateTraceSampleCounts.set(sampleKey, seen + 1);
  hotStateTraceSamples.push({
    segmentLabel,
    workerId: currentWorkerIndex,
    round: currentRound,
    bucket: context.bucket,
    dremSlot: context.dremSlot,
    startRC: context.startRC,
    initialStateKey: context.initialStateKey,
    dealerUpTag: context.dealerUpTag,
    dealerHoleTag: context.dealerHoleTag,
    dealerFinalClass: context.dealerFinalClass,
    firstAction,
    roundNet,
    betUnits,
    hands,
    splitEvents,
    doubledHands,
    surrenderedHands,
    remainingByRank: { ...context.remainingByRank },
  });
}
function maybeCaptureFocusedStateTraceRow(
  context: HotCellRoundContext,
  currentRound: number,
  roundStartShoeId: number,
  roundsInCurrentShoeStart: number,
  shoePtrStart: number,
  shoePtrEnd: number,
  cardsRemainingAtStart: number,
  cardsSeenAtStartExBurn: number,
  burnCardsAppliedAtRoundStart: number,
  cutCardIndex: number,
  prngCallsAtRoundStart: number,
  playerInitialCards: Card[],
  shadowInitialCardsBySeat: Card[][],
  dealerInitialCards: Card[],
  dealerFinalCards: Card[],
  playerFinalHands: FocusedStateTraceHandSummary[],
  roundOutcomeClass: string,
  roundNet: number,
  betUnits: number,
  roundTotalWagered: number,
  hands: number,
  splitEvents: number,
  doubledHands: number,
  surrenderedHands: number,
  firstAction: keyof ActionTapRecordWithNoDecision,
  playerNatural: boolean,
  dealerNatural: boolean,
): void {
  if (!isFocusedStateTraceTarget(context.bucket, context.dremSlot, context.initialStateKey)) return;
  const segmentLabel = checkpointSegmentLabel(currentRound);
  const sampleKey = `${segmentLabel}|${context.bucket}|${context.dremSlot}|${context.initialStateKey}`;
  const seen = (focusedStateTraceSeenCounts.get(sampleKey) || 0) + 1;
  focusedStateTraceSeenCounts.set(sampleKey, seen);
  const row: FocusedStateTraceRow = {
    segmentLabel,
    workerId: currentWorkerIndex,
    round: currentRound,
    bucket: context.bucket,
    dremSlot: context.dremSlot,
    startRC: context.startRC,
    roundStartShoeId,
    roundsInCurrentShoeStart,
    isFirstRoundOfShoe: roundsInCurrentShoeStart === 0,
    shoePtrStart,
    shoePtrEnd,
    cardsRemainingAtStart,
    cardsSeenAtStartExBurn,
    burnCardsAppliedInCurrentShoe: burnCardsAppliedAtRoundStart,
    cutCardIndex,
    prngCallsAtRoundStart,
    shoeShufflePrngStateBefore: serializePrngStateIfPresent(currentShoeShufflePrngStateBefore),
    shoeShufflePrngCallsBefore: currentShoeShufflePrngCallsBefore,
    shoeShufflePrngStateAfter: serializePrngStateIfPresent(currentShoeShufflePrngStateAfter),
    shoeShufflePrngCallsAfter: currentShoeShufflePrngCallsAfter,
    initialStateKey: context.initialStateKey!,
    playerInitialCardsKey: cardsAuditKey(playerInitialCards),
    playerInitialRanksKey: cardsRankCompositionKey(playerInitialCards),
    shadowPlayerCount: shadowInitialCardsBySeat.length,
    shadowInitialCardsKeys: shadowInitialCardsBySeat.map(cardsAuditKey),
    dealerInitialCardsKey: cardsAuditKey(dealerInitialCards),
    initialDealSequenceKey: buildInitialDealSequenceKey(playerInitialCards, shadowInitialCardsBySeat, dealerInitialCards),
    dealerUpTag: context.dealerUpTag,
    dealerHoleTag: context.dealerHoleTag,
    dealerFinalCardsKey: cardsAuditKey(dealerFinalCards),
    dealerFinalTotal: dealerFinalTotalForTrace(dealerFinalCards, context.dealerFinalClass),
    dealerFinalClass: context.dealerFinalClass,
    firstAction,
    roundOutcomeClass,
    roundNet,
    betUnits,
    roundTotalWagered,
    hands,
    splitEvents,
    doubledHands,
    surrenderedHands,
    playerNatural,
    dealerNatural,
    remainingByRank: { ...context.remainingByRank },
    splitInitialDrawTrace: context.splitInitialDrawTrace
      ? {
          leftPreDrawShoePtr: context.splitInitialDrawTrace.leftPreDrawShoePtr,
          rightPreDrawShoePtr: context.splitInitialDrawTrace.rightPreDrawShoePtr,
          leftPreDrawRemainingByRank: { ...context.splitInitialDrawTrace.leftPreDrawRemainingByRank },
          rightPreDrawRemainingByRank: { ...context.splitInitialDrawTrace.rightPreDrawRemainingByRank },
          leftPreDrawUndealtByRank: { ...context.splitInitialDrawTrace.leftPreDrawUndealtByRank },
          rightPreDrawUndealtByRank: { ...context.splitInitialDrawTrace.rightPreDrawUndealtByRank },
          leftPreDrawTopRanksKey: context.splitInitialDrawTrace.leftPreDrawTopRanksKey,
          rightPreDrawTopRanksKey: context.splitInitialDrawTrace.rightPreDrawTopRanksKey,
          leftDrawCardKey: context.splitInitialDrawTrace.leftDrawCardKey,
          rightDrawCardKey: context.splitInitialDrawTrace.rightDrawCardKey,
        }
      : null,
    playerFinalHands: playerFinalHands.map(summary => ({
      ...summary,
    })),
  };
  let sampleRows = focusedStateTraceRowsByKey.get(sampleKey);
  if (!sampleRows) {
    sampleRows = [];
    focusedStateTraceRowsByKey.set(sampleKey, sampleRows);
  }
  if (sampleRows.length < FOCUSED_STATE_TRACE_SAMPLE_LIMIT_PER_TARGET_SEGMENT_PER_WORKER) {
    sampleRows.push(row);
    return;
  }
  const replacementIndex = Math.floor(focusedStateTraceSamplingRng() * seen);
  if (replacementIndex < FOCUSED_STATE_TRACE_SAMPLE_LIMIT_PER_TARGET_SEGMENT_PER_WORKER) {
    sampleRows[replacementIndex] = row;
  }
}

function settleHand(player: Card[], dealer: Card[], wagerUnits: number): number {
  // returns net units (win positive)
  const pTot = handTotal(player).total;
  const dTot = handTotal(dealer).total;
  if (pTot > 21) return -wagerUnits;
  if (dTot > 21) return +wagerUnits;
  if (pTot > dTot) return +wagerUnits;
  if (pTot < dTot) return -wagerUnits;
  return 0;
}

function playOneRound(): boolean {
  // Phase 3: reset per-round mistake-RNG counters before any decision wrapper
  // can be invoked. The mistakeRoundIndex IS the per-partition local round
  // counter; we increment it at the END of an accepted round so the next
  // round sees a fresh value (see post-playOneRound logic).
  resetMistakeRoundState();
  // Observed-round cap BEFORE the cut-card preflight: if the cap was
  // reached on a round that also crossed the cut card, reshuffling
  // first would open (and count) a fresh shoe that never deals a card
  // (Codex P2, 2026-07-31).
  if (entryPolicy && entryPolicy.recheck_each_round) {
    const observedCap = persistentTableWonging
      ? (wongingMaxObservedOverride ?? undefined)
      : entryPolicy.shadow?.max_observed_rounds;
    if (observedCap && wongingTotalRounds >= observedCap) {
      // This attempt deals nothing; under forced-state sampling the
      // outer loop already counted it in forcedStateTotalRounds, so
      // record it as a no-deal exit for the shoe-metric subtraction.
      wongingCapExitAttempts++;
      terminationReason = `wonging_observed_rounds_cap (${wongingTotalRounds}/${observedCap})`;
      return false;
    }
  }
  // ---------- PREFLIGHT: Check cut card BEFORE round starts ----------
  // This prevents mid-round reshuffles that violate the Addition Principle
  // In casinos, dealers never shuffle mid-round - they finish the round first
  if (shoePtr >= cutCard) {
    if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
      finalizeCurrentShoe(shoePtr, RC, shoe.length);
    }
    shoe = buildShoe(rules.decks);
    shoePtr = 0;
    RC = getInitialRunningCount(); obsRC = obsStartingCount;
    resetCheckpointSnapshots();
    resetWongingActiveForNewShoe();
    resetRemainingCompositionCountsForCurrentShoe();
    applyBurnCardsToCurrentShoe();
    recordFreshShoeTopProbeForCurrentShoe();
    recordMatchedDepthFixedProbeForCurrentShoe();
    currentShoeId++;
    shoesConsumed++;
    roundsInCurrentShoe = 0;

    // Reset card trackers on reshuffle (v2 - OPTIMIZED array reset)
    if (hasCardTrackers) {
      for (let i = 0; i < trackerCounts.length; i++) {
        trackerCounts[i] = 0;
      }
    }

    if (enableAccuracyTelemetry && debugShoes) {
      currentShoeStats = startNewShoeStats(RC);
    }
  }

  // Track which shoe this round starts in (for validation)
  roundStartShoeId = currentShoeId;

  // ---------- Reset round-scoped instrumentation ----------
  did_split_this_round = false;
  split_depth_this_round = 0;
  initial_pair_flag = false;
  initial_pair_rank = null;
  let roundSplitEvents = 0;
  let roundDoubledHands = 0;
  let roundSurrenderedHands = 0;

  let insuranceSnapshotTaken = false;
  let playerActionOccurred = false;

  const startRC = RC;
  const shoePtrAtStart = shoePtr;
  const cardsRemainingAtStart = Math.max(0, shoe.length - shoePtrAtStart);
  const cardsSeenAtStartExBurn = Math.max(0, shoePtrAtStart - burnCardsAppliedInCurrentShoe);
  const prngCallsAtRoundStart = rnd.__calls();
  const decksRemainingAtStart = decksRemaining(shoe, shoePtr, rules.decks);
  const startTC = customTCFunction ? customTCFunction(startRC, shoe, shoePtr, rules.decks) : trueCount(startRC, shoe, shoePtr, rules.decks);
  const startRawTcBucket = roundTcBucketValue(startTC);
  const startRCPerDeck = decksRemainingAtStart ? startRC / decksRemainingAtStart : startRC;

  const startBucket = currentBucket();
  if (forcedStateEnabled) {
    recordRoundMetrics = forcedStateMatches(startRC, startTC, startRCPerDeck, startBucket, decksRemainingAtStart);
  } else {
    recordRoundMetrics = true;
  }

  const hotCellRound = (enableHotCellCompositionTelemetry && recordRoundMetrics && bucketing.name === 'TC' && isHotCellTarget(startRawTcBucket, decksRemainingAtStart))
    ? createHotCellRoundContext(startRawTcBucket, decksRemainingAtStart, startRC)
    : null;

  // Wonging: Check entry/exit conditions before recording metrics.
  // NOTE: the cap check itself lives at the TOP of playOneRound,
  // before the cut-card preflight, so a capped run cannot open (and
  // count) a fresh shoe it will never deal from (Codex P2, 2026-07-31).
  if (entryPolicy && entryPolicy.recheck_each_round) {
    wongingTotalRounds++;

    // Update wonging state based on current count
    if (!wongingActive && !wongingLockedOutUntilShuffle && shouldEnterTable(startRC, startTC)) {
      // Not at table, but count is favorable → enter
      wongingActive = true;
    } else if (wongingActive && shouldExitTable(startRC, startTC)) {
      // At table, but count is unfavorable → exit
      wongingActive = false;
      if (persistentTableWonging && entryPolicy.when_out === 'reshuffle') {
        // Walk-away exit: refuse re-entry until the next natural shuffle.
        // NOT counted in reshuffle_exits — that counter means "no-deal
        // early shoe terminations" (heads-up path) and feeds the
        // rounds_dealt subtraction; multi-seat walk-away rounds all deal.
        wongingLockedOutUntilShuffle = true;
        wongingWalkawayLockouts++;
      }
    }

    // If not active, either sit out or bet table min
    if (!wongingActive) {
      wongingRoundsSatOut++;

      if (entryPolicy.when_out === 'sit_out' ||
          (persistentTableWonging && entryPolicy.when_out === 'reshuffle')) {
        if (persistentTableWonging) {
          // v8.1: the real co-seats play; the wong observes. For
          // when_out=reshuffle this is the locked-out walk-away player:
          // same observed round, re-entry deferred to the next shuffle.
          simulateObserverRound(observerSeats);
          // Observer rounds deal from the shoe like any table round, so
          // they advance the per-shoe round index (Codex P2, 2026-07-31).
          roundsInCurrentShoe++;
          return false;
        }
        if (!entryPolicy.shadow) {
          fail('entry_policy.shadow required for sit_out wonging.');
        }
        simulateShadowRound(entryPolicy.shadow);
        roundsInCurrentShoe++;
        return false;
      }
      if (entryPolicy.when_out === 'reshuffle') {
        // No cards dealt this round — excluded from dealt-round
        // shoe metrics via this counter.
        wongingReshuffleExits++;
        terminateShoeEarly('entry_policy_exit');
        return false;
      }
      // else 'flat_min' - continue with table minimum bet (handled below)
    } else {
      wongingRoundsPlayed++;
    }
  }

  let rcBin: number | null = null;
  let rcPerDeckBin: number | null = null;
  let tcBin: number | null = null;
  let monotonicityBin: number | null = null;

  if (enableAccuracyTelemetry && recordRoundMetrics) {
    const rcDim = histogramDimensionsByName.get('RC');
    if (rcDim) rcBin = recordHistogramValue(rcDim, startRC);
    const rcPerDeckDim = histogramDimensionsByName.get('RC_per_deck');
    if (rcPerDeckDim) rcPerDeckBin = recordHistogramValue(rcPerDeckDim, startRCPerDeck);
    const tcDim = histogramDimensionsByName.get('TC');
    if (tcDim) tcBin = recordHistogramValue(tcDim, startTC);
    if (monotonicityDimension) {
      if (monotonicityDimension.name === 'RC') monotonicityBin = rcBin;
      else if (monotonicityDimension.name === 'RC_per_deck') monotonicityBin = rcPerDeckBin;
      else if (monotonicityDimension.name === 'TC') monotonicityBin = tcBin;
    }

    // Diagnostic-only telemetry for residual analysis (--enable-diagnostics flag required):
    // capture the raw TC before bucket rounding/clamping and depth snapshots
    // at the exact bet-decision point. Disabled by default for performance.
    if (enableDiagnosticTelemetry) decisionSnapshotSamples += 1;
    if (enableDiagnosticTelemetry) {

    const cardsDealtAtDecision = shoePtr;
    const cardsRemainingAtDecision = Math.max(0, shoe.length - cardsDealtAtDecision);
    const cardsSeenAtDecision = Math.max(0, cardsDealtAtDecision - burnCardsAppliedInCurrentShoe);

    const decksRemainingContinuous = Math.max(0.0001, cardsRemainingAtDecision / 52);
    const dealtDecksContinuous = cardsDealtAtDecision / 52;
    const decksRemainingFromRemainingQuantized = Math.max(
      0.0001,
      quantizeDecksRemaining(decksRemainingContinuous, tcDivisorMode)
    );
    const decksRemainingFromDealtQuantized = Math.max(
      0.0001,
      Math.max(0, rules.decks - quantizeDecksRemaining(dealtDecksContinuous, tcDivisorMode))
    );

    const tcRawContinuous = startRC / decksRemainingContinuous;
    const tcRawFromRemainingQuantized = startRC / decksRemainingFromRemainingQuantized;
    const tcRawFromDealtQuantized = startRC / decksRemainingFromDealtQuantized;

    recordNumericHistogram(rawTcHistogram, startTC, RAW_TC_BIN_STEP);
    recordNumericHistogram(roundedTcUnclampedHistogram, roundTcBucketValue(startTC), 1);
    recordNumericHistogram(decisionBucketHistogram, startBucket, 1);
    recordNumericHistogram(cardsDealtHistogram, cardsDealtAtDecision, CARD_COUNT_BIN_STEP);
    recordNumericHistogram(cardsSeenHistogram, cardsSeenAtDecision, CARD_COUNT_BIN_STEP);
    recordNumericHistogram(cardsRemainingHistogram, cardsRemainingAtDecision, CARD_COUNT_BIN_STEP);
    recordNumericHistogram(decksRemainingHistogram, decksRemainingAtStart, DECKS_REMAINING_BIN_STEP);
    recordNumericHistogram(decksRemainingContinuousHistogram, decksRemainingContinuous, DECKS_REMAINING_BIN_STEP);
    recordNumericHistogram(
      decksRemainingFromRemainingQuantizedHistogram,
      decksRemainingFromRemainingQuantized,
      DECKS_REMAINING_BIN_STEP
    );
    recordNumericHistogram(
      decksRemainingFromDealtQuantizedHistogram,
      decksRemainingFromDealtQuantized,
      DECKS_REMAINING_BIN_STEP
    );
    recordNumericHistogram(tcRawContinuousHistogram, tcRawContinuous, RAW_TC_BIN_STEP);
    recordNumericHistogram(tcRawFromRemainingQuantizedHistogram, tcRawFromRemainingQuantized, RAW_TC_BIN_STEP);
    recordNumericHistogram(tcRawFromDealtQuantizedHistogram, tcRawFromDealtQuantized, RAW_TC_BIN_STEP);
    const depthPctAtDecision = shoe.length > 0 ? (shoePtr / shoe.length) * 100 : 0;
    recordNumericHistogram(depthPctHistogram, depthPctAtDecision, DEPTH_PCT_BIN_STEP);
    } // end enableDiagnosticTelemetry

    if (debugShoes && currentShoeStats) {
      currentShoeStats.rc_sum += startRC;
      currentShoeStats.rc_samples += 1;
    }
  }

  // EXACT DECISION VARIABLE: Record the bucket value used for betting (Test 1: Claude AI Critique Response)
  // This is the EXACT value used for bet decisions - same as evByBucket uses
  currentDecisionVar = startBucket;

  // Bet size
  let units = unitsFromBetPolicy(startBucket);
  if (units == null) units = bettingCfg.table_min_units;

  // If wonging with flat_min mode and not active, force table minimum
  if (entryPolicy && !wongingActive && entryPolicy.when_out === 'flat_min') {
    units = bettingCfg.table_min_units;
  }

  units = Math.max(bettingCfg.table_min_units, Math.min(bettingCfg.table_max_units, units));

  // Unified-research-engine (2026-11): per-state play-permission gate. The BVM's
  // current betting state is settled for this round once the bet above is taken,
  // so read the active play permissions ONCE here and AND them into the double /
  // split decisions below. Default allow-all when there is no BVM or the policy
  // is not a state machine, which is the historical behaviour (no gating).
  const playPerms = bettingVM
    ? bettingVM.getActivePlayPermissions()
    : { allow_double: true, allow_split: true };

  // Ensure bankroll can cover bet.
  // D3 (v5 SPEC decision record, 2026-07-13): on a short stack, bet what
  // you have left — clamp desired to floor(balance) — rather than dropping
  // to the table minimum (the pre-v5 behavior). Ruin when even the table
  // minimum is unaffordable.
  if (bankrollEnabled) {
    const currentBalance = getCurrentBalance();
    if (currentBalance < bettingCfg.table_min_units) {
      bankrollStoppedReason = `Bankroll below table minimum: have ${currentBalance}, need at least ${bettingCfg.table_min_units}`;
      return false;
    }
    if (currentBalance < units) {
      units = Math.max(bettingCfg.table_min_units, Math.floor(currentBalance));
    }
  }

  // D7/D8 support: units committed to wagers in THIS round (initial bet,
  // plus insurance premium / double / split increments as they are taken).
  // Balance excludes the in-flight round (round nets post at round end), so
  // affordability for a new mid-round wager is balance minus committed.
  // v9.1 observer: accumulate at bet time (initial bet is final here).
  if (observerActive && recordRoundMetrics) {
    const obsTcAtBet = trueCount(obsRC, shoe, shoePtr, rules.decks);
    expObs.n++;
    expObs.sum_bet += units;
    expObs.sum_bet2 += units * units;
    expObs.sum_tc += obsTcAtBet;
    expObs.sum_tc2 += obsTcAtBet * obsTcAtBet;
    expObs.sum_bet_tc += units * obsTcAtBet;
    const depthBin = Math.min(2, Math.max(0, Math.floor((shoePtr / obsCutCards) * 3)));
    expObs.depth_bins[depthBin].n++;
    expObs.depth_bins[depthBin].sum_bet += units;
    if (counting.key === observerSpec.key && obsRC !== RC) {
      expObs.rounds_observer_rc_neq_played_rc++;
    }
  }
  let roundCommittedUnits = units;
  const availableForNewWagers = (): number =>
    bankrollEnabled ? getCurrentBalance() - roundCommittedUnits : Number.POSITIVE_INFINITY;

  if (enableAccuracyTelemetry) {
    recordBetTraceForRound(actualRoundsPlayed + 1, units, {
      rc: startRC,
      rcPerDeck: startRCPerDeck,
      tc: startTC,
      bucket: startBucket,
    });
  }

  // Initial deal in real table order: our first card, each non-primary seat's first card
  // (in canonical seat order), dealer upcard, our second card, each non-primary seat's
  // second card, then dealer hole. Non-primary seats still act after our hand completes
  // but before the dealer plays.
  // We skip this when wonging is driving its own shadow round via simulateShadowRound
  // to avoid double-dealing.
  // Phase 1 / Chunk 5: player_seat is enforced =1 at manifest load (Chunk 4 gate), so the
  // non-primary seats are 2..N and the draw sequence is bit-identical to the legacy
  // right-only first-base path. Chunk 6 lifts the player_seat=1 gate and adds the
  // left-of-primary deal-order branch.
  // v8.1: with persistent-table wonging the played-round path uses the SAME
  // co-seats as observation rounds (the whole point of the feature). Legacy
  // heads-up wonging (total_players=1) still yields the empty list here.
  const nonPrimarySeatsThisRound: { seat: number; role: 'co_seat' }[] =
    (tableCfg.total_players > 1) ? buildNonPrimarySeats(tableCfg) : [];
  const initialDeal = dealMainAndNonPrimaryInitialHandsInSeatOrder(tableCfg, nonPrimarySeatsThisRound);
  const p1: Card[] = initialDeal.playerHand;
  const nonPrimarySeatsActorsThisRound: NonPrimarySeat[] = initialDeal.nonPrimary;
  // Action-order partitions used in the play loop below: left-of-primary seats
  // act before primary, right-of-primary seats act after. For player_seat=1 the
  // left list is empty and the right list is the full non-primary list, so the
  // post-primary call site below is bit-identical to Chunk 5 in that case.
  const leftOfPrimaryActors: NonPrimarySeat[] =
    nonPrimarySeatsActorsThisRound.filter(np => np.seat < tableCfg.player_seat);
  const rightOfPrimaryActors: NonPrimarySeat[] =
    nonPrimarySeatsActorsThisRound.filter(np => np.seat > tableCfg.player_seat);
  // Backward-compat aliases used downstream by buildInitialDealSequenceKey, audit logs,
  // split bookkeeping, etc. These keep the same semantics and the same draw-sequence
  // ordering as the legacy code; only the names of the construction helpers changed.
  const shadowHandsThisRound: ShadowHandNode[][] = nonPrimarySeatsActorsThisRound.map(np => np.hands);
  const shadowInitialCardsBySeat: Card[][] = shadowHandsThisRound.map(nodes => nodes[0] ? [...nodes[0].cards] : []);
  const dealerUpcard = initialDeal.dealerUpcard;
  const dealer: Card[] = [dealerUpcard, initialDeal.dealerHoleCard];
  const dealerUp = dealerUpcard;
  const initialHand = [...p1];
  const dealerInitialCards = [...dealer];
  const initialDealSequenceKey = buildInitialDealSequenceKey(initialHand, shadowInitialCardsBySeat, dealerInitialCards);
  if (hotCellRound) {
    hotCellRound.dealerUpTag = toCountTag(dealerUp.r);
  }

  if (enableAccuracyTelemetry && recordRoundMetrics) {
    const upTag = normalizeRank(dealerUp.r);
    dealerUpcardHistogram[upTag] = (dealerUpcardHistogram[upTag] || 0) + 1;
  }

  // ---------- Initial pair detection ----------
  if (p1.length === 2 && ranksMatch(p1)) {
    initial_pair_flag = true;
    initial_pair_rank = normalizeRank(p1[0].r);
    if (recordRoundMetrics) {
      initial_pairs_total++;
      initial_pairs_by_rank[initial_pair_rank]++;
      if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
        currentShoeStats.pairs += 1;
      }
      // Track dealer upcard distribution when player has a pair
      if (enableAccuracyTelemetry) {
        const upTag = normalizeRank(dealerUp.r);
        dealerUpcardWhenPairHistogram[upTag] = (dealerUpcardWhenPairHistogram[upTag] || 0) + 1;
      }
    }
  }

  // Check player natural (dealer natural checked after hole card dealt)
  const playerNatural = isBlackjack(p1);

  // Insurance - handle separately from regular hand betting
  const insuranceState = createInsuranceState();

  const firstDecisionStateKey = enableAccuracyTelemetry ? classifyInitialState(p1, dealerUp) : null;
  if (hotCellRound) {
    hotCellRound.initialStateKey = classifyInitialState(p1, dealerUp);
  }
  let firstDecisionRecorded = false;
  if (enableAccuracyTelemetry && recordRoundMetrics && firstDecisionStateKey) {
    bumpStateCountHistogram(firstDecisionStateKey, 'RC', rcBin);
    bumpStateCountHistogram(firstDecisionStateKey, 'RC_per_deck', rcPerDeckBin);
    bumpStateCountHistogram(firstDecisionStateKey, 'TC', tcBin);
  }

  function recordActionTelemetry(
    stateKey: string,
    action: ActionName,
    source: ActionSourceName,
    isOriginalHand: boolean,
  ) {
    if (!enableAccuracyTelemetry || !recordRoundMetrics) return;
    bumpAction(actionsByStateUpcardAll, stateKey, action);
    if (isOriginalHand && !firstDecisionRecorded) {
      if (enableFirstDecisionMap) {
        bumpAction(actionsByStateUpcardFirst, stateKey, action);
        bumpFirstDecisionSource(stateKey, source);
      }
      firstDecisionRecorded = true;
    }
  }

  function recordDeferredFirstDecision(action: ActionName, source: ActionSourceName) {
    if (!enableAccuracyTelemetry || !recordRoundMetrics || firstDecisionRecorded || !firstDecisionStateKey) return;
    recordActionTelemetry(firstDecisionStateKey, action, source, true);
  }

  function recordNoDecisionFirst() {
    if (!enableAccuracyTelemetry || !recordRoundMetrics || firstDecisionRecorded || !firstDecisionStateKey) return;
    if (enableFirstDecisionMap) {
      bumpFirstDecisionSource(firstDecisionStateKey, 'no_decision');
    }
    firstDecisionRecorded = true;
  }

  // Phase 3: process co-seat insurance offers under the same dealer-Ace
  // gate. Co-seats default to declining; the mistake model can flip that
  // to take. We track baseline + mistake counts in the per-seat
  // histograms but do not credit/debit any side-bet P&L (insurance does
  // not draw cards, so the choice has no card-flow effect on the primary,
  // and v1 doesn't model co-seat P&L).
  if (dealerUp.r === 'A') {
    processCoSeatInsuranceOffers(nonPrimarySeatsActorsThisRound);
  }
  // Count the OFFER whenever upcard is Ace (standard LS/S17 games)
  if (dealerUp.r === 'A') {
    if (hotCellRound) {
      hotCellRound.insuranceOffered = true;
    }
    if (recordRoundMetrics) {
      if (playerActionOccurred) {
        counters.insurance_snapshot_violations++;
      }

      counters.insurance_offered++;

      // Capture count and depth at insurance decision for bucket tracking
      const countAtDecision = currentBucket();
      const depthAtDecision = decksRemaining(shoe, shoePtr, rules.decks);
      const countBin = getCountBin(countAtDecision);
      const depthBin = getDepthBin(depthAtDecision);

      // Store bucket info for later settlement
      insuranceState.countBin = countBin;
      insuranceState.depthBin = depthBin;

      // Track opportunity in native buckets
      insuranceBuckets[countBin][depthBin].opportunities++;

      // Track opportunity in per-deck buckets
      const countPerDeck = countAtDecision / depthAtDecision;
      const countPerDeckBin = getCountPerDeckBin(countPerDeck);
      insuranceBucketsPerDeck[countPerDeckBin][depthBin].opportunities++;

      // Store per-deck bucket info for later settlement
      insuranceState.countPerDeckBin = countPerDeckBin;
    }
  }

  // D8 (v5 SPEC): with a bankroll, insurance may only be taken when the
  // half-bet premium is affordable from uncommitted balance; else decline.
  if (dealerUp.r === 'A' && shouldTakeInsurance(dealerUp, currentInsuranceBucket())
      && (!bankrollEnabled || availableForNewWagers() >= units / 2)) {
    if (bankrollEnabled) roundCommittedUnits += units / 2;
    insuranceState.wasTaken = true;
    if (hotCellRound) {
      hotCellRound.insuranceTaken = true;
    }
    if (recordRoundMetrics) {
      counters.insured++;        // keep old field updated
      counters.insurance_taken++;
      if (observerActive) {
        expObs.insured_rounds++;
        if (units >= 2 * obsMinUnits) expObs.insured_rounds_bet_ge_2min++;
      }

      // Track insurance taken in buckets
      if (insuranceState.countBin && insuranceState.depthBin) {
        insuranceBuckets[insuranceState.countBin][insuranceState.depthBin].insured_events++;
      }

      // Track insurance taken in per-deck buckets
      if (insuranceState.countPerDeckBin && insuranceState.depthBin) {
        insuranceBucketsPerDeck[insuranceState.countPerDeckBin][insuranceState.depthBin].insured_events++;
      }
    }
  }

  // Dealer hole card was dealt in round-robin order with the second card to each seat,
  // but remains hidden from the count until reveal.
  if (hotCellRound && dealer[1]) {
    hotCellRound.dealerHoleTag = toCountTag(dealer[1].r);
  }
  let dealerHoleRevealed = false;
  const revealDealerHoleCard = () => {
    if (!dealerHoleRevealed && dealer[1]) {
      revealDealerHole(dealer[1]);
      dealerHoleRevealed = true;
    }
  };

  // Check for dealer natural via peek rules
  let dealerNatural = false;
  if (rules.dealer_peek_mode === 'A_or_T') {
    if (dealerUp.r === 'A' || isTenValued(dealerUp.r)) {
      dealerNatural = isBlackjack(dealer);
    }
  } else if (rules.dealer_peek_mode === 'A_only') {
    if (dealerUp.r === 'A') {
      dealerNatural = isBlackjack(dealer);
    }
  } else if (rules.dealer_peek_mode === 'none') {
    // In no-peek games, dealer natural is only checked after all player actions
    // For now we handle this the same way - we'll fix later if needed
  }

  // --- Round-level net accumulator (regular hand betting only) ---
  // This tracks only regular hand bet results. Insurance is handled separately
  // to ensure bet policy state updates are based only on hand outcomes.
  let roundNet = 0;
  let roundHandResults: number[] = [];
  let roundHandOutcomes: ('win'|'loss'|'push')[] = [];
  let roundHandCount = 0;

  if (dealerNatural || playerNatural) {
    revealDealerHoleCard();
    // Settle insurance bet independently if taken
    if (insuranceState.wasTaken) {
      settleInsuranceBet(insuranceState, dealerNatural, units);
      if (hotCellRound) {
        hotCellRound.insuranceWon = insuranceState.wasWon;
        hotCellRound.insuranceNetUnits += insuranceState.netResult;
      }
    }
    if (hotCellRound) {
      hotCellRound.playerNatural = playerNatural;
      hotCellRound.dealerNatural = dealerNatural;
      hotCellRound.naturalPush = dealerNatural && playerNatural;
      hotCellRound.dealerFinalClass = classifyDealerFinalClass(dealer, dealerNatural, false);
    }
    
    const earlyTraceHands: FocusedStateTraceHandSummary[] = [];
    if (dealerNatural && playerNatural) {
      if (recordRoundMetrics) {
        naturalPushCount++;
      }
      // Hand-level: push (roundNet remains 0 - no regular bet outcome)
      if (recordRoundMetrics) {
        handPushes++; pushes++; handsTotal++; roundHandCount++;
      }
      roundHandResults.push(0);
      roundHandOutcomes.push('push');
      if (recordRoundMetrics) {
        updateStreakTracking('push');
        logHand(currentShoeId, roundsInCurrentShoe, p1, dealer, 'push_natural', units, 0);
      }
      if (enableAccuracyTelemetry) {
        recordBetOutcome(units, 0);
      }
      earlyTraceHands.push({
        cardsKey: cardsAuditKey(p1),
        total: handTotal(p1).total,
        wager: units,
        handOutcome: 'push',
        outcomeLabel: 'push_natural',
        fromSplit: false,
        doubled: false,
        surrendered: false,
      });
    } else if (dealerNatural) {
      if (recordRoundMetrics) {
        dealerNaturalCount++;
        if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
          currentShoeStats.naturals_dealer += 1;
        }
      }
      roundNet -= units; // Regular hand loses

      if (recordRoundMetrics) {
        handLosses++; losses++; handsTotal++; roundHandCount++;
      }
      roundHandResults.push(-units);
      roundHandOutcomes.push('loss');
      if (recordRoundMetrics) {
        updateStreakTracking('loss');
        logHand(currentShoeId, roundsInCurrentShoe, p1, dealer, 'loss_dealer_natural', units, -units);
      }
      if (enableAccuracyTelemetry) {
        recordBetOutcome(units, -units);
      }
      earlyTraceHands.push({
        cardsKey: cardsAuditKey(p1),
        total: handTotal(p1).total,
        wager: units,
        handOutcome: 'loss',
        outcomeLabel: 'loss_dealer_natural',
        fromSplit: false,
        doubled: false,
        surrendered: false,
      });
    } else {
      if (recordRoundMetrics) {
        playerNaturalCount++;
        if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
          currentShoeStats.naturals_player += 1;
        }
      }
      roundNet += payouts.blackjack * units; // Regular hand wins
      if (recordRoundMetrics) {
        counters.blackjacks++; blackjacksCount++;
        handWins++; wins++; handsTotal++; roundHandCount++;
      }
      roundHandResults.push(payouts.blackjack * units);
      roundHandOutcomes.push('win');
      if (recordRoundMetrics) {
        updateStreakTracking('win');
        logHand(currentShoeId, roundsInCurrentShoe, p1, dealer, 'win_player_natural', units, payouts.blackjack * units);
      }
      if (enableAccuracyTelemetry) {
        recordBetOutcome(units, payouts.blackjack * units);
      }
      earlyTraceHands.push({
        cardsKey: cardsAuditKey(p1),
        total: handTotal(p1).total,
        wager: units,
        handOutcome: 'win',
        outcomeLabel: 'win_player_natural',
        fromSplit: false,
        doubled: false,
        surrendered: false,
      });
    }
    if (enableAccuracyTelemetry && !firstDecisionRecorded) {
      recordNoDecisionFirst();
    }
    // Option A (flag-gated): on a primary natural with NO dealer
    // natural, co-seats play out and the dealer draws. Dealer-natural
    // rounds are excluded — the round genuinely ends for every seat.
    // Runs regardless of recordRoundMetrics so warmup rounds keep the
    // same card flow as recorded ones. The primary's settle above is
    // untouched; only card flow (and dealer-final telemetry) changes.
    let dealerFinalEarly: Card[] = dealer;
    let coseatPlayoutRan = false;
    if (enableFullCoseatPlayout && playerNatural && !dealerNatural
        && nonPrimarySeatsActorsThisRound.length > 0) {
      if (leftOfPrimaryActors.length > 0) {
        playNonPrimaryHandsAgainstSharedDealer(leftOfPrimaryActors, dealerUpcard);
      }
      if (rightOfPrimaryActors.length > 0) {
        playNonPrimaryHandsAgainstSharedDealer(rightOfPrimaryActors, dealerUpcard);
      }
      // Engine convention: the dealer always plays out (see the v7d
      // note) — mirror the normal path's copy-then-draw shape.
      dealerFinalEarly = [dealer[0], dealer[1]];
      dealerPlays(dealerFinalEarly, shoe);
      coseatPlayoutRan = true;
      if (hotCellRound) {
        hotCellRound.dealerFinalClass = classifyDealerFinalClass(dealerFinalEarly, false, true);
      }
    }
    sumNetUnitsAllRounds += roundNet;
    if (recordRoundMetrics) {
      sumNetUnits += roundNet;
      if (enableRoundNetHistogram) {
        bumpRoundNetHistogram(roundNet);
      }
      bumpBucketAgg(evByBucket[startBucket], roundNet, units, roundHandCount);
      bumpEvByBucketByDrem(startBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
      if (enableRawTcEvTelemetry && bucketing.name === 'TC') {
        bumpRawTcEvByBucket(startRawTcBucket, roundNet, units, roundHandCount);
        bumpRawTcByDremCrossTab(startRawTcBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
      }
      if (hotCellRound) {
        const currentRound = actualRoundsPlayed + 1;
        recordHotCellRound(
          hotCellRound,
          roundNet,
          units,
          roundHandCount,
          roundSplitEvents,
          roundDoubledHands,
          roundSurrenderedHands,
          'no_decision'
        );
        maybeCaptureHotStateTraceSample(
          hotCellRound,
          currentRound,
          roundNet,
          units,
          roundHandCount,
          roundSplitEvents,
          roundDoubledHands,
          roundSurrenderedHands,
          'no_decision'
        );
        maybeCaptureFocusedStateTraceRow(
          hotCellRound,
          currentRound,
          roundStartShoeId,
          roundsInCurrentShoe,
          shoePtrAtStart,
          shoePtr,
          cardsRemainingAtStart,
          cardsSeenAtStartExBurn,
          burnCardsAppliedInCurrentShoe,
          cutCard,
          prngCallsAtRoundStart,
          p1,
          shadowInitialCardsBySeat,
          dealer.slice(0, 2),
          dealerFinalEarly,
          earlyTraceHands,
          classifyRoundOutcomeClass(earlyTraceHands, playerNatural, dealerNatural),
          roundNet,
          units,
          units,
          roundHandCount,
          roundSplitEvents,
          roundDoubledHands,
          roundSurrenderedHands,
          'no_decision',
          playerNatural,
          dealerNatural,
        );
      }
      // TC × d_rem cross-tab (early-return path: dealer/player natural). Gated behind diagnostics.
      if (enableDiagnosticTelemetry) {
        bumpTcByDremCrossTab(startBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
      }
      // Round-level outcome
      if (roundNet > 0) roundWins++;
      else if (roundNet < 0) roundLosses++;
      else roundPushes++;
    }

    // ---------- Round end instrumentation (early return case) ----------
    // Per-seat telemetry: primary received p1 (typically 2 cards) and is the
    // only "hand". Non-primary seats received their initial deal but did not
    // play. Splits and hits don't apply on the early-return path.
    bumpSeatTelemetryForRound(1, p1.length, nonPrimarySeatsActorsThisRound);
    // Update split depth histogram (bins: 0,1,2,3,4,5+)
    recordDepth();
    
    // ---------- CSV logging ----------
    if (csvFile && recordRoundMetrics) {
      const roundNum = actualRoundsPlayed; // will be incremented after this function
      const pairFlag = initial_pair_flag ? 1 : 0;
      const pairRank = initial_pair_rank || '';
      const splitFlag = did_split_this_round ? 1 : 0;
      csvFile.write(`${roundNum + 1},${pairFlag},${pairRank},${splitFlag},${split_depth_this_round}\n`);
    }
    
    // ---------- Bet Policy State Update (Early Return) ----------
    // Determine round outcome for bet policy
    let roundOutcome: 'win' | 'loss' | 'push';
    if (roundNet > 0) roundOutcome = 'win';
    else if (roundNet < 0) roundOutcome = 'loss';
    else roundOutcome = 'push';

    // Update authored bet policy state
    updateAuthoredBetPolicyState(roundOutcome, units, roundNet);

    if (enableAccuracyTelemetry && recordRoundMetrics) {
      recordRoundOutcome(roundNet, monotonicityBin);
      if (enablePostOutcomeEv) {
        recordPostOutcomeEv(roundNet, units);
      }
      if (enableRoundNetStream) {
        recordRoundNetStream(roundNet);
      }
      recordRoundBetOutcome(units, roundNet);
      for (const val of roundHandResults) {
        recordHandOutcome(val);
      }
      recordRoundHandsWithInsurance(roundHandResults, insuranceState.netResult);
      if (debugShoes && currentShoeStats) {
        currentShoeStats.rounds += 1;
        if (did_split_this_round) currentShoeStats.splits += 1;
        currentShoeStats.rc_end = RC;
      }
    }

    // Update betting telemetry
    if (recordRoundMetrics) {
      betUnitsHistogram[units] = (betUnitsHistogram[units] || 0) + 1;
      totalBetUnits += units;
      totalRoundsPlayed++;
    }

    if (recordRoundMetrics) {
      if (enableDealerOutcomeTelemetry && dealerNatural) {
        // Early-return rounds: record only resolved dealer hands. When
        // this branch is reached on playerNatural alone, the dealer never
        // plays out — an unresolved 2-card hand is not a terminal outcome
        // (Codex r3 2026-07-28).
        recordDealerOutcome(startBucket, dealer, true);
      } else if (enableDealerOutcomeTelemetry && coseatPlayoutRan) {
        // Option A flag-on: the dealer DID play out on this
        // primary-natural round — record the resolved hand exactly as
        // the normal path does.
        recordDealerOutcome(startBucket, dealerFinalEarly, false);
      }
      updateRoundAuditDigest({
        round: actualRoundsPlayed + 1,
        startRC,
        startBucket,
        startRawTcBucket,
        decksRemainingAtStart,
        shoePtrStart: shoePtrAtStart,
        shoePtrEnd: shoePtr,
        endRC: RC,
        units,
        roundNet,
        hands: roundHandCount,
        splitEvents: roundSplitEvents,
        doubledHands: roundDoubledHands,
        surrenderedHands: roundSurrenderedHands,
        firstAction: 'no_decision',
        playerInitial: cardsAuditKey(initialHand),
        shadowInitialCardsKeys: shadowInitialCardsBySeat.map(cardsAuditKey),
        dealerInitial: cardsAuditKey(dealerInitialCards),
        initialDealSequenceKey,
        dealerFinal: cardsAuditKey(dealerFinalEarly),
        playerNatural,
        dealerNatural,
      });
    }

    return recordRoundMetrics;
  }
  
  // Handle insurance bet for non-natural case (dealer doesn't have blackjack)
  if (insuranceState.wasTaken) {
    settleInsuranceBet(insuranceState, false, units); // false = dealer doesn't have blackjack
    // The settled premium has now POSTED to the balance (via
    // insuranceNetUnitsAccrued inside settleInsuranceBet), so it is no
    // longer in flight: release its reservation or availableForNewWagers()
    // would subtract it twice and wrongly decline affordable D7
    // doubles/splits later this round (Codex review on PR #120).
    if (bankrollEnabled) roundCommittedUnits -= units / 2;
    if (hotCellRound) {
      hotCellRound.insuranceWon = insuranceState.wasWon;
      hotCellRound.insuranceNetUnits += insuranceState.netResult;
    }
  }

  // Left-of-primary co-seats act before the primary's first decision. The cards
  // they consume update RC via draw(), so the primary's running count at decision
  // time reflects the post-left-play shoe state. For player_seat=1 the left list
  // is empty and this is a no-op (preserving Chunk 5's bit-identity gate).
  if (leftOfPrimaryActors.length > 0) {
    playNonPrimaryHandsAgainstSharedDealer(leftOfPrimaryActors, dealerUpcard);
  }

  // Split/hand queue
  type HandNode = {
    cards: Card[];
    fromSplit: boolean;
    originalWasAA: boolean;
    splitDepth: number;
    splitSituation?: string;  // Situation key for split tracking (e.g., "P88v6")
  };
  const hands: HandNode[] = [{ cards: p1, fromSplit: false, originalWasAA: isPair(p1) && p1[0].r === 'A', splitDepth: 0 }];

  // Capture the initial 2-card hand for decision telemetry (before any action)
  let firstActionTaken: ActionName | null = null;

  // Capture decision point for deviation discovery (before any action)
  captureDecisionPoint(initialHand, dealerUp, startBucket);

  // PHASE 2: Shadow hands for true deviation discovery
  // Play all legal actions to collect exact counterfactual EVs
  if (enableDecisionTelemetry) {
    const snapshotShoePtr = shoePtr;
    const snapshotRC = RC;
    const snapshotDealer = dealer.length === 1 ? null : dealer[1];

    // Determine legal actions for initial hand
    const canDbl = canDouble(initialHand, false);
    const canSur = canSurrender(false);
    const canSpl = isPair(initialHand);

    // Helper: play a single action to completion and return net units
    const playShadowAction = (action: 'hit' | 'stand' | 'double' | 'split' | 'surrender'): number => {
      // Restore deck state
      shoePtr = snapshotShoePtr;
      RC = snapshotRC;

      const shadowHand = [...initialHand];
      let shadowBet = units;

      if (action === 'surrender') {
        return -0.5 * shadowBet;
      }

      if (action === 'split') {
        // Play BOTH split hands using basic strategy
        let totalResult = 0;

        // Helper: play one split hand to completion using basic strategy
        const playSplitHand = (card: Card): { finalTotal: number; bet: number } => {
          const hand = [card, draw()];
          let bet = shadowBet;
          let actedFirst = false;

          while (true) {
            const { total } = handTotal(hand);

            // Bust check
            if (total > 21) break;
            if (total === 21) break;

            // Get basic strategy action (no deviations)
            const act = getBasicStrategyAction(hand, dealerUp);

            if (!actedFirst && act === 'double' && canDouble(hand, true)) {
              // Double After Split
              hand.push(draw());
              bet *= 2;
              break;
            } else if (!actedFirst && act === 'surrender') {
              // Surrender not allowed on split hands - hit instead
              hand.push(draw());
            } else if (act === 'hit') {
              hand.push(draw());
            } else if (act === 'stand') {
              break;
            } else {
              // For any other action (split not allowed on split hands), default to hit
              hand.push(draw());
            }

            actedFirst = true;
          }

          return { finalTotal: handTotal(hand).total, bet };
        };

        // Play both split hands
        const left = playSplitHand(shadowHand[0]);
        const right = playSplitHand(shadowHand[1]);

        // Play dealer hand once
        const dealerFinal = [dealerUp];
        if (snapshotDealer) {
          dealerFinal.push(snapshotDealer);
        } else {
          dealerFinal.push(draw());
        }

        let dealerResult = handTotal(dealerFinal);
        while (dealerResult.total < 17 || (dealerResult.total === 17 && dealerResult.soft && rules.dealer_hits_soft_17)) {
          dealerFinal.push(draw());
          dealerResult = handTotal(dealerFinal);
        }

        const dealerTotal = dealerResult.total;

        // Evaluate left hand
        let leftResult = 0;
        if (left.finalTotal > 21) {
          leftResult = -left.bet;
        } else if (dealerTotal > 21) {
          leftResult = left.bet;
        } else if (left.finalTotal > dealerTotal) {
          leftResult = left.bet;
        } else if (left.finalTotal < dealerTotal) {
          leftResult = -left.bet;
        }

        // Evaluate right hand
        let rightResult = 0;
        if (right.finalTotal > 21) {
          rightResult = -right.bet;
        } else if (dealerTotal > 21) {
          rightResult = right.bet;
        } else if (right.finalTotal > dealerTotal) {
          rightResult = right.bet;
        } else if (right.finalTotal < dealerTotal) {
          rightResult = -right.bet;
        }

        totalResult = leftResult + rightResult;

        return totalResult;
      }

      if (action === 'double') {
        shadowHand.push(draw());
        shadowBet *= 2;
      } else if (action === 'hit') {
        // Hit to 17 (simplified basic strategy)
        let { total, soft } = handTotal(shadowHand);
        while (total < 17 && total <= 21) {
          shadowHand.push(draw());
          ({ total, soft } = handTotal(shadowHand));
        }
      }
      // 'stand' requires no cards

      // Evaluate final hand
      const { total: finalTotal } = handTotal(shadowHand);

      if (finalTotal > 21) {
        return -shadowBet;
      }

      // Play dealer hand
      const dealerFinal = [dealerUp];
      if (snapshotDealer) {
        dealerFinal.push(snapshotDealer);
      } else {
        dealerFinal.push(draw());
      }

      let dealerResult = handTotal(dealerFinal);
      while (dealerResult.total < 17 || (dealerResult.total === 17 && dealerResult.soft && rules.dealer_hits_soft_17)) {
        dealerFinal.push(draw());
        dealerResult = handTotal(dealerFinal);
      }

      const dealerTotal = dealerResult.total;

      if (dealerTotal > 21) return shadowBet;
      if (finalTotal > dealerTotal) return shadowBet;
      if (finalTotal < dealerTotal) return -shadowBet;
      return 0; // push
    };

    // Play shadow hands for all legal actions
    const actions: ('hit' | 'stand' | 'double' | 'split' | 'surrender')[] = ['hit', 'stand'];
    if (canDbl) actions.push('double');
    if (canSpl) actions.push('split');
    if (canSur) actions.push('surrender');

    for (const action of actions) {
      const shadowResult = playShadowAction(action);
      // Normalize to EV per unit (shadow hands return total net units)
      const evPerUnit = shadowResult / units;
      recordShadowOutcome(initialHand, dealerUp, startBucket, action, evPerUnit);
    }

    // Restore deck state for normal play
    shoePtr = snapshotShoePtr;
    RC = snapshotRC;
  }

  // Split-capacity gate shared by policy resolution and the actual split
  // execution below. Passing it into policyAction keeps a 'P' from being
  // resolved when the runtime would refuse the split (split cap, RSA,
  // bankroll): a matched 'P' deviation is skipped as illegal so the
  // first-match cascade reaches the hand's equivalent hard-total rules, and
  // a chart 'P' falls back to the chart's own total-row action.
  const splitGateOpen = (node: HandNode): boolean => {
    const isAA = node.cards[0].r === 'A';
    // Only apply RSA restriction to resplits, not initial A,A splits
    const canRSA = (isAA && node.fromSplit) ? !!rules.resplit_aces : true;
    // Check both lineage depth and total hands to prevent exponential blowup
    const currentSplits = hands.length - 1;
    // D7 (v5 SPEC): with a bankroll, a split needs one more `units` of
    // uncommitted balance; unaffordable → same fallback as cannot-split.
    const canAffordSplit = !bankrollEnabled || availableForNewWagers() >= units;
    return currentSplits < rules.max_splits && node.splitDepth < rules.max_splits && canRSA && canAffordSplit && playPerms.allow_split;
  };

  // Build all resulting hands (including splits)
  for (let idx = 0; idx < hands.length; idx++) {
    // Allow one split sequence per node (policy may guide multiple splits; we loop)
    let splitLoops = 0;

    while (true) {
      splitLoops++;
      const node = hands[idx]; // Get fresh reference each iteration
      const choice = policyAction(node.cards, dealerUp, currentBucket(), node.fromSplit, splitGateOpen(node));
      if (choice === 'P' && isSplittablePair(node.cards)) {
        // ---------- Split instrumentation ----------
        // Validate that split is attempted on a proper pair
        if (!isSplittablePair(node.cards)) {
          split_events_without_pair++;
        }

        const rank = node.cards[0].r;
        const isAA = rank === 'A';
        // Unified-research-engine: count a split the policy asked for on a legal
        // pair, suppressed by the play-permission gate. Checked here (not inside
        // splitGateOpen, which is also called speculatively) so it counts the
        // actual decision point once.
        if (recordRoundMetrics && !playPerms.allow_split) {
          counters.play_blocked_split++;
        }
        // RSA (resplits only), split cap (lineage depth and total hands), and
        // D7 bankroll affordability all live in splitGateOpen so this gate and
        // the deviation-legality gate can never drift apart.
        if (splitGateOpen(node)) {
          // Build situation key for split tracking (only for first split of original hand)
          let splitSituation: string | undefined;
          if (enableAccuracyTelemetry) {
            if (!node.fromSplit) {
              // First split: create the situation key and record the split event
              splitSituation = buildStateKey(node.cards, dealerUp);
              const outcome = getOrCreateSplitOutcome(splitSituation);
              outcome.split_events++;
              outcome.split_hands_total += 2;
            } else {
              // Resplit: inherit the situation key from parent, but don't count as new split event
              // When resplitting, we replace 1 hand with 2 hands, so net increase is +1
              splitSituation = node.splitSituation;
              if (splitSituation) {
                const outcome = getOrCreateSplitOutcome(splitSituation);
                outcome.split_hands_total += 1;  // Net increase: replacing 1 hand with 2 hands
              }
            }
          }

          if (enableAccuracyTelemetry) {
            const stateKey = buildStateKey(node.cards, dealerUp);
            const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !node.fromSplit;
            recordActionTelemetry(stateKey, 'split', 'policy', isOriginalFirst);
          }
          // Track first action for deviation telemetry
          if (idx === 0 && !node.fromSplit && firstActionTaken === null) {
            firstActionTaken = 'split';
          }
          const newSplitDepth = node.splitDepth + 1;
          const captureSplitInitialDrawTrace =
            !!hotCellRound &&
            !node.fromSplit &&
            hotCellRound.splitInitialDrawTrace === null &&
            !!hotCellRound.initialStateKey &&
            isFocusedStateTraceTarget(hotCellRound.bucket, hotCellRound.dremSlot, hotCellRound.initialStateKey);
          const captureMatchedDepthSplitSite = enableMatchedDepthTopProbe && !node.fromSplit;
          const captureAnySplitSiteProbe = captureSplitInitialDrawTrace || captureMatchedDepthSplitSite;
          const leftPreDrawRemainingByRank = captureAnySplitSiteProbe ? { ...remainingRankCounts } : null;
          const leftPreDrawUndealtByRank = captureAnySplitSiteProbe ? normalizedRankHistogramFromShoeSuffix(shoePtr) : null;
          const leftPreDrawTopRanksKey = captureAnySplitSiteProbe ? normalizedRankPrefixKeyFromShoeSuffix(shoePtr, 12) : null;
          const leftPreDrawShoePtr = shoePtr;
          const leftSecondCard = draw();
          if (captureMatchedDepthSplitSite && leftPreDrawRemainingByRank && leftPreDrawUndealtByRank) {
            recordMatchedDepthSplitSiteProbe(
              'left',
              leftPreDrawShoePtr,
              leftPreDrawRemainingByRank,
              leftPreDrawUndealtByRank,
              leftSecondCard,
            );
          }
          const rightPreDrawRemainingByRank = captureAnySplitSiteProbe ? { ...remainingRankCounts } : null;
          const rightPreDrawUndealtByRank = captureAnySplitSiteProbe ? normalizedRankHistogramFromShoeSuffix(shoePtr) : null;
          const rightPreDrawTopRanksKey = captureAnySplitSiteProbe ? normalizedRankPrefixKeyFromShoeSuffix(shoePtr, 12) : null;
          const rightPreDrawShoePtr = shoePtr;
          const rightSecondCard = draw();
          if (captureMatchedDepthSplitSite && rightPreDrawRemainingByRank && rightPreDrawUndealtByRank) {
            recordMatchedDepthSplitSiteProbe(
              'right',
              rightPreDrawShoePtr,
              rightPreDrawRemainingByRank,
              rightPreDrawUndealtByRank,
              rightSecondCard,
            );
          }
          if (
            captureSplitInitialDrawTrace &&
            leftPreDrawRemainingByRank &&
            rightPreDrawRemainingByRank &&
            leftPreDrawUndealtByRank &&
            rightPreDrawUndealtByRank &&
            leftPreDrawTopRanksKey !== null &&
            rightPreDrawTopRanksKey !== null
          ) {
            hotCellRound.splitInitialDrawTrace = {
              leftPreDrawShoePtr,
              rightPreDrawShoePtr,
              leftPreDrawRemainingByRank,
              rightPreDrawRemainingByRank,
              leftPreDrawUndealtByRank,
              rightPreDrawUndealtByRank,
              leftPreDrawTopRanksKey,
              rightPreDrawTopRanksKey,
              leftDrawCardKey: cardsAuditKey([leftSecondCard]),
              rightDrawCardKey: cardsAuditKey([rightSecondCard]),
            };
          }
          const left: Card[] = [node.cards[0], leftSecondCard];
          const right: Card[] = [node.cards[1], rightSecondCard];
          hands[idx] = { cards: left, fromSplit: true, originalWasAA: isAA, splitDepth: newSplitDepth, splitSituation };
          hands.push({ cards: right, fromSplit: true, originalWasAA: isAA, splitDepth: newSplitDepth, splitSituation });
          if (recordRoundMetrics) {
            splitsCount++; counters.split_hands += 2;
            counters.split_events++;
            roundSplitEvents++;
          }
          if (bankrollEnabled) roundCommittedUnits += units;
          playerActionOccurred = true;
          // ---------- Round-level split instrumentation ----------
          if (!did_split_this_round) {
            did_split_this_round = true;
            if (recordRoundMetrics) {
              rounds_with_split++;
            }
          }
          // Update the maximum split depth seen in this round
          split_depth_this_round = Math.max(split_depth_this_round, newSplitDepth);
          
          // loop again to see if policy still wants more splitting at this node
          continue;
        }
      }
      break;
    }

    // Now play the node to completion  
    const finalNode = hands[idx]; // Get fresh reference after all splits are done
    let actedFirst = false;
    while (true) {
      const { total, soft } = handTotal(finalNode.cards);
      if (!actedFirst) {
        // Early surrender window
        const a0 = policyAction(finalNode.cards, dealerUp, currentBucket(), finalNode.fromSplit, splitGateOpen(finalNode));
        if ((a0 === 'SU' || a0 === 'R') && canSurrender(finalNode.fromSplit)) {
          if (enableAccuracyTelemetry) {
            const stateKey = buildStateKey(finalNode.cards, dealerUp);
            const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
            recordActionTelemetry(stateKey, 'surrender', 'policy', isOriginalFirst);
          }
          // Track first action for deviation telemetry
          if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
            firstActionTaken = 'surrender';
          }
          playerActionOccurred = true;
          if (recordRoundMetrics) {
            surrendersCount++; counters.surrendered++;
            roundSurrenderedHands++;
          }
          // Mark with sentinel: we'll settle as surrender later (-0.5 units)
          (finalNode as any)._surrender = true;
          break;
        }
        actedFirst = true;
      }

      // If split Aces and no RHSA, auto-stand after one draw (already got second card on split)
      if (finalNode.originalWasAA && finalNode.fromSplit && !rules.hit_split_aces) break;

      if (total >= 21) break;

      //const act = policyAction(finalNode.cards, dealerUp, currentBucket());
      // Normalize once when you read it
      const act = policyAction(finalNode.cards, dealerUp, currentBucket(), finalNode.fromSplit, splitGateOpen(finalNode)).trim().toUpperCase();

      // D7 (v5 SPEC): with a bankroll, a double needs one more `units` of
      // uncommitted balance; unaffordable → same fallback as cannot-double
      // (no double-for-less).
      const canAffordDouble = !bankrollEnabled || availableForNewWagers() >= units;

      // Unified-research-engine: count a double the policy asked for and could
      // legally+affordably take, suppressed ONLY by the play-permission gate.
      if (recordRoundMetrics && !playPerms.allow_double
          && (act === 'D' || act === 'DH' || act === 'DS' || act === 'D/S')
          && canDouble(finalNode.cards, finalNode.fromSplit) && canAffordDouble) {
        counters.play_blocked_double++;
      }

      if (act === 'D' && canDouble(finalNode.cards, finalNode.fromSplit) && canAffordDouble && playPerms.allow_double) {
        if (enableAccuracyTelemetry) {
          const stateKey = buildStateKey(finalNode.cards, dealerUp);
          const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
          recordActionTelemetry(stateKey, 'double', 'policy', isOriginalFirst);
        }
        // Track first action for deviation telemetry
        if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
          firstActionTaken = 'double';
        }

        hitCard(finalNode.cards, shoe);
        // Doubled wager = 2x initial. Do NOT cap at table_max_units here: that field
        // refers to the per-bet-placement maximum (initial bet), not a total-hand-wager
        // ceiling. Capping the doubled wager at table_max_units turns a positive-EV
        // double into half-EV when initial bet == table_max_units — the player
        // plays the single-card-stop behavior but only collects payout on the first
        // unit of wager. See probe note on DS Ch 10 Table 10.59/10.67: DS's Practical
        // ramps cap initial bet at the spread top but allow full doubles above it.
        (finalNode as any)._wager = units * 2;
        (finalNode as any)._doubled = true;
        if (bankrollEnabled) roundCommittedUnits += units;
        if (recordRoundMetrics) {
          doublesCount++;
          roundDoubledHands++;
        }
        playerActionOccurred = true;
        if (finalNode.fromSplit) {
          if (recordRoundMetrics) {
            counters.das_hands++;
          }
          // Track doubled split hands
          if (enableAccuracyTelemetry && finalNode.splitSituation) {
            const outcome = getOrCreateSplitOutcome(finalNode.splitSituation);
            outcome.hands_doubled++;
          }
        }
        break;
      } else if (act === 'DH') {
          // Double if allowed, else Hit (DH semantics)
          const can = canDouble(finalNode.cards, finalNode.fromSplit) && canAffordDouble && playPerms.allow_double;
          if (enableAccuracyTelemetry) {
            const stateKey = buildStateKey(finalNode.cards, dealerUp);
            const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
            const actionName: ActionName = can ? 'double' : 'hit';
            // DH is a valid authored policy action, so keep this in the policy path.
            recordActionTelemetry(stateKey, actionName, 'policy', isOriginalFirst);
          }
          if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
            firstActionTaken = can ? 'double' : 'hit';
          }
          if (can) {
            hitCard(finalNode.cards, shoe);
            // Doubled wager = 2x initial. Do NOT cap at table_max_units here: that field
            // refers to the per-bet-placement maximum (initial bet), not a total-hand-wager
            // ceiling. Capping the doubled wager at table_max_units turns a positive-EV
            // double into half-EV when initial bet == table_max_units — the player
            // plays the single-card-stop behavior but only collects payout on the first
            // unit of wager. See probe note on DS Ch 10 Table 10.59/10.67: DS's Practical
            // ramps cap initial bet at the spread top but allow full doubles above it.
            (finalNode as any)._wager = units * 2;
            (finalNode as any)._doubled = true;
            if (bankrollEnabled) roundCommittedUnits += units;
            if (recordRoundMetrics) {
              doublesCount++;
              roundDoubledHands++;
            }
            playerActionOccurred = true;
            if (finalNode.fromSplit) {
              if (recordRoundMetrics) {
                counters.das_hands++;
              }
              if (enableAccuracyTelemetry && finalNode.splitSituation) {
                const outcome = getOrCreateSplitOutcome(finalNode.splitSituation);
                outcome.hands_doubled++;
              }
            }
            break;
          }
          hitCard(finalNode.cards, shoe);
          playerActionOccurred = true;
          continue;
      } else if (act === 'DS' || act === 'D/S') {
          // Double if allowed, else Stand (DS semantics)
          const can = canDouble(finalNode.cards, finalNode.fromSplit) && canAffordDouble && playPerms.allow_double;
          if (enableAccuracyTelemetry) {
            const stateKey = buildStateKey(finalNode.cards, dealerUp);
            const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
            const actionName: ActionName = can ? 'double' : 'stand';
            recordActionTelemetry(stateKey, actionName, 'policy', isOriginalFirst);
          }
          // Track first action for deviation telemetry
          if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
            firstActionTaken = can ? 'double' : 'stand';
          }
          if (can) {
            hitCard(finalNode.cards, shoe);
            // Doubled wager = 2x initial. Do NOT cap at table_max_units here: that field
            // refers to the per-bet-placement maximum (initial bet), not a total-hand-wager
            // ceiling. Capping the doubled wager at table_max_units turns a positive-EV
            // double into half-EV when initial bet == table_max_units — the player
            // plays the single-card-stop behavior but only collects payout on the first
            // unit of wager. See probe note on DS Ch 10 Table 10.59/10.67: DS's Practical
            // ramps cap initial bet at the spread top but allow full doubles above it.
            (finalNode as any)._wager = units * 2;
            (finalNode as any)._doubled = true;
            if (bankrollEnabled) roundCommittedUnits += units;
            if (recordRoundMetrics) {
              doublesCount++;
              roundDoubledHands++;
            }
            if (finalNode.fromSplit) {
              if (recordRoundMetrics) {
                counters.das_hands++;
              }
              // Track doubled split hands
              if (enableAccuracyTelemetry && finalNode.splitSituation) {
                const outcome = getOrCreateSplitOutcome(finalNode.splitSituation);
                outcome.hands_doubled++;
              }
            }
          }
          playerActionOccurred = true;
          break;
      } else if (act === 'H') {
        if (enableAccuracyTelemetry) {
          const stateKey = buildStateKey(finalNode.cards, dealerUp);
          const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
          recordActionTelemetry(stateKey, 'hit', 'policy', isOriginalFirst);
        }
        // Track first action for deviation telemetry
        if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
          firstActionTaken = 'hit';
        }

        hitCard(finalNode.cards, shoe);
        playerActionOccurred = true;
        continue;
      } else if (act === 'S') {
        if (enableAccuracyTelemetry) {
          const stateKey = buildStateKey(finalNode.cards, dealerUp);
          const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
          recordActionTelemetry(stateKey, 'stand', 'policy', isOriginalFirst);
        }
        // Track first action for deviation telemetry
        if (idx === 0 && !finalNode.fromSplit && firstActionTaken === null) {
          firstActionTaken = 'stand';
        }
        playerActionOccurred = true;
        break;
      } else {
        // unrecognized; simple fallback
        const fallbackAction: ActionName = (!soft && total >= 17) ? 'stand' : 'hit';
        const fallbackSource: ActionSourceName = act === 'D' || act === 'P' ? 'ds_fallback' : 'generic_fallback';
        if (enableAccuracyTelemetry) {
          const stateKey = buildStateKey(finalNode.cards, dealerUp);
          const isOriginalFirst = idx === 0 && !firstDecisionRecorded && !finalNode.fromSplit;
          recordActionTelemetry(stateKey, fallbackAction, fallbackSource, isOriginalFirst);
        }
        if (fallbackAction === 'stand') {
          break;
        }
        hitCard(finalNode.cards, shoe);
      }
    }
  }

  // Right-of-primary co-seats act after the primary completes its hand, before the
  // dealer plays. Cards they consume update RC via draw() but do not affect the
  // primary's decisions on this round. For player_seat=1 (no seats to the left)
  // the rightOfPrimaryActors list equals the full non-primary list and the call
  // shape matches Chunk 5 / legacy bit-for-bit.
  if (rightOfPrimaryActors.length > 0) {
    playNonPrimaryHandsAgainstSharedDealer(rightOfPrimaryActors, dealerUpcard);
  }

  // Per-seat telemetry: every seat has now finished playing this round. Sum
  // cards across all hands at the seat (initial + hits + post-double + splits)
  // and count hands as the size of the per-seat hand-tree.
  {
    let primaryCards = 0;
    for (const h of hands) primaryCards += h.cards.length;
    bumpSeatTelemetryForRound(hands.length, primaryCards, nonPrimarySeatsActorsThisRound);
  }

  // Dealer plays once
  revealDealerHoleCard();
  const dealerFinal = [dealer[0], dealer[1]];
  dealerPlays(dealerFinal, shoe);
  if (hotCellRound) {
    hotCellRound.dealerFinalClass = classifyDealerFinalClass(dealerFinal, false, true);
  }

  // Settle each hand
  let roundTotalWagered = 0; // Track total wagered including doubles/splits
  let totalDecisionResult = 0; // Sum of all hand results for deviation telemetry
  const focusedTraceHandSummaries: FocusedStateTraceHandSummary[] = [];

  for (let handIdx = 0; handIdx < hands.length; handIdx++) {
    const node = hands[handIdx];
    const wager = (node as any)._wager ?? units;
    roundTotalWagered += wager; // Accumulate actual wagers
    let handResult = 0;
    let handOutcome: 'win'|'loss'|'push' = 'push';
    let outcomeLabel = 'push';
    if ((node as any)._surrender) {
      handResult = -0.5 * units;
      handOutcome = 'loss';
      outcomeLabel = 'surrender';
      // surrendersCount already incremented when surrender was decided
      if (recordRoundMetrics) {
        handLosses++; losses++;
      }
    } else {
      const pTot = handTotal(node.cards).total;
      const dTot = handTotal(dealerFinal).total;
      if (pTot > 21) { handResult = -wager; handOutcome = 'loss'; if (recordRoundMetrics) { handLosses++; losses++; } outcomeLabel = 'loss_bust'; }
      else if (dTot > 21) { handResult = wager; handOutcome = 'win'; if (recordRoundMetrics) { handWins++; wins++; } outcomeLabel = 'win_dealer_bust'; }
      else if (pTot > dTot) { handResult = wager; handOutcome = 'win'; if (recordRoundMetrics) { handWins++; wins++; } outcomeLabel = 'win'; }
      else if (pTot < dTot) { handResult = -wager; handOutcome = 'loss'; if (recordRoundMetrics) { handLosses++; losses++; } outcomeLabel = 'loss'; }
      else { handResult = 0; handOutcome = 'push'; if (recordRoundMetrics) { handPushes++; pushes++; } outcomeLabel = 'push'; }
    }
    focusedTraceHandSummaries.push({
      cardsKey: cardsAuditKey(node.cards),
      total: handTotal(node.cards).total,
      wager,
      handOutcome,
      outcomeLabel,
      fromSplit: node.fromSplit,
      doubled: !!(node as any)._doubled,
      surrendered: !!(node as any)._surrender,
    });

    // Accumulate total result for this decision
    totalDecisionResult += handResult;

    // Log this hand
    if (recordRoundMetrics) {
      logHand(currentShoeId, roundsInCurrentShoe, node.cards, dealerFinal, outcomeLabel, wager, handResult);
    }

    // Track split hand outcomes
    if (enableAccuracyTelemetry && recordRoundMetrics && node.fromSplit && node.splitSituation) {
      const outcome = getOrCreateSplitOutcome(node.splitSituation);
      if (handOutcome === 'win') outcome.hand_wins++;
      else if (handOutcome === 'loss') outcome.hand_losses++;
      else outcome.hand_pushes++;
      outcome.net_units += handResult;
    }

    if (enableLegacyVarianceTelemetry) {
      recordBetOutcome(wager, handResult);
    }

    roundNet += handResult;

    // EXACT DECISION VARIABLE: Update stats for this exact value (Test 1: Claude AI Critique Response)
    if (recordRoundMetrics && currentDecisionVar !== null) {
      if (!exactDecisionVarMap.has(currentDecisionVar)) {
        exactDecisionVarMap.set(currentDecisionVar, {
          hands: 0,
          sumNetUnits: 0,
          sumNetUnitsSq: 0,
          totalBetUnits: 0
        });
      }
      const record = exactDecisionVarMap.get(currentDecisionVar)!;
      record.hands++;
      record.sumNetUnits += handResult;
      record.sumNetUnitsSq += handResult * handResult;
      record.totalBetUnits += wager;
    }

    if (recordRoundMetrics) {
      roundHandResults.push(handResult);
      roundHandOutcomes.push(handOutcome);
      updateStreakTracking(handOutcome);
      handsTotal++; roundHandCount++;
    }
  }

  // Record decision outcome for deviation discovery
  // NOTE: In Phase 2 (shadow hands), we don't record the normal hand outcome
  // because we already have exact counterfactual EVs from shadow hands.
  // Recording both would double-count the policy's chosen action.
  // DISABLED for Phase 2:
  // if (firstActionTaken !== null) {
  //   // Normalize total result to units (divide by initial bet)
  //   const netResultInUnits = totalDecisionResult / units;
  //   recordDecisionOutcome(initialHand, dealerUp, startBucket, firstActionTaken, netResultInUnits);
  // }

  sumNetUnitsAllRounds += roundNet;
  if (recordRoundMetrics) {
    sumNetUnits += roundNet;
    if (enableRoundNetHistogram) {
      bumpRoundNetHistogram(roundNet);
    }
    bumpBucketAgg(evByBucket[startBucket], roundNet, units, roundHandCount); // IBA = Initial Bet Advantage (per CVData definition)
    bumpEvByBucketByDrem(startBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
    if (enableRawTcEvTelemetry && bucketing.name === 'TC') {
      bumpRawTcEvByBucket(startRawTcBucket, roundNet, units, roundHandCount);
      bumpRawTcByDremCrossTab(startRawTcBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
    }
    if (hotCellRound) {
      const currentRound = actualRoundsPlayed + 1;
      recordHotCellRound(
        hotCellRound,
        roundNet,
        units,
        roundHandCount,
        roundSplitEvents,
        roundDoubledHands,
        roundSurrenderedHands,
        firstActionTaken ?? 'no_decision'
      );
      maybeCaptureHotStateTraceSample(
        hotCellRound,
        currentRound,
        roundNet,
        units,
        roundHandCount,
        roundSplitEvents,
        roundDoubledHands,
        roundSurrenderedHands,
        firstActionTaken ?? 'no_decision'
      );
      maybeCaptureFocusedStateTraceRow(
        hotCellRound,
        currentRound,
        roundStartShoeId,
        roundsInCurrentShoe,
        shoePtrAtStart,
        shoePtr,
        cardsRemainingAtStart,
        cardsSeenAtStartExBurn,
        burnCardsAppliedInCurrentShoe,
        cutCard,
        prngCallsAtRoundStart,
        initialHand,
        shadowInitialCardsBySeat,
        dealer.slice(0, 2),
        dealerFinal,
        focusedTraceHandSummaries,
        classifyRoundOutcomeClass(focusedTraceHandSummaries, playerNatural, dealerNatural),
        roundNet,
        units,
        roundTotalWagered,
        roundHandCount,
        roundSplitEvents,
        roundDoubledHands,
        roundSurrenderedHands,
        firstActionTaken ?? 'no_decision',
        playerNatural,
        dealerNatural,
      );
    }
    // TC × d_rem cross-tab: decksRemainingAtStart is the quantized d_rem slot under current tc_divisor_mode.
    // Recording (startBucket, decksRemainingAtStart) lets us investigate parity/reachability artifacts at high TCs.
    // Gated behind --enable-diagnostics since it adds per-round Map lookup overhead and is only needed
    // for specific diagnostic probes.
    if (enableDiagnosticTelemetry) {
      bumpTcByDremCrossTab(startBucket, decksRemainingAtStart, roundNet, units, roundHandCount);
    }
    // Round-level outcome
    if (roundNet > 0) roundWins++;
    else if (roundNet < 0) roundLosses++;
    else roundPushes++;
  }

  // ---------- Round end instrumentation ----------
  // Update split depth histogram (bins: 0,1,2,3,4,5+)
  // const depth = Math.min(split_depth_this_round, 5);
  // split_depth_histogram[depth]++;

  // At the end of each round, after split_depth_this_round is finalized:
  recordDepth();

  if (enableAccuracyTelemetry && !firstDecisionRecorded) {
    recordNoDecisionFirst();
  }

  if (enableAccuracyTelemetry && recordRoundMetrics) {
    recordRoundOutcome(roundNet, monotonicityBin);
    if (enablePostOutcomeEv) {
      recordPostOutcomeEv(roundNet, units);
    }
    if (enableRoundNetStream) {
      recordRoundNetStream(roundNet);
    }
    if (enableLegacyVarianceTelemetry) {
      recordRoundBetOutcome(units, roundNet);
    }
    for (const val of roundHandResults) {
      recordHandOutcome(val);
    }
    recordRoundHandsWithInsurance(roundHandResults, insuranceState.netResult);
    if (debugShoes && currentShoeStats) {
      currentShoeStats.rounds += 1;
      if (did_split_this_round) currentShoeStats.splits += 1;
      currentShoeStats.rc_end = RC;
    }
  }


  // ---------- CSV logging ----------
  if (csvFile && recordRoundMetrics) {
    const roundNum = actualRoundsPlayed; // will be incremented after this function
    const pairFlag = initial_pair_flag ? 1 : 0;
    const pairRank = initial_pair_rank || '';
    const splitFlag = did_split_this_round ? 1 : 0;
    csvFile.write(`${roundNum + 1},${pairFlag},${pairRank},${splitFlag},${split_depth_this_round}\n`);
  }
  
  // ---------- Bet Policy State Update ----------
  // Determine round outcome for bet policy
  let roundOutcome: 'win' | 'loss' | 'push';
  if (roundNet > 0) roundOutcome = 'win';
  else if (roundNet < 0) roundOutcome = 'loss';
  else roundOutcome = 'push';
  
  // Update authored bet policy state
  updateAuthoredBetPolicyState(roundOutcome, units, roundNet);

  // Track realized EV by count for Kelly telemetry
  if (recordRoundMetrics && isKellyMode && bettingVM) {
    // Use the same count value that Kelly calculation uses (respects input_var)
    const inputVar = bettingVM.getKellyInputVar();
    let countValue: number;
    
    if (inputVar === 'running_count') {
      countValue = bucketing.name === 'RC' ? startBucket : startBucket * rules.decks;
    } else if (inputVar === 'true_count') {
      countValue = bucketing.name === 'TC' ? startBucket : startBucket / rules.decks;
    } else {
      // Fallback to TC calculation
      countValue = bucketing.name === 'TC' ? startBucket : startBucket / rules.decks;
    }
    
    trackRealizedEV(countValue, roundNet / units); // EV per unit bet
  }

  // Update betting telemetry
  if (recordRoundMetrics) {
    betUnitsHistogram[units] = (betUnitsHistogram[units] || 0) + 1;
    totalBetUnits += roundTotalWagered; // Use actual total wagered including doubles/splits
    totalRoundsPlayed++;
  }

  if (recordRoundMetrics) {
    if (enableDealerOutcomeTelemetry) {
      // dealerFinal (not dealer): in this path the dealer plays out into a
      // separate array; `dealer` holds only the initial two cards.
      recordDealerOutcome(startBucket, dealerFinal, dealerNatural);
    }
    updateRoundAuditDigest({
      round: actualRoundsPlayed + 1,
      startRC,
      startBucket,
      startRawTcBucket,
      decksRemainingAtStart,
      shoePtrStart: shoePtrAtStart,
      shoePtrEnd: shoePtr,
      endRC: RC,
      units,
      roundNet,
      hands: roundHandCount,
      splitEvents: roundSplitEvents,
      doubledHands: roundDoubledHands,
      surrenderedHands: roundSurrenderedHands,
      firstAction: firstActionTaken ?? 'no_decision',
      playerInitial: cardsAuditKey(initialHand),
      shadowInitialCardsKeys: shadowInitialCardsBySeat.map(cardsAuditKey),
      dealerInitial: cardsAuditKey(dealerInitialCards),
      initialDealSequenceKey,
      dealerFinal: cardsAuditKey(dealer),
      playerNatural,
      dealerNatural,
    });
  }

  // ---------- Validate Addition Principle: No mid-round shuffles ----------
  // After fix, currentShoeId should ALWAYS equal roundStartShoeId
  // If not, we reshuffled mid-round, which violates the Addition Principle
  if (currentShoeId !== roundStartShoeId) {
    console.error(`[BUG] Mid-round shuffle detected! Round started in shoe ${roundStartShoeId}, ended in shoe ${currentShoeId}`);
    counters.mid_round_shuffles++;
  }

  // Increment rounds in current shoe (for hand logging)
  roundsInCurrentShoe++;

  return recordRoundMetrics;
}

function recordDepth() {
  if (!recordRoundMetrics) return;
  const depth = split_depth_this_round;
  const bin = (depth >= 5) ? 5 : depth;
  split_depth_histogram[bin]++;
}

// ---------- Main loop ----------
if (process && process.stdout && process.stdout.write) {
  process.stdout.write('[INFO] Reporting both round- and hand-level stats in output.\n');
}

// Function to check if we can continue playing
function canContinuePlay(): boolean {
  if (!bankrollEnabled) return true;
  
  const currentBalance = getCurrentBalance();
  
  // Check if bankroll goal reached
  if (bankrollGoal !== null && currentBalance >= bankrollGoal) {
    bankrollStoppedReason = `bankroll_goal_reached (${currentBalance.toFixed(2)} >= ${bankrollGoal})`;
    terminationReason = bankrollStoppedReason;
    return false;
  }
  
  // Check if bankroll stop-loss reached
  if (bankrollStopLoss !== null && currentBalance <= bankrollStopLoss) {
    bankrollStoppedReason = `bankroll_stop_loss_reached (${currentBalance.toFixed(2)} <= ${bankrollStopLoss})`;
    terminationReason = bankrollStoppedReason;
    return false;
  }
  
  // Check if bankroll is sufficient for minimum bet
  if (currentBalance < bettingCfg.table_min_units) {
    bankrollStoppedReason = `insufficient_bankroll (${currentBalance.toFixed(2)} < ${bettingCfg.table_min_units})`;
    terminationReason = bankrollStoppedReason;
    return false;
  }
  
  return true;
}

// Initialize betting system (BVM first, then legacy fallback)
if (bettingCfg.policy_vm) {
  try {
    bettingVM = new BettingVM(bettingCfg.policy_vm);
    
    // Detect Kelly mode and extract fraction
    const bucketSpread = bettingCfg.policy_vm?.bucket_spread;
    if (bucketSpread?.kelly_mode && bucketSpread?.kelly_params) {
      isKellyMode = true;
      const params = bucketSpread.kelly_params;
      if (typeof params.fraction === 'number') {
        kellyFractionUsed = params.fraction;
      } else if (typeof params.fractional_kelly === 'number') {
        kellyFractionUsed = params.fractional_kelly;
      } else {
        kellyFractionUsed = 1.0;
      }
    }
    
    if (process.env.DEBUG) {
      console.error(`Betting: BVM(kind=${bettingVM.getKind()},source=${bettingCfg.policy_source?.key || 'unknown'})`);
    }
  } catch (error) {
    console.error(`Warning: Failed to initialize BVM, falling back to legacy: ${error}`);
    bettingVM = null;
  }
}

// Legacy fallback initialization
if (!bettingVM && pol.bet_policy && isAuthoredBetPolicy(pol.bet_policy)) {
  initializeAuthoredBetPolicyState(pol.bet_policy);
  if (process.env.DEBUG) {
    console.error(`Betting: bet_policy(mode=${pol.bet_policy.mode},key=${pol.bet_policy.key})`);
  }
} else if (!bettingVM && pol.bet_policy) {
  if (process.env.DEBUG) {
    console.error(`Betting: spread(counting=${counting.system || counting.key},count_based=true)`);
  }
} else if (!bettingVM) {
  if (process.env.DEBUG) {
    console.error(`Betting: flat(table_min=${bettingCfg.table_min_units})`);
  }
}

// Build numeric policy index for fast lookups (eliminates string concatenation overhead)
numericPolicyIndex = buildNumericPolicyIndex(pol.play_policy);
if (process.env.DEBUG) {
  console.error(`Numeric policy index built: ${numericPolicyIndex.size} entries`);
}

compiledDeviationFallbackReason = null;
compiledDeviationProgram = compileDeviationProgram();
if (process.env.DEBUG) {
  if (compiledDeviationProgram === null) {
    console.error(`Deviation precompiler: raw fallback (${compiledDeviationFallbackReason || 'compile_failed'})`);
  } else if (!compiledDeviationProgram.enabled) {
    console.error('Deviation precompiler: no active deviations');
  } else {
    console.error(
      `Deviation precompiler: packs=${compiledDeviationProgram.sourcePackCount}, rules=${compiledDeviationProgram.sourceRuleCount}, ` +
      `state_entries=${compiledDeviationProgram.stateKeyedEntryCount}, state_exact_entries=${compiledDeviationProgram.stateScopedExactCompositionEntryCount}, ` +
      `exact_entries=${compiledDeviationProgram.exactCompositionKeyedEntryCount}, ` +
      `wildcards=${compiledDeviationProgram.wildcardRuleCount}, compile_ms=${compiledDeviationProgram.compileMs}`
    );
  }
}

function emitProgressLine(payload: Record<string, string | number>): void {
  const parts = Object.entries(payload).map(([key, value]) => `${key}=${value}`);
  console.error(`[PROGRESS] ${parts.join(' ')}`);
}

const forcedRoundLimit = forcedStateEnabled
  ? (forcedStateMaxRounds === 0 ? Number.POSITIVE_INFINITY : forcedStateMaxRounds)
  : rounds;

let nextProgressCheckpoint = progressIntervalRounds > 0 ? progressIntervalRounds : Number.POSITIVE_INFINITY;

if (forcedStateEnabled) {
  for (let i = 0; i < forcedRoundLimit; i++) {
    if (!canContinuePlay()) {
      break;
    }

    forcedStateTotalRounds++;
    const accepted = playOneRound();

    if (terminationReason) {
      break;
    }

    if (accepted) {
      actualRoundsPlayed++;
      // Phase 3: advance per-partition mistake round index. Always advances
      // on accepted rounds, regardless of whether any mistake-bearing
      // co-seat actually played, so the keying tuple's round_index stays
      // consistent across worker partitions playing the same shoes.
      mistakeRoundIndex++;
      maybeCaptureRoundCheckpoints(actualRoundsPlayed);
    }

    if (forcedStateTotalRounds >= nextProgressCheckpoint) {
      const pct = Number.isFinite(forcedRoundLimit)
        ? ((forcedStateTotalRounds / forcedRoundLimit) * 100).toFixed(2)
        : 'n/a';
      emitProgressLine({
        mode: 'forced',
        rounds_completed: forcedStateTotalRounds,
        rounds_target: Number.isFinite(forcedRoundLimit) ? forcedRoundLimit : 'unbounded',
        accepted_rounds: actualRoundsPlayed,
        accepted_hands: handsTotal,
        pct
      });

      while (forcedStateTotalRounds >= nextProgressCheckpoint) {
        nextProgressCheckpoint += progressIntervalRounds;
      }
    }

    if (handsTotal >= forcedStateAcceptedHandsTarget) {
      terminationReason = `forced_state_target_reached (${handsTotal}/${forcedStateAcceptedHandsTarget})`;
      break;
    }
  }
} else {
  while (actualRoundsPlayed < rounds) {
    if (!canContinuePlay()) {
      break;
    }

    const accepted = playOneRound();

    if (terminationReason) {
      break;
    }

    if (accepted) {
      actualRoundsPlayed++;
      // Phase 3: advance per-partition mistake round index. Always advances
      // on accepted rounds, regardless of whether any mistake-bearing
      // co-seat actually played, so the keying tuple's round_index stays
      // consistent across worker partitions playing the same shoes.
      mistakeRoundIndex++;
      maybeCaptureRoundCheckpoints(actualRoundsPlayed);
    }

    if (actualRoundsPlayed >= nextProgressCheckpoint) {
      emitProgressLine({
        mode: 'normal',
        rounds_completed: actualRoundsPlayed,
        rounds_target: rounds,
        pct: ((actualRoundsPlayed / rounds) * 100).toFixed(2)
      });

      while (actualRoundsPlayed >= nextProgressCheckpoint) {
        nextProgressCheckpoint += progressIntervalRounds;
      }
    }
  }
}

if (progressIntervalRounds > 0) {
  if (forcedStateEnabled) {
    const pct = Number.isFinite(forcedRoundLimit) && forcedRoundLimit > 0
      ? ((forcedStateTotalRounds / forcedRoundLimit) * 100).toFixed(2)
      : 'n/a';
    emitProgressLine({
      mode: 'forced',
      rounds_completed: forcedStateTotalRounds,
      rounds_target: Number.isFinite(forcedRoundLimit) ? forcedRoundLimit : 'unbounded',
      accepted_rounds: actualRoundsPlayed,
      accepted_hands: handsTotal,
      pct
    });
  } else {
    emitProgressLine({
      mode: 'normal',
      rounds_completed: actualRoundsPlayed,
      rounds_target: rounds,
      pct: ((actualRoundsPlayed / rounds) * 100).toFixed(2)
    });
  }
}

// Check if we completed all requested rounds
if (!forcedStateEnabled && actualRoundsPlayed < rounds && !terminationReason) {
  terminationReason = `incomplete_rounds (${actualRoundsPlayed}/${rounds})`;
}
if (forcedStateEnabled && forcedStateMaxRounds > 0 && forcedStateTotalRounds >= forcedStateMaxRounds && !terminationReason) {
  terminationReason = `forced_state_max_rounds_reached (${forcedStateTotalRounds}/${forcedStateMaxRounds})`;
}

// Add Kelly-specific warnings
if (isKellyMode && totalRoundsPlayed > 0) {
  const pctAtCap = (betsAtCap / totalRoundsPlayed) * 100;
  const CAP_THRESHOLD = 10; // 10% threshold
  
  if (pctAtCap > CAP_THRESHOLD) {
    warnings.push(`Kelly betting: ${pctAtCap.toFixed(1)}% of bets hit table cap (>${CAP_THRESHOLD}% threshold) - consider higher table limits or lower Kelly fraction`);
  }
}

// ---------- Instrumentation Checks ----------
type CheckResult = {
  name: string;
  status: 'PASS' | 'WARN' | 'FAIL' | 'INFO';
  details: string;
  target?: string;
  observed?: string;
  threshold?: string;
};

function performInstrumentationChecks(): CheckResult[] {
  const checks: CheckResult[] = [];
  
  // 1. Child-hands accounting
  const expectedSplitHands = 2 * counters.split_events;
  if (counters.split_hands === expectedSplitHands) {
    checks.push({
      name: 'child_hands_accounting',
      status: 'PASS',
      details: `split_hands == 2 * split_events (${counters.split_hands} == ${expectedSplitHands})`
    });
  } else {
    checks.push({
      name: 'child_hands_accounting', 
      status: 'FAIL',
      details: `split_hands != 2 * split_events (${counters.split_hands} != ${expectedSplitHands})`
    });
  }
  
  // 2. Split requires pair
  if (split_events_without_pair === 0) {
    checks.push({
      name: 'split_requires_pair',
      status: 'PASS',
      details: '0 violations'
    });
  } else {
    checks.push({
      name: 'split_requires_pair',
      status: 'FAIL', 
      details: `${split_events_without_pair} violations`
    });
  }
  
  // 3. Initial pair baseline (random shoe)
  const initial_pair_rate = actualRoundsPlayed ? initial_pairs_total / actualRoundsPlayed : 0;
  const expected_rate = theoreticalPairRate(rules.decks);
  const tolerance_pp = 0.6 / 100; // 0.6 percentage points
  const deviation = Math.abs(initial_pair_rate - expected_rate);
  
  const isRandomSource = effectiveRandom.type === 'prng';
  if (!isRandomSource) {
    checks.push({
      name: 'initial_pair_baseline',
      status: 'INFO',
      details: 'Non-random source detected, skipping baseline check',
      target: `${rules.decks}D ${(expected_rate * 100).toFixed(3)}% ±${tolerance_pp * 100}pp`,
      observed: `${(initial_pair_rate * 100).toFixed(3)}%`
    });
  } else if (actualRoundsPlayed >= 1000000) { // Only check for large runs
    if (deviation <= tolerance_pp) {
      checks.push({
        name: 'initial_pair_baseline',
        status: 'PASS',
        details: 'Within expected range',
        target: `${rules.decks}D ${(expected_rate * 100).toFixed(3)}% ±${tolerance_pp * 100}pp`,
        observed: `${(initial_pair_rate * 100).toFixed(3)}%`
      });
    } else if (deviation <= tolerance_pp * 2) {
      checks.push({
        name: 'initial_pair_baseline',
        status: 'WARN',
        details: 'Outside expected range but within 2x tolerance',
        target: `${rules.decks}D ${(expected_rate * 100).toFixed(3)}% ±${tolerance_pp * 100}pp`,
        observed: `${(initial_pair_rate * 100).toFixed(3)}%`
      });
    } else {
      checks.push({
        name: 'initial_pair_baseline',
        status: 'FAIL',
        details: 'Significantly outside expected range',
        target: `${rules.decks}D ${(expected_rate * 100).toFixed(3)}% ±${tolerance_pp * 100}pp`,
        observed: `${(initial_pair_rate * 100).toFixed(3)}%`
      });
    }
  } else {
    checks.push({
      name: 'initial_pair_baseline',
      status: 'INFO',
      details: 'Insufficient rounds for baseline check (<1M)',
      target: `${rules.decks}D ${(expected_rate * 100).toFixed(3)}%`,
      observed: `${(initial_pair_rate * 100).toFixed(3)}%`
    });
  }
  
  // 4. Round-with-split sanity bound
  const rounds_with_split_rate = actualRoundsPlayed ? rounds_with_split / actualRoundsPlayed : 0;
  const max_threshold = 0.08; // 8% default threshold
  
  if (!isRandomSource) {
    checks.push({
      name: 'rounds_with_split_bound',
      status: 'INFO',
      details: 'Non-random source detected, skipping bound check',
      threshold: `≤ ${(max_threshold * 100).toFixed(1)}%`,
      observed: `${(rounds_with_split_rate * 100).toFixed(2)}%`
    });
  } else if (rounds_with_split_rate <= max_threshold) {
    checks.push({
      name: 'rounds_with_split_bound',
      status: 'PASS',
      details: 'Within expected bound',
      threshold: `≤ ${(max_threshold * 100).toFixed(1)}%`,
      observed: `${(rounds_with_split_rate * 100).toFixed(2)}%`
    });
  } else {
    checks.push({
      name: 'rounds_with_split_bound',
      status: 'WARN',
      details: 'Above expected threshold, inspect histogram',
      threshold: `≤ ${(max_threshold * 100).toFixed(1)}%`,
      observed: `${(rounds_with_split_rate * 100).toFixed(2)}%`
    });
  }
  
  return checks;
}

// ---------- Output ----------
const finalBankroll = bankrollEnabled ? getCurrentBalance() : null;

const round_summary = {
  rounds: actualRoundsPlayed,
  roundWins,
  roundLosses,
  roundPushes,
  winRateRound: actualRoundsPlayed ? roundWins / actualRoundsPlayed : 0,
  lossRateRound: actualRoundsPlayed ? roundLosses / actualRoundsPlayed : 0,
  pushRateRound: actualRoundsPlayed ? roundPushes / actualRoundsPlayed : 0,
};

// Finalize any active streaks at end of simulation
if (currentWinStreak > 0) {
  longestWinStreak = Math.max(longestWinStreak, currentWinStreak);
  totalWinStreaks++;
  sumWinStreakLengths += currentWinStreak;
  winStreakHistogram[currentWinStreak] = (winStreakHistogram[currentWinStreak] || 0) + 1;
}
if (currentLossStreak > 0) {
  longestLossStreak = Math.max(longestLossStreak, currentLossStreak);
  totalLossStreaks++;
  sumLossStreakLengths += currentLossStreak;
  lossStreakHistogram[currentLossStreak] = (lossStreakHistogram[currentLossStreak] || 0) + 1;
}

const streak_statistics = {
  win_streaks: {
    longest: longestWinStreak,
    average: totalWinStreaks > 0 ? sumWinStreakLengths / totalWinStreaks : 0,
    total_count: totalWinStreaks,
    histogram: winStreakHistogram,
  },
  loss_streaks: {
    longest: longestLossStreak,
    average: totalLossStreaks > 0 ? sumLossStreakLengths / totalLossStreaks : 0,
    total_count: totalLossStreaks,
    histogram: lossStreakHistogram,
  },
};

const hand_summary = {
  handsTotal,
  handWins,
  handLosses,
  handPushes,
  winRateHand: handsTotal ? handWins / handsTotal : 0,
  lossRateHand: handsTotal ? handLosses / handsTotal : 0,
  pushRateHand: handsTotal ? handPushes / handsTotal : 0,
};
const volume = {
  rounds: actualRoundsPlayed,
  handsTotal,
  avgHandsPerRound: actualRoundsPlayed ? parseFloat((handsTotal / actualRoundsPlayed).toFixed(6)) : 0,
  split_events: counters.split_events,
  split_hands: counters.split_hands,
};

// ---------- Compute derived metrics and checks ----------
const initial_pair_rate = actualRoundsPlayed ? initial_pairs_total / actualRoundsPlayed : 0;
const rounds_with_split_rate = actualRoundsPlayed ? rounds_with_split / actualRoundsPlayed : 0;
const checks = performInstrumentationChecks();

// Build split depth histogram object  
const split_depth_histogram_obj: Record<string, number> = {};
for (let i = 0; i < split_depth_histogram.length; i++) {
  const key = i === 5 ? '5+' : i.toString();
  split_depth_histogram_obj[key] = split_depth_histogram[i];
}

const round_level = {
  rounds_total: actualRoundsPlayed,
  rounds_with_split: rounds_with_split,
  rounds_with_split_rate: parseFloat(rounds_with_split_rate.toFixed(6)),
  split_depth_histogram: split_depth_histogram_obj,
  initial_pairs_total: initial_pairs_total,
  initial_pair_rate: parseFloat(initial_pair_rate.toFixed(6)),
  initial_pairs_by_rank: initial_pairs_by_rank
};

// Calculate corrected insurance net using formula: 1.5 * payout - bet
const correctedInsuranceNet = 1.5 * counters.insurance_payout_units - counters.insurance_bet_units;

// Update counters.insurance_net_units to use the same corrected calculation
counters.insurance_net_units = correctedInsuranceNet;

// Two-ledger reconciliation identity: the per-event accrual must equal the
// summary formula exactly (both are exact sums of the same events). A
// mismatch means an accounting bug — warn loudly, emit both regardless.
if (Math.abs(insuranceNetUnitsAccrued - correctedInsuranceNet) > 1e-9) {
  console.error(`[INSURANCE-LEDGER-MISMATCH] accrued=${insuranceNetUnitsAccrued} corrected=${correctedInsuranceNet} diff=${insuranceNetUnitsAccrued - correctedInsuranceNet}`);
}

// Compute insurance buckets output
const insuranceBucketOutput = computeInsuranceBucketsOutput();

// Compute per-deck insurance buckets output
const insuranceBucketPerDeckOutput = computeInsuranceBucketsPerDeckOutput();

// Compute monotone-safe calibration
const monotonicityCalibration = computeMonotoneSafeCalibration();

// Compute insurance monotonicity QA
const monotonicityQA = computeInsuranceMonotonicityQA(insuranceBucketOutput.buckets);

if (enableAccuracyTelemetry && debugShoes && currentShoeStats) {
  finalizeCurrentShoe(shoePtr, RC, shoe.length);
}

const unitsDollarsGuard = {
  units_mode: true,
  unit_size: bettingCfg.unit_size ?? 1,
  dollar_to_unit_conversions: 0,
  assert_no_conversion_in_units_mode: true,
};

const handOutcomeVariance = handOutcomeWelford.count > 1
  ? handOutcomeWelford.m2 / (handOutcomeWelford.count - 1)
  : 0;
const handOutcomeStdDev = Math.sqrt(Math.max(0, handOutcomeVariance));
const roundOutcomeVariance = roundOutcomeWelford.count > 1
  ? roundOutcomeWelford.m2 / (roundOutcomeWelford.count - 1)
  : 0;
const roundOutcomeStdDev = Math.sqrt(Math.max(0, roundOutcomeVariance));
const initialBetUnitsTotal = Object.entries(betUnitsHistogram).reduce((sum, [betUnits, frequency]) => {
  const bet = Number(betUnits);
  const count = Number(frequency);
  if (!Number.isFinite(bet) || !Number.isFinite(count)) {
    return sum;
  }
  return sum + (bet * count);
}, 0);

const bettingKind = bettingVM?.getKind();
const isCountBasedRisk = (bettingKind === 'bucket_spread' || isKellyMode) &&
                         counting.key !== "notcounting";
const observedVariancePerHand = handOutcomeVariance;
const observedSdPerHand = handOutcomeStdDev;
const observedVariancePerRound = roundOutcomeVariance;
const observedSdPerRound = roundOutcomeStdDev;
// sumNetUnits / evPerHandUnits / evPerRoundUnits are MAIN-BET ONLY (hand-only
// stat definitions per the literature / CVData conventions). Total money —
// including insurance P&L — is the *_WithInsurance triplet below.
const evPerHandUnits = handsTotal ? sumNetUnits / handsTotal : 0;
const evPerRoundUnits = actualRoundsPlayed ? sumNetUnits / actualRoundsPlayed : 0;
const sumNetUnitsWithInsurance = sumNetUnits + correctedInsuranceNet;
const evPerHandUnitsWithInsurance = handsTotal ? sumNetUnitsWithInsurance / handsTotal : 0;
const evPerRoundUnitsWithInsurance = actualRoundsPlayed ? sumNetUnitsWithInsurance / actualRoundsPlayed : 0;
const primaryRiskBasis = isCountBasedRisk ? 'per_round' : 'per_hand';
const primaryVariance = isCountBasedRisk ? observedVariancePerRound : observedVariancePerHand;
const primarySd = isCountBasedRisk ? observedSdPerRound : observedSdPerHand;
const primaryEv = isCountBasedRisk ? evPerRoundUnits : evPerHandUnits;
const primaryScore = primaryVariance > 0
  ? 1_000_000 * Math.pow(primaryEv, 2) / primaryVariance
  : null;
const primaryDi = primarySd > 0 ? (1000 * primaryEv / primarySd) : null;
const primaryN0 = primaryEv !== 0 ? Math.pow(primarySd / primaryEv, 2) : null;
const primaryMethodology = isCountBasedRisk ? 'observed_round' : 'observed_hand';

let countHistogramMeta: any = null;
let countHistogramData: any = null;
let stateCountHistogramMeta: any = null;
let decisionCountDiagnosticsMeta: any = null;
let decisionCountDiagnosticsData: any = null;
let actionsByStateOutput: Record<string, ActionTapRecord> = {};
let actionsByStateFirstOutput: Record<string, ActionTapRecord> = {};
let actionsByStateFirstSourcesOutput: Record<string, ActionSourceTapRecord> = {};
let betTraceCountsOutput = betTraceCounts;
const evMonotonicityOutput = buildEvMonotonicityOutput();

if (enableAccuracyTelemetry) {
  countHistogramMeta = {
    system: counting.system,
    dimensions: countHistogramDimensions.map(dim => dim.name),
    binning: {} as Record<string, { min: number; max: number; step: number; rounding: string }>,
    sample_time: 'bet_decision',
  };
  stateCountHistogramMeta = {
    system: counting.system,
    dimensions: countHistogramDimensions.map(dim => dim.name),
    binning: {} as Record<string, { min: number; max: number; step: number; rounding: string }>,
    sample_time: 'initial_decision_state',
  };
  if (enableDiagnosticTelemetry) decisionCountDiagnosticsMeta = {
    system: counting.system,
    tc_divisor_mode: tcDivisorMode,
    tc_divisor_basis: tcDivisorBasis,
    tc_bucket_rounding_mode: tcBucketRoundingMode,
    burn_cards: burnCards,
    sample_time: 'bet_decision',
    sample_count: decisionSnapshotSamples,
    fields: {
      raw_tc: 'true count before integer bucket rounding/clamping',
      rounded_tc_unclamped: 'tc bucket rounding (configured mode) before range clamping',
      decision_bucket: 'final bucket used for bet-policy lookup',
      cards_dealt: 'cards dealt before the round starts (includes burn cards)',
      cards_seen: 'cards seen before the round starts (excludes burn cards)',
      cards_remaining: 'cards remaining in shoe before the round starts',
      decks_remaining: 'decks remaining at bet decision',
      decks_remaining_continuous: 'continuous decks_remaining = cards_remaining / 52',
      decks_remaining_quantized_from_remaining: 'quantize(cards_remaining/52) with current tc_divisor_mode',
      decks_remaining_quantized_from_dealt: 'decks - quantize(cards_dealt/52) with current tc_divisor_mode',
      tc_raw_continuous: 'RC / (cards_remaining / 52)',
      tc_raw_from_remaining_quantized: 'RC / quantize(cards_remaining/52)',
      tc_raw_from_dealt_quantized: 'RC / (decks - quantize(cards_dealt/52))',
      depth_pct: 'cards dealt / shoe size * 100 at bet decision',
    },
    binning: {
      raw_tc: { step: RAW_TC_BIN_STEP, rounding: 'nearest' },
      rounded_tc_unclamped: { step: 1, rounding: tcBucketRoundingMode === 'nearest' ? 'round_nearest' : tcBucketRoundingMode === 'floor' ? 'round_floor' : 'round_away_from_zero' },
      decision_bucket: { step: 1, rounding: 'discrete' },
      cards_dealt: { step: CARD_COUNT_BIN_STEP, rounding: 'nearest' },
      cards_seen: { step: CARD_COUNT_BIN_STEP, rounding: 'nearest' },
      cards_remaining: { step: CARD_COUNT_BIN_STEP, rounding: 'nearest' },
      decks_remaining: { step: DECKS_REMAINING_BIN_STEP, rounding: 'nearest' },
      decks_remaining_continuous: { step: DECKS_REMAINING_BIN_STEP, rounding: 'nearest' },
      decks_remaining_quantized_from_remaining: { step: DECKS_REMAINING_BIN_STEP, rounding: 'nearest' },
      decks_remaining_quantized_from_dealt: { step: DECKS_REMAINING_BIN_STEP, rounding: 'nearest' },
      tc_raw_continuous: { step: RAW_TC_BIN_STEP, rounding: 'nearest' },
      tc_raw_from_remaining_quantized: { step: RAW_TC_BIN_STEP, rounding: 'nearest' },
      tc_raw_from_dealt_quantized: { step: RAW_TC_BIN_STEP, rounding: 'nearest' },
      depth_pct: { step: DEPTH_PCT_BIN_STEP, rounding: 'nearest' },
    },
  };
  countHistogramData = {} as Record<string, Record<string, number>>;
  if (enableDiagnosticTelemetry) decisionCountDiagnosticsData = {
    raw_tc: buildNumericHistogramBuckets(rawTcHistogram),
    rounded_tc_unclamped: buildNumericHistogramBuckets(roundedTcUnclampedHistogram),
    decision_bucket: buildNumericHistogramBuckets(decisionBucketHistogram),
    cards_dealt: buildNumericHistogramBuckets(cardsDealtHistogram),
    cards_seen: buildNumericHistogramBuckets(cardsSeenHistogram),
    cards_remaining: buildNumericHistogramBuckets(cardsRemainingHistogram),
    decks_remaining: buildNumericHistogramBuckets(decksRemainingHistogram),
    decks_remaining_continuous: buildNumericHistogramBuckets(decksRemainingContinuousHistogram),
    decks_remaining_quantized_from_remaining: buildNumericHistogramBuckets(decksRemainingFromRemainingQuantizedHistogram),
    decks_remaining_quantized_from_dealt: buildNumericHistogramBuckets(decksRemainingFromDealtQuantizedHistogram),
    tc_raw_continuous: buildNumericHistogramBuckets(tcRawContinuousHistogram),
    tc_raw_from_remaining_quantized: buildNumericHistogramBuckets(tcRawFromRemainingQuantizedHistogram),
    tc_raw_from_dealt_quantized: buildNumericHistogramBuckets(tcRawFromDealtQuantizedHistogram),
    depth_pct: buildNumericHistogramBuckets(depthPctHistogram),
  };
  for (const dim of countHistogramDimensions) {
    const min = Number.isFinite(dim.min) ? dim.min : 0;
    const max = Number.isFinite(dim.max) ? dim.max : 0;
    countHistogramMeta.binning[dim.name] = {
      min,
      max,
      step: dim.step,
      rounding: dim.rounding,
    };
    stateCountHistogramMeta.binning[dim.name] = {
      min,
      max,
      step: dim.step,
      rounding: dim.rounding,
    };
    countHistogramData[dim.name] = buildHistogramBuckets(dim);
  }

  actionsByStateOutput = Object.keys(actionsByStateUpcardAll).reduce((acc, key) => {
    acc[key] = { ...actionsByStateUpcardAll[key] };
    return acc;
  }, {} as Record<string, ActionTapRecord>);

  if (enableFirstDecisionMap) {
    actionsByStateFirstOutput = Object.keys(actionsByStateUpcardFirst).reduce((acc, key) => {
      acc[key] = { ...actionsByStateUpcardFirst[key] };
      return acc;
    }, {} as Record<string, ActionTapRecord>);
    actionsByStateFirstSourcesOutput = Object.keys(actionsByStateUpcardFirstSources).reduce((acc, key) => {
      acc[key] = { ...actionsByStateUpcardFirstSources[key] };
      return acc;
    }, {} as Record<string, ActionSourceTapRecord>);
  }

  if (!betTraceCounts.policy_mode) {
    betTraceCounts.policy_mode = bettingVM ? bettingVM.getKind() : (pol.bet_policy ? 'legacy' : 'flat');
  }
}

// ---------- Risk of Ruin and Bankroll Sizing Calculations ----------

/**
 * Calculate Risk of Ruin using exponential approximation
 * Formula: RoR ≈ exp(-2 × Bankroll × Edge / Variance)
 *
 * @param bankroll Starting bankroll in units
 * @param edge Expected value per hand (as decimal, e.g., 0.0082 for +0.82%)
 * @param variance Variance in units²
 * @returns Risk of ruin as probability (0.0 to 1.0), or null if not applicable
 */
function calculateRiskOfRuin(bankroll: number, edge: number, variance: number): number | null {
  // Only calculate for positive edge (advantage play)
  if (edge <= 0) return null;
  if (variance <= 0) return null;
  if (bankroll <= 0) return null;

  const exponent = (-2 * bankroll * edge) / variance;
  const ror = Math.exp(exponent);

  // Clamp to [0, 1] range (numerical safety)
  return Math.max(0, Math.min(1, ror));
}

/**
 * Calculate recommended bankroll sizes for standard RoR thresholds
 * Formula: Bankroll = -ln(RoR) × Variance / (2 × Edge)
 *
 * @param edge Expected value per hand (as decimal)
 * @param variance Variance in units²
 * @returns Bankroll recommendations for 1%, 5%, 10%, 25% RoR, or null if not applicable
 */
function calculateBankrollSizing(edge: number, variance: number): Record<string, number> | null {
  // Only calculate for positive edge (advantage play)
  if (edge <= 0) return null;
  if (variance <= 0) return null;

  const standardRoRs = {
    ror_1pct: 0.01,
    ror_5pct: 0.05,
    ror_10pct: 0.10,
    ror_25pct: 0.25
  };

  const recommendations: Record<string, number> = {};

  for (const [key, targetRoR] of Object.entries(standardRoRs)) {
    const bankroll = (-Math.log(targetRoR) * variance) / (2 * edge);
    recommendations[key] = Math.ceil(bankroll); // Round up for safety
  }

  return recommendations;
}

// Physical table rounds for shoe-consumption metrics: sit-out wonging and
// forced-state rejection still deal cards from the shoe, so accepted/played
// round counts understate rounds-per-shoe in those modes (Codex P2,
// 2026-07-31). Wonging counts DEALT rounds only — played + observer +
// shadow — because when_out='reshuffle' exits increment
// wongingTotalRounds without dealing a card (second Codex P2, same day).
// Plain runs: identical to actualRoundsPlayed.
// Dealt rounds = processed rounds minus no-deal reshuffle exits. The
// direct exit counter (not played+observer+shadow) also covers
// forced-state runs where a dealt round is REJECTED and never reaches
// actualRoundsPlayed (Codex P2 follow-ons, 2026-07-31).
const wongingDealtRounds = wongingTotalRounds - wongingReshuffleExits;
const physicalRoundsForShoeMetrics = forcedStateEnabled
  // Cap-exit attempts never reach wongingTotalRounds but WERE counted
  // by the forced-state loop — subtract both no-deal kinds here.
  ? forcedStateTotalRounds - wongingReshuffleExits - wongingCapExitAttempts
  : (entryPolicy ? wongingDealtRounds : actualRoundsPlayed);

const out = {
  manifest: {
    version: manifest.manifest_version,
    sim_hash: manifest.sim_hash,
    manifest_id: manifest.manifest_id ?? null,
  },
  rules: {
    decks: rules.decks,
    h17: rules.dealer_hits_soft_17,
    ls: rules.surrender_allowed,
    doa: rules.double_on_any_two,
    das: rules.double_after_split,
    rsa: rules.resplit_aces,
    max_splits: rules.max_splits,
    peek: rules.dealer_peek_mode,
    burn_cards: burnCards,
    hit_split_aces: !!rules.hit_split_aces,
    double_after_split_aces: !!rules.double_after_split_aces,
    surrender_after_split_allowed: !!rules.surrender_after_split_allowed,
  },
  table: {
    total_players: tableCfg.total_players,
    player_seat: tableCfg.player_seat,
    seat_profiles: tableCfg.seat_profiles,
  },
  // Phase 1 / Chunk 7: per-seat baseline telemetry. Counters are accumulated
  // across all rounds in this run. handsPlayed counts hands resolved at the
  // seat (each split adds one). cardsConsumed counts every card drawn into the
  // seat's hands (initial 2 per hand + hits + post-double + post-split). For
  // Phase 1 with total_players>1 forbidden in wonging configurations,
  // roundsActive is always equal to round_summary.rounds for every seat; the
  // field is emitted to keep the schema general for future phases.
  seats: Array.from(seatTelemetry.values())
    .sort((a, b) => a.seat - b.seat)
    .map(t => {
      // Phase 3: derived realized error rate per class. mistakes / baseline
      // when baseline > 0, otherwise null (the bucket was never visited).
      const realized: Record<string, number | null> = {};
      for (const k of ACTION_CLASS_KEYS) {
        const b = t.baselineActionsByClass[k];
        const m = t.mistakesByClass[k];
        realized[k] = b > 0 ? m / b : null;
      }
      return {
        seat: t.seat,
        role: t.role,
        // Phase 2: policyKey identifies the seat-style policy assigned at config
        // time. null for primary (uses the manifest's top-level policies.play_policy)
        // and for any co_seat that wasn't given an explicit assignment in older
        // pre-Chunk-3 manifests.
        policyKey: t.policyKey,
        // Phase 3: mistakeModelKey identifies the mistake-rate model assigned
        // at config time, or null if the seat has no mistake model attached.
        mistakeModelKey: t.mistakeModelKey,
        handsPlayed: t.handsPlayed,
        cardsConsumed: t.cardsConsumed,
        roundsActive: t.roundsActive,
        // Phase 2: per-seat first-decision classification histogram, with one
        // bucket per ACTION_CLASS_KEYS entry. Counts each hand's first decision
        // (post-split sub-hands count separately).
        actionsByClass: t.actionsByClass,
        // Phase 3: per-seat baseline + mistake counts and realized rates.
        // baselineActionsByClass = actions the seat WOULD have taken absent
        // perturbation; mistakesByClass = perturbations that fired;
        // realizedErrorRateByClass = mistakes/baseline (recomputed in
        // index.ts after worker aggregation).
        baselineActionsByClass: t.baselineActionsByClass,
        mistakesByClass: t.mistakesByClass,
        realizedErrorRateByClass: realized,
      };
    }),
  // Phase 3: provenance for the mistake-RNG. Always emitted so downstream
  // consumers (including future hash-function migrations) can identify the
  // exact derivation a result file was produced under. The keying-tuple
  // fields here document the per-run constants; per-decision values are
  // not emitted (would balloon result size; the formula is fixed).
  mistake_rng: {
    hash: MISTAKE_RNG_HASH,
    keying_tuple_constants: {
      manifest_seed: mistakeManifestSeed.toString(),
      shoe_prng_variant: mistakeShoePrngVariant,
      binary_deck_partition: mistakeBinaryDeckPartition,
    },
  },
  counting: {
    system: counting.system,
    ...(counting.key && { key: counting.key }),
    bucket_name: bucketing.name,
    range: [bucketing.range.min, bucketing.range.max],
    tc_divisor_mode: tcDivisorMode,
    tc_divisor_basis: tcDivisorBasis,
    tc_bucket_rounding_mode: tcBucketRoundingMode,
    ...(counting.validation && { validation: counting.validation }),
    ...(counting.insurance && { insurance: counting.insurance }),
  },
  ...(deviationsKey && { deviations_key: deviationsKey }),
  ...(deviationStackKeys && deviationStackKeys.length > 1 && { deviation_stack_keys: deviationStackKeys }),
  deviation_precompiler: compiledDeviationProgram
    ? {
        enabled: compiledDeviationProgram.enabled,
        mode: compiledDeviationProgram.enabled ? 'compiled' : 'none',
        source_pack_count: compiledDeviationProgram.sourcePackCount,
        source_rule_count: compiledDeviationProgram.sourceRuleCount,
        state_keyed_entry_count: compiledDeviationProgram.stateKeyedEntryCount,
        state_scoped_exact_composition_entry_count: compiledDeviationProgram.stateScopedExactCompositionEntryCount,
        exact_composition_keyed_entry_count: compiledDeviationProgram.exactCompositionKeyedEntryCount,
        wildcard_rule_count: compiledDeviationProgram.wildcardRuleCount,
        compile_ms: compiledDeviationProgram.compileMs,
      }
    : {
        enabled: false,
        mode: 'raw_fallback',
        reason: compiledDeviationFallbackReason || 'compile_failed',
      },
  isParallel: false,
  performance: (() => {
    const elapsedMs = Math.max(1, Date.now() - simulationStartMs);
    const throughputRounds = forcedStateEnabled ? forcedStateTotalRounds : actualRoundsPlayed;
    return {
      elapsedMs,
      roundsPerSecond: Math.round(throughputRounds / (elapsedMs / 1000)),
    };
  })(),
  run: {
    rounds: actualRoundsPlayed,
    requestedRounds: forcedStateEnabled ? forcedStateMaxRounds : rounds,
    ...(terminationReason && { terminationReason }),
    ...(entryPolicy && {
      flags: {
        wonging: true,
        entry_policy_key: entryPolicy.key
      }
    }),
    // Semantics provenance (Codex P2, 2026-08-01): flag-on results
    // must self-describe — card flow differs from Phase-1 semantics
    // under the same manifest hash. Emitted ONLY when the flag is on,
    // so default-off outputs (and the bit-identity guarantee against
    // pre-change binaries) are untouched; absence of this field means
    // Phase-1 early-settle semantics.
    ...(enableFullCoseatPlayout && {
      semantics: { full_coseat_playout: true }
    }),
    // Round-net distribution (task #81): emitted ONLY when the flag
    // is on, same bit-identity convention as run.semantics. Keys are
    // roundNet*10 (0.1u resolution — exact for 3:2/6:5/surrender);
    // counts cover RECORDED rounds only.
    ...(enableRoundNetHistogram && {
      round_net_histogram: {
        resolution_units: 0.1,
        counts: roundNetHistogram
      }
    }),
    // Per-round net stream (Work Queue B5): the ordered sequence is written to a
    // separate binary sidecar (not inlined here), as little-endian Int16 at 0.5u
    // resolution. This block records where it is and how many rounds it holds.
    ...(enableRoundNetStream && {
      round_net_stream: {
        path: roundNetStreamPath,
        encoding: 'int16le',
        resolution_units: 0.5,
        count: roundNetStreamCount,
        note: 'read as Int16Array; divide by 2 for units; ordered per-round net'
      }
    }),
    // Post-outcome EV (Work Queue B4): per-round net and bet bucketed by the
    // PREVIOUS round's outcome. Emitted only under --emit-post-outcome-ev;
    // bit-identical absence otherwise. For each bucket, ev_per_round is the mean
    // net per following round, ev_per_initial_bet is net / summed bet (the
    // house-edge basis), and sd_per_round is the per-round standard deviation.
    // Compare the "loss" and "win" buckets: if the return on post-loss rounds
    // differs from post-win rounds, that is the shoe-composition correlation; if
    // they coincide, the prior round carries no signal.
    ...(enablePostOutcomeEv && {
      post_outcome_ev: {
        note: 'per-round net/bet bucketed by the previous round outcome; buckets cover recorded rounds; prev_outcome="none" is each worker\'s first recorded round',
        by_prev_outcome: Object.fromEntries(
          (['win', 'loss', 'push', 'none'] as const).map((k) => {
            const a = postOutcomeByPrev[k];
            const mean = a.rounds > 0 ? a.sumNet / a.rounds : 0;
            const variance = a.rounds > 1 ? (a.sumNetSq - a.rounds * mean * mean) / (a.rounds - 1) : 0;
            return [k, {
              rounds: a.rounds,
              sum_net_units: a.sumNet,
              sum_net_sq_units: a.sumNetSq,  // retained so multi-worker merge can recompute SD exactly
              sum_bet_units: a.sumBet,
              ev_per_round_units: mean,
              ev_per_initial_bet_units: a.sumBet > 0 ? a.sumNet / a.sumBet : 0,
              sd_per_round_units: variance > 0 ? Math.sqrt(variance) : 0,
            }];
          })
        ),
      }
    }),
    ...(observerActive && {
      exposure_observer: (() => {
        const n = expObs.n;
        const covN = n * expObs.sum_bet_tc - expObs.sum_bet * expObs.sum_tc;
        const vbN = n * expObs.sum_bet2 - expObs.sum_bet * expObs.sum_bet;
        const vtN = n * expObs.sum_tc2 - expObs.sum_tc * expObs.sum_tc;
        return {
          observer_key: observerSpec.key,
          n_rounds: n,
          sum_bet: expObs.sum_bet, sum_bet2: expObs.sum_bet2,
          sum_tc: expObs.sum_tc, sum_tc2: expObs.sum_tc2,
          sum_bet_tc: expObs.sum_bet_tc,
          corr_bet_tc: vbN > 0 && vtN > 0 ? covN / Math.sqrt(vbN * vtN) : null,
          depth_bins: expObs.depth_bins,
          insured_rounds: expObs.insured_rounds,
          insured_rounds_bet_ge_2min: expObs.insured_rounds_bet_ge_2min,
          ...(counting.key === observerSpec.key && {
            rounds_observer_rc_neq_played_rc: expObs.rounds_observer_rc_neq_played_rc,
          }),
        };
      })(),
    }),
    ...(bankrollEnabled && {
      bankrollConfig: {
        startingBankroll,
        ...(bankrollGoal !== null && { bankrollGoal }),
        ...(bankrollStopLoss !== null && { bankrollStopLoss }),
      }
    }),
    ...(shoesTerminatedEarly > 0 && {
      shoes_terminated_early: shoesTerminatedEarly,
      shoes_terminated_early_reasons: shoesTerminatedEarlyReasons
    }),
    // Shoe consumption tracking. v8.2 (2026-07-31): emitted for ALL modes
    // (was binary-deck-only, which left session-row shoes_consumed silently
    // null on PRNG runs). Purely additive output fields; the counter itself
    // was always maintained.
    shoes_consumed: physicalRoundsForShoeMetrics > 0 ? shoesConsumed : 0,
    avg_rounds_per_shoe: (physicalRoundsForShoeMetrics > 0 && shoesConsumed > 0)
      ? parseFloat((physicalRoundsForShoeMetrics / shoesConsumed).toFixed(2))
      : 0,
    ...(effectiveRandom.type === 'preshuffled_binary' && {
      final_shoe_index: binaryDeckShoeIndex
    })
  },
  ...(forcedStateEnabled && {
    forced_state: {
      enabled: true,
      count_name: forcedStateCountName,
      count_min: forcedStateCountMin,
      count_max: forcedStateCountMax,
      decks_remaining_min: forcedStateDecksRemainingMin,
      decks_remaining_max: forcedStateDecksRemainingMax,
      accepted_hands_target: forcedStateAcceptedHandsTarget,
      max_rounds: forcedStateMaxRounds,
      sample_time: forcedStateSampleTime,
      total_rounds: forcedStateTotalRounds,
      accepted_rounds: actualRoundsPlayed,
      accepted_hands: handsTotal,
      acceptance_rate: forcedStateTotalRounds > 0
        ? parseFloat((actualRoundsPlayed / forcedStateTotalRounds).toFixed(6))
        : 0,
    }
  }),
  round_summary,
  hand_summary,
  streak_statistics,
  volume,
  round_level,
  checks,
  summary: {
    // Main-bet-only ledger (hand-only stat definitions; excludes insurance).
    sumNetUnits,
    evPerHandUnits,
    // Total-money ledger: main bets + insurance P&L. The truth for money.
    sumNetUnitsWithInsurance,
    evPerHandUnitsWithInsurance,
    evPerRoundUnitsWithInsurance,
    insuranceNetUnitsAccrued,
    initialBetUnitsTotal,
    evPerInitialBetUnits: initialBetUnitsTotal > 0 ? sumNetUnits / initialBetUnitsTotal : 0,
    evPerInitialBetPct: initialBetUnitsTotal > 0 ? (sumNetUnits / initialBetUnitsTotal) * 100 : 0,
    score: primaryScore,
    // Generate warnings for edge cases
    ...((() => {
      const warnings: string[] = [];
      const evPerHand = evPerHandUnits;

      // Warning for very small positive edge
      if (evPerHand > 0 && evPerHand < 0.001) {
        warnings.push("Edge is very small (<0.1%) - bankroll requirements may be impractically large");
      }

      // Warning for negative edge without bankroll
      if (evPerHand <= 0 && !bankrollEnabled) {
        warnings.push("Negative EV - cannot calculate bankroll sizing (house has advantage)");
      }

      return warnings.length > 0 ? { warnings } : {};
    })()),
    ...(enableAccuracyTelemetry ? {
      // Legacy top-level aliases remain per-hand quantities only.
      sdPerHandUnits: parseFloat(observedSdPerHand.toFixed(6)),
      varPerHandUnits: parseFloat(observedVariancePerHand.toFixed(6)),
      variance_methodology: primaryMethodology,
      // Raw Welford state at full IEEE-754 precision. Downstream consumers
      // can recompute variance independently and detect bit-level run-to-run
      // divergence without relying on the parseFloat(toFixed(6)) rounding
      // applied to the public sd/var fields.
      welfordRaw: {
        handOutcome: {
          count: handOutcomeWelford.count,
          mean: handOutcomeWelford.mean,
          m2: handOutcomeWelford.m2,
        },
        handOutcomeWithInsurance: {
          count: handWithInsuranceWelford.count,
          mean: handWithInsuranceWelford.mean,
          m2: handWithInsuranceWelford.m2,
        },
        roundOutcome: {
          count: roundOutcomeWelford.count,
          mean: roundOutcomeWelford.mean,
          m2: roundOutcomeWelford.m2,
        },
      },
      // BJA Ch.10 SD basis (per hand, insurance included): the round's
      // insurance net rides on the round's first hand observation. Mean is
      // emitted at full precision — the multi-worker pooled merge needs it.
      insurance_inclusive: (() => {
        const v = handWithInsuranceWelford.count > 1
          ? handWithInsuranceWelford.m2 / (handWithInsuranceWelford.count - 1)
          : 0;
        return {
          hands: handWithInsuranceWelford.count,
          mean_per_hand: handWithInsuranceWelford.mean,
          variance_per_hand: parseFloat(v.toFixed(6)),
          sd_per_hand: parseFloat(Math.sqrt(Math.max(0, v)).toFixed(6)),
        };
      })(),
      observed: {
        sd: parseFloat(observedSdPerHand.toFixed(6)),
        variance: parseFloat(observedVariancePerHand.toFixed(6)),
        sd_per_round: parseFloat(observedSdPerRound.toFixed(6)),
        variance_per_round: parseFloat(observedVariancePerRound.toFixed(6)),
        sd_per_hand: parseFloat(observedSdPerHand.toFixed(6)),
        variance_per_hand: parseFloat(observedVariancePerHand.toFixed(6)),
      },
      naive: {
        // Legacy fields retained for backward compatibility (per-hand semantics)
        sd: parseFloat(observedSdPerHand.toFixed(6)),
        variance: parseFloat(observedVariancePerHand.toFixed(6)),
        // Explicit per-round and per-hand fields
        sd_per_round: parseFloat(observedSdPerRound.toFixed(6)),
        variance_per_round: parseFloat(observedVariancePerRound.toFixed(6)),
        sd_per_hand: parseFloat(observedSdPerHand.toFixed(6)),
        variance_per_hand: parseFloat(observedVariancePerHand.toFixed(6)),
      },
      risk_primary: {
        methodology: primaryMethodology,
        ev_basis: primaryRiskBasis,
        variance_basis: primaryRiskBasis,
        sd_basis: primaryRiskBasis,
        ev: parseFloat(primaryEv.toFixed(6)),
        variance: parseFloat(primaryVariance.toFixed(6)),
        sd: parseFloat(primarySd.toFixed(6)),
        score: primaryScore !== null ? parseFloat(primaryScore.toFixed(6)) : null,
        di: primaryDi !== null ? parseFloat(primaryDi.toFixed(6)) : null,
        n0: primaryN0 !== null && Number.isFinite(primaryN0) ? parseFloat(primaryN0.toFixed(6)) : null,
      },
      ...(enableLegacyVarianceTelemetry ? {
        legacy_variance_telemetry: {
          per_hand: {
            sum_b: ch10_sum_b,
            sum_w: ch10_sum_w,
            sum_b2: ch10_sum_b2,
            sum_w2: ch10_sum_w2,
            sum_bw: ch10_sum_bw,
            count: ch10_count,
          },
          per_round: {
            sum_b: ch10_round_sum_b,
            sum_w: ch10_round_sum_w,
            sum_b2: ch10_round_sum_b2,
            sum_w2: ch10_round_sum_w2,
            sum_bw: ch10_round_sum_bw,
            count: ch10_round_count,
          },
        }
      } : {}),
    } : {}),
    winLossPush: { wins, losses, pushes }, // hand-level
    doubles: doublesCount,
    surrenders: surrendersCount,
    splits: splitsCount,
    blackjacks: blackjacksCount,
    ...(bankrollEnabled && {
      bankroll: (() => {
        const ror = calculateRiskOfRuin(startingBankroll!, primaryEv, primaryVariance);
        const ruined = !!terminationReason && terminationReason.startsWith('insufficient_bankroll');

        return {
          starting: startingBankroll,
          final: finalBankroll,
          net: finalBankroll! - startingBankroll!,
          ruined,
          ...(ruined ? { ruin_round: actualRoundsPlayed } : {}),
          insurance_net_accrued: insuranceNetUnitsAccrued,
          ...(bankrollStoppedReason ? { stoppedReason: bankrollStoppedReason } : {}),
          ...(ror !== null && { riskOfRuin: parseFloat(ror.toFixed(6)) })
        };
      })()
    }),
    // Bankroll sizing recommendations when bankroll NOT provided
    ...(!bankrollEnabled && (() => {
      const sizing = calculateBankrollSizing(primaryEv, primaryVariance);
      return sizing !== null ? { bankrollRecommendations: sizing } : {};
    })())
  },
  betting: {
    bet_units_histogram: betUnitsHistogram,
    avgBetUnits: totalRoundsPlayed > 0 ? parseFloat((totalBetUnits / totalRoundsPlayed).toFixed(3)) : 0,
    totalBetUnits,
    totalRoundsPlayed,
    ...(isKellyMode && {
      betting_mode: "kelly",
      kelly_fraction_used: kellyFractionUsed,
      pct_bets_at_cap: totalRoundsPlayed > 0 ? parseFloat(((betsAtCap / totalRoundsPlayed) * 100).toFixed(2)) : 0,
      pct_bets_at_min: totalRoundsPlayed > 0 ? parseFloat(((betsAtMin / totalRoundsPlayed) * 100).toFixed(2)) : 0,
      model_edge_by_tc: Object.keys(modelEdgeByTC).reduce((acc, key) => {
        const bucket = parseInt(key);
        const data = modelEdgeByTC[bucket];
        acc[bucket] = data.count > 0 ? parseFloat((data.totalEdge / data.count).toFixed(6)) : 0;
        return acc;
      }, {} as Record<number, number>),
      realized_ev_by_tc: Object.keys(realizedEVByTC).reduce((acc, key) => {
        const bucket = parseInt(key);
        const data = realizedEVByTC[bucket];
        acc[bucket] = data.count > 0 ? parseFloat((data.totalEV / data.count).toFixed(6)) : 0;
        return acc;
      }, {} as Record<number, number>)
    }),
    ...(bettingVM && {
      policy: {
        mode: isKellyMode ? "kelly" : bettingVM.getKind(),
        key: bettingCfg.policy_source?.key || 'bvm',
        name: 'BVM Policy',
        ...(bettingCfg.policy_source && {
          source_spread: {
            key: bettingCfg.policy_source.key,
            path: bettingCfg.policy_source.path,
            ...(bettingCfg.policy_source.spread_definition && {
              spread_definition: bettingCfg.policy_source.spread_definition
            })
          }
        })
      }
    }),
    ...((!bettingVM && pol.bet_policy && isAuthoredBetPolicy(pol.bet_policy)) && {
      policy: {
        mode: pol.bet_policy.mode,
        key: pol.bet_policy.key,
        name: pol.bet_policy.name
      }
    }),
    ...(entryPolicy && {
      wonging: {
        policy_key: entryPolicy.key,
        policy_name: entryPolicy.name,
        enter_condition: describeEntryPredicate(entryPolicy.enter),
        exit_condition: describeEntryPredicate(entryPolicy.exit),
        when_out: entryPolicy.when_out,
        // Provable activation for gate receipts: the original G3 was
        // vacuous because index.js never forwarded the flag and worker
        // stderr is not relayed (Codex P1, 2026-07-31).
        observer_accounting_checks: enableObserverAccountingChecks,
        // No-deal counters emitted so the multi-worker recalc can
        // reconstruct dealt rounds under forced-state (each worker's
        // final cap attempt is in forced_state.total_rounds but in
        // neither wonging round counter — Codex P2, 2026-07-31).
        reshuffle_exits: wongingReshuffleExits,
        // Emitted only for the multi-seat walk-away combination (new
        // 2026-09-14) so every previously-valid configuration's result
        // schema is byte-identical to before.
        ...(persistentTableWonging && entryPolicy?.when_out === 'reshuffle'
          ? { walkaway_lockouts: wongingWalkawayLockouts } : {}),
        cap_exit_attempts: wongingCapExitAttempts,
        total_rounds: wongingTotalRounds,
        // Rounds that actually dealt cards (played + observer + shadow);
        // differs from total_rounds only for HEADS-UP when_out='reshuffle',
        // whose exits consume no cards. Multi-seat reshuffle lockout rounds
        // all deal (observer rounds), so dealt == total there. Shoe metrics
        // use THIS denominator.
        rounds_dealt: wongingDealtRounds,
        rounds_played: wongingRoundsPlayed,
        rounds_sat_out: wongingRoundsSatOut,
        pct_time_at_table: wongingTotalRounds > 0
          ? parseFloat(((wongingRoundsPlayed / wongingTotalRounds) * 100).toFixed(2))
          : 0
      }
    })
  },
  evByBucket: buildEvByBucketRows(evByBucket),
  evByBucketByDremMeta: {
    system: counting.system,
    sample_time: 'bet_decision',
    bucket_definition: 'final clamped bucket used for bet-policy and play-policy lookup (matches evByBucket)',
    drem_definition: 'quantized decksRemainingAtStart under current tc_divisor_mode',
    tc_divisor_mode: tcDivisorMode,
    tc_divisor_basis: tcDivisorBasis,
  },
  evByBucketByDrem: buildBucketDremCrossTabRows(evByBucketByDrem),
  ...(enableRawTcEvTelemetry && bucketing.name === 'TC' ? {
    rawTcEvByBucketMeta: {
      system: counting.system,
      sample_time: 'bet_decision',
      bucket_definition: 'roundTcBucketValue(startTC) before bucketing.range clamp',
      decision_bucket_field: 'evByBucket',
      decision_bucket_definition: 'final clamped bucket used for bet-policy and play-policy lookup',
      tc_bucket_rounding_mode: tcBucketRoundingMode,
      tc_divisor_mode: tcDivisorMode,
      tc_divisor_basis: tcDivisorBasis,
    },
    rawTcEvByBucket: buildRawTcEvByBucketRows(),
    rawTcByDremCrossTabMeta: {
      system: counting.system,
      sample_time: 'bet_decision',
      bucket_definition: 'roundTcBucketValue(startTC) before bucketing.range clamp',
      drem_definition: 'quantized decksRemainingAtStart under current tc_divisor_mode',
      tc_bucket_rounding_mode: tcBucketRoundingMode,
      tc_divisor_mode: tcDivisorMode,
      tc_divisor_basis: tcDivisorBasis,
    },
    rawTcByDremCrossTab: buildBucketDremCrossTabRows(rawTcByDremCrossTab),
  } : {}),
  ...(enableHotCellCompositionTelemetry && bucketing.name === 'TC' ? {
    hotCellCompositionMeta: {
      system: counting.system,
      sample_time: 'bet_decision',
      bucket_definition: 'roundTcBucketValue(startTC) before bucketing.range clamp',
      drem_definition: 'quantized decksRemainingAtStart under current tc_divisor_mode',
      tc_bucket_rounding_mode: tcBucketRoundingMode,
      tc_divisor_mode: tcDivisorMode,
      tc_divisor_basis: tcDivisorBasis,
      target_cells_source: hotCellTargetSource,
      target_cells: HOT_CELL_TARGETS.map(target => ({ ...target })),
      remaining_card_fields: {
        avgRemainingAces: 'actual aces remaining in the undealt shoe at bet decision',
        avgRemainingTens: 'actual ten-valued cards remaining in the undealt shoe at bet decision',
        avgRemainingLow: 'actual low cards (2-6) remaining in the undealt shoe at bet decision',
        avgRemainingNeutral: 'actual neutral cards (7-9) remaining in the undealt shoe at bet decision',
        avgRemainingByRank: 'actual remaining normalized rank counts (A,2-9,T) in the undealt shoe at bet decision',
      },
      initial_state_definition: 'classifyInitialState(player initial hand, dealer upcard) at the first decision point',
    },
    hotCellComposition: buildHotCellCompositionRows(hotCellComposition),
    hotCellStateOutcomeMeta: {
      system: counting.system,
      sample_time: 'round_end',
      bucket_definition: 'roundTcBucketValue(startTC) before bucketing.range clamp',
      drem_definition: 'quantized decksRemainingAtStart under current tc_divisor_mode',
      initial_state_definition: 'classifyInitialState(player initial hand, dealer upcard) at the first decision point',
      first_action_definition: 'first action taken on the original hand, or no_decision for natural-resolved rounds',
      tc_bucket_rounding_mode: tcBucketRoundingMode,
      tc_divisor_mode: tcDivisorMode,
      tc_divisor_basis: tcDivisorBasis,
      target_cells_source: hotCellTargetSource,
      target_cells: HOT_CELL_TARGETS.map(target => ({ ...target })),
    },
    hotCellStateOutcome: buildHotCellStateOutcomeRows(hotCellStateOutcome),
    hotStateCompositionSignaturesMeta: {
      system: counting.system,
      enabled: enableHotStateCompositionSignatures,
      sample_time: 'round_end',
      bucket_definition: 'roundTcBucketValue(startTC) before bucketing.range clamp',
      drem_definition: 'quantized decksRemainingAtStart under current tc_divisor_mode',
      initial_state_definition: 'classifyInitialState(player initial hand, dealer upcard) at the first decision point',
      signature_definition: 'exact normalized remaining rank counts (A,2-9,T) at bet decision for the unresolved target state',
      signature_key_format: 'comma-separated counts aligned to [A,2,3,4,5,6,7,8,9,T]',
      signature_hash: 'sha1(signature_key_format) truncated to 12 hex chars',
      tc_bucket_rounding_mode: tcBucketRoundingMode,
      tc_divisor_mode: tcDivisorMode,
      tc_divisor_basis: tcDivisorBasis,
      target_cells_source: hotCellTargetSource,
      target_cells: HOT_CELL_TARGETS.map(target => ({ ...target })),
      target_states_source: hotStateTraceTargetSource,
      target_states: [...HOT_STATE_TRACE_TARGETS],
      worker_histogram_definition: 'worker index to round-count contribution map after worker aggregation',
    },
    ...(enableHotStateCompositionSignatures ? {
      hotStateCompositionSignatures: buildHotStateCompositionSignatureRows(hotStateCompositionSignatures),
    } : {}),
    hotStateTraceMeta: {
      system: counting.system,
      sample_limit_per_segment: HOT_STATE_TRACE_SAMPLE_LIMIT_PER_SEGMENT,
      signatures_enabled: enableHotStateCompositionSignatures,
      target_cells_source: hotCellTargetSource,
      target_cells: HOT_CELL_TARGETS.map(target => ({ ...target })),
      target_states_source: hotStateTraceTargetSource,
      target_states: [...HOT_STATE_TRACE_TARGETS],
      checkpoint_segment_definition: sortedCustomCheckpointRounds.length > 0
        ? `per-worker round windows derived from --checkpoint-rounds: ${sortedCustomCheckpointRounds.join(',')}`
        : 'all',
      fields: {
        workerId: 'worker index that emitted the trace sample before aggregation',
        dealerHoleTag: 'normalized hidden dealer hole-card tag for the round',
        dealerFinalClass: 'dealer terminal class: BJ, bust, 17-21, or no_play for player-natural early settlement',
        remainingByRank: 'remaining normalized rank counts at bet decision',
      },
    },
    hotStateTraceSamples: hotStateTraceSamples.slice(),
    ...(FOCUSED_STATE_TRACE_TARGETS.length > 0 ? {
      focusedStateTraceMeta: {
        system: counting.system,
        sample_time: 'round_end',
        target_source: focusedStateTraceTargetSource,
        target_rows_definition: 'capture every accepted round whose exact (bucket, dremSlot, initialStateKey) matches BJW_FOCUSED_STATE_TRACE_TARGETS',
        sampling_strategy: 'per-worker reservoir sample over exact target+segment matches',
        sample_limit_per_target_segment_per_worker: FOCUSED_STATE_TRACE_SAMPLE_LIMIT_PER_TARGET_SEGMENT_PER_WORKER,
        targets: FOCUSED_STATE_TRACE_TARGETS.map(target => ({ ...target })),
        checkpoint_segment_definition: sortedCustomCheckpointRounds.length > 0
          ? `per-worker round windows derived from --checkpoint-rounds: ${sortedCustomCheckpointRounds.join(',')}`
          : 'all',
        classification_rules: { ...FOCUSED_STATE_TRACE_CLASSIFICATION_RULES },
        fields: {
          playerInitialCardsKey: 'exact two-card player deal with rank and suit in deal order',
          playerInitialRanksKey: 'sorted two-card player rank composition, normalized to A/2-9/T',
          shadowInitialCardsKeys: 'exact two-card shadow-seat deals in seat order after us',
          dealerInitialCardsKey: 'dealer upcard and hole card with rank and suit in deal order',
          initialDealSequenceKey: 'full initial table deal sequence in actual deal order under current seat convention',
          roundStartShoeId: 'shoe index in force when the traced round began',
          roundsInCurrentShoeStart: 'round count already consumed from the current shoe before this round began',
          isFirstRoundOfShoe: 'true when the traced round started immediately after a reshuffle/burn sequence',
          shoePtrStart: 'shoe pointer at round start, before the round consumed any cards',
          shoePtrEnd: 'shoe pointer after the round completed',
          cardsRemainingAtStart: 'cards left in the current shoe before the round started',
          cardsSeenAtStartExBurn: 'cards dealt from the current shoe before round start, excluding configured burn cards',
          burnCardsAppliedInCurrentShoe: 'configured burn cards removed from the current shoe before any rounds were dealt',
          cutCardIndex: 'cut-card trigger index for the current shoe',
          prngCallsAtRoundStart: 'cumulative PRNG call count at round start for this worker',
          shoeShufflePrngStateBefore: 'PRNG state immediately before the current shoe was shuffled, or null for non-PRNG shoe sources',
          shoeShufflePrngCallsBefore: 'PRNG call count immediately before the current shoe was shuffled, or null for non-PRNG shoe sources',
          shoeShufflePrngStateAfter: 'PRNG state immediately after the current shoe was shuffled, or null for non-PRNG shoe sources',
          shoeShufflePrngCallsAfter: 'PRNG call count immediately after the current shoe was shuffled, or null for non-PRNG shoe sources',
          dealerFinalCardsKey: 'dealer terminal card sequence after reveal and draw',
          dealerFinalTotal: 'dealer terminal hard/soft total, or null when dealer did not play',
          dealerFinalClass: 'dealer terminal class: BJ, bust, 17-21, or no_play for player-natural early settlement',
          firstAction: 'first action taken on the original hand, or no_decision for natural-resolved rounds',
          roundOutcomeClass: 'natural outcome label, single-hand settlement label, or +joined multihand settlement labels',
          playerFinalHands: 'terminal player hands with cards, wager, outcome label, and split/double/surrender flags',
          remainingByRank: 'remaining normalized rank counts at bet decision',
          splitInitialDrawTrace: 'optional live state for the first original-hand split: pre-left/pre-right draw shoe pointers, cache snapshots, actual undealt-shoe histograms, normalized top-of-shoe prefixes, and the actual second cards dealt to each split hand',
        },
      },
      focusedStateTraceRows: Array.from(focusedStateTraceRowsByKey.values())
        .flat()
        .sort((a, b) => (
          a.bucket !== b.bucket ? a.bucket - b.bucket
          : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
          : a.initialStateKey.localeCompare(b.initialStateKey)
          || a.segmentLabel.localeCompare(b.segmentLabel)
          || a.workerId - b.workerId
          || a.round - b.round
        )),
    } : {}),
  } : {}),
  ...(enableFreshShoeTopProbe ? {
    freshShoeTopProbeMeta: {
      enabled: true,
      scope: 'post-burn positions 0 and 1 of each newly shuffled shoe actually entered by the simulator',
      burn_cards_per_shoe: burnCards,
      position_definition: 'position 0 is shoe[shoePtr] immediately after applyBurnCardsToCurrentShoe; position 1 is the next undealt card',
      ordered_pair_key_format: 'comma-separated normalized ranks for (position0,position1)',
      rank_normalization: 'J/Q/K collapsed to T',
    },
    freshShoeTopProbe: {
      shoesObserved: freshShoeTopProbe.shoesObserved,
      shortShoesSkipped: freshShoeTopProbe.shortShoesSkipped,
      postBurnPosition0Ranks: { ...freshShoeTopProbe.postBurnPosition0Ranks },
      postBurnPosition1Ranks: { ...freshShoeTopProbe.postBurnPosition1Ranks },
      orderedPairHistogram: { ...freshShoeTopProbe.orderedPairHistogram },
    },
  } : {}),
  ...(enableMatchedDepthTopProbe ? {
    matchedDepthTopProbeMeta: {
      enabled: true,
      fixed_positions_after_burn: [...matchedDepthFixedPositions],
      split_ptr_min: matchedDepthSplitPtrMin,
      split_ptr_max: matchedDepthSplitPtrMax,
      fixed_position_definition: 'for each entered shoe, record the undealt cards at post-burn absolute positions listed in fixed_positions_after_burn and compare position 0 vs position 1 there',
      split_site_definition: 'record the first original-hand split second-card draw sites whose pre-draw shoePtr falls within [split_ptr_min, split_ptr_max], regardless of hand state',
      ordered_pair_key_format: 'comma-separated normalized ranks for (position0,position1)',
      rank_normalization: 'J/Q/K collapsed to T',
      expected_distribution_definition: 'per-observation exact undealt-shoe rank histogram normalized to single-draw probabilities, then averaged across observations',
    },
    matchedDepthTopProbe: {
      fixedPositionBuckets: Object.fromEntries(
        Object.entries(matchedDepthTopProbe.fixedPositionBuckets).map(([position, bucket]) => [
          position,
          {
            observations: bucket.observations,
            shortSuffixSkipped: bucket.shortSuffixSkipped,
            cacheVsShoeMismatchRows: bucket.cacheVsShoeMismatchRows,
            position0Ranks: { ...bucket.position0Ranks },
            position1Ranks: { ...bucket.position1Ranks },
            orderedPairHistogram: { ...bucket.orderedPairHistogram },
            expectedRankSums: { ...bucket.expectedRankSums },
          },
        ])
      ),
      leftSplitSiteBucket: {
        observations: matchedDepthTopProbe.leftSplitSiteBucket.observations,
        shortSuffixSkipped: matchedDepthTopProbe.leftSplitSiteBucket.shortSuffixSkipped,
        cacheVsShoeMismatchRows: matchedDepthTopProbe.leftSplitSiteBucket.cacheVsShoeMismatchRows,
        position0Ranks: { ...matchedDepthTopProbe.leftSplitSiteBucket.position0Ranks },
        position1Ranks: { ...matchedDepthTopProbe.leftSplitSiteBucket.position1Ranks },
        orderedPairHistogram: { ...matchedDepthTopProbe.leftSplitSiteBucket.orderedPairHistogram },
        expectedRankSums: { ...matchedDepthTopProbe.leftSplitSiteBucket.expectedRankSums },
      },
      rightSplitSiteBucket: {
        observations: matchedDepthTopProbe.rightSplitSiteBucket.observations,
        shortSuffixSkipped: matchedDepthTopProbe.rightSplitSiteBucket.shortSuffixSkipped,
        cacheVsShoeMismatchRows: matchedDepthTopProbe.rightSplitSiteBucket.cacheVsShoeMismatchRows,
        position0Ranks: { ...matchedDepthTopProbe.rightSplitSiteBucket.position0Ranks },
        position1Ranks: { ...matchedDepthTopProbe.rightSplitSiteBucket.position1Ranks },
        orderedPairHistogram: { ...matchedDepthTopProbe.rightSplitSiteBucket.orderedPairHistogram },
        expectedRankSums: { ...matchedDepthTopProbe.rightSplitSiteBucket.expectedRankSums },
      },
    },
  } : {}),
  ...(bucketCheckpoints.length > 0 ? { bucketCheckpoints } : {}),
  ...(hotCellCompositionCheckpoints.length > 0 ? { hotCellCompositionCheckpoints } : {}),
  ...(hotCellStateOutcomeCheckpoints.length > 0 ? { hotCellStateOutcomeCheckpoints } : {}),
  ...(enableHotStateCompositionSignatures && hotStateCompositionSignaturesCheckpoints.length > 0
    ? { hotStateCompositionSignaturesCheckpoints }
    : {}),
  // Per-(TC bucket, quantized d_rem slot) cross-tab. Added 2026-04-19 to investigate the parity
  // oscillation in per-TC EV observed at high true counts. Each entry reports rounds, hands, net
  // units, total bet units, and per-hand EV for the (bucket, d_rem_slot) cell. d_rem_slot is the
  // quantized decks-remaining at bet decision (already in half-deck/quarter-deck/etc. increments
  // per `tc_divisor_mode`).
  tcByDremCrossTab: buildBucketDremCrossTabRows(tcByDremCrossTab),
  // PRNG audit checkpoints: state and call-count at selected round boundaries, recorded only
  // when --enable-diagnostics is on. Used to verify the "1B is prefix of 20B" hypothesis —
  // if state at round N matches across runs with same seed, the prefix holds up to round N.
  prngCheckpoints: prngCheckpoints.slice(),
  ...(enableRoundAuditTelemetry ? {
    roundAuditMeta: {
      sample_time: 'round_end',
      purpose: 'deterministic rolling digest for same-seed prefix audits across different total run lengths',
      checkpoint_definition: 'snapshots are emitted at explicit --checkpoint-rounds per-worker accepted-round boundaries',
      hash_definition: 'two independent unsigned 32-bit rolling hashes over selected round-start, initial-card, action, settlement, and round-end fields',
      fields: [
        'round',
        'startRC',
        'startBucket',
        'startRawTcBucket',
        'decksRemainingAtStart',
        'shoePtrStart',
        'shoePtrEnd',
        'endRC',
        'units',
        'roundNet',
        'hands',
        'splitEvents',
        'doubledHands',
        'surrenderedHands',
        'firstAction',
        'playerInitial',
        'shadowInitialCardsKeys',
        'dealerInitial',
        'initialDealSequenceKey',
        'dealerFinal',
        'playerNatural',
        'dealerNatural',
      ],
    },
    roundAuditCheckpoints: roundAuditCheckpoints.slice(),
  } : {}),
  ...(enableDealerOutcomeTelemetry ? { dealerOutcomeStats } : {}),
  // EXACT DECISION VARIABLE STATS (Test 1: Claude AI Critique Response)
  // Track EV by the exact count value used for betting decisions (not bucketed)
  // This definitively tests if KO monotonicity violations are binning artifacts
  exactDecisionVarStats: Array.from(exactDecisionVarMap.entries())
    .map(([value, stats]) => ({
      decisionVar: value,
      hands: stats.hands,
      evPerHandUnits: stats.hands > 0 ? stats.sumNetUnits / stats.hands : 0,
      totalBetUnits: stats.totalBetUnits,
      avgBetUnits: stats.hands > 0 ? stats.totalBetUnits / stats.hands : 0,
      // Calculate SD using Bessel's correction (n-1)
      sd: stats.hands > 1
        ? Math.sqrt((stats.sumNetUnitsSq - (stats.sumNetUnits * stats.sumNetUnits) / stats.hands) / (stats.hands - 1))
        : 0
    }))
    .sort((a, b) => a.decisionVar - b.decisionVar),
  effective: {
    random_source: effectiveRandom,
  },
  downgrades,
  ignored_settings,
  warnings,
  counters,
  ...(enableAccuracyTelemetry ? {
    actions_by_state_upcard: actionsByStateOutput,
    ...(enableFirstDecisionMap ? {
      actions_by_state_upcard_first: actionsByStateFirstOutput,
      actions_by_state_upcard_first_sources: actionsByStateFirstSourcesOutput,
    } : {}),
    count_histogram_meta: countHistogramMeta,
    count_histogram: countHistogramData,
    state_count_histogram_meta: stateCountHistogramMeta,
    state_count_histogram: stateCountHistogram,
    decision_count_diagnostics_meta: decisionCountDiagnosticsMeta,
    decision_count_diagnostics: decisionCountDiagnosticsData,
    ev_monotonicity: evMonotonicityOutput,
    dealer_upcard_histogram: dealerUpcardHistogram,
    dealer_upcard_when_pair_histogram: dealerUpcardWhenPairHistogram,
    bet_trace_counts: betTraceCountsOutput,
    bet_trace_samples: betTraceSamples,
    units_dollars_guard: unitsDollarsGuard,
    split_hand_outcomes: splitHandOutcomes,
    ...(debugShoes && shoeSummaries.length > 0 ? { shoe_summaries: shoeSummaries } : {}),
  } : {}),
  ...(enableDecisionTelemetry ? {
    decision_telemetry: {
      total_decision_points: totalDecisionPoints,
      situations: Array.from(decisionTelemetry.entries()).map(([situationKey, data]) => {
        // Convert actions Map to object
        const actionsObj: Record<string, { count: number; avgEV: number; sdEV: number }> = {};
        for (const [actionName, record] of data.actions.entries()) {
          const avgEV = record.count > 0 ? record.sumEV / record.count : 0;
          const variance = record.count > 1
            ? (record.sumEVSq - (record.sumEV * record.sumEV / record.count)) / (record.count - 1)
            : 0;
          const sdEV = Math.sqrt(Math.max(0, variance));
          actionsObj[actionName] = {
            count: record.count,
            avgEV: parseFloat(avgEV.toFixed(6)),
            sdEV: parseFloat(sdEV.toFixed(6))
          };
        }

        return {
          situation: situationKey,
          frequency: data.frequency,
          player: data.player,
          dealer_upcard: data.dealer_upcard,
          tc_bucket: data.tc_bucket,
          basic_strategy_action: data.basic_strategy_action,
          actions: actionsObj
        };
      }).sort((a, b) => {
        // Sort by TC bucket first, then by situation
        if (a.tc_bucket !== b.tc_bucket) return a.tc_bucket - b.tc_bucket;
        return a.situation.localeCompare(b.situation);
      })
    }
  } : {}),
  debug: {
    playerNaturalCount,
    dealerNaturalCount,
    naturalPushCount,
    naturalRates: {
      playerNaturalRate: actualRoundsPlayed ? playerNaturalCount / actualRoundsPlayed : 0,
      dealerNaturalRate: actualRoundsPlayed ? dealerNaturalCount / actualRoundsPlayed : 0,
      naturalPushRate: actualRoundsPlayed ? naturalPushCount / actualRoundsPlayed : 0
    },
    insuranceStats: {
      insuranceNetUnits: correctedInsuranceNet,
      insuranceWinRate: counters.insurance_taken > 0 ? counters.insurance_wins / counters.insurance_taken : 0,
      grossPayoutRate: counters.insurance_bet_units > 0 ? counters.insurance_payout_units / counters.insurance_bet_units : 0,
      insuranceBetCount: counters.insurance_taken,
      insuranceWinCount: counters.insurance_wins
    },
    insurance_qa: {
      bet_units: counters.insurance_bet_units,
      wins: counters.insurance_wins,
      payout_units: counters.insurance_payout_units,
      stake_on_wins: counters.insurance_payout_units / 2,
      net_units: correctedInsuranceNet,
      effective_p: counters.insurance_bet_units > 0 ? (counters.insurance_payout_units / 2) / counters.insurance_bet_units : 0,
      expected_ev_per_unit_at_p: counters.insurance_bet_units > 0 ? 
        3 * ((counters.insurance_payout_units / 2) / counters.insurance_bet_units) - 1 : 0
    },
    // COUNT×DEPTH Insurance Buckets (system-agnostic)
    insurance_buckets_meta: insuranceBucketOutput.meta,
    insurance_buckets: insuranceBucketOutput.buckets,
    ...(insuranceBucketOutput.calibration && {
      insuranceCalibration: insuranceBucketOutput.calibration
    }),
    // Per-Deck Insurance Buckets (normalized view)
    insurance_buckets_per_deck_meta: insuranceBucketPerDeckOutput.meta,
    insurance_buckets_per_deck: insuranceBucketPerDeckOutput.buckets,
    // Monotone-Safe Calibration (both dimensions)
    insuranceCalibration_monotone: monotonicityCalibration,
    // Insurance Monotonicity QA (finalize-time only)
    insurance_monotonicity: monotonicityQA.monotonicity,
    ...(monotonicityQA.warning && {
      insurance_buckets_warning: monotonicityQA.warning
    })
  },
  // COUNT×DEPTH Insurance Buckets (system-agnostic) - moved to top-level for easier access
  insurance_buckets_meta: insuranceBucketOutput.meta,
  insurance_buckets: insuranceBucketOutput.buckets,
  ...(insuranceBucketOutput.calibration && {
    insuranceCalibration: insuranceBucketOutput.calibration
  }),
  // Per-Deck Insurance Buckets (normalized view)
  insurance_buckets_per_deck_meta: insuranceBucketPerDeckOutput.meta,
  insurance_buckets_per_deck: insuranceBucketPerDeckOutput.buckets,
  // Monotone-Safe Calibration (both dimensions)
  insuranceCalibration_monotone: monotonicityCalibration,
  // Insurance Monotonicity QA (finalize-time only)
  insurance_monotonicity: monotonicityQA.monotonicity,
  meta: {
    output_version: "lite-telemetry-1.2",
    notes: "Adds count- and rule-agnostic telemetry for accuracy & regression. Adds actions_by_state_upcard_first (first-decision only).",
    insurance_fix: "Insurance net calculation corrected to: 1.5 * payout_units - bet_units"
  },
};

// ---------- Close CSV file ----------
if (csvFile) {
  csvFile.end();
}

// ---------- Close binary deck file ----------
if (binaryDeckFd !== null) {
  fs.closeSync(binaryDeckFd);
  console.log(`[INFO] Binary deck file closed`);
}

if (enableRoundNetStream && roundNetStreamFd >= 0) {
  flushRoundNetStream();
  fs.closeSync(roundNetStreamFd);
  console.log(`[INFO] Round-net stream written: ${roundNetStreamCount.toLocaleString()} rounds -> ${roundNetStreamPath}`);
}

if (outPath) {
  fs.writeFileSync(path.resolve(outPath), JSON.stringify(out, null, 2), 'utf-8');
}
console.log(JSON.stringify(out, null, 2));

  })();
  __simulationDone.catch((err: unknown) => { console.error('[FATAL] simulator entry crashed:', err); process.exit(1); });
  // Batch-host reload mode (docs/design/batch_session_host_SPEC.md):
  // expose the CLI IIFE's completion promise so a host that re-requires
  // this module per session (require-cache reset) can await the run.
  // Inert everywhere else — nothing in the repo reads it except
  // batch_host.js --mode reload.
  try { (module as any).exports.done = __simulationDone; } catch { /* non-CJS context */ }
} // End of CLI execution block
