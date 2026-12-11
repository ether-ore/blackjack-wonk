#!/usr/bin/env node
/**
 * Blackjack Simulator - Unified Entry Point
 *
 * Automatically runs in single-threaded or multi-threaded mode based on --workers flag.
 *
 * Usage:
 *   # Single-threaded (default)
 *   node dist/index.js --manifest path.json --rounds 1000000 [--out results.json]
 *
 *   # Multi-threaded
 *   node dist/index.js --manifest path.json --rounds 500000000 --workers 8 [--out results.json]
 *
 * Features:
 * - Single-threaded mode (--workers 1 or omitted): Fast startup, lower overhead
 * - Multi-threaded mode (--workers N): 4-8x speedup on multi-core systems
 * - Deterministic seeding (base seed + worker index in parallel mode)
 * - Result aggregation with proper statistical merging (parallel mode)
 */

import { Worker } from 'worker_threads';
import { spawn } from 'child_process';
import * as os from 'os';
import * as fs from 'fs';
import * as path from 'path';

// ---------- CLI Argument Parsing ----------
function arg(flag: string, fallback?: string): string | undefined {
  const ix = process.argv.indexOf(flag);
  return ix >= 0 ? process.argv[ix + 1] : fallback;
}

function findOutputPathsConfig(startDir: string): string | null {
  let dir = path.resolve(startDir);
  while (true) {
    const candidate = path.join(dir, 'data', 'config', 'output_paths.json');
    if (fs.existsSync(candidate)) {
      return candidate;
    }
    const parent = path.dirname(dir);
    if (parent === dir) {
      break;
    }
    dir = parent;
  }
  return null;
}

function resolveConfigBaseDir(configPath: string): { baseDir: string; repoRoot: string } {
  const baseDir = path.dirname(configPath);
  const parent = path.dirname(baseDir);
  const grandparent = path.dirname(parent);
  if (path.basename(baseDir) === 'config' && path.basename(parent) === 'data') {
    return { baseDir, repoRoot: grandparent };
  }
  return { baseDir, repoRoot: path.dirname(baseDir) };
}

function loadOutputPathsConfig(manifestPath: string): { config: any; baseDir: string; repoRoot: string } {
  const envPath = process.env.OUTPUT_PATHS_CONFIG;
  if (envPath && fs.existsSync(envPath)) {
    const { baseDir, repoRoot } = resolveConfigBaseDir(envPath);
    return { config: JSON.parse(fs.readFileSync(envPath, 'utf-8')), baseDir, repoRoot };
  }
  const searchFromManifest = findOutputPathsConfig(path.dirname(path.resolve(manifestPath)));
  if (searchFromManifest) {
    const { baseDir, repoRoot } = resolveConfigBaseDir(searchFromManifest);
    return {
      config: JSON.parse(fs.readFileSync(searchFromManifest, 'utf-8')),
      baseDir,
      repoRoot
    };
  }
  const searchFromCwd = findOutputPathsConfig(process.cwd());
  if (searchFromCwd) {
    const { baseDir, repoRoot } = resolveConfigBaseDir(searchFromCwd);
    return {
      config: JSON.parse(fs.readFileSync(searchFromCwd, 'utf-8')),
      baseDir,
      repoRoot
    };
  }
  throw new Error('Missing output_paths.json. Set OUTPUT_PATHS_CONFIG or place data/config/output_paths.json in the repo.');
}

function determineResultKind(manifestData: any, simulationMode: string, outKindArg?: string): string {
  if (outKindArg && outKindArg !== 'auto') {
    return outKindArg;
  }
  if (simulationMode === 'deviation-discovery') {
    return 'deviation_discovery';
  }
  const manifestKind = manifestData?.meta?.manifest_kind;
  if (manifestKind) {
    return manifestKind;
  }
  if (manifestData?.forced_state?.enabled) {
    return 'forced_state';
  }
  return 'play';
}

function renderFilenameTemplate(template: string, manifestPath: string, manifestId: string | null): string {
  const manifestBasename = path.basename(manifestPath);
  const safeManifestId = manifestId || manifestBasename.replace('.json', '');
  return template
    .replaceAll('{manifest_id}', safeManifestId)
    .replaceAll('{manifest_basename}', manifestBasename);
}

function resolveResultsOutPath(
  manifestData: any,
  manifestPath: string,
  simulationMode: string,
  outKindArg?: string
): { outPath: string; resultKind: string } {
  const { config: outputPaths, repoRoot } = loadOutputPathsConfig(manifestPath);
  const resultKind = determineResultKind(manifestData, simulationMode, outKindArg);
  const resultsCfg = outputPaths?.results || {};
  const resultsDirRaw = resultsCfg[resultKind];
  if (!resultsDirRaw) {
    throw new Error(`results.${resultKind} not found in output_paths.json`);
  }
  const resultsDir = path.isAbsolute(resultsDirRaw)
    ? resultsDirRaw
    : path.join(repoRoot, resultsDirRaw);
  const template = resultsCfg.filename_template;
  if (!template || typeof template !== 'string') {
    throw new Error('results.filename_template missing in output_paths.json');
  }
  const manifestId = manifestData?.manifest_id ?? null;
  const filename = renderFilenameTemplate(template, manifestPath, manifestId);
  return { outPath: path.join(resultsDir, filename), resultKind };
}

function attachResultLinkage(
  resultObj: any,
  manifestPath: string,
  manifestKind: string | null,
  resultPath: string | null,
  resultKind: string,
  simulationMode: string
) {
  if (!resultObj.manifest || typeof resultObj.manifest !== 'object') {
    resultObj.manifest = {};
  }
  resultObj.manifest.path = manifestPath;
  resultObj.manifest.kind = manifestKind;
  if (!resultObj.result || typeof resultObj.result !== 'object') {
    resultObj.result = {};
  }
  resultObj.result.path = resultPath;
  resultObj.result.kind = resultKind;
  resultObj.result.mode = simulationMode;
  resultObj.result.generated_at = new Date().toISOString();
}

function updateManifestLinkage(
  manifestPath: string,
  resultPath: string,
  resultKind: string,
  simulationMode: string
) {
  // Linkage lives in a gitignored sidecar (<manifest>.lastrun.json), never in
  // the manifest itself. The manifest is a content-addressed artifact: its
  // embedded sim_hash covers every field except generated_at/sim_hash/
  // manifest_id, so an in-place rewrite breaks `recompute(file) == embedded`
  // — the pre-2026-09-06 mutation did exactly that (and JSON.stringify also
  // retyped Python's integral floats, e.g. unit_size 1.0 -> 1). The sidecar
  // is written atomically (tmp + rename), which also removes the concurrent-
  // write corruption the old in-place rewrite suffered.
  try {
    const sidecarPath = manifestPath + '.lastrun.json';
    const tmpPath = sidecarPath + `.tmp-${process.pid}`;
    const linkage = {
      manifest_path: manifestPath,
      last_result_path: resultPath,
      last_result_kind: resultKind,
      last_result_mode: simulationMode,
      last_result_generated_at: new Date().toISOString(),
    };
    fs.writeFileSync(tmpPath, JSON.stringify(linkage, null, 2) + '\n');
    fs.renameSync(tmpPath, sidecarPath);
  } catch (err: any) {
    console.error(`[WARN] Failed to write manifest linkage sidecar: ${err.message}`);
  }
}

const manifestPath = arg('--manifest')!;
const totalRoundsStr = arg('--rounds', '1000000')!;
const totalRounds = parseInt(totalRoundsStr, 10);
const workerCountStr = arg('--workers', '1')!;  // Default to single-threaded
const workerCount = parseInt(workerCountStr, 10);
let outPath = arg('--out');
const outKindArg = arg('--out-kind');
const simulationMode = arg('--mode', 'normal')!;
// Accuracy telemetry is now always enabled (no longer optional)
const enableAccuracyTelemetry = true;
const enableDecisionTelemetry = simulationMode === 'deviation-discovery';
// Diagnostic telemetry: off by default for performance. Pass --enable-diagnostics to enable.
const enableDiagnostics = process.argv.includes('--enable-diagnostics');
// --no-manifest-linkage disables updateManifestLinkage's sidecar write
// (<manifest>.lastrun.json). Since 2026-09-06 the manifest file itself is
// never touched after a run; the flag remains for runners that want no
// bookkeeping artifact at all.
const noManifestLinkage = process.argv.includes('--no-manifest-linkage');
const enableRawTcEvTelemetry = process.argv.includes('--enable-raw-tc-ev');
const enableHotCellCompositionTelemetry = process.argv.includes('--enable-hot-cell-composition');
const enableRoundAuditTelemetry = process.argv.includes('--enable-round-audit');
const enableDealerOutcomeTelemetry = process.argv.includes('--enable-dealer-outcome-telemetry');
const enableObserverAccountingChecks = process.argv.includes('--enable-observer-accounting-checks');
const enableFullCoseatPlayout = process.argv.includes('--full-coseat-playout');
const enableRoundNetHistogram = process.argv.includes('--emit-round-net-histogram');
const enablePostOutcomeEv = process.argv.includes('--emit-post-outcome-ev');
const enableObserverCountTelemetry = process.argv.includes('--enable-observer-count-telemetry');
const enableLegacyVarianceTelemetry = process.argv.includes('--enable-legacy-variance-telemetry');
const heapSizeMB = arg('--heap-size'); // Optional heap size in MB for workers

// Show help if requested
if (process.argv.includes('--help') || process.argv.includes('-h')) {
  console.error(`
Blackjack Simulator - Unified Entry Point

USAGE:
  node dist/index.js --manifest <path> --rounds <N> [OPTIONS]

REQUIRED:
  --manifest <path>        Path to manifest JSON file

OPTIONS:
  --rounds <N>             Number of rounds to simulate (default: 1,000,000)
  --workers <N>            Number of parallel workers (default: 1, single-threaded)
  --out <path>             Write results to JSON file (default: stdout)
  --out-kind <kind>        Auto-resolve output path using output_paths.json (kind: play, forced_state, deviation_discovery, auto)
  --mode <mode>            Simulation mode: 'normal' or 'deviation-discovery' (default: normal)
  --seed <N>               Override manifest seed
  --heap-size <MB>         Set heap size in MB for workers
  --enable-diagnostics     Enable 14 per-round diagnostic histograms (TC/depth/cards distribution).
                           Off by default (~2M rounds/sec). Enabling costs ~55% throughput (~900k/sec).
  --enable-raw-tc-ev       Emit reporting-only EV by rounded, unclamped true count at bet decision.
                           Does not change clamped betting/play-policy buckets.
  --enable-hot-cell-composition
                           Emit reporting-only composition telemetry for the fixed hot
                           (raw TC, d_rem) cells implicated in the 10B->20B high-TC collapse.
  --checkpoint-rounds <csv>
                           Capture cumulative evByBucket snapshots and PRNG state at the given
                           per-worker round boundaries (comma-separated positive integers).
                           Useful for exact prefix audits, e.g. --checkpoint-rounds 62500000
  --enable-round-audit     Emit deterministic per-round rolling digest checkpoints at
                           --checkpoint-rounds boundaries for same-seed prefix audits.
  --enable-legacy-variance-telemetry
                           Preserve raw telemetry for BJW's legacy variable-betting variance analysis.
                           Off by default. Does not emit derived chapter10/di_adjusted blocks.
  --bankroll <units>       Starting bankroll in units
  --bankroll-goal <units>  Stop when bankroll reaches goal
  --bankroll-stop-loss <units>  Stop when bankroll drops below threshold
  --wonging-other-players <N>   Number of other players at table (1-5)
  --wonging-max-observed-rounds <N>  Cap observed rounds (incl. sit-outs)
  --compat                 Enable compatibility mode
  --no-manifest-linkage    Do NOT write the <manifest>.lastrun.json linkage
                           sidecar after the run. The manifest file itself is
                           never modified either way (its embedded sim_hash
                           must keep recomputing from the file on disk).
  --help, -h               Show this help message

NOTE:
  Accuracy telemetry is now always enabled (no flag required)

MODES:
  Single-threaded (default):
    node dist/index.js --manifest manifest.json --rounds 1000000

  Multi-threaded (parallel):
    node dist/index.js --manifest manifest.json --rounds 500000000 --workers 8

EXAMPLES:
  # Run 1M rounds single-threaded
  node dist/index.js --manifest path.json --rounds 1000000

  # Run 500M rounds with 8 workers, save to file
  node dist/index.js --manifest path.json --rounds 500000000 --workers 8 \\
    --out results.json

  # Run with custom seed
  node dist/index.js --manifest path.json --rounds 100000 --seed 42

  # Deviation discovery mode (collects decision telemetry for analysis)
  node dist/index.js --manifest path.json --rounds 1000000000 \\
    --mode deviation-discovery --workers 8 --out deviation_data.json

For more information, see docs/concepts/claude_code_first_look.md
`);
  process.exit(0);
}

if (!manifestPath) {
  console.error('Error: --manifest is required');
  console.error('Usage: node dist/index.js --manifest path.json --rounds N [--workers N] [--out results.json]');
  console.error('Run with --help for more information');
  process.exit(1);
}

// Validate simulation mode
const validModes = ['normal', 'deviation-discovery'];
if (!validModes.includes(simulationMode)) {
  console.error(`Error: Invalid --mode "${simulationMode}"`);
  console.error(`Valid modes: ${validModes.join(', ')}`);
  console.error('Run with --help for more information');
  process.exit(1);
}

if (!fs.existsSync(manifestPath)) {
  console.error(`Error: Manifest file not found: ${manifestPath}`);
  process.exit(1);
}

// Load manifest to read seed (if not provided via --seed flag)
const manifestData = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
const manifestSeed = manifestData.environment?.random_source?.seed ?? 12345;

// Use --seed flag if provided, otherwise use manifest seed
const seedArg = arg('--seed');
const baseSeed = seedArg ? parseInt(seedArg, 10) : manifestSeed;

const manifestKind = manifestData?.meta?.manifest_kind
  ?? (manifestData?.forced_state?.enabled ? 'forced_state' : null);
let resultKind = determineResultKind(manifestData, simulationMode, outKindArg);

if (!outPath && outKindArg) {
  const resolved = resolveResultsOutPath(manifestData, manifestPath, simulationMode, outKindArg);
  outPath = resolved.outPath;
  resultKind = resolved.resultKind;
  console.error(`[INFO] Results output path resolved to: ${outPath}`);
}

// ---------- Single-threaded Mode ----------
// If workers === 1, run simulator.js directly (no parallel overhead)
if (workerCount === 1) {
  console.error(`[INFO] Running in single-threaded mode`);
  console.error(`[INFO] Simulation mode: ${simulationMode}`);
  console.error(`[INFO] Manifest: ${manifestPath}`);
  console.error(`[INFO] Rounds: ${totalRounds.toLocaleString()}`);
  console.error(`[INFO] Seed: ${baseSeed}`);
  if (enableDecisionTelemetry) {
    console.error(`[INFO] Decision telemetry: ENABLED (for deviation discovery)`);
  }
  console.error('');

  const startTime = Date.now();

  // Build args for simulator
  const args = [];

  if (heapSizeMB) {
    args.push(`--max-old-space-size=${heapSizeMB}`);
  }

  args.push(
    path.join(__dirname, 'simulator.js'),
    '--manifest', path.resolve(manifestPath),
    '--rounds', totalRounds.toString()
  );

  // Note: Accuracy telemetry is now always enabled in simulator.ts (no flag needed)

  // Pass additional CLI args that simulator.ts supports
  const additionalArgs = [
    '--bankroll',
    '--bankroll-goal',
    '--bankroll-stop-loss',
    '--compat',
    '--mode',
    '--wonging-other-players',
    '--wonging-max-observed-rounds',
    '--checkpoint-rounds',
    '--enable-diagnostics',
    '--enable-raw-tc-ev',
    '--enable-hot-cell-composition',
    '--enable-round-audit',
    '--enable-legacy-variance-telemetry',
    '--enable-dealer-outcome-telemetry',
    '--enable-observer-accounting-checks', '--full-coseat-playout',
    '--emit-round-net-histogram',
    '--emit-post-outcome-ev',
    '--enable-observer-count-telemetry',
  ];
  for (const argName of additionalArgs) {
    const argValue = arg(argName);
    if (argValue !== undefined) {
      args.push(argName, argValue);
    } else if (process.argv.includes(argName)) {
      args.push(argName);
    }
  }

  // Check if binary deck mode is enabled
  const isBinaryDeckModeSingle = manifestData.environment?.random_source?.type === 'preshuffled_binary';

  // Build environment variables
  const env: Record<string, string> = { ...process.env as Record<string, string>, PRNG_SEED_OVERRIDE: baseSeed.toString() };

  // For binary deck mode in single-threaded: pass WORKER_INDEX=0, TOTAL_WORKERS=1
  if (isBinaryDeckModeSingle) {
    env.WORKER_INDEX = '0';
    env.TOTAL_WORKERS = '1';
  }

  // Use process.execPath (absolute path to the currently-running node
  // binary) instead of bare 'node'. Bare 'node' relies on PATH lookup,
  // which fails when the parent was launched from a GUI app whose
  // inherited PATH is /usr/bin:/bin:/usr/sbin:/sbin (no Homebrew, no
  // pyenv, no nvm). Symptom in that case: ENOENT on 'spawn node'.
  // process.execPath is always an absolute path and always works.
  const simulatorProcess = spawn(process.execPath, args, {
    cwd: process.cwd(),
    env: env,
    stdio: ['inherit', 'pipe', 'pipe']
  });

  // Accumulate raw Buffers and decode ONCE at close. Per-chunk
  // data.toString() decodes each chunk independently, so a multi-byte
  // UTF-8 character (e.g. the '→' in bet_trace rule_path labels or the
  // '–' in insurance count_bin labels) that straddles a chunk boundary
  // decodes as U+FFFD replacement characters — which then get baked into
  // the re-serialized result file. Found by the batch-host gate-1
  // three-path sweep (2026-07-17); numeric fields were never affected
  // (ASCII is single-byte).
  const stdoutChunks: Buffer[] = [];
  const stderrChunks: Buffer[] = [];

  simulatorProcess.stdout.on('data', (data) => {
    stdoutChunks.push(data);
  });

  simulatorProcess.stderr.on('data', (data) => {
    stderrChunks.push(data);
    process.stderr.write(data);
  });

  simulatorProcess.on('close', (code) => {
    const stdout = Buffer.concat(stdoutChunks).toString('utf-8');
    if (code === 0) {
      const elapsed = Date.now() - startTime;

      // Parse JSON output
      let result;
      try {
        const lines = stdout.split('\n');
        let jsonStr = '';
        let inJson = false;

        for (const line of lines) {
          if (line.trim().startsWith('{')) {
            inJson = true;
          }
          if (inJson) {
            jsonStr += line + '\n';
          }
        }

        if (!jsonStr.trim()) {
          jsonStr = stdout;
        }

        result = JSON.parse(jsonStr);
      } catch (err: any) {
        console.error(`Error parsing simulator output: ${err.message}`);
        process.exit(1);
      }

      attachResultLinkage(
        result,
        manifestPath,
        manifestKind,
        outPath || null,
        resultKind,
        simulationMode
      );

      const throughputRounds = manifestData?.forced_state?.enabled && result?.forced_state
        ? (result.forced_state.total_rounds || totalRounds)
        : totalRounds;
      result.performance = {
        elapsedMs: elapsed,
        roundsPerSecond: Math.round(throughputRounds / (elapsed / 1000))
      };

      // Output result
      const output = JSON.stringify(result, null, 2);

      if (outPath) {
        fs.mkdirSync(path.dirname(outPath), { recursive: true });
        fs.writeFileSync(outPath, output);
        console.error('');
        console.error(`[INFO] Simulation completed in ${(elapsed / 1000).toFixed(2)}s`);
        console.error(`[INFO] Rounds/second: ${result.performance.roundsPerSecond.toLocaleString()}`);
        console.error(`[INFO] Results written to: ${outPath}`);
        if (!noManifestLinkage) {
          updateManifestLinkage(manifestPath, outPath, resultKind, simulationMode);
        }
      } else {
        console.log(output); // JSON output goes to stdout
      }

      process.exit(0);
    } else {
      console.error(`Simulator exited with code ${code}`);
      process.exit(code || 1);
    }
  });

  // Exit early - single-threaded mode doesn't need worker management
  // The rest of the file is parallel mode logic
} else {
  console.error(`[INFO] Running in multi-threaded mode`);
}

// ---------- Types ----------
interface WorkerMessage {
  type: 'config' | 'done' | 'error' | 'progress' | 'start';
  manifestPath?: string;
  rounds?: number;
  seed?: number;
  result?: any;
  error?: string;
  workerId?: number;
  roundsCompleted?: number;
  roundsTarget?: number;
  progressPct?: number;
  simulatorPath?: string;
  enableAccuracyTelemetry?: boolean;
  heapSizeMB?: string;
  totalWorkers?: number;
}

interface WorkerResult {
  workerId: number;
  result: any;
  elapsedMs: number;
}

// ---------- Worker Management ----------
// These are declared at module scope so the parallel-mode aggregation helper
// (aggregateAndOutput, defined later) can see them. They're only populated
// when the parallel-mode block below actually runs (workerCount > 1).
const workerResults: WorkerResult[] = [];
const startTime = Date.now();

// IMPORTANT: this entire block runs for parallel mode ONLY (workerCount > 1).
// In single-threaded mode (workerCount === 1) the simulator subprocess
// spawned at line 312 emits the result file directly; running the worker
// loop here too would race two writers on the same outPath and let the
// parallel-mode path (recalculateMetrics → syncObservedRiskContract) win
// occasionally, which strips the parseFloat(toFixed(6)) rounding the
// simulator applies and produces flickering raw IEEE-754 sd/score values.
//
if (workerCount > 1) {
const roundsPerWorker = Math.floor(totalRounds / workerCount);
const remainder = totalRounds % workerCount;

// Check if binary deck mode is enabled
const isBinaryDeckMode = manifestData.environment?.random_source?.type === 'preshuffled_binary';
const manifestBinaryOffset = manifestData.environment?.random_source?.offset || 0;

console.error(`[INFO] Starting parallel simulation`);
console.error(`[INFO] Simulation mode: ${simulationMode}`);
console.error(`[INFO] Total rounds: ${totalRounds.toLocaleString()}`);
console.error(`[INFO] Workers: ${workerCount}`);
console.error(`[INFO] Rounds per worker: ${roundsPerWorker.toLocaleString()}`);
console.error(`[INFO] Base seed: ${baseSeed}`);
if (enableDecisionTelemetry) {
  console.error(`[INFO] Decision telemetry: ENABLED (for deviation discovery)`);
}
if (enableDiagnostics) {
  console.error(`[INFO] Diagnostic telemetry: ENABLED (--enable-diagnostics) — throughput reduced ~55%`);
}
if (enableRawTcEvTelemetry) {
  console.error(`[INFO] Raw TC EV telemetry: ENABLED (--enable-raw-tc-ev)`);
}
if (enableHotCellCompositionTelemetry) {
  console.error(`[INFO] Hot cell composition telemetry: ENABLED (--enable-hot-cell-composition)`);
}
if (enableLegacyVarianceTelemetry) {
  console.error(`[INFO] Legacy variance telemetry: ENABLED (--enable-legacy-variance-telemetry)`);
}
if (isBinaryDeckMode) {
  console.error(`[INFO] Binary deck mode: Base offset ${manifestBinaryOffset}`);
}
console.error('');

// Create workers
const workers: Worker[] = [];
let completedWorkers = 0;
const workerPlannedRounds: Record<number, number> = {};
const workerProgressRounds: Record<number, number> = {};
const workerLastProgressPct: Record<number, number> = {};

for (let i = 0; i < workerCount; i++) {
  const workerRounds = roundsPerWorker + (i < remainder ? 1 : 0);
  const workerSeed = baseSeed + i;

  // Worker will run the compiled simulator.js with specific args
  const workerCode = `
    const { parentPort } = require('worker_threads');
    const { spawn } = require('child_process');
    const fs = require('fs');
    const path = require('path');
    const os = require('os');

    parentPort.on('message', (msg) => {
      if (msg.type === 'start') {
        const { manifestPath, rounds, seed, workerId, simulatorPath, totalWorkers } = msg;

        // Create temp output file for this worker
        const tempOut = path.join(os.tmpdir(), \`worker_\${workerId}_\${Date.now()}.json\`);

        // Run the simulator
        const args = [];

        // Add heap size flag if specified
        if (msg.heapSizeMB) {
          args.push(\`--max-old-space-size=\${msg.heapSizeMB}\`);
        }

        args.push(
          simulatorPath,
          '--manifest', manifestPath,
          '--rounds', rounds.toString()
        );

        // Note: Accuracy telemetry is now always enabled in simulator.ts (no flag needed)

        // Pass additional CLI args that simulator.ts supports (same as single-threaded mode)
        const additionalArgs = [
          '--bankroll',
          '--bankroll-goal',
          '--bankroll-stop-loss',
          '--compat',
          '--mode',
          '--wonging-other-players',
          '--wonging-max-observed-rounds',
          '--checkpoint-rounds',
          '--enable-diagnostics',
          '--enable-raw-tc-ev',
          '--enable-hot-cell-composition',
          '--enable-round-audit',
          '--enable-legacy-variance-telemetry',
          '--enable-dealer-outcome-telemetry',
          '--enable-observer-accounting-checks', '--full-coseat-playout',
    '--emit-round-net-histogram',
    '--emit-post-outcome-ev',
    '--enable-observer-count-telemetry',
        ];
        for (const argName of additionalArgs) {
          const argValue = msg.additionalArgs?.[argName];
          if (argValue !== undefined) {
            // Boolean flags stored as 'true' sentinel — push just the flag name
            if (argValue === 'true') {
              args.push(argName);
            } else {
              args.push(argName, argValue);
            }
          }
        }

        // Add seed if different from default
        if (seed !== 12345) {
          // Note: Current simulator doesn't accept --seed flag, so we rely on manifest seed
          // This is a limitation we'll address in the refactor
        }

        const env = {
          ...process.env,
          PRNG_SEED_OVERRIDE: seed.toString(),
          // Always pass worker index so PRNG-mode telemetry can attribute samples correctly.
          WORKER_INDEX: workerId.toString()
        };
        // For binary deck mode: also pass total workers for leapfrogging
        if (totalWorkers !== undefined) {
          env.TOTAL_WORKERS = totalWorkers.toString();
        }

        // process.execPath: absolute path to the running node binary.
        // Required when launched from a GUI app whose PATH doesn't
        // contain node (see comment at the line-379 spawn above).
        const nodeProcess = spawn(process.execPath, args, {
          cwd: process.cwd(),
          env: env
        });

        // Buffer-accumulate stdout, decode once at close: per-chunk
        // toString() mangles multi-byte UTF-8 straddling chunk boundaries
        // (same fix as the single-worker path; see comment there).
        const stdoutChunks = [];
        let stderr = '';
        let stderrBuffer = '';

        nodeProcess.stdout.on('data', (data) => {
          stdoutChunks.push(data);
        });

        nodeProcess.stderr.on('data', (data) => {
          const text = data.toString();
          stderr += text;
          stderrBuffer += text;

          let newlineIndex = stderrBuffer.indexOf('\\n');
          while (newlineIndex >= 0) {
            let line = stderrBuffer.slice(0, newlineIndex).trim();
            stderrBuffer = stderrBuffer.slice(newlineIndex + 1);
            if (line.endsWith('\\r')) {
              line = line.slice(0, -1);
            }

            if (line.startsWith('[PROGRESS]')) {
              const roundsCompletedMatch = line.match(/rounds_completed=(\\d+)/);
              const roundsTargetMatch = line.match(/rounds_target=(\\d+)/);
              const pctMatch = line.match(/pct=([0-9.]+)/);

              parentPort.postMessage({
                type: 'progress',
                workerId,
                roundsCompleted: roundsCompletedMatch ? parseInt(roundsCompletedMatch[1], 10) : undefined,
                roundsTarget: roundsTargetMatch ? parseInt(roundsTargetMatch[1], 10) : undefined,
                progressPct: pctMatch ? parseFloat(pctMatch[1]) : undefined,
              });
            }

            newlineIndex = stderrBuffer.indexOf('\\n');
          }
        });

        nodeProcess.on('close', (code) => {
          const stdout = Buffer.concat(stdoutChunks).toString('utf-8');
          if (code === 0) {
            try {
              // Parse the JSON output from stdout
              const lines = stdout.split('\\n');
              let jsonStr = '';
              let inJson = false;

              for (const line of lines) {
                if (line.trim().startsWith('{')) {
                  inJson = true;
                }
                if (inJson) {
                  jsonStr += line + '\\n';
                }
              }

              if (!jsonStr.trim()) {
                jsonStr = stdout; // Fallback: entire output might be JSON
              }

              const result = JSON.parse(jsonStr);
              parentPort.postMessage({ type: 'done', workerId, result });
            } catch (err) {
              parentPort.postMessage({
                type: 'error',
                workerId,
                error: \`Failed to parse worker output: \${err.message}\`
              });
            }
          } else {
            parentPort.postMessage({
              type: 'error',
              workerId,
              error: \`Worker exited with code \${code}. stderr: \${stderr}\`
            });
          }
        });
      }
    });
  `;

  const worker = new Worker(workerCode, { eval: true });
  workerPlannedRounds[i] = workerRounds;
  workerProgressRounds[i] = 0;
  workerLastProgressPct[i] = 0;

  worker.on('message', (msg: WorkerMessage) => {
    if (msg.type === 'done') {
      const elapsed = Date.now() - startTime;
      workerResults.push({
        workerId: msg.workerId!,
        result: msg.result,
        elapsedMs: elapsed
      });

      if (msg.workerId !== undefined) {
        workerProgressRounds[msg.workerId] = workerPlannedRounds[msg.workerId] || workerProgressRounds[msg.workerId] || 0;
      }

      completedWorkers++;
      console.error(`[Worker ${msg.workerId}] Completed (${completedWorkers}/${workerCount})`);

      if (completedWorkers === workerCount) {
        aggregateAndOutput();
      }
    } else if (msg.type === 'progress') {
      const workerId = msg.workerId;
      if (workerId === undefined || msg.roundsCompleted === undefined) {
        return;
      }

      const plannedRounds = workerPlannedRounds[workerId] || 0;
      const boundedRounds = plannedRounds > 0
        ? Math.min(msg.roundsCompleted, plannedRounds)
        : msg.roundsCompleted;
      workerProgressRounds[workerId] = boundedRounds;

      const workerPct = plannedRounds > 0 ? (boundedRounds / plannedRounds) * 100 : (msg.progressPct || 0);
      if (workerPct <= workerLastProgressPct[workerId]) {
        return;
      }
      workerLastProgressPct[workerId] = workerPct;

      const totalCompletedRounds = Object.values(workerProgressRounds).reduce((sum, value) => sum + value, 0);
      const overallPct = totalRounds > 0 ? (totalCompletedRounds / totalRounds) * 100 : 0;

      console.error(
        `[Progress] ${totalCompletedRounds.toLocaleString()}/${totalRounds.toLocaleString()} (${overallPct.toFixed(2)}%)`
      );
    } else if (msg.type === 'error') {
      console.error(`[Worker ${msg.workerId}] Error: ${msg.error}`);
      process.exit(1);
    }
  });

  worker.on('error', (err) => {
    console.error(`[Worker ${i}] Unexpected error:`, err);
    process.exit(1);
  });

  worker.on('exit', (code) => {
    if (code !== 0 && completedWorkers < workerCount) {
      console.error(`[Worker ${i}] Exited with code ${code}`);
    }
  });

  workers.push(worker);

  // Collect additional CLI arguments to pass to workers
  const additionalArgs: Record<string, string> = {};
  for (const argName of [
    '--bankroll',
    '--bankroll-goal',
    '--bankroll-stop-loss',
    '--compat',
    '--mode',
    '--wonging-other-players',
    '--wonging-max-observed-rounds',
    '--checkpoint-rounds',
  ]) {
    const argValue = arg(argName);
    if (argValue !== undefined) {
      additionalArgs[argName] = argValue;
    }
  }
  // Boolean flags: store as 'true' sentinel so workers can forward them
  if (enableDiagnostics) additionalArgs['--enable-diagnostics'] = 'true';
  if (enableRawTcEvTelemetry) additionalArgs['--enable-raw-tc-ev'] = 'true';
  if (enableHotCellCompositionTelemetry) additionalArgs['--enable-hot-cell-composition'] = 'true';
  if (enableRoundAuditTelemetry) additionalArgs['--enable-round-audit'] = 'true';
  if (enableLegacyVarianceTelemetry) additionalArgs['--enable-legacy-variance-telemetry'] = 'true';
  if (enableDealerOutcomeTelemetry) additionalArgs['--enable-dealer-outcome-telemetry'] = 'true';
  if (enableObserverAccountingChecks) additionalArgs['--enable-observer-accounting-checks'] = 'true';
  if (enableFullCoseatPlayout) additionalArgs['--full-coseat-playout'] = 'true';
  if (enableRoundNetHistogram) additionalArgs['--emit-round-net-histogram'] = 'true';
  if (enablePostOutcomeEv) additionalArgs['--emit-post-outcome-ev'] = 'true';
  if (enableObserverCountTelemetry) additionalArgs['--enable-observer-count-telemetry'] = 'true';

  // Start the worker
  worker.postMessage({
    type: 'start',
    manifestPath: path.resolve(manifestPath),
    rounds: workerRounds,
    seed: workerSeed,
    workerId: i,
    simulatorPath: path.join(__dirname, 'simulator.js'),
    enableAccuracyTelemetry,
    heapSizeMB: heapSizeMB,
    totalWorkers: isBinaryDeckMode ? workerCount : undefined,
    additionalArgs
  });

  const logMsg = `[Worker ${i}] Started: ${workerRounds.toLocaleString()} rounds, seed ${workerSeed}`;
  console.error(isBinaryDeckMode ? `${logMsg} (leapfrog mode)` : logMsg);
}
} // end if (workerCount > 1) — parallel-mode worker setup

// ---------- Rule-Based Aggregation System ----------

/**
 * Aggregation strategies for merging worker results
 */
type AggregationStrategy =
  | 'sum'              // Simple addition (counters, totals)
  | 'histogram'        // Merge histograms (key-value maps)
  | 'nested_histogram' // Merge nested histograms (dimension → key → value)
  | 'nested_object'    // Merge objects with numeric fields (nested: key → {field1, field2, ...})
  | 'flat_object'      // Merge flat objects by summing numeric fields directly
  | 'array_by_key'     // Merge arrays by key field
  | 'first'            // Take first worker's value
  | 'custom'           // Custom handler function
  | 'derived';         // Skip (recalculated later)

/**
 * Aggregation rule configuration
 */
interface AggregationRule {
  strategy: AggregationStrategy;
  fields?: string[];           // For nested_object: which fields to sum
  keyField?: string;            // For array_by_key: which field is the key
  mergeFields?: string[];       // For array_by_key: which fields to sum
  recalcFields?: string[];      // For array_by_key: which fields to recalculate
  handler?: (target: any, source: any, path: string) => void; // For custom
}

/**
 * Declarative aggregation rules
 * Maps field paths to aggregation strategies
 */
const AGGREGATION_RULES: Record<string, AggregationRule> = {
  // Simple sum fields
  'round_summary.rounds': { strategy: 'sum' },
  'round_summary.roundWins': { strategy: 'sum' },
  'round_summary.roundLosses': { strategy: 'sum' },
  'round_summary.roundPushes': { strategy: 'sum' },

  'hand_summary.handsTotal': { strategy: 'sum' },
  'hand_summary.handWins': { strategy: 'sum' },
  'hand_summary.handLosses': { strategy: 'sum' },
  'hand_summary.handPushes': { strategy: 'sum' },

  'streak_statistics': { strategy: 'custom', handler: mergeStreakStatistics },

  'volume.rounds': { strategy: 'sum' },
  'volume.handsTotal': { strategy: 'sum' },
  'volume.split_events': { strategy: 'sum' },
  'volume.split_hands': { strategy: 'sum' },

  // Shoe consumption tracking (for Addition Principle validation)
  'run.shoes_consumed': { strategy: 'sum' },
  'run.final_shoe_index': { strategy: 'custom', handler: mergeFinalShoeIndex },
  'run.exposure_observer': { strategy: 'custom', handler: mergeExposureObserver },
  'run.avg_rounds_per_shoe': { strategy: 'derived' },  // Recalculated after aggregation
  'run.shoes_terminated_early': { strategy: 'sum' },
  'run.shoes_terminated_early_reasons': { strategy: 'histogram' },
  'run.flags': { strategy: 'first' },
  'run.semantics': { strategy: 'first' },
  'run.round_net_histogram.resolution_units': { strategy: 'first' },
  'run.round_net_histogram.counts': { strategy: 'histogram' },
  // Post-outcome EV (B4): sum the raw accumulators per prev-outcome bucket across
  // workers, then recompute the per-bucket derived fields (ev/round, ev/initial
  // bet, sd). Custom because the worker boundary matters: each worker's first
  // recorded round has no predecessor and lands in prev_outcome="none".
  'run.post_outcome_ev': { strategy: 'custom', handler: mergePostOutcomeEv },
  // Forced-state metadata
  'forced_state.enabled': { strategy: 'first' },
  'forced_state.count_name': { strategy: 'first' },
  'forced_state.count_min': { strategy: 'first' },
  'forced_state.count_max': { strategy: 'first' },
  'forced_state.decks_remaining_min': { strategy: 'first' },
  'forced_state.decks_remaining_max': { strategy: 'first' },
  'forced_state.accepted_hands_target': { strategy: 'first' },
  'forced_state.max_rounds': { strategy: 'first' },
  'forced_state.sample_time': { strategy: 'first' },
  'forced_state.total_rounds': { strategy: 'sum' },
  'forced_state.accepted_rounds': { strategy: 'sum' },
  'forced_state.accepted_hands': { strategy: 'sum' },
  'forced_state.acceptance_rate': { strategy: 'derived' },

  'summary.sumNetUnits': { strategy: 'sum' },
  // Two-ledger insurance fields (v5): the inclusive sum and the per-event
  // accrual both sum across workers; the two inclusive EV rates are derived.
  'summary.sumNetUnitsWithInsurance': { strategy: 'sum' },
  'summary.insuranceNetUnitsAccrued': { strategy: 'sum' },
  'summary.winLossPush': { strategy: 'flat_object', fields: ['wins', 'losses', 'pushes'] },
  'summary.doubles': { strategy: 'sum' },
  'summary.surrenders': { strategy: 'sum' },
  'summary.splits': { strategy: 'sum' },
  'summary.blackjacks': { strategy: 'sum' },

  'betting.totalBetUnits': { strategy: 'sum' },
  'betting.totalRoundsPlayed': { strategy: 'sum' },
  'betting.bet_units_histogram': { strategy: 'histogram' },
  'betting.policy': { strategy: 'first' },
  'betting.wonging.policy_key': { strategy: 'first' },
  'betting.wonging.policy_name': { strategy: 'first' },
  'betting.wonging.enter_condition': { strategy: 'first' },
  'betting.wonging.exit_condition': { strategy: 'first' },
  'betting.wonging.when_out': { strategy: 'first' },
  'betting.wonging.observer_accounting_checks': { strategy: 'first' },
  'betting.wonging.total_rounds': { strategy: 'sum' },
  'betting.wonging.rounds_dealt': { strategy: 'sum' },
  'betting.wonging.reshuffle_exits': { strategy: 'sum' },
  // Multi-seat walk-away lockouts (when_out=reshuffle at total_players>1,
  // 2026-09-14). Field is only present on that combination; the engine
  // skips rules whose source field is absent, so older results are safe.
  'betting.wonging.walkaway_lockouts': { strategy: 'sum' },
  'betting.wonging.cap_exit_attempts': { strategy: 'sum' },
  'betting.wonging.rounds_played': { strategy: 'sum' },
  'betting.wonging.rounds_sat_out': { strategy: 'sum' },
  'betting.wonging.pct_time_at_table': { strategy: 'derived' },

  'counters.policy_fallbacks': { strategy: 'sum' },
  'counters.split_hands': { strategy: 'sum' },
  'counters.split_events': { strategy: 'sum' },
  'counters.das_hands': { strategy: 'sum' },
  'counters.play_blocked_double': { strategy: 'sum' },
  'counters.play_blocked_split': { strategy: 'sum' },
  'counters.surrendered': { strategy: 'sum' },
  'counters.insured': { strategy: 'sum' },
  'counters.blackjacks': { strategy: 'sum' },
  'counters.insurance_offered': { strategy: 'sum' },
  'counters.insurance_taken': { strategy: 'sum' },
  'counters.insurance_wins': { strategy: 'sum' },
  'counters.insurance_bet_units': { strategy: 'sum' },
  'counters.insurance_payout_units': { strategy: 'sum' },
  'counters.insurance_net_units': { strategy: 'sum' },
  'counters.deviations_applied': { strategy: 'sum' },
  'counters.deviations_skipped_illegal': { strategy: 'sum' },
  'counters.deviation_counters': { strategy: 'histogram' },
  // Basic-strategy ERROR counters (M3). error_counters is a FLAT {key:int} map,
  // so it uses 'histogram' (sums {key:number} key-by-key), NOT 'nested_histogram'
  // (which expects {dim:{key:int}} and would silently drop every count). Same
  // shape as deviation_counters above.
  'counters.errors_applied': { strategy: 'sum' },
  'counters.errors_skipped_illegal': { strategy: 'sum' },
  'counters.error_counters': { strategy: 'histogram' },

  'round_level.rounds_total': { strategy: 'sum' },
  'round_level.rounds_with_split': { strategy: 'sum' },
  'round_level.initial_pairs_total': { strategy: 'sum' },
  'round_level.split_depth_histogram': { strategy: 'histogram' },
  'round_level.initial_pairs_by_rank': { strategy: 'histogram' },

  // Histogram fields (top-level, optional)
  'dealer_upcard_histogram': { strategy: 'histogram' },
  'dealer_upcard_when_pair_histogram': { strategy: 'histogram' },
  'count_histogram': { strategy: 'nested_histogram' },
  'dealerOutcomeStats': { strategy: 'nested_histogram' },  // v7d gated telemetry
  'state_count_histogram': { strategy: 'custom', handler: mergeStateCountHistogram },
  'state_count_histogram_meta': { strategy: 'first' },
  'decision_count_diagnostics': { strategy: 'nested_histogram' },
  'decision_count_diagnostics_meta': { strategy: 'first' },
  'decision_count_diagnostics_meta.sample_count': { strategy: 'sum' },

  // Nested action tracking
  'actions_by_state_upcard': {
    strategy: 'nested_object',
    fields: ['hit', 'stand', 'double', 'split', 'surrender']
  },
  'actions_by_state_upcard_first': {
    strategy: 'nested_object',
    fields: ['hit', 'stand', 'double', 'split', 'surrender']
  },
  'actions_by_state_upcard_first_sources': {
    strategy: 'nested_object',
    fields: ['policy', 'ds_fallback', 'generic_fallback', 'no_decision']
  },

  // Split hand outcomes by situation (e.g. "P88v6"). Without this rule the
  // merged result silently carried only worker 0's table (1/N scale).
  'split_hand_outcomes': {
    strategy: 'nested_object',
    fields: ['split_events', 'split_hands_total', 'hands_doubled', 'hand_wins', 'hand_losses', 'hand_pushes', 'net_units']
  },

  // Bet trace counts
  'bet_trace_counts.policy_mode': { strategy: 'first' },
  'bet_trace_counts.bucket_matches': { strategy: 'histogram' },
  'bet_trace_counts.unmatched_rules': { strategy: 'sum' },

  // EV by bucket (array with custom merge logic)
  'evByBucket': {
    strategy: 'array_by_key',
    keyField: 'bucket',
    mergeFields: ['rounds', 'handsTotal', 'sumNetUnits', 'sumNetUnitsSq', 'totalBetUnits'],
    recalcFields: ['evPerHandUnits', 'avgBetUnits', 'sdPerHandUnits']
  },
  // EV by bucket × decks-remaining (depth-stratified). Keyed by canonical bet/play
  // lookup bucket (same axis as evByBucket) crossed with quantized decksRemainingAtStart.
  // Needed for honest pivot derivation on unbalanced counts where the aggregate
  // evByBucket is depth-confounded.
  'evByBucketByDremMeta': { strategy: 'first' },
  'evByBucketByDrem': {
    strategy: 'custom',
    handler: mergeEvByBucketByDrem,
  },
  // Phase 1 / Chunk 7: per-seat baseline telemetry. Each seat is keyed by its
  // seat number; the three counters (handsPlayed, cardsConsumed, roundsActive)
  // sum across workers. The table block (including seat_profiles, total_players,
  // player_seat) is identical across workers since each worker reads the same
  // manifest, so 'first' is correct for it.
  'table': { strategy: 'first' },
  // Phase 2: seats[] aggregation. Top-level counters (handsPlayed, cardsConsumed,
  // roundsActive) sum across workers; the nested actionsByClass histogram sums
  // bucket-by-bucket; role and policyKey are identity (taken from the first
  // worker since they're constant). The custom handler is required because
  // array_by_key.mergeFields only handles top-level numeric fields, not nested
  // objects.
  'seats': { strategy: 'custom', handler: mergeSeats },
  // Phase 3: mistake_rng provenance block. The hash and keying-tuple
  // constants are per-run constants (identical across workers in a
  // parallel run because manifest_seed / shoe_prng_variant are run-
  // wide; binary_deck_partition is per-worker but the aggregated
  // result file represents the run-wide view, so we take the first
  // worker's value as the canonical answer). The per-worker partitions
  // are captured separately via parallelExecution.workerSeeds /
  // workerIds when needed.
  'mistake_rng': { strategy: 'first' },

  'rawTcEvByBucketMeta': { strategy: 'first' },
  'rawTcEvByBucket': {
    strategy: 'array_by_key',
    keyField: 'bucket',
    mergeFields: ['rounds', 'handsTotal', 'sumNetUnits', 'sumNetUnitsSq', 'totalBetUnits'],
    recalcFields: ['evPerHandUnits', 'avgBetUnits', 'sdPerHandUnits']
  },
  'rawTcByDremCrossTabMeta': { strategy: 'first' },
  'rawTcByDremCrossTab': {
    strategy: 'custom',
    handler: mergeRawTcByDremCrossTab,
  },
  'hotCellCompositionMeta': { strategy: 'first' },
  'hotCellComposition': {
    strategy: 'custom',
    handler: mergeHotCellComposition,
  },
  'hotCellStateOutcomeMeta': { strategy: 'first' },
  'hotCellStateOutcome': {
    strategy: 'custom',
    handler: mergeHotCellStateOutcome,
  },
  'hotStateCompositionSignaturesMeta': { strategy: 'first' },
  'hotStateCompositionSignatures': {
    strategy: 'custom',
    handler: mergeHotStateCompositionSignatures,
  },
  'hotStateTraceMeta': { strategy: 'first' },
  'hotStateTraceSamples': {
    strategy: 'custom',
    handler: mergeHotStateTraceSamples,
  },
  'focusedStateTraceMeta': { strategy: 'first' },
  'focusedStateTraceRows': {
    strategy: 'custom',
    handler: mergeFocusedStateTraceRows,
  },
  'freshShoeTopProbeMeta': { strategy: 'first' },
  'freshShoeTopProbe': {
    strategy: 'custom',
    handler: mergeFreshShoeTopProbe,
  },
  'matchedDepthTopProbeMeta': { strategy: 'first' },
  'matchedDepthTopProbe': {
    strategy: 'custom',
    handler: mergeMatchedDepthTopProbe,
  },

  // TC × d_rem cross-tab (array with composite bucket+dremSlot key)
  // Using a custom composite-key strategy: each worker outputs rows per (bucket, dremSlot),
  // and we merge by concatenating the two fields into a single key.
  'tcByDremCrossTab': {
    strategy: 'custom',
    handler: mergeTcByDremCrossTab,
  },

  // Per-worker cumulative evByBucket snapshots captured at explicit round boundaries and merged
  // across workers by round. Used for exact prefix audits against longer runs.
  'bucketCheckpoints': {
    strategy: 'custom',
    handler: mergeBucketCheckpoints,
  },
  'hotCellCompositionCheckpoints': {
    strategy: 'custom',
    handler: mergeHotCellCompositionCheckpoints,
  },
  'hotCellStateOutcomeCheckpoints': {
    strategy: 'custom',
    handler: mergeHotCellStateOutcomeCheckpoints,
  },
  'hotStateCompositionSignaturesCheckpoints': {
    strategy: 'custom',
    handler: mergeHotStateCompositionSignaturesCheckpoints,
  },

  // PRNG audit checkpoints (diagnostic only). Each worker emits its own checkpoint array keyed
  // by (seed, round). Each worker has a unique seed (baseSeed + workerId) so we just concatenate.
  'prngCheckpoints': {
    strategy: 'custom',
    handler: mergePrngCheckpoints,
  },
  'roundAuditMeta': { strategy: 'first' },
  'roundAuditCheckpoints': {
    strategy: 'custom',
    handler: mergeRoundAuditCheckpoints,
  },

  // Debug counters
  'debug.playerNaturalCount': { strategy: 'sum' },
  'debug.dealerNaturalCount': { strategy: 'sum' },
  'debug.naturalPushCount': { strategy: 'sum' },

  // Raw telemetry for optional legacy variance analysis
  'summary.legacy_variance_telemetry': { strategy: 'custom', handler: mergeLegacyVarianceTelemetry },

  // Decision telemetry for deviation discovery (custom handler)
  'decision_telemetry': { strategy: 'custom', handler: mergeDecisionTelemetry },

  // Insurance buckets (custom handler) - top-level fields
  'insurance_buckets': { strategy: 'custom', handler: mergeInsuranceBuckets },
  'insurance_buckets_meta': { strategy: 'first' },
  'insurance_buckets_per_deck': { strategy: 'custom', handler: mergeInsuranceBucketsPerDeck },
  'insurance_buckets_per_deck_meta': { strategy: 'first' },

  // Metadata (take first)
  'units_dollars_guard': { strategy: 'first' },

  // Derived fields (recalculated later, skip during merge)
  'round_summary.winRateRound': { strategy: 'derived' },
  'round_summary.lossRateRound': { strategy: 'derived' },
  'round_summary.pushRateRound': { strategy: 'derived' },
  'hand_summary.winRateHand': { strategy: 'derived' },
  'hand_summary.lossRateHand': { strategy: 'derived' },
  'hand_summary.pushRateHand': { strategy: 'derived' },
  'volume.avgHandsPerRound': { strategy: 'derived' },
  'betting.avgBetUnits': { strategy: 'derived' },
  'summary.evPerHandUnits': { strategy: 'derived' },
  'summary.evPerHandUnitsWithInsurance': { strategy: 'derived' },
  'summary.evPerRoundUnitsWithInsurance': { strategy: 'derived' },
  // Bankroll block semantics are single-run; multi-worker bankroll runs are
  // not a supported configuration (v5 sessions run --workers 1).
  'summary.bankroll': { strategy: 'first' },
  'summary.initialBetUnitsTotal': { strategy: 'derived' },
  'summary.evPerInitialBetUnits': { strategy: 'derived' },
  'summary.evPerInitialBetPct': { strategy: 'derived' },
  'summary.score': { strategy: 'derived' },
  'debug.naturalRates': { strategy: 'derived' },
  'round_level.rounds_with_split_rate': { strategy: 'derived' },
  'round_level.initial_pair_rate': { strategy: 'derived' }
};

/**
 * Custom handler for raw telemetry that supports offline recomputation of the
 * legacy variable-betting variance path.
 */
function mergeLegacyVarianceTelemetry(target: any, source: any, path: string): void {
  if (!source.summary?.legacy_variance_telemetry) return;

  if (!target.summary.legacy_variance_telemetry) {
    target.summary.legacy_variance_telemetry = {
      per_hand: { sum_b: 0, sum_w: 0, sum_b2: 0, sum_w2: 0, sum_bw: 0, count: 0 },
      per_round: { sum_b: 0, sum_w: 0, sum_b2: 0, sum_w2: 0, sum_bw: 0, count: 0 },
    };
  }

  for (const level of ['per_hand', 'per_round'] as const) {
    const sourceLevel = source.summary.legacy_variance_telemetry?.[level];
    if (!sourceLevel) continue;
    const targetLevel = target.summary.legacy_variance_telemetry[level];
    targetLevel.sum_b += (sourceLevel.sum_b || 0);
    targetLevel.sum_w += (sourceLevel.sum_w || 0);
    targetLevel.sum_b2 += (sourceLevel.sum_b2 || 0);
    targetLevel.sum_w2 += (sourceLevel.sum_w2 || 0);
    targetLevel.sum_bw += (sourceLevel.sum_bw || 0);
    targetLevel.count += (sourceLevel.count || 0);
  }
}

/**
 * Phase 2: merge per-seat telemetry across workers. seats[] is keyed by seat
 * number; each entry carries top-level numeric counters (handsPlayed,
 * cardsConsumed, roundsActive) plus a nested actionsByClass histogram. Top-level
 * counters sum directly; actionsByClass values sum bucket-by-bucket; identity
 * fields (role, policyKey) come from the first worker since they are constant
 * across workers (configurator embeds them once per manifest).
 */
function mergeSeats(target: any, source: any, _path: string): void {
  if (!Array.isArray(source.seats)) return;
  if (!Array.isArray(target.seats)) {
    target.seats = JSON.parse(JSON.stringify(source.seats));
    // Phase 3: when this is the first source seen, finalize realized
    // rates immediately so downstream reads (without further merges) get
    // a consistent value. Subsequent merges will recompute below.
    finalizeSeatRealizedRates(target.seats);
    return;
  }
  const targetMap: Record<number, any> = {};
  for (const t of target.seats) targetMap[t.seat] = t;
  for (const src of source.seats) {
    const tgt = targetMap[src.seat];
    if (!tgt) {
      target.seats.push(JSON.parse(JSON.stringify(src)));
      continue;
    }
    tgt.handsPlayed += src.handsPlayed || 0;
    tgt.cardsConsumed += src.cardsConsumed || 0;
    tgt.roundsActive += src.roundsActive || 0;
    if (src.actionsByClass) {
      if (!tgt.actionsByClass) tgt.actionsByClass = {};
      for (const k of Object.keys(src.actionsByClass)) {
        tgt.actionsByClass[k] = (tgt.actionsByClass[k] || 0) + src.actionsByClass[k];
      }
    }
    // Phase 3: aggregate baseline + mistake histograms by sum, then
    // recompute realizedErrorRateByClass = mistakes / baseline as a
    // derived field. Direct aggregation of the rates would produce
    // worker-count-weighted averages that don't match the truth at
    // 1B-round scale.
    if (src.baselineActionsByClass) {
      if (!tgt.baselineActionsByClass) tgt.baselineActionsByClass = {};
      for (const k of Object.keys(src.baselineActionsByClass)) {
        tgt.baselineActionsByClass[k] = (tgt.baselineActionsByClass[k] || 0) + src.baselineActionsByClass[k];
      }
    }
    if (src.mistakesByClass) {
      if (!tgt.mistakesByClass) tgt.mistakesByClass = {};
      for (const k of Object.keys(src.mistakesByClass)) {
        tgt.mistakesByClass[k] = (tgt.mistakesByClass[k] || 0) + src.mistakesByClass[k];
      }
    }
    // role / policyKey / mistakeModelKey are constant across workers — keep target's value.
  }
  // Phase 3: recompute realized rates from the now-aggregated baseline +
  // mistake histograms. This must happen AFTER both sums are updated.
  finalizeSeatRealizedRates(target.seats);
}

function finalizeSeatRealizedRates(seats: any[]): void {
  if (!Array.isArray(seats)) return;
  for (const s of seats) {
    if (!s.baselineActionsByClass || !s.mistakesByClass) continue;
    const out: Record<string, number | null> = {};
    for (const k of Object.keys(s.baselineActionsByClass)) {
      const b = s.baselineActionsByClass[k];
      const m = s.mistakesByClass[k] || 0;
      out[k] = b > 0 ? m / b : null;
    }
    s.realizedErrorRateByClass = out;
  }
}

/**
 * Custom handler for decision telemetry (deviation discovery)
 * Merges decision data from multiple workers by aggregating statistics for each situation
 */
function mergeDecisionTelemetry(target: any, source: any, path: string): void {
  if (!source.decision_telemetry) return;

  if (!target.decision_telemetry) {
    target.decision_telemetry = {
      total_decision_points: 0,
      situations: []
    };
  }

  // Add total decision points
  target.decision_telemetry.total_decision_points += (source.decision_telemetry.total_decision_points || 0);

  // Build a map of situations from target for efficient lookup
  const situationMap = new Map<string, any>();
  for (const sit of target.decision_telemetry.situations) {
    situationMap.set(sit.situation, sit);
  }

  // Merge situations from source
  for (const sourceSit of source.decision_telemetry.situations || []) {
    const existingSit = situationMap.get(sourceSit.situation);

    if (!existingSit) {
      // New situation - add it to the target
      situationMap.set(sourceSit.situation, JSON.parse(JSON.stringify(sourceSit)));
    } else {
      // Existing situation - merge the statistics
      existingSit.frequency += sourceSit.frequency;

      // Merge action records
      for (const [actionName, sourceActionStats] of Object.entries(sourceSit.actions)) {
        const sourceStats: any = sourceActionStats;
        const existingAction = existingSit.actions[actionName];

        if (!existingAction) {
          // New action for this situation
          existingSit.actions[actionName] = { ...sourceStats };
        } else {
          // Merge statistics using pooling formulas
          const n1 = existingAction.count;
          const n2 = sourceStats.count;
          const mean1 = existingAction.avgEV;
          const mean2 = sourceStats.avgEV;
          const sd1 = existingAction.sdEV;
          const sd2 = sourceStats.sdEV;

          // Pooled count
          const nTotal = n1 + n2;

          // Pooled mean: (n1*mean1 + n2*mean2) / (n1 + n2)
          const pooledMean = (n1 * mean1 + n2 * mean2) / nTotal;

          // Pooled variance using parallel algorithm
          // var1 = sd1^2, var2 = sd2^2
          const var1 = sd1 * sd1;
          const var2 = sd2 * sd2;

          // Pooled variance: ((n1-1)*var1 + (n2-1)*var2 + n1*n2/(n1+n2)*(mean1-mean2)^2) / (n1+n2-1)
          const pooledVar = nTotal > 1
            ? ((n1 - 1) * var1 + (n2 - 1) * var2 + (n1 * n2 / nTotal) * Math.pow(mean1 - mean2, 2)) / (nTotal - 1)
            : 0;
          const pooledSD = Math.sqrt(Math.max(0, pooledVar));

          existingAction.count = nTotal;
          existingAction.avgEV = parseFloat(pooledMean.toFixed(6));
          existingAction.sdEV = parseFloat(pooledSD.toFixed(6));
        }
      }
    }
  }

  // Convert map back to array and sort
  target.decision_telemetry.situations = Array.from(situationMap.values()).sort((a: any, b: any) => {
    if (a.tc_bucket !== b.tc_bucket) return a.tc_bucket - b.tc_bucket;
    return a.situation.localeCompare(b.situation);
  });
}

/**
 * Custom handler for insurance buckets (insurance discovery)
 * Merges insurance data from multiple workers by aggregating statistics for each count/depth bin
 */
function mergeInsuranceBuckets(target: any, source: any, path: string): void {
  if (!source.insurance_buckets) return;

  if (!target.insurance_buckets) {
    target.insurance_buckets = [];
  }

  // Build a map of buckets from target for efficient lookup
  // Key: "count_bin|depth_bin"
  const bucketMap = new Map<string, any>();
  for (const bucket of target.insurance_buckets) {
    const key = `${bucket.count_bin}|${bucket.depth_bin}`;
    bucketMap.set(key, bucket);
  }

  // Merge buckets from source
  for (const sourceBucket of source.insurance_buckets || []) {
    const key = `${sourceBucket.count_bin}|${sourceBucket.depth_bin}`;
    const existingBucket = bucketMap.get(key);

    if (!existingBucket) {
      // New bucket - add it to the target
      bucketMap.set(key, JSON.parse(JSON.stringify(sourceBucket)));
    } else {
      // Existing bucket - sum raw counters
      existingBucket.opportunities += sourceBucket.opportunities;
      existingBucket.insured_events += sourceBucket.insured_events;
      existingBucket.bet_units += sourceBucket.bet_units;
      existingBucket.payout_units += sourceBucket.payout_units;
      existingBucket.wins += sourceBucket.wins;

      // Recalculate derived fields
      existingBucket.peff = existingBucket.bet_units > 0
        ? parseFloat(((existingBucket.payout_units / 2) / existingBucket.bet_units).toFixed(6))
        : 0;
      existingBucket.ev_per_unit = existingBucket.bet_units > 0
        ? parseFloat((3 * existingBucket.peff - 1).toFixed(6))
        : 0;
    }
  }

  // Convert map back to array and sort by count_bin, then depth_bin
  target.insurance_buckets = Array.from(bucketMap.values()).sort((a: any, b: any) => {
    if (a.count_bin !== b.count_bin) return a.count_bin - b.count_bin;
    return a.depth_bin - b.depth_bin;
  });
}

/**
 * Custom handler for TC × d_rem cross-tab.
 * Key: "bucket|dremSlot" (composite). Sums raw counters across workers and recomputes
 * derived fields (evPerHandUnits, avgBetUnits, sdPerHandUnits) using Bessel-corrected variance.
 */
function mergeTcByDremCrossTab(target: any, source: any, _path: string): void {
  if (!source.tcByDremCrossTab) return;
  if (!target.tcByDremCrossTab) target.tcByDremCrossTab = [];
  const cellMap = new Map<string, any>();
  for (const cell of target.tcByDremCrossTab) {
    cellMap.set(`${cell.bucket}|${cell.dremSlot}`, cell);
  }
  for (const src of source.tcByDremCrossTab || []) {
    const key = `${src.bucket}|${src.dremSlot}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
    } else {
      existing.rounds += src.rounds;
      existing.handsTotal += src.handsTotal;
      existing.sumNetUnits += src.sumNetUnits;
      existing.sumNetUnitsSq += src.sumNetUnitsSq;
      existing.totalBetUnits += src.totalBetUnits;
    }
  }
  // Recalculate derived fields
  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
  }
  target.tcByDremCrossTab = Array.from(cellMap.values()).sort((a, b) => {
    if (a.bucket !== b.bucket) return a.bucket - b.bucket;
    return a.dremSlot - b.dremSlot;
  });
}

/**
 * Custom handler for raw TC × d_rem cross-tab.
 * Same shape as tcByDremCrossTab, but keyed by rounded, unclamped raw TC bucket.
 */
function mergeRawTcByDremCrossTab(target: any, source: any, _path: string): void {
  if (!source.rawTcByDremCrossTab) return;
  if (!target.rawTcByDremCrossTab) target.rawTcByDremCrossTab = [];
  const cellMap = new Map<string, any>();
  for (const cell of target.rawTcByDremCrossTab) {
    cellMap.set(`${cell.bucket}|${cell.dremSlot}`, cell);
  }
  for (const src of source.rawTcByDremCrossTab || []) {
    const key = `${src.bucket}|${src.dremSlot}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
    } else {
      existing.rounds += src.rounds;
      existing.handsTotal += src.handsTotal;
      existing.sumNetUnits += src.sumNetUnits;
      existing.sumNetUnitsSq += src.sumNetUnitsSq;
      existing.totalBetUnits += src.totalBetUnits;
    }
  }
  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
  }
  target.rawTcByDremCrossTab = Array.from(cellMap.values()).sort((a, b) => {
    if (a.bucket !== b.bucket) return a.bucket - b.bucket;
    return a.dremSlot - b.dremSlot;
  });
}

/**
 * Custom handler for evByBucket × d_rem cross-tab.
 * Same shape as rawTcByDremCrossTab, but keyed by the canonical (clamped) bet/play
 * lookup bucket — i.e. matches evByBucket's bucket axis.
 */
function mergeEvByBucketByDrem(target: any, source: any, _path: string): void {
  if (!source.evByBucketByDrem) return;
  if (!target.evByBucketByDrem) target.evByBucketByDrem = [];
  const cellMap = new Map<string, any>();
  for (const cell of target.evByBucketByDrem) {
    cellMap.set(`${cell.bucket}|${cell.dremSlot}`, cell);
  }
  for (const src of source.evByBucketByDrem || []) {
    const key = `${src.bucket}|${src.dremSlot}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
    } else {
      existing.rounds += src.rounds;
      existing.handsTotal += src.handsTotal;
      existing.sumNetUnits += src.sumNetUnits;
      existing.sumNetUnitsSq += src.sumNetUnitsSq;
      existing.totalBetUnits += src.totalBetUnits;
    }
  }
  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
  }
  target.evByBucketByDrem = Array.from(cellMap.values()).sort((a, b) => {
    if (a.bucket !== b.bucket) return a.bucket - b.bucket;
    return a.dremSlot - b.dremSlot;
  });
}

/**
 * Custom handler for filtered hot-cell composition telemetry.
 * Keyed by (bucket, dremSlot) and merges numeric counters plus nested histograms.
 */
function mergeSingleHotCellCompositionArray(targetRows: any[], sourceRows: any[]): any[] {
  const cellMap = new Map<string, any>();
  for (const cell of targetRows) {
    cellMap.set(`${cell.bucket}|${cell.dremSlot}`, cell);
  }
  for (const src of sourceRows || []) {
    const key = `${src.bucket}|${src.dremSlot}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
      continue;
    }

    for (const field of [
      'rounds',
      'handsTotal',
      'sumNetUnits',
      'sumNetUnitsSq',
      'totalBetUnits',
      'sumRemainingAces',
      'sumRemainingTens',
      'sumRemainingLow',
      'sumRemainingNeutral',
      'playerNaturalRounds',
      'dealerNaturalRounds',
      'naturalPushRounds',
      'insuranceOfferedRounds',
      'insuranceTakenRounds',
      'insuranceWonRounds',
      'insuranceNetUnits',
      'roundsWithSplit',
      'splitEvents',
      'roundsWithDouble',
      'doubledHands',
      'roundsWithSurrender',
      'surrenderedHands',
    ]) {
      existing[field] += src[field] || 0;
    }

    for (const [histKey, count] of Object.entries(src.dealerUpcardHistogram || {})) {
      existing.dealerUpcardHistogram[histKey] = (existing.dealerUpcardHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.firstActionHistogram || {})) {
      existing.firstActionHistogram[histKey] = (existing.firstActionHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.startRcHistogram || {})) {
      existing.startRcHistogram[histKey] = (existing.startRcHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.sumRemainingByRank || {})) {
      existing.sumRemainingByRank[histKey] = (existing.sumRemainingByRank[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.initialStateHistogram || {})) {
      existing.initialStateHistogram[histKey] = (existing.initialStateHistogram[histKey] || 0) + (count as number);
    }
  }

  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
    cell.avgRemainingAces = parseFloat((cell.rounds > 0 ? cell.sumRemainingAces / cell.rounds : 0).toFixed(6));
    cell.avgRemainingTens = parseFloat((cell.rounds > 0 ? cell.sumRemainingTens / cell.rounds : 0).toFixed(6));
    cell.avgRemainingLow = parseFloat((cell.rounds > 0 ? cell.sumRemainingLow / cell.rounds : 0).toFixed(6));
    cell.avgRemainingNeutral = parseFloat((cell.rounds > 0 ? cell.sumRemainingNeutral / cell.rounds : 0).toFixed(6));
    cell.avgRemainingByRank = Object.fromEntries(
      Object.entries(cell.sumRemainingByRank || {}).map(([rank, value]) => [
        rank,
        parseFloat((cell.rounds > 0 ? Number(value) / cell.rounds : 0).toFixed(6)),
      ])
    );
  }

  return Array.from(cellMap.values()).sort((a, b) => {
    if (a.bucket !== b.bucket) return a.bucket - b.bucket;
    return a.dremSlot - b.dremSlot;
  });
}

function mergeHotCellComposition(target: any, source: any, _path: string): void {
  if (!source.hotCellComposition) return;
  if (!target.hotCellComposition) target.hotCellComposition = [];
  target.hotCellComposition = mergeSingleHotCellCompositionArray(target.hotCellComposition, source.hotCellComposition || []);
}

function mergeSingleHotCellStateOutcomeArray(targetRows: any[], sourceRows: any[]): any[] {
  const cellMap = new Map<string, any>();
  for (const cell of targetRows) {
    cellMap.set(`${cell.bucket}|${cell.dremSlot}|${cell.initialStateKey}`, cell);
  }
  for (const src of sourceRows || []) {
    const key = `${src.bucket}|${src.dremSlot}|${src.initialStateKey}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
      continue;
    }

    for (const field of ['rounds', 'handsTotal', 'sumNetUnits', 'sumNetUnitsSq', 'totalBetUnits']) {
      existing[field] += src[field] || 0;
    }
    for (const [histKey, count] of Object.entries(src.firstActionHistogram || {})) {
      existing.firstActionHistogram[histKey] = (existing.firstActionHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.startRcHistogram || {})) {
      existing.startRcHistogram[histKey] = (existing.startRcHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.sumRemainingByRank || {})) {
      existing.sumRemainingByRank[histKey] = (existing.sumRemainingByRank[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.dealerHoleHistogram || {})) {
      existing.dealerHoleHistogram[histKey] = (existing.dealerHoleHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.dealerFinalHistogram || {})) {
      existing.dealerFinalHistogram[histKey] = (existing.dealerFinalHistogram[histKey] || 0) + (count as number);
    }
  }

  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
    cell.avgRemainingByRank = Object.fromEntries(
      Object.entries(cell.sumRemainingByRank || {}).map(([rank, value]) => [
        rank,
        parseFloat((cell.rounds > 0 ? Number(value) / cell.rounds : 0).toFixed(6)),
      ])
    );
  }

  return Array.from(cellMap.values()).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : String(a.initialStateKey).localeCompare(String(b.initialStateKey))
  ));
}

function mergeHotCellStateOutcome(target: any, source: any, _path: string): void {
  if (!source.hotCellStateOutcome) return;
  if (!target.hotCellStateOutcome) target.hotCellStateOutcome = [];
  target.hotCellStateOutcome = mergeSingleHotCellStateOutcomeArray(target.hotCellStateOutcome, source.hotCellStateOutcome || []);
}

function mergeSingleHotStateCompositionSignaturesArray(targetRows: any[], sourceRows: any[]): any[] {
  const cellMap = new Map<string, any>();
  for (const cell of targetRows) {
    cellMap.set(
      `${cell.bucket}|${cell.dremSlot}|${cell.initialStateKey}|${cell.remainingByRankSignature}`,
      cell
    );
  }
  for (const src of sourceRows || []) {
    const key = `${src.bucket}|${src.dremSlot}|${src.initialStateKey}|${src.remainingByRankSignature}`;
    const existing = cellMap.get(key);
    if (!existing) {
      cellMap.set(key, JSON.parse(JSON.stringify(src)));
      continue;
    }

    for (const field of ['rounds', 'handsTotal', 'sumNetUnits', 'sumNetUnitsSq', 'totalBetUnits']) {
      existing[field] += src[field] || 0;
    }
    for (const [histKey, count] of Object.entries(src.startRcHistogram || {})) {
      existing.startRcHistogram[histKey] = (existing.startRcHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.dealerHoleHistogram || {})) {
      existing.dealerHoleHistogram[histKey] = (existing.dealerHoleHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.dealerFinalHistogram || {})) {
      existing.dealerFinalHistogram[histKey] = (existing.dealerFinalHistogram[histKey] || 0) + (count as number);
    }
    for (const [histKey, count] of Object.entries(src.workerHistogram || {})) {
      existing.workerHistogram[histKey] = (existing.workerHistogram[histKey] || 0) + (count as number);
    }
  }

  for (const cell of cellMap.values()) {
    cell.evPerHandUnits = cell.handsTotal > 0
      ? parseFloat((cell.sumNetUnits / cell.handsTotal).toFixed(6))
      : 0;
    cell.avgBetUnits = cell.rounds > 0
      ? parseFloat((cell.totalBetUnits / cell.rounds).toFixed(3))
      : 0;
    const variance = cell.handsTotal > 1
      ? (cell.sumNetUnitsSq - (cell.sumNetUnits * cell.sumNetUnits / cell.handsTotal)) / (cell.handsTotal - 1)
      : 0;
    cell.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
  }

  return Array.from(cellMap.values()).sort((a, b) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : String(a.initialStateKey).localeCompare(String(b.initialStateKey))
      || String(a.remainingByRankHash).localeCompare(String(b.remainingByRankHash))
  ));
}

function mergeHotStateCompositionSignatures(target: any, source: any, _path: string): void {
  if (!source.hotStateCompositionSignatures) return;
  if (!target.hotStateCompositionSignatures) target.hotStateCompositionSignatures = [];
  target.hotStateCompositionSignatures = mergeSingleHotStateCompositionSignaturesArray(
    target.hotStateCompositionSignatures,
    source.hotStateCompositionSignatures || []
  );
}

function mergeHotStateTraceSamples(target: any, source: any, _path: string): void {
  if (!source.hotStateTraceSamples) return;
  if (!target.hotStateTraceSamples) target.hotStateTraceSamples = [];
  for (const sample of source.hotStateTraceSamples || []) {
    target.hotStateTraceSamples.push(JSON.parse(JSON.stringify(sample)));
  }
  target.hotStateTraceSamples.sort((a: any, b: any) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : String(a.initialStateKey).localeCompare(String(b.initialStateKey))
    || String(a.segmentLabel).localeCompare(String(b.segmentLabel))
    || Number(a.workerId || 0) - Number(b.workerId || 0)
    || Number(a.round) - Number(b.round)
  ));
}

function mergeFocusedStateTraceRows(target: any, source: any, _path: string): void {
  if (!source.focusedStateTraceRows) return;
  if (!target.focusedStateTraceRows) target.focusedStateTraceRows = [];
  for (const row of source.focusedStateTraceRows || []) {
    target.focusedStateTraceRows.push(JSON.parse(JSON.stringify(row)));
  }
  target.focusedStateTraceRows.sort((a: any, b: any) => (
    a.bucket !== b.bucket ? a.bucket - b.bucket
    : a.dremSlot !== b.dremSlot ? a.dremSlot - b.dremSlot
    : String(a.initialStateKey).localeCompare(String(b.initialStateKey))
    || String(a.segmentLabel).localeCompare(String(b.segmentLabel))
    || Number(a.workerId || 0) - Number(b.workerId || 0)
    || Number(a.round) - Number(b.round)
  ));
}

function mergeFreshShoeTopProbe(target: any, source: any, _path: string): void {
  if (!source.freshShoeTopProbe) return;
  if (!target.freshShoeTopProbe) {
    target.freshShoeTopProbe = JSON.parse(JSON.stringify(source.freshShoeTopProbe));
    return;
  }

  target.freshShoeTopProbe.shoesObserved =
    (target.freshShoeTopProbe.shoesObserved || 0) + (source.freshShoeTopProbe.shoesObserved || 0);
  target.freshShoeTopProbe.shortShoesSkipped =
    (target.freshShoeTopProbe.shortShoesSkipped || 0) + (source.freshShoeTopProbe.shortShoesSkipped || 0);

  for (const [rank, count] of Object.entries(source.freshShoeTopProbe.postBurnPosition0Ranks || {})) {
    target.freshShoeTopProbe.postBurnPosition0Ranks[rank] =
      (target.freshShoeTopProbe.postBurnPosition0Ranks[rank] || 0) + (count as number);
  }
  for (const [rank, count] of Object.entries(source.freshShoeTopProbe.postBurnPosition1Ranks || {})) {
    target.freshShoeTopProbe.postBurnPosition1Ranks[rank] =
      (target.freshShoeTopProbe.postBurnPosition1Ranks[rank] || 0) + (count as number);
  }
  for (const [pairKey, count] of Object.entries(source.freshShoeTopProbe.orderedPairHistogram || {})) {
    target.freshShoeTopProbe.orderedPairHistogram[pairKey] =
      (target.freshShoeTopProbe.orderedPairHistogram[pairKey] || 0) + (count as number);
  }
}

function mergeTopProbeBucket(targetBucket: any, sourceBucket: any): void {
  targetBucket.observations = (targetBucket.observations || 0) + (sourceBucket.observations || 0);
  targetBucket.shortSuffixSkipped = (targetBucket.shortSuffixSkipped || 0) + (sourceBucket.shortSuffixSkipped || 0);
  targetBucket.cacheVsShoeMismatchRows = (targetBucket.cacheVsShoeMismatchRows || 0) + (sourceBucket.cacheVsShoeMismatchRows || 0);

  for (const [rank, count] of Object.entries(sourceBucket.position0Ranks || {})) {
    targetBucket.position0Ranks[rank] = (targetBucket.position0Ranks[rank] || 0) + (count as number);
  }
  for (const [rank, count] of Object.entries(sourceBucket.position1Ranks || {})) {
    targetBucket.position1Ranks[rank] = (targetBucket.position1Ranks[rank] || 0) + (count as number);
  }
  for (const [pairKey, count] of Object.entries(sourceBucket.orderedPairHistogram || {})) {
    targetBucket.orderedPairHistogram[pairKey] = (targetBucket.orderedPairHistogram[pairKey] || 0) + (count as number);
  }
  for (const [rank, value] of Object.entries(sourceBucket.expectedRankSums || {})) {
    targetBucket.expectedRankSums[rank] = (targetBucket.expectedRankSums[rank] || 0) + (value as number);
  }
}

function mergeMatchedDepthTopProbe(target: any, source: any, _path: string): void {
  if (!source.matchedDepthTopProbe) return;
  if (!target.matchedDepthTopProbe) {
    target.matchedDepthTopProbe = JSON.parse(JSON.stringify(source.matchedDepthTopProbe));
    return;
  }

  for (const [position, sourceBucket] of Object.entries(source.matchedDepthTopProbe.fixedPositionBuckets || {})) {
    if (!target.matchedDepthTopProbe.fixedPositionBuckets[position]) {
      target.matchedDepthTopProbe.fixedPositionBuckets[position] = JSON.parse(JSON.stringify(sourceBucket));
      continue;
    }
    mergeTopProbeBucket(target.matchedDepthTopProbe.fixedPositionBuckets[position], sourceBucket);
  }
  mergeTopProbeBucket(target.matchedDepthTopProbe.leftSplitSiteBucket, source.matchedDepthTopProbe.leftSplitSiteBucket || {});
  mergeTopProbeBucket(target.matchedDepthTopProbe.rightSplitSiteBucket, source.matchedDepthTopProbe.rightSplitSiteBucket || {});
}

function mergeHotCellCompositionCheckpoints(target: any, source: any, _path: string): void {
  if (!source.hotCellCompositionCheckpoints) return;
  if (!target.hotCellCompositionCheckpoints) target.hotCellCompositionCheckpoints = [];

  const checkpointMap = new Map<number, any>();
  for (const checkpoint of target.hotCellCompositionCheckpoints) {
    checkpoint.workersContributed = checkpoint.workersContributed || 1;
    checkpoint.roundsRepresented = checkpoint.round * checkpoint.workersContributed;
    checkpointMap.set(checkpoint.round, checkpoint);
  }

  for (const sourceCheckpoint of source.hotCellCompositionCheckpoints || []) {
    const existingCheckpoint = checkpointMap.get(sourceCheckpoint.round);
    if (!existingCheckpoint) {
      const cloned = JSON.parse(JSON.stringify(sourceCheckpoint));
      cloned.workersContributed = cloned.workersContributed || 1;
      cloned.roundsRepresented = cloned.round * cloned.workersContributed;
      checkpointMap.set(cloned.round, cloned);
      continue;
    }

    existingCheckpoint.workersContributed = (existingCheckpoint.workersContributed || 1) + 1;
    existingCheckpoint.hotCellComposition = mergeSingleHotCellCompositionArray(
      existingCheckpoint.hotCellComposition || [],
      sourceCheckpoint.hotCellComposition || []
    );
    existingCheckpoint.roundsRepresented = existingCheckpoint.round * existingCheckpoint.workersContributed;
  }

  target.hotCellCompositionCheckpoints = Array.from(checkpointMap.values()).sort((a: any, b: any) => a.round - b.round);
}

function mergeHotCellStateOutcomeCheckpoints(target: any, source: any, _path: string): void {
  if (!source.hotCellStateOutcomeCheckpoints) return;
  if (!target.hotCellStateOutcomeCheckpoints) target.hotCellStateOutcomeCheckpoints = [];

  const checkpointMap = new Map<number, any>();
  for (const checkpoint of target.hotCellStateOutcomeCheckpoints) {
    checkpoint.workersContributed = checkpoint.workersContributed || 1;
    checkpoint.roundsRepresented = checkpoint.round * checkpoint.workersContributed;
    checkpointMap.set(checkpoint.round, checkpoint);
  }

  for (const sourceCheckpoint of source.hotCellStateOutcomeCheckpoints || []) {
    const existingCheckpoint = checkpointMap.get(sourceCheckpoint.round);
    if (!existingCheckpoint) {
      const cloned = JSON.parse(JSON.stringify(sourceCheckpoint));
      cloned.workersContributed = cloned.workersContributed || 1;
      cloned.roundsRepresented = cloned.round * cloned.workersContributed;
      checkpointMap.set(cloned.round, cloned);
      continue;
    }

    existingCheckpoint.workersContributed = (existingCheckpoint.workersContributed || 1) + 1;
    existingCheckpoint.hotCellStateOutcome = mergeSingleHotCellStateOutcomeArray(
      existingCheckpoint.hotCellStateOutcome || [],
      sourceCheckpoint.hotCellStateOutcome || []
    );
    existingCheckpoint.roundsRepresented = existingCheckpoint.round * existingCheckpoint.workersContributed;
  }

  target.hotCellStateOutcomeCheckpoints = Array.from(checkpointMap.values()).sort((a: any, b: any) => a.round - b.round);
}

function mergeHotStateCompositionSignaturesCheckpoints(target: any, source: any, _path: string): void {
  if (!source.hotStateCompositionSignaturesCheckpoints) return;
  if (!target.hotStateCompositionSignaturesCheckpoints) target.hotStateCompositionSignaturesCheckpoints = [];

  const checkpointMap = new Map<number, any>();
  for (const checkpoint of target.hotStateCompositionSignaturesCheckpoints) {
    checkpoint.workersContributed = checkpoint.workersContributed || 1;
    checkpoint.roundsRepresented = checkpoint.round * checkpoint.workersContributed;
    checkpointMap.set(checkpoint.round, checkpoint);
  }

  for (const sourceCheckpoint of source.hotStateCompositionSignaturesCheckpoints || []) {
    const existingCheckpoint = checkpointMap.get(sourceCheckpoint.round);
    if (!existingCheckpoint) {
      const cloned = JSON.parse(JSON.stringify(sourceCheckpoint));
      cloned.workersContributed = cloned.workersContributed || 1;
      cloned.roundsRepresented = cloned.round * cloned.workersContributed;
      checkpointMap.set(cloned.round, cloned);
      continue;
    }

    existingCheckpoint.workersContributed = (existingCheckpoint.workersContributed || 1) + 1;
    existingCheckpoint.hotStateCompositionSignatures = mergeSingleHotStateCompositionSignaturesArray(
      existingCheckpoint.hotStateCompositionSignatures || [],
      sourceCheckpoint.hotStateCompositionSignatures || []
    );
    existingCheckpoint.roundsRepresented = existingCheckpoint.round * existingCheckpoint.workersContributed;
  }

  target.hotStateCompositionSignaturesCheckpoints = Array.from(checkpointMap.values()).sort((a: any, b: any) => a.round - b.round);
}

/**
 * Custom handler for PRNG audit checkpoints.
 * Each worker emits its own checkpoint array with entries tagged by seed.
 * Merge = concatenate, then sort by (seed, round) for readability.
 */
function mergePrngCheckpoints(target: any, source: any, _path: string): void {
  if (!source.prngCheckpoints) return;
  if (!target.prngCheckpoints) target.prngCheckpoints = [];
  for (const cp of source.prngCheckpoints) {
    target.prngCheckpoints.push({ ...cp });
  }
  target.prngCheckpoints.sort((a: any, b: any) => {
    if (a.seed !== b.seed) return a.seed - b.seed;
    return a.round - b.round;
  });
}

/**
 * Custom handler for round audit digest checkpoints.
 * Each worker emits independent digest checkpoints keyed by (workerId, seed, round).
 */
function mergeRoundAuditCheckpoints(target: any, source: any, _path: string): void {
  if (!source.roundAuditCheckpoints) return;
  if (!target.roundAuditCheckpoints) target.roundAuditCheckpoints = [];
  for (const cp of source.roundAuditCheckpoints) {
    target.roundAuditCheckpoints.push({ ...cp });
  }
  target.roundAuditCheckpoints.sort((a: any, b: any) => {
    if (a.workerId !== b.workerId) return a.workerId - b.workerId;
    if (a.seed !== b.seed) return a.seed - b.seed;
    return a.round - b.round;
  });
}

/**
 * Custom handler for cumulative evByBucket snapshots captured at explicit round boundaries.
 * Each worker emits cumulative raw bucket totals at the requested per-worker round number; merge
 * sums those raw fields across workers for the same round and recomputes derived metrics.
 */
function mergeBucketCheckpoints(target: any, source: any, _path: string): void {
  if (!source.bucketCheckpoints) return;
  if (!target.bucketCheckpoints) target.bucketCheckpoints = [];

  const checkpointMap = new Map<number, any>();
  for (const checkpoint of target.bucketCheckpoints) {
    checkpoint.workersContributed = checkpoint.workersContributed || 1;
    checkpoint.roundsRepresented = checkpoint.round * checkpoint.workersContributed;
    checkpointMap.set(checkpoint.round, checkpoint);
  }

  for (const sourceCheckpoint of source.bucketCheckpoints || []) {
    const existingCheckpoint = checkpointMap.get(sourceCheckpoint.round);
    if (!existingCheckpoint) {
      const cloned = JSON.parse(JSON.stringify(sourceCheckpoint));
      cloned.workersContributed = cloned.workersContributed || 1;
      cloned.roundsRepresented = cloned.round * cloned.workersContributed;
      checkpointMap.set(cloned.round, cloned);
      continue;
    }

    existingCheckpoint.workersContributed = (existingCheckpoint.workersContributed || 1) + 1;
    const bucketMap = new Map<number, any>();
    for (const bucket of existingCheckpoint.evByBucket || []) {
      bucketMap.set(bucket.bucket, bucket);
    }

    for (const sourceBucket of sourceCheckpoint.evByBucket || []) {
      const existingBucket = bucketMap.get(sourceBucket.bucket);
      if (!existingBucket) {
        bucketMap.set(sourceBucket.bucket, JSON.parse(JSON.stringify(sourceBucket)));
        continue;
      }

      existingBucket.rounds += sourceBucket.rounds;
      existingBucket.handsTotal += sourceBucket.handsTotal;
      existingBucket.sumNetUnits += sourceBucket.sumNetUnits;
      existingBucket.sumNetUnitsSq += sourceBucket.sumNetUnitsSq;
      existingBucket.totalBetUnits += sourceBucket.totalBetUnits;

      existingBucket.evPerHandUnits = existingBucket.handsTotal > 0
        ? parseFloat((existingBucket.sumNetUnits / existingBucket.handsTotal).toFixed(6))
        : 0;
      existingBucket.avgBetUnits = existingBucket.rounds > 0
        ? parseFloat((existingBucket.totalBetUnits / existingBucket.rounds).toFixed(3))
        : 0;
      const variance = existingBucket.handsTotal > 1
        ? (existingBucket.sumNetUnitsSq - (existingBucket.sumNetUnits * existingBucket.sumNetUnits / existingBucket.handsTotal)) / (existingBucket.handsTotal - 1)
        : 0;
      existingBucket.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
    }

    existingCheckpoint.evByBucket = Array.from(bucketMap.values()).sort((a, b) => a.bucket - b.bucket);
    existingCheckpoint.roundsRepresented = existingCheckpoint.round * existingCheckpoint.workersContributed;
  }

  target.bucketCheckpoints = Array.from(checkpointMap.values()).sort((a: any, b: any) => a.round - b.round);
}

/**
 * Custom handler for insurance buckets per deck (insurance discovery)
 * Merges per-deck insurance data from multiple workers
 */
function mergeInsuranceBucketsPerDeck(target: any, source: any, path: string): void {
  if (!source.insurance_buckets_per_deck) return;

  if (!target.insurance_buckets_per_deck) {
    target.insurance_buckets_per_deck = [];
  }

  // Build a map of buckets from target for efficient lookup
  // Key: "count_bin|depth_bin"
  const bucketMap = new Map<string, any>();
  for (const bucket of target.insurance_buckets_per_deck) {
    const key = `${bucket.count_bin}|${bucket.depth_bin}`;
    bucketMap.set(key, bucket);
  }

  // Merge buckets from source
  for (const sourceBucket of source.insurance_buckets_per_deck || []) {
    const key = `${sourceBucket.count_bin}|${sourceBucket.depth_bin}`;
    const existingBucket = bucketMap.get(key);

    if (!existingBucket) {
      // New bucket - add it to the target
      bucketMap.set(key, JSON.parse(JSON.stringify(sourceBucket)));
    } else {
      // Existing bucket - sum raw counters
      existingBucket.opportunities += sourceBucket.opportunities;
      existingBucket.insured_events += sourceBucket.insured_events;
      existingBucket.bet_units += sourceBucket.bet_units;
      existingBucket.payout_units += sourceBucket.payout_units;
      existingBucket.wins += sourceBucket.wins;

      // Recalculate derived fields
      existingBucket.peff = existingBucket.bet_units > 0
        ? parseFloat(((existingBucket.payout_units / 2) / existingBucket.bet_units).toFixed(6))
        : 0;
      existingBucket.ev_per_unit = existingBucket.bet_units > 0
        ? parseFloat((3 * existingBucket.peff - 1).toFixed(6))
        : 0;
    }
  }

  // Convert map back to array and sort by count_bin, then depth_bin
  target.insurance_buckets_per_deck = Array.from(bucketMap.values()).sort((a: any, b: any) => {
    if (a.count_bin !== b.count_bin) return a.count_bin - b.count_bin;
    return a.depth_bin - b.depth_bin;
  });
}

/**
 * Custom handler for state-conditional count histograms
 * Structure: state -> dimension -> bin -> count
 */
function mergeStateCountHistogram(target: any, source: any, path: string): void {
  if (!source.state_count_histogram) return;

  if (!target.state_count_histogram) {
    target.state_count_histogram = {};
  }

  for (const [stateKey, dimMap] of Object.entries(source.state_count_histogram)) {
    if (!target.state_count_histogram[stateKey]) {
      target.state_count_histogram[stateKey] = {};
    }
    const targetDimMap = target.state_count_histogram[stateKey];
    if (typeof dimMap !== 'object' || dimMap === null) continue;

    for (const [dimName, binMap] of Object.entries(dimMap as Record<string, any>)) {
      if (!targetDimMap[dimName]) {
        targetDimMap[dimName] = {};
      }
      const targetBins = targetDimMap[dimName];
      if (typeof binMap !== 'object' || binMap === null) continue;

      for (const [binKey, count] of Object.entries(binMap as Record<string, any>)) {
        targetBins[binKey] = (targetBins[binKey] || 0) + (count as number);
      }
    }
  }
}

/**
 * Custom handler for streak statistics
 */
function mergeStreakStatistics(target: any, source: any, path: string): void {
  if (!source.streak_statistics) return;

  if (!target.streak_statistics) {
    target.streak_statistics = {
      win_streaks: {
        longest: 0,
        average: 0,
        total_count: 0,
        histogram: {},
        _sum: 0, // Internal tracking for average calculation
      },
      loss_streaks: {
        longest: 0,
        average: 0,
        total_count: 0,
        histogram: {},
        _sum: 0, // Internal tracking for average calculation
      },
    };
  }

  // Merge win streaks
  if (source.streak_statistics.win_streaks) {
    const targetWin = target.streak_statistics.win_streaks;
    const sourceWin = source.streak_statistics.win_streaks;

    targetWin.longest = Math.max(targetWin.longest, sourceWin.longest);

    // Merge histogram
    for (const [len, count] of Object.entries(sourceWin.histogram)) {
      targetWin.histogram[len] = (targetWin.histogram[len] || 0) + count;
    }

    // Derive count and average from the merged histogram (exact ground truth).
    // The histogram is summed exactly across workers, so count = sum of its
    // bar counts and average = sum(len*count)/count. Reconstructing a running
    // _sum from each worker's float `average * total_count` loses precision and
    // was producing a materially wrong average on multi-worker runs; the
    // histogram-derived values are exact and internally consistent on any
    // worker count.
    finalizeStreakStatsFromHistogram(targetWin);
  }

  // Merge loss streaks
  if (source.streak_statistics.loss_streaks) {
    const targetLoss = target.streak_statistics.loss_streaks;
    const sourceLoss = source.streak_statistics.loss_streaks;

    targetLoss.longest = Math.max(targetLoss.longest, sourceLoss.longest);

    // Merge histogram
    for (const [len, count] of Object.entries(sourceLoss.histogram)) {
      targetLoss.histogram[len] = (targetLoss.histogram[len] || 0) + count;
    }

    // Derive count and average from the merged histogram (see note above).
    finalizeStreakStatsFromHistogram(targetLoss);
  }
}

// Recompute total_count and average for a merged streak block directly from its
// histogram, so both are exact and mutually consistent regardless of worker count.
function finalizeStreakStatsFromHistogram(block: any): void {
  let count = 0;
  let sum = 0;
  for (const [len, c] of Object.entries(block.histogram)) {
    const L = Number(len);
    const n = Number(c);
    count += n;
    sum += L * n;
  }
  block.total_count = count;
  block.average = count > 0 ? sum / count : 0;
  delete block._sum;
}

/**
 * Custom handler for final shoe index (binary decks)
 * Use the maximum index observed across workers to reflect actual coverage.
 */
function mergeExposureObserver(target: any, source: any, path: string): void {
  const src = source.run?.exposure_observer;
  if (!src) return;
  if (!target.run) target.run = {};
  const t = target.run.exposure_observer;
  if (!t) {
    target.run.exposure_observer = JSON.parse(JSON.stringify(src));
    return;
  }
  t.n_rounds += src.n_rounds;
  t.sum_bet += src.sum_bet; t.sum_bet2 += src.sum_bet2;
  t.sum_tc += src.sum_tc; t.sum_tc2 += src.sum_tc2;
  t.sum_bet_tc += src.sum_bet_tc;
  for (let i = 0; i < 3; i++) {
    t.depth_bins[i].n += src.depth_bins[i].n;
    t.depth_bins[i].sum_bet += src.depth_bins[i].sum_bet;
  }
  t.insured_rounds += src.insured_rounds;
  t.insured_rounds_bet_ge_2min += src.insured_rounds_bet_ge_2min;
  if (typeof src.rounds_observer_rc_neq_played_rc === 'number') {
    t.rounds_observer_rc_neq_played_rc =
      (t.rounds_observer_rc_neq_played_rc ?? 0) + src.rounds_observer_rc_neq_played_rc;
  }
  const n = t.n_rounds;
  const covN = n * t.sum_bet_tc - t.sum_bet * t.sum_tc;
  const vbN = n * t.sum_bet2 - t.sum_bet * t.sum_bet;
  const vtN = n * t.sum_tc2 - t.sum_tc * t.sum_tc;
  t.corr_bet_tc = vbN > 0 && vtN > 0 ? covN / Math.sqrt(vbN * vtN) : null;
}

/**
 * Custom handler for post-outcome EV (Work Queue B4).
 * Sums the raw per-bucket accumulators (rounds, sum_net, sum_net_sq, sum_bet)
 * across workers, then recomputes the derived per-bucket fields. The raw sums
 * are additive across workers, so the merged EV and SD are exact.
 */
function mergePostOutcomeEv(target: any, source: any, path: string): void {
  const src = source.run?.post_outcome_ev;
  if (!src) return;
  if (!target.run) target.run = {};
  if (!target.run.post_outcome_ev) {
    target.run.post_outcome_ev = JSON.parse(JSON.stringify(src));
    return;
  }
  const t = target.run.post_outcome_ev;
  for (const k of ['win', 'loss', 'push', 'none']) {
    const sb = src.by_prev_outcome?.[k];
    if (!sb) continue;
    const tb = t.by_prev_outcome[k] || (t.by_prev_outcome[k] = {
      rounds: 0, sum_net_units: 0, sum_net_sq_units: 0, sum_bet_units: 0,
      ev_per_round_units: 0, ev_per_initial_bet_units: 0, sd_per_round_units: 0,
    });
    tb.rounds += sb.rounds;
    tb.sum_net_units += sb.sum_net_units;
    tb.sum_net_sq_units += sb.sum_net_sq_units;
    tb.sum_bet_units += sb.sum_bet_units;
  }
  // Recompute derived fields from the merged sums.
  for (const k of ['win', 'loss', 'push', 'none']) {
    const b = t.by_prev_outcome[k];
    if (!b) continue;
    const mean = b.rounds > 0 ? b.sum_net_units / b.rounds : 0;
    const variance = b.rounds > 1
      ? (b.sum_net_sq_units - b.rounds * mean * mean) / (b.rounds - 1)
      : 0;
    b.ev_per_round_units = mean;
    b.ev_per_initial_bet_units = b.sum_bet_units > 0 ? b.sum_net_units / b.sum_bet_units : 0;
    b.sd_per_round_units = variance > 0 ? Math.sqrt(variance) : 0;
  }
}

function mergeFinalShoeIndex(target: any, source: any, path: string): void {
  const value = source.run?.final_shoe_index;
  if (value === undefined || value === null) return;

  if (!target.run) target.run = {};
  if (target.run.final_shoe_index === undefined || target.run.final_shoe_index === null) {
    target.run.final_shoe_index = value;
    return;
  }

  target.run.final_shoe_index = Math.max(target.run.final_shoe_index, value);
}

/**
 * Generic aggregation engine
 * Applies aggregation rules to merge source into target
 */
function applyAggregationRules(target: any, source: any): void {
  for (const [path, rule] of Object.entries(AGGREGATION_RULES)) {
    const parts = path.split('.');
    let targetParent = target;
    let sourceParent = source;
    let valid = true;

    // Navigate to parent object
    for (let i = 0; i < parts.length - 1; i++) {
      if (!sourceParent[parts[i]]) {
        valid = false;
        break;
      }
      targetParent = targetParent[parts[i]];
      sourceParent = sourceParent[parts[i]];
    }

    if (!valid) continue;

    const fieldName = parts[parts.length - 1];
    const sourceValue = sourceParent[fieldName];

    if (sourceValue === undefined || sourceValue === null) continue;

    switch (rule.strategy) {
      case 'sum':
        targetParent[fieldName] = (targetParent[fieldName] || 0) + sourceValue;
        break;

      case 'histogram':
        if (!targetParent[fieldName]) targetParent[fieldName] = {};
        for (const [key, count] of Object.entries(sourceValue)) {
          targetParent[fieldName][key] = (targetParent[fieldName][key] || 0) + (count as number);
        }
        break;

      case 'nested_histogram':
        if (!targetParent[fieldName]) targetParent[fieldName] = {};
        for (const [dimension, hist] of Object.entries(sourceValue)) {
          if (!targetParent[fieldName][dimension]) targetParent[fieldName][dimension] = {};
          for (const [key, count] of Object.entries(hist as Record<string, number>)) {
            targetParent[fieldName][dimension][key] =
              (targetParent[fieldName][dimension][key] || 0) + count;
          }
        }
        break;

      case 'flat_object':
        // For flat objects like { wins: 123, losses: 456, pushes: 789 }
        // Sum each numeric field directly
        if (!targetParent[fieldName]) targetParent[fieldName] = {};
        for (const field of rule.fields!) {
          targetParent[fieldName][field] = (targetParent[fieldName][field] || 0) + (sourceValue[field] || 0);
        }
        break;

      case 'nested_object':
        // For nested objects like { "H5:A": { hit: 10, stand: 20 }, "H6:2": { hit: 5, stand: 15 } }
        // Ensure target is an object (overwrite if it's a primitive)
        if (!targetParent[fieldName] || typeof targetParent[fieldName] !== 'object') {
          targetParent[fieldName] = {};
        }
        for (const [key, values] of Object.entries(sourceValue)) {
          if (!targetParent[fieldName][key] || typeof targetParent[fieldName][key] !== 'object') {
            targetParent[fieldName][key] = {};
            for (const field of rule.fields!) {
              targetParent[fieldName][key][field] = 0;
            }
          }
          for (const field of rule.fields!) {
            targetParent[fieldName][key][field] += ((values as any)[field] || 0);
          }
        }
        break;

      case 'array_by_key':
        if (!targetParent[fieldName]) targetParent[fieldName] = sourceValue;
        else if (sourceValue) {
          // Build lookup map
          const keyField = rule.keyField!;
          const targetMap: Record<any, any> = {};
          targetParent[fieldName].forEach((item: any) => {
            targetMap[item[keyField]] = item;
          });

          // Merge each source item
          sourceValue.forEach((sourceItem: any) => {
            const targetItem = targetMap[sourceItem[keyField]];
            if (targetItem) {
              // Merge raw fields
              for (const field of rule.mergeFields!) {
                targetItem[field] += sourceItem[field];
              }
              // Recalculate derived fields
              if (rule.recalcFields) {
                for (const field of rule.recalcFields) {
                  if (field === 'evPerHandUnits') {
                    targetItem.evPerHandUnits = targetItem.handsTotal
                      ? parseFloat((targetItem.sumNetUnits / targetItem.handsTotal).toFixed(6))
                      : 0;
                  } else if (field === 'avgBetUnits') {
                    targetItem.avgBetUnits = targetItem.rounds
                      ? parseFloat((targetItem.totalBetUnits / targetItem.rounds).toFixed(3))
                      : 0;
                  } else if (field === 'sdPerHandUnits') {
                    // Calculate per-hand SD using sample variance (Bessel's correction)
                    const variance = targetItem.handsTotal > 1
                      ? (targetItem.sumNetUnitsSq - (targetItem.sumNetUnits * targetItem.sumNetUnits / targetItem.handsTotal)) / (targetItem.handsTotal - 1)
                      : 0;
                    targetItem.sdPerHandUnits = parseFloat(Math.sqrt(Math.max(0, variance)).toFixed(6));
                  }
                }
              }
            } else {
              // FIX: Bucket exists in source but not in target - add it
              const newItem = JSON.parse(JSON.stringify(sourceItem));
              targetParent[fieldName].push(newItem);
              targetMap[newItem[keyField]] = newItem;  // Update map for future workers
            }
          });
        }
        break;

      case 'first':
        if (!Object.prototype.hasOwnProperty.call(targetParent, fieldName)) {
          targetParent[fieldName] = sourceValue;
        }
        break;

      case 'custom':
        if (rule.handler) {
          rule.handler(target, source, path);
        }
        break;

      case 'derived':
        // Skip - recalculated later
        break;
    }
  }
}

// ---------- Result Aggregation ----------
function aggregateAndOutput() {
  const totalElapsed = Date.now() - startTime;

  console.error('');
  console.error('[INFO] All workers completed');
  console.error(`[INFO] Total time: ${(totalElapsed / 1000).toFixed(2)}s`);
  const manifestForcedStateEnabled = !!manifestData?.forced_state?.enabled;
  console.error(`[INFO] Rounds/second: ${Math.round(totalRounds / (totalElapsed / 1000)).toLocaleString()}`);
  console.error('');
  console.error('[INFO] Aggregating results...');

  // Sort by worker ID to ensure consistent aggregation
  workerResults.sort((a, b) => a.workerId - b.workerId);

  // DEBUG: Log each worker's winLossPush before aggregation
  // console.log('\n[DEBUG] Worker winLossPush values before aggregation:');
  // for (let i = 0; i < workerResults.length; i++) {
  //   const wlp = workerResults[i].result.summary?.winLossPush;
  //   const hs = workerResults[i].result.hand_summary;
  //   const rounds = workerResults[i].result.round_summary?.rounds;
  //   console.log(`  Worker ${i}: rounds=${rounds}, summary.winLossPush=${JSON.stringify(wlp)}, hand_summary={w:${hs?.handWins},l:${hs?.handLosses},p:${hs?.handPushes}}`);
  // }

  // Start with first worker's result as base
  const aggregated = JSON.parse(JSON.stringify(workerResults[0].result));
  // console.log(`\n[DEBUG] Starting aggregation with Worker 0's winLossPush: ${JSON.stringify(aggregated.summary?.winLossPush)}`);

  // Merge additional workers using rule-based aggregation
  for (let i = 1; i < workerResults.length; i++) {
    const result = workerResults[i].result;
    // const beforeMerge = JSON.stringify(aggregated.summary?.winLossPush);
    applyAggregationRules(aggregated, result);
    // const afterMerge = JSON.stringify(aggregated.summary?.winLossPush);
    // console.log(`[DEBUG] After merging Worker ${i}: ${beforeMerge} + ${JSON.stringify(result.summary?.winLossPush)} = ${afterMerge}`);
  }
  // console.log(`\n[DEBUG] Final aggregated winLossPush: ${JSON.stringify(aggregated.summary?.winLossPush)}\n`);

  // Recalculate pooled variance/SD from all workers (can't just average!)
  recalculatePooledVariance(aggregated, workerResults);

  // Update run metadata
  if (manifestForcedStateEnabled && aggregated.forced_state) {
    aggregated.run.rounds = aggregated.forced_state.accepted_rounds;
  } else {
    aggregated.run.rounds = aggregated.round_summary?.rounds ?? aggregated.volume?.rounds ?? totalRounds;
  }
  aggregated.isParallel = true;

  const roundsForThroughput = manifestForcedStateEnabled && aggregated.forced_state
    ? aggregated.forced_state.total_rounds
    : totalRounds;
  aggregated.parallelExecution = {
    workers: workerCount,
    totalElapsedMs: totalElapsed,
    roundsPerSecond: Math.round(roundsForThroughput / (totalElapsed / 1000)),
    workerSeeds: workerResults.map(w => baseSeed + w.workerId)
  };
  aggregated.performance = {
    elapsedMs: totalElapsed,
    roundsPerSecond: aggregated.parallelExecution.roundsPerSecond
  };

  // Recalculate derived metrics
  recalculateMetrics(aggregated);

  attachResultLinkage(
    aggregated,
    manifestPath,
    manifestKind,
    outPath || null,
    resultKind,
    simulationMode
  );

  // Output
  const output = JSON.stringify(aggregated, null, 2);

  if (outPath) {
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, output);
    console.error(`[INFO] Results written to: ${outPath}`);
    if (!noManifestLinkage) {
      updateManifestLinkage(manifestPath, outPath, resultKind, simulationMode);
    }
  } else {
    console.log(output); // JSON output goes to stdout
  }

  process.exit(0);
}

function isCountBasedResult(result: any): boolean {
  const counting = result?.counting || {};
  const bettingPolicy = result?.betting?.policy || {};
  const countingKey = counting?.key;
  const system = String(counting?.system || '');
  const bettingMode = bettingPolicy?.mode;
  if (countingKey === 'notcounting' || system.includes('No Counting')) {
    return false;
  }
  return bettingMode === 'bucket_spread' || bettingMode === 'kelly';
}

function syncObservedRiskContract(result: any): void {
  const summary = result?.summary;
  const naive = summary?.naive;
  if (!summary || !naive) return;

  const observed = {
    sd: naive.sd,
    variance: naive.variance,
    sd_per_round: naive.sd_per_round,
    variance_per_round: naive.variance_per_round,
    sd_per_hand: naive.sd_per_hand ?? naive.sd,
    variance_per_hand: naive.variance_per_hand ?? naive.variance,
  };

  summary.observed = observed;
  summary.sdPerHandUnits = observed.sd_per_hand;
  summary.varPerHandUnits = observed.variance_per_hand;

  const countBased = isCountBasedResult(result);
  const basis = countBased ? 'per_round' : 'per_hand';
  const methodology = countBased ? 'observed_round' : 'observed_hand';
  const rounds = Number(result?.round_summary?.rounds || result?.run?.rounds || 0);
  const evPerHand = Number(summary.evPerHandUnits || 0);
  const evPerRound = rounds > 0 ? Number(summary.sumNetUnits || 0) / rounds : 0;
  const variance = countBased ? Number(observed.variance_per_round || 0) : Number(observed.variance_per_hand || 0);
  const sd = countBased ? Number(observed.sd_per_round || 0) : Number(observed.sd_per_hand || 0);
  const ev = countBased ? evPerRound : evPerHand;
  const score = variance > 0 ? 1_000_000 * Math.pow(ev, 2) / variance : null;
  const di = sd > 0 ? 1000 * ev / sd : null;
  const n0 = ev !== 0 ? Math.pow(sd / ev, 2) : null;

  summary.variance_methodology = methodology;
  summary.risk_primary = {
    methodology,
    ev_basis: basis,
    variance_basis: basis,
    sd_basis: basis,
    ev,
    variance,
    sd,
    score,
    di,
    n0,
  };
  summary.score = score;
}

function recalculatePooledVariance(aggregated: any, workerResults: Array<{workerId: number, result: any}>) {
  // Use pooled variance formula to properly combine variance across workers
  // Formula: var_pooled = Σ[(n_i - 1) * var_i + n_i * (mean_i - mean_pooled)²] / (N - 1)

  const totalHands = aggregated.volume.handsTotal;
  const pooledMean = aggregated.summary.evPerHandUnits;

  // Calculate pooled variance for naive
  if (aggregated.summary.naive) {
    let sumVariance = 0;
    for (const worker of workerResults) {
      const workerHands = worker.result.volume.handsTotal;
      const workerMean = worker.result.summary.evPerHandUnits;
      const workerVariance = worker.result.summary.naive?.variance || 0;

      sumVariance += (workerHands - 1) * workerVariance +
                     workerHands * Math.pow(workerMean - pooledMean, 2);
    }
    const pooledVariance = sumVariance / (totalHands - 1);
    aggregated.summary.naive.variance = pooledVariance;
    aggregated.summary.naive.sd = Math.sqrt(pooledVariance);

    const totalRounds = aggregated.round_summary?.rounds || 0;
    const pooledRoundMean = totalRounds > 0 ? aggregated.summary.sumNetUnits / totalRounds : 0;
    if (totalRounds > 1) {
      let sumRoundVariance = 0;
      for (const worker of workerResults) {
        const workerRounds = worker.result.round_summary?.rounds || 0;
        if (workerRounds <= 0) continue;
        const workerRoundMean = workerRounds > 0 ? (worker.result.summary?.sumNetUnits || 0) / workerRounds : 0;
        const workerRoundVariance = worker.result.summary?.naive?.variance_per_round || 0;
        sumRoundVariance += (workerRounds - 1) * workerRoundVariance
                         + workerRounds * Math.pow(workerRoundMean - pooledRoundMean, 2);
      }
      const pooledRoundVariance = sumRoundVariance / (totalRounds - 1);
      aggregated.summary.naive.variance_per_round = pooledRoundVariance;
      aggregated.summary.naive.sd_per_round = Math.sqrt(Math.max(0, pooledRoundVariance));
    }

    // Keep explicit per-hand aliases in sync
    aggregated.summary.naive.variance_per_hand = aggregated.summary.naive.variance;
    aggregated.summary.naive.sd_per_hand = aggregated.summary.naive.sd;
  }

  // Pooled merge for the insurance-inclusive per-hand SD (BJA Ch.10 basis:
  // per hand, insurance included). Uses the accumulator's own means —
  // insurance shifts the per-hand mean, so evPerHandUnits cannot be reused.
  {
    const workersWithIns = workerResults.filter(w => w.result?.summary?.insurance_inclusive);
    if (workersWithIns.length === workerResults.length && workerResults.length > 0) {
      let totalObs = 0;
      let weightedMeanSum = 0;
      for (const worker of workersWithIns) {
        const ins = worker.result.summary.insurance_inclusive;
        totalObs += ins.hands;
        weightedMeanSum += ins.hands * ins.mean_per_hand;
      }
      if (totalObs > 1) {
        const pooledInsMean = weightedMeanSum / totalObs;
        let sumVar = 0;
        for (const worker of workersWithIns) {
          const ins = worker.result.summary.insurance_inclusive;
          sumVar += (ins.hands - 1) * (ins.variance_per_hand || 0)
                  + ins.hands * Math.pow(ins.mean_per_hand - pooledInsMean, 2);
        }
        const pooledInsVar = sumVar / (totalObs - 1);
        aggregated.summary.insurance_inclusive = {
          hands: totalObs,
          mean_per_hand: pooledInsMean,
          variance_per_hand: parseFloat(pooledInsVar.toFixed(6)),
          sd_per_hand: parseFloat(Math.sqrt(Math.max(0, pooledInsVar)).toFixed(6)),
        };
      }
    }
  }

  // Calculate pooled varPerHandUnits (top-level variance field)
  if (aggregated.summary.varPerHandUnits !== undefined) {
    let sumVariance = 0;
    for (const worker of workerResults) {
      const workerHands = worker.result.volume.handsTotal;
      const workerMean = worker.result.summary.evPerHandUnits;
      const workerVariance = worker.result.summary.varPerHandUnits || 0;

      sumVariance += (workerHands - 1) * workerVariance +
                     workerHands * Math.pow(workerMean - pooledMean, 2);
    }
    aggregated.summary.varPerHandUnits = sumVariance / (totalHands - 1);
  }
}

function recalculateMetrics(result: any) {
  const initialBetUnitsTotal = Object.entries(result?.betting?.bet_units_histogram || {})
    .reduce((sum: number, [betUnits, frequency]) => {
      const bet = Number(betUnits);
      const count = Number(frequency);
      if (!Number.isFinite(bet) || !Number.isFinite(count)) {
        return sum;
      }
      return sum + (bet * count);
    }, 0);

  // Recalculate rates
  const rounds = result.round_summary.rounds;
  result.round_summary.winRateRound = result.round_summary.roundWins / rounds;
  result.round_summary.lossRateRound = result.round_summary.roundLosses / rounds;
  result.round_summary.pushRateRound = result.round_summary.roundPushes / rounds;

  const handsTotal = result.hand_summary.handsTotal;
  result.hand_summary.winRateHand = result.hand_summary.handWins / handsTotal;
  result.hand_summary.lossRateHand = result.hand_summary.handLosses / handsTotal;
  result.hand_summary.pushRateHand = result.hand_summary.handPushes / handsTotal;

  // Recalculate avgHandsPerRound
  result.volume.avgHandsPerRound = handsTotal / rounds;

  // Recalculate avgBetUnits
  result.betting.avgBetUnits = result.betting.totalBetUnits / result.betting.totalRoundsPlayed;

  // Recalculate wonging pct_time_at_table if present
  if (result.betting?.wonging) {
    const totalRoundsObserved = result.betting.wonging.total_rounds || 0;
    const roundsPlayed = result.betting.wonging.rounds_played || 0;
    result.betting.wonging.pct_time_at_table = totalRoundsObserved > 0
      ? parseFloat(((roundsPlayed / totalRoundsObserved) * 100).toFixed(2))
      : 0;
  }

  // Recalculate EV
  result.summary.evPerHandUnits = result.summary.sumNetUnits / handsTotal;
  if (result.summary.sumNetUnitsWithInsurance !== undefined) {
    result.summary.evPerHandUnitsWithInsurance = result.summary.sumNetUnitsWithInsurance / handsTotal;
    result.summary.evPerRoundUnitsWithInsurance = rounds > 0
      ? result.summary.sumNetUnitsWithInsurance / rounds
      : 0;
  }
  result.summary.initialBetUnitsTotal = initialBetUnitsTotal;
  result.summary.evPerInitialBetUnits = initialBetUnitsTotal > 0
    ? result.summary.sumNetUnits / initialBetUnitsTotal
    : 0;
  result.summary.evPerInitialBetPct = result.summary.evPerInitialBetUnits * 100;
  syncObservedRiskContract(result);

  // Recalculate round_level rates
  result.round_level.rounds_with_split_rate = result.round_level.rounds_with_split / rounds;
  result.round_level.initial_pair_rate = result.round_level.initial_pairs_total / rounds;

  // Recalculate shoe consumption metrics (if present). Same physical-rounds
  // denominator as the single-worker emission: sit-out wonging and
  // forced-state rejection deal cards without counting as played rounds
  // (Codex P2, 2026-07-31).
  const wongingAgg = result.betting && result.betting.wonging;
  // No-deal rounds under forced state = summed reshuffle exits + summed
  // per-worker cap attempts (the latter appear in forced_state
  // total_rounds but in neither wonging round counter — Codex P2
  // 2026-07-31). Falls back to total-dealt for pre-fix result files,
  // then 0.
  const wongingNoDeal = (wongingAgg && wongingAgg.reshuffle_exits !== undefined)
    ? ((wongingAgg.reshuffle_exits || 0) + (wongingAgg.cap_exit_attempts || 0))
    : (wongingAgg && wongingAgg.rounds_dealt !== undefined)
      ? ((wongingAgg.total_rounds || 0) - wongingAgg.rounds_dealt)
      : 0;
  const physicalRoundsForShoeMetrics = (result.forced_state && result.forced_state.enabled)
    ? ((result.forced_state.total_rounds || 0) - wongingNoDeal)
    : wongingAgg
      // rounds_dealt excludes reshuffle exits (no cards dealt); fall
      // back to total_rounds only for pre-fix result files.
      ? (wongingAgg.rounds_dealt ?? wongingAgg.total_rounds ?? 0)
      : rounds;
  if (result.run.shoes_consumed !== undefined && result.run.shoes_consumed > 0 && physicalRoundsForShoeMetrics > 0) {
    result.run.avg_rounds_per_shoe = parseFloat((physicalRoundsForShoeMetrics / result.run.shoes_consumed).toFixed(2));
  } else if (result.run.shoes_consumed !== undefined) {
    result.run.avg_rounds_per_shoe = 0;
  }

  if (result.forced_state && result.forced_state.enabled) {
    const total = result.forced_state.total_rounds || 0;
    const accepted = result.forced_state.accepted_rounds || 0;
    result.forced_state.acceptance_rate = total > 0
      ? parseFloat((accepted / total).toFixed(6))
      : 0;
  }

  recomputeInsuranceTelemetry(result);
}

/**
 * Recompute the two derived insurance telemetry blocks from the aggregated
 * counters after a multi-worker merge.
 *
 * `debug.insuranceStats` and `debug.insurance_qa` are emitted PER WORKER by the
 * simulator, each derived from that worker's own `counters.insurance_*`. The
 * parallel aggregator sums `counters.insurance_*` (AGGREGATION_RULES) but has no
 * rule for either debug block, so after the merge both blocks retain WORKER 0's
 * values (the aggregate object is seeded from worker 0 — see the deep-copy at
 * the top of the merge loop). That left every field in those two blocks showing
 * ~1/N of the run: a drifting `effective_p`/`insuranceWinRate` and, worse, an
 * absolute `insuranceNetUnits` that was off by roughly the worker count.
 *
 * Fix: derive both blocks here from the already-correct summed counters, using
 * the SAME formulas the simulator uses at emit time (simulator.ts: the
 * `correctedInsuranceNet = 1.5*payout - bet` net, `effective_p =
 * (payout/2)/bet`, etc.). On a single-worker run these formulas reproduce the
 * emitted values exactly, so this is a no-op there and a correction only in the
 * multi-worker case. The `counters.insurance_*` ledger and
 * `summary.insuranceNetUnitsAccrued` were always summed correctly and are not
 * touched.
 */
function recomputeInsuranceTelemetry(result: any) {
  const counters = result?.counters;
  const dbg = result?.debug;
  if (!counters || !dbg) return;

  const bet = counters.insurance_bet_units;
  const payout = counters.insurance_payout_units;
  const wins = counters.insurance_wins;
  const taken = counters.insurance_taken;
  // Only act when the counters carry insurance data; leave the blocks alone
  // (e.g. older result files) if the fields are absent.
  if (bet === undefined || payout === undefined || wins === undefined || taken === undefined) {
    return;
  }

  // Same corrected net the simulator writes to counters.insurance_net_units.
  const correctedInsuranceNet = 1.5 * payout - bet;
  const effectiveP = bet > 0 ? (payout / 2) / bet : 0;

  if (dbg.insuranceStats) {
    dbg.insuranceStats.insuranceNetUnits = correctedInsuranceNet;
    dbg.insuranceStats.insuranceWinRate = taken > 0 ? wins / taken : 0;
    dbg.insuranceStats.grossPayoutRate = bet > 0 ? payout / bet : 0;
    dbg.insuranceStats.insuranceBetCount = taken;
    dbg.insuranceStats.insuranceWinCount = wins;
  }

  if (dbg.insurance_qa) {
    dbg.insurance_qa.bet_units = bet;
    dbg.insurance_qa.wins = wins;
    dbg.insurance_qa.payout_units = payout;
    dbg.insurance_qa.stake_on_wins = payout / 2;
    dbg.insurance_qa.net_units = correctedInsuranceNet;
    dbg.insurance_qa.effective_p = effectiveP;
    dbg.insurance_qa.expected_ev_per_unit_at_p = bet > 0 ? 3 * effectiveP - 1 : 0;
  }
}
