/**
 * Batch Session Host — amortized per-session process cost
 * ========================================================
 *
 * Runs K single-session simulations in ONE node process, each session in
 * a fresh worker_threads Worker. A fresh Worker owns a fresh module
 * registry, so every session gets fully re-initialized simulator module
 * state (the engine keeps its state in module-scope variables by design)
 * — the same isolation contract as today's process-per-session runners,
 * without the per-session node spawn, Python subprocess round trip, and
 * engine re-load costs.
 *
 * Design, measurements, gates, risks: docs/design/batch_session_host_SPEC.md
 *
 * Usage:
 *   node dist/batch_host.js \
 *     --manifest <path> --rounds <n> \
 *     --seeds 1,2,3 | --seeds-file <path (one seed per line)> \
 *     --out-dir <dir> [--bankroll <units>] [--report <path>] \
 *     [--extra-args "--flag value ..."] [--inject-fail-seed <seed>]
 *
 * Per seed, the worker runs dist/simulator.js with argv equivalent to:
 *   --manifest M --rounds R --seed S --out <out-dir>/session_<S>.json
 *   --no-manifest-linkage [--bankroll B] [extra args]
 * and writes its result file exactly as a per-process invocation would.
 * Sessions run SEQUENTIALLY inside the host: parallelism stays at the
 * orchestration layer (N host processes), keeping the concurrency model
 * identical to the per-process runners.
 *
 * Failure granularity is per seed: a nonzero worker exit (including the
 * engine's process.exit(1) error paths, which in a Worker terminate only
 * that worker thread) is recorded with a stderr tail and the batch
 * continues — matching the runners' one-crashed-session-doesn't-kill-
 * the-cell semantics.
 *
 * The batch report (JSON) is written to --report (default
 * <out-dir>/batch_report.json), NOT stdout, so worker [INFO] chatter
 * can't corrupt it. Host exit code: 0 = all sessions ok, 2 = some
 * failed (see report), 1 = host-level error.
 *
 * --inject-fail-seed is a TEST-ONLY flag for the failure-granularity
 * validation gate: the named seed is launched with a nonexistent
 * manifest path so its worker exits nonzero deterministically.
 */

import { Worker } from 'worker_threads';
import * as fs from 'fs';
import * as path from 'path';

function arg(flag: string, fallback?: string): string | undefined {
  const ix = process.argv.indexOf(flag);
  return ix >= 0 ? process.argv[ix + 1] : fallback;
}

function fatal(msg: string): never {
  console.error(`[batch_host FATAL] ${msg}`);
  process.exit(1);
}

const manifestPath = arg('--manifest') ?? fatal('--manifest is required');
const roundsStr = arg('--rounds') ?? fatal('--rounds is required');
const outDir = arg('--out-dir') ?? fatal('--out-dir is required');
const bankroll = arg('--bankroll');
const extraArgs = (arg('--extra-args') ?? '').split(/\s+/).filter(Boolean);
const injectFailSeed = arg('--inject-fail-seed');
const reportPath = arg('--report') ?? path.join(outDir, 'batch_report.json');
const memLogEvery = parseInt(arg('--mem-log-every', '0')!, 10);

// --mode worker (default): one fresh worker_threads Worker per session —
//   strongest isolation (fresh module registry AND fresh V8 isolate), but
//   isolate creation costs ~120ms+ per session on WSL2 (measured
//   2026-07-17, the SPEC's D2 decision point).
// --mode reload: re-require simulator.js in-process per session after
//   purging the require cache — fresh module state (the engine keeps all
//   state at module scope) without isolate creation; ~3-6x faster on WSL.
//   Trade-offs vs worker mode: (a) a fatal error path in the engine calls
//   process.exit(1), which kills the WHOLE host (callers must treat a
//   dead host as "retry this chunk per-session"); (b) isolation relies on
//   the module-scope-only state audit (no globalThis/timers/signals in
//   the engine — verified) rather than V8-level separation. Identity is
//   gated per mode by validate_batch_host.py.
const mode = arg('--mode', 'worker');
if (mode !== 'worker' && mode !== 'reload') {
  fatal(`--mode must be 'worker' or 'reload', got '${mode}'`);
}

const seedsArg = arg('--seeds');
const seedsFile = arg('--seeds-file');
if (!seedsArg && !seedsFile) fatal('--seeds or --seeds-file is required');
if (seedsArg && seedsFile) fatal('pass --seeds or --seeds-file, not both');

const seeds: string[] = (seedsArg
  ? seedsArg.split(',')
  : fs.readFileSync(seedsFile!, 'utf8').split(/\r?\n/)
).map(s => s.trim()).filter(Boolean);
if (seeds.length === 0) fatal('empty seed list');
for (const s of seeds) {
  if (!/^\d+$/.test(s)) fatal(`seed '${s}' is not a non-negative integer`);
}

if (!fs.existsSync(manifestPath)) fatal(`manifest not found: ${manifestPath}`);
fs.mkdirSync(outDir, { recursive: true });

const simulatorPath = path.join(__dirname, 'simulator.js');
if (!fs.existsSync(simulatorPath)) fatal(`simulator.js not found at ${simulatorPath}`);

type FailedSeed = { seed: string; exitCode: number; stderrTail: string };

function runOneSession(seed: string): Promise<{ code: number; stderrTail: string }> {
  const argv = buildArgv(seed);
  return new Promise((resolve) => {
    const worker = new Worker(simulatorPath, {
      workerData: { argv },
      // The seed is NOT an argv flag at the simulator.js layer: index.js
      // delivers it to its child processes via the PRNG_SEED_OVERRIDE
      // environment variable (index.ts, child-spawn env). Worker threads
      // accept a per-worker env, giving each session its own seed the
      // same way. (Found by the gate-1 three-path sweep, 2026-07-17.)
      env: { ...process.env as Record<string, string>, PRNG_SEED_OVERRIDE: seed },
      stdout: true,   // capture; keeps host stdout clean of sim [INFO] chatter
      stderr: true,
    });
    let stderrBuf = '';
    worker.stdout.resume(); // drain, discard
    worker.stderr.on('data', (d: Buffer) => {
      stderrBuf = (stderrBuf + d.toString()).slice(-2000);
    });
    worker.on('error', (err) => {
      stderrBuf = (stderrBuf + `\n[worker error] ${err.message}`).slice(-2000);
    });
    worker.on('exit', (code) => {
      resolve({ code, stderrTail: stderrBuf.slice(-800) });
    });
  });
}

function buildArgv(seed: string): string[] {
  const useManifest = (injectFailSeed && seed === injectFailSeed)
    ? manifestPath + '.does-not-exist'
    : manifestPath;
  return [
    process.execPath, simulatorPath,
    '--manifest', useManifest,
    '--rounds', roundsStr,
    '--out', path.join(outDir, `session_${seed}.json`),
    '--no-manifest-linkage',
    ...(bankroll ? ['--bankroll', bankroll] : []),
    ...extraArgs,
  ];
}

async function runOneSessionReload(seed: string): Promise<{ code: number; stderrTail: string }> {
  const savedArgv = process.argv;
  const savedLog = console.log;
  try {
    process.argv = buildArgv(seed);
    process.env.PRNG_SEED_OVERRIDE = seed;
    process.env.BJW_BATCH_RELOAD = '1';  // lets the engine's CLI block run under require()
    // The engine prints its full result JSON to stdout unconditionally
    // (index.js's child-parse contract). In-process that would spew
    // hundreds of KB per session into the host's stdout — suppress
    // console.log for the session; the result is read from the --out
    // file, and engine warnings/errors go to console.error untouched.
    console.log = () => { /* suppressed during reload session */ };
    // Purge every dist module so the engine (and its dependency subtree,
    // e.g. betting_vm.js) re-initializes all module-scope state from
    // scratch — the reload-mode equivalent of a fresh process.
    for (const key of Object.keys(require.cache)) {
      if (key.startsWith(__dirname)) delete require.cache[key];
    }
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require(simulatorPath);
    if (!mod || typeof mod.done?.then !== 'function') {
      return { code: 1, stderrTail: '[batch_host] simulator.js did not export a done promise — build predates reload mode' };
    }
    await mod.done;
    return { code: 0, stderrTail: '' };
  } catch (err: unknown) {
    return { code: 1, stderrTail: `[reload session error] ${(err as Error)?.message ?? String(err)}`.slice(-800) };
  } finally {
    console.log = savedLog;
    process.argv = savedArgv;
    delete process.env.PRNG_SEED_OVERRIDE;
    delete process.env.BJW_BATCH_RELOAD;
  }
}

(async () => {
  const t0 = Date.now();
  const ok: string[] = [];
  const failed: FailedSeed[] = [];
  let rssPeak = 0;
  // Quantitative memory trail for the soak gate: when --mem-log-every is
  // set, RSS is recorded into the report every N sessions (not just
  // logged to stderr) so validate_batch_host.py can ENFORCE the per-mode
  // memory criteria instead of eyeballing them.
  const rssSamples: { session: number; rss_mb: number }[] = [];

  for (let i = 0; i < seeds.length; i++) {
    const seed = seeds[i];
    const { code, stderrTail } = mode === 'reload'
      ? await runOneSessionReload(seed)
      : await runOneSession(seed);
    const outFile = path.join(outDir, `session_${seed}.json`);
    if (code === 0 && fs.existsSync(outFile)) {
      ok.push(seed);
    } else {
      failed.push({
        seed,
        exitCode: code,
        stderrTail: code === 0
          ? `[batch_host] exit 0 but result file missing: ${outFile}`
          : stderrTail,
      });
    }
    const rss = process.memoryUsage().rss;
    if (rss > rssPeak) rssPeak = rss;
    if (memLogEvery > 0 && (i + 1) % memLogEvery === 0) {
      rssSamples.push({ session: i + 1,
                        rss_mb: Math.round(rss / 1048576) });
      console.error(`[batch_host mem] session ${i + 1}/${seeds.length} `
        + `rss=${(rss / 1048576).toFixed(1)}MB`);
    }
  }

  const report = {
    n: seeds.length,
    ok_count: ok.length,
    failed_count: failed.length,
    elapsed_ms: Date.now() - t0,
    rss_peak_mb: Math.round(rssPeak / 1048576),
    ...(rssSamples.length > 0 ? { rss_samples: rssSamples } : {}),
    ok,
    failed,
  };
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf-8');
  console.error(`[batch_host] ${ok.length}/${seeds.length} ok, `
    + `${failed.length} failed, ${report.elapsed_ms}ms `
    + `(${(report.elapsed_ms / seeds.length).toFixed(1)}ms/session), `
    + `report: ${reportPath}`);
  process.exit(failed.length > 0 ? 2 : 0);
})().catch((err: unknown) => {
  console.error('[batch_host FATAL] host crashed:', err);
  process.exit(1);
});
