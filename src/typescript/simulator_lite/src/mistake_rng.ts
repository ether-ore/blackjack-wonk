/**
 * Mistake-RNG: deterministic, per-decision random source for Phase 3 mistake
 * perturbation on non-primary co-seat decisions.
 *
 * Contract is defined in docs/design/mistake_rng_determinism_spec.md.
 *
 * Summary:
 *   - The shoe PRNG and the mistake RNG are physically separate streams.
 *     A mistake roll never advances the shoe PRNG; a card draw never
 *     advances the mistake RNG.
 *   - For each eligible decision, we serialize a fixed-layout keying tuple
 *     and hash it with BLAKE3. The first 8 bytes (big-endian) are taken as
 *     a u64 seed for a fresh xoshiro256ss instance, which produces a single
 *     uniform [0, 1) draw — the "did this player make a mistake?" roll.
 *   - The xoshiro256ss(seed) constructor in prng.ts already runs four
 *     SplitMix64 steps to expand the seed into the 256-bit state (the
 *     official Blackman & Vigna seeding pattern), so no warm-up discards
 *     are needed before the first output.
 *
 * Cross-seat / cross-model / cross-seed isolation comes from the keying
 * tuple, not from RNG ordering — see invariants I1..I7 in the spec.
 */

import { blake3 as blake3Noble } from '@noble/hashes/blake3';
import { createBLAKE3 } from 'hash-wasm';
import { xoshiro256ss, xoshiro256ssFirstFloat } from './prng';

// Optimization-1: hash-wasm BLAKE3 (~3.4× faster than @noble/hashes pure JS
// on the MacBook; verified byte-identical to @noble/hashes output). The
// hasher is created async (WASM module compile) on first hashBlake3 call;
// during the brief init window subsequent callers fall back to the pure-JS
// @noble/hashes implementation, which produces identical output.
//
// Callers may also pre-warm explicitly by awaiting initMistakeRng() before
// the hot loop begins; this is recommended in any path that has an
// available async init point.
let hashWasmHasher: any = null;
let hashWasmInitInflight: Promise<void> | null = null;
let hashWasmInitFailed = false;

function startHashWasmInit(): void {
  if (hashWasmHasher || hashWasmInitInflight || hashWasmInitFailed) return;
  hashWasmInitInflight = createBLAKE3()
    .then((h: any) => {
      hashWasmHasher = h;
      hashWasmInitInflight = null;
    })
    .catch((_err: any) => {
      hashWasmInitFailed = true;
      hashWasmInitInflight = null;
    });
}

/**
 * Optional pre-warm. Returns the in-flight promise so callers can `await`
 * before entering the hot loop and avoid the noble-fallback window.
 */
export function initMistakeRng(): Promise<void> {
  startHashWasmInit();
  return hashWasmInitInflight ?? Promise.resolve();
}

function hashBlake3(input: Uint8Array): Uint8Array {
  if (hashWasmHasher) {
    hashWasmHasher.init();
    hashWasmHasher.update(input);
    return hashWasmHasher.digest('binary');
  }
  // Lazy-kick the WASM init on first call; subsequent calls during the
  // ~20-50ms compile window fall back to noble (which is byte-identical).
  startHashWasmInit();
  return blake3Noble(input);
}

/**
 * Action class taxonomy for v1 mistake models. Must stay in sync with the
 * required keys in src/python/configurator/schemas/mistake_model.v1.json.
 */
export type MistakeActionClass =
  | 'hard_hit_stand'
  | 'soft_hit_stand'
  | 'hard_double'
  | 'soft_double'
  | 'pair_split'
  | 'surrender'
  | 'insurance';

export const MISTAKE_ACTION_CLASSES: readonly MistakeActionClass[] = [
  'hard_hit_stand',
  'soft_hit_stand',
  'hard_double',
  'soft_double',
  'pair_split',
  'surrender',
  'insurance',
] as const;

/** Resolved mistake-model instance as embedded in the manifest. */
export interface MistakeModel {
  version: 'v1';
  key: string;
  name?: string;
  mode: 'error_rates_by_class';
  error_rates: Record<MistakeActionClass, number>;
  fallback_policy?: string;
  description?: string;
}

/**
 * Keying tuple inputs. All fields are required — the spec commits to every
 * one, including shoe_prng_variant (for futureproofing).
 *
 * NOTE on manifest_seed: stored as a bigint at the type level so callers
 * can supply 64-bit seeds, but in practice every BJW caller uses a Number
 * (seeds come from manifest.environment.random_source.seed which is a
 * regular int) and we serialize via two 32-bit halves to avoid BigInt
 * arithmetic in the hot path. Seeds outside Number.MAX_SAFE_INTEGER
 * would require restoring the bigint serialization path — flagged as a
 * future concern, not a v1 issue.
 */
export interface MistakeKeyingTuple {
  manifest_seed: bigint;
  shoe_prng_variant: string;
  binary_deck_partition: number;
  round_index: number;
  seat_number: number;
  hand_index_within_seat: number;
  decision_index_in_hand: number;
  mistake_model_key: string;
}

/**
 * Provenance for the result file. Always 'blake3' for v1 — recorded so
 * downstream consumers can detect future hash-function changes.
 */
export const MISTAKE_RNG_HASH = 'blake3' as const;

const TEXT_ENCODER = new TextEncoder();

function writeU8(buf: number[], value: number): void {
  buf.push(value & 0xff);
}

function writeU32BE(buf: number[], value: number): void {
  buf.push((value >>> 24) & 0xff);
  buf.push((value >>> 16) & 0xff);
  buf.push((value >>> 8) & 0xff);
  buf.push(value & 0xff);
}

function writeU64BE(buf: number[], value: bigint): void {
  // Force unsigned 64-bit and write big-endian.
  const v = BigInt.asUintN(64, value);
  for (let i = 7; i >= 0; i--) {
    buf.push(Number((v >> BigInt(i * 8)) & 0xffn));
  }
}

/**
 * Optimization-2: write a u64 BE using two 32-bit halves and integer math
 * only — no BigInt allocations in the hot path. Caller is responsible for
 * ensuring `value` fits in Number.MAX_SAFE_INTEGER (seeds and round
 * indices both do; we don't go above 2^53 in any realistic BJW manifest).
 */
function writeU64BE_safeNumber(buf: number[], value: number): void {
  // Split into high 32 and low 32 bits without BigInt.
  // Math.floor(value / 2^32) gets the upper 32 bits (only correct for
  // non-negative integers up to 2^53, which our seeds always are).
  const hi = Math.floor(value / 0x100000000);
  const lo = value - hi * 0x100000000; // exact for integer inputs
  buf.push((hi >>> 24) & 0xff);
  buf.push((hi >>> 16) & 0xff);
  buf.push((hi >>> 8) & 0xff);
  buf.push(hi & 0xff);
  buf.push((lo >>> 24) & 0xff);
  buf.push((lo >>> 16) & 0xff);
  buf.push((lo >>> 8) & 0xff);
  buf.push(lo & 0xff);
}

function writeLengthPrefixedString(buf: number[], s: string): void {
  const bytes = TEXT_ENCODER.encode(s);
  if (bytes.length > 0xff) {
    throw new Error(`mistake_rng: length-prefixed string exceeds 255 bytes (got ${bytes.length}): ${s}`);
  }
  writeU8(buf, bytes.length);
  for (let i = 0; i < bytes.length; i++) buf.push(bytes[i]);
}

/**
 * Serialize the keying tuple to the byte layout from spec §2:
 *   u64_be(manifest_seed),
 *   u8(len) utf8(shoe_prng_variant),
 *   u32_be(binary_deck_partition),
 *   u64_be(round_index),
 *   u8(seat_number),
 *   u8(hand_index_within_seat),
 *   u8(decision_index_in_hand),
 *   u8(len) utf8(mistake_model_key)
 *
 * Exposed for testing — production callers should use draw().
 */
export function serializeKeyingTuple(tuple: MistakeKeyingTuple): Uint8Array {
  const buf: number[] = [];
  // Optimization-2: cast bigint manifest_seed to Number once (assumes seed
  // fits in 53 bits, which all BJW manifest seeds do) and serialize with
  // pure integer math. Falls back to the BigInt path for seeds that don't
  // fit safely — preserves correctness for hypothetical 64-bit seeds.
  const seedNum = Number(tuple.manifest_seed);
  if (Number.isSafeInteger(seedNum)) {
    writeU64BE_safeNumber(buf, seedNum);
  } else {
    writeU64BE(buf, tuple.manifest_seed);
  }
  writeLengthPrefixedString(buf, tuple.shoe_prng_variant);
  writeU32BE(buf, tuple.binary_deck_partition >>> 0);
  writeU64BE_safeNumber(buf, tuple.round_index);
  writeU8(buf, tuple.seat_number);
  writeU8(buf, tuple.hand_index_within_seat);
  writeU8(buf, tuple.decision_index_in_hand);
  writeLengthPrefixedString(buf, tuple.mistake_model_key);
  return new Uint8Array(buf);
}

// Optimization-3: reusable serialization buffer for the production hot
// path. Per-decision callers write into this buffer in-place and pass a
// subarray view to BLAKE3 — eliminates the per-call number[] + Uint8Array
// allocation pair. Sized to the spec's max keying-tuple length (8 + 1+255
// + 4 + 8 + 3 + 1+255 = 535 bytes). Module-scoped because the simulator
// is single-threaded within a process.
const HOT_BUF = new Uint8Array(535);

function writeBytesIntoHotBuf(offset: number, valueBytes: Uint8Array): number {
  HOT_BUF.set(valueBytes, offset);
  return offset + valueBytes.length;
}

function writeU8Hot(offset: number, value: number): number {
  HOT_BUF[offset] = value & 0xff;
  return offset + 1;
}

function writeU32BEHot(offset: number, value: number): number {
  HOT_BUF[offset] = (value >>> 24) & 0xff;
  HOT_BUF[offset + 1] = (value >>> 16) & 0xff;
  HOT_BUF[offset + 2] = (value >>> 8) & 0xff;
  HOT_BUF[offset + 3] = value & 0xff;
  return offset + 4;
}

function writeU64BENumberHot(offset: number, value: number): number {
  const hi = Math.floor(value / 0x100000000);
  const lo = value - hi * 0x100000000;
  HOT_BUF[offset] = (hi >>> 24) & 0xff;
  HOT_BUF[offset + 1] = (hi >>> 16) & 0xff;
  HOT_BUF[offset + 2] = (hi >>> 8) & 0xff;
  HOT_BUF[offset + 3] = hi & 0xff;
  HOT_BUF[offset + 4] = (lo >>> 24) & 0xff;
  HOT_BUF[offset + 5] = (lo >>> 16) & 0xff;
  HOT_BUF[offset + 6] = (lo >>> 8) & 0xff;
  HOT_BUF[offset + 7] = lo & 0xff;
  return offset + 8;
}

function writeLengthPrefixedStringHot(offset: number, s: string): number {
  const bytes = TEXT_ENCODER.encode(s);
  if (bytes.length > 0xff) {
    throw new Error(`mistake_rng: length-prefixed string exceeds 255 bytes (got ${bytes.length}): ${s}`);
  }
  HOT_BUF[offset] = bytes.length;
  return writeBytesIntoHotBuf(offset + 1, bytes);
}

// ---------- Optimization-4: per-seat pre-encoded prefix ----------
// 5 of the 8 keying-tuple fields are constant per (seat, mistake_model_key)
// pair: manifest_seed, shoe_prng_variant, binary_deck_partition,
// seat_number, mistake_model_key. Only round_index, hand_index_within_seat,
// and decision_index_in_hand vary per decision.
//
// We encode the full byte layout once per seat-context at startup, then
// per decision overwrite only the 10 varying bytes. The full buffer
// (still 54-ish bytes total) is hashed each time — BLAKE3 needs the full
// bytes — but the JS-side serialization work drops from ~12 field writes
// to 3.
//
// Determinism is preserved: the byte layout is identical to what
// serializeKeyingTuple would produce, just constructed once and reused.

export interface SeatMistakeContext {
  /** The pre-encoded buffer, ready for per-decision varying-field overwrites. */
  buf: Uint8Array;
  /** Total length of valid bytes in buf. */
  length: number;
  /** Offset of round_index (8 bytes BE). */
  roundIndexOffset: number;
  /** Offset of hand_index_within_seat (1 byte). */
  handIndexOffset: number;
  /** Offset of decision_index_in_hand (1 byte). */
  decisionIndexOffset: number;
}

/**
 * Build a per-seat reusable context: pre-encode the static fields once,
 * record the offsets where per-decision fields will be written. Call
 * once per (seat, mistake_model_key) at simulator startup.
 */
export function buildSeatMistakeContext(
  manifestSeed: bigint,
  shoePrngVariant: string,
  binaryDeckPartition: number,
  seatNumber: number,
  mistakeModelKey: string,
): SeatMistakeContext {
  // Compute total length first to size the buffer exactly.
  const variantBytes = TEXT_ENCODER.encode(shoePrngVariant);
  const modelKeyBytes = TEXT_ENCODER.encode(mistakeModelKey);
  if (variantBytes.length > 0xff) {
    throw new Error(`mistake_rng: shoe_prng_variant exceeds 255 bytes: ${shoePrngVariant}`);
  }
  if (modelKeyBytes.length > 0xff) {
    throw new Error(`mistake_rng: mistake_model_key exceeds 255 bytes: ${mistakeModelKey}`);
  }
  const totalLen = 8 + 1 + variantBytes.length + 4 + 8 + 1 + 1 + 1 + 1 + modelKeyBytes.length;
  const buf = new Uint8Array(totalLen);
  let off = 0;

  // manifest_seed (u64 BE)
  const seedNum = Number(manifestSeed);
  if (Number.isSafeInteger(seedNum)) {
    const hi = Math.floor(seedNum / 0x100000000);
    const lo = seedNum - hi * 0x100000000;
    buf[off++] = (hi >>> 24) & 0xff;
    buf[off++] = (hi >>> 16) & 0xff;
    buf[off++] = (hi >>> 8) & 0xff;
    buf[off++] = hi & 0xff;
    buf[off++] = (lo >>> 24) & 0xff;
    buf[off++] = (lo >>> 16) & 0xff;
    buf[off++] = (lo >>> 8) & 0xff;
    buf[off++] = lo & 0xff;
  } else {
    // BigInt fallback for very large seeds
    const v = BigInt.asUintN(64, manifestSeed);
    for (let i = 7; i >= 0; i--) {
      buf[off++] = Number((v >> BigInt(i * 8)) & 0xffn);
    }
  }

  // length-prefixed shoe_prng_variant
  buf[off++] = variantBytes.length;
  buf.set(variantBytes, off);
  off += variantBytes.length;

  // binary_deck_partition (u32 BE)
  buf[off++] = (binaryDeckPartition >>> 24) & 0xff;
  buf[off++] = (binaryDeckPartition >>> 16) & 0xff;
  buf[off++] = (binaryDeckPartition >>> 8) & 0xff;
  buf[off++] = binaryDeckPartition & 0xff;

  // round_index placeholder (u64 BE) — will be overwritten per decision
  const roundIndexOffset = off;
  off += 8;

  // seat_number (u8)
  buf[off++] = seatNumber & 0xff;

  // hand_index_within_seat placeholder (u8)
  const handIndexOffset = off;
  off += 1;

  // decision_index_in_hand placeholder (u8)
  const decisionIndexOffset = off;
  off += 1;

  // length-prefixed mistake_model_key
  buf[off++] = modelKeyBytes.length;
  buf.set(modelKeyBytes, off);
  off += modelKeyBytes.length;

  if (off !== totalLen) {
    throw new Error(`mistake_rng: prefix encoding produced ${off} bytes, expected ${totalLen}`);
  }
  return {
    buf,
    length: totalLen,
    roundIndexOffset,
    handIndexOffset,
    decisionIndexOffset,
  };
}

/**
 * Per-decision draw using a pre-encoded seat context. Overwrites only the
 * 10 varying bytes (round_index u64 BE + hand_index_within_seat u8 +
 * decision_index_in_hand u8) and hashes. Output is bit-identical to
 * drawMistakeUniform with the equivalent full keying tuple.
 */
export function drawMistakeUniformFast(
  ctx: SeatMistakeContext,
  roundIndex: number,
  handIndex: number,
  decisionIndex: number,
): number {
  const buf = ctx.buf;
  // Overwrite round_index (u64 BE).
  const ro = ctx.roundIndexOffset;
  const hi = Math.floor(roundIndex / 0x100000000);
  const lo = roundIndex - hi * 0x100000000;
  buf[ro] = (hi >>> 24) & 0xff;
  buf[ro + 1] = (hi >>> 16) & 0xff;
  buf[ro + 2] = (hi >>> 8) & 0xff;
  buf[ro + 3] = hi & 0xff;
  buf[ro + 4] = (lo >>> 24) & 0xff;
  buf[ro + 5] = (lo >>> 16) & 0xff;
  buf[ro + 6] = (lo >>> 8) & 0xff;
  buf[ro + 7] = lo & 0xff;
  // Overwrite single-byte fields.
  buf[ctx.handIndexOffset] = handIndex & 0xff;
  buf[ctx.decisionIndexOffset] = decisionIndex & 0xff;

  const digest = hashBlake3(buf);
  // Pack first 8 bytes BE into hi32 + lo32.
  const seedHi = ((digest[0] << 24) | (digest[1] << 16) | (digest[2] << 8) | digest[3]) >>> 0;
  const seedLo = ((digest[4] << 24) | (digest[5] << 16) | (digest[6] << 8) | digest[7]) >>> 0;
  const seed = (BigInt(seedHi) << 32n) | BigInt(seedLo);
  return xoshiro256ssFirstFloat(seed);
}

/**
 * Hot-path version of serializeKeyingTuple — writes into a module-scoped
 * reusable buffer and returns a subarray view (no allocation if the
 * subarray returns a view; V8 typically does for Uint8Array.subarray).
 * Output is byte-identical to serializeKeyingTuple.
 */
function serializeKeyingTupleHot(tuple: MistakeKeyingTuple): Uint8Array {
  let off = 0;
  const seedNum = Number(tuple.manifest_seed);
  if (Number.isSafeInteger(seedNum)) {
    off = writeU64BENumberHot(off, seedNum);
  } else {
    // Slow-path fallback for unsafe-integer seeds: build via the public
    // serializer and copy in. Caller is paying the BigInt cost knowingly.
    const bytes = serializeKeyingTuple(tuple);
    HOT_BUF.set(bytes, 0);
    return HOT_BUF.subarray(0, bytes.length);
  }
  off = writeLengthPrefixedStringHot(off, tuple.shoe_prng_variant);
  off = writeU32BEHot(off, tuple.binary_deck_partition >>> 0);
  off = writeU64BENumberHot(off, tuple.round_index);
  off = writeU8Hot(off, tuple.seat_number);
  off = writeU8Hot(off, tuple.hand_index_within_seat);
  off = writeU8Hot(off, tuple.decision_index_in_hand);
  off = writeLengthPrefixedStringHot(off, tuple.mistake_model_key);
  return HOT_BUF.subarray(0, off);
}

/**
 * Compute the per-decision u64 seed: first 8 bytes (big-endian) of the
 * BLAKE3 hash of the serialized keying tuple. Exposed for testing.
 *
 * Optimization-2: assemble the seed from two 32-bit halves built with
 * integer math, then a single BigInt construction at the end (replaces
 * 8 BigInt shifts + 8 BigInt(byte) conversions + 8 BigInt OR ops). The
 * downstream xoshiro256ss(seed) constructor still wants a bigint, so we
 * can't avoid one BigInt allocation per decision — but we can avoid 23
 * of them.
 */
export function deriveDecisionSeed(tuple: MistakeKeyingTuple): bigint {
  // Optimization-3: use the hot-path serializer that writes into a
  // reusable Uint8Array (no per-call allocation). serializeKeyingTuple
  // (the public, allocating version) is preserved for tests.
  const serialized = serializeKeyingTupleHot(tuple);
  const digest = hashBlake3(serialized);
  // Pack first 8 bytes BE into hi32 + lo32 with pure integer math.
  const hi = ((digest[0] << 24) | (digest[1] << 16) | (digest[2] << 8) | digest[3]) >>> 0;
  const lo = ((digest[4] << 24) | (digest[5] << 16) | (digest[6] << 8) | digest[7]) >>> 0;
  // Combine into a single u64 BigInt. Multiplying hi by 2^32 stays in
  // safe-integer range only up to 2^53, so for full-precision combination
  // we use BigInt math just for the final assembly.
  return (BigInt(hi) << 32n) | BigInt(lo);
}

/**
 * Draw the single uniform [0, 1) "mistake" roll for one decision. Returns
 * the draw in [0, 1) — caller compares against the configured class rate
 * to determine whether the mistake fires.
 *
 * This is the only externally-used draw function. It is a pure function of
 * its input tuple; identical tuples ALWAYS produce identical draws across
 * runs, workers, hosts, and (by construction) seat-policy/mistake-model
 * permutations on other seats.
 */
export function drawMistakeUniform(tuple: MistakeKeyingTuple): number {
  // Optimization-3: skip the xoshiro256ss closure construction. We need
  // exactly one uniform draw per decision, so compute the first output
  // directly via xoshiro256ssFirstFloat (which inlines the SplitMix64
  // expansion + first xoshiro step + word64ToUnitFloat). Saves a closure
  // allocation, four Word64 [lo,hi] arrays, and the captured-state machinery
  // per call. Output is bit-identical to the previous path.
  const seed = deriveDecisionSeed(tuple);
  return xoshiro256ssFirstFloat(seed);
}

/**
 * Test-only convenience: did the mistake fire for this (tuple, rate) pair?
 * Production code rolls drawMistakeUniform once per decision and compares
 * against the rate appropriate for the decision's action class.
 */
export function mistakeFires(tuple: MistakeKeyingTuple, rate: number): boolean {
  if (rate <= 0) return false;
  if (rate >= 1) return true;
  return drawMistakeUniform(tuple) < rate;
}
