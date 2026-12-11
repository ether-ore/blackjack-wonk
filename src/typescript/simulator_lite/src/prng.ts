export type ShufflePrngVariant = 'mulberry32' | 'xoshiro256ss';
export type PrngStateSnapshot = number | readonly number[];
export type SerializedPrngState = number | string;

export type ShufflePrng = (() => number) & {
  __state: () => PrngStateSnapshot;
  __calls: () => number;
  __variant: () => ShufflePrngVariant;
};

const UINT32_MOD = 0x100000000;
const TWO_POW_53 = 9007199254740992;
const MASK64 = (1n << 64n) - 1n;
const SPLITMIX64_GAMMA = 0x9e3779b97f4a7c15n;
const SPLITMIX64_MULT1 = 0xbf58476d1ce4e5b9n;
const SPLITMIX64_MULT2 = 0x94d049bb133111ebn;

// xoshiro256** source and seeding reference:
//   - Blackman & Vigna, "Scrambled Linear Pseudorandom Number Generators",
//     ACM TOMS 47(4), 2021, doi:10.1145/3460772
//   - Official public-domain sources:
//       https://prng.di.unimi.it/xoshiro256starstar.c
//       https://prng.di.unimi.it/splitmix64.c
//
// The runtime path below keeps the authors' state transition exactly, but stores each
// 64-bit word as two uint32 lanes so the simulator can avoid BigInt in the hot shuffle loop.
// We still use the official SplitMix64 arithmetic once per seed to initialize the 256-bit state.

type Word64 = [number, number]; // [lo32, hi32]

function toUint64Seed(seed: number | bigint): bigint {
  if (typeof seed === 'bigint') return BigInt.asUintN(64, seed);
  if (!Number.isFinite(seed)) return 0n;
  return BigInt.asUintN(64, BigInt(Math.trunc(seed)));
}

function splitmix64Step(state: bigint): [bigint, bigint] {
  let x = (state + SPLITMIX64_GAMMA) & MASK64;
  let z = x;
  z = ((z ^ (z >> 30n)) * SPLITMIX64_MULT1) & MASK64;
  z = ((z ^ (z >> 27n)) * SPLITMIX64_MULT2) & MASK64;
  z = (z ^ (z >> 31n)) & MASK64;
  return [x, z];
}

function bigintToWord64(value: bigint): Word64 {
  return [
    Number(value & 0xffffffffn) >>> 0,
    Number((value >> 32n) & 0xffffffffn) >>> 0,
  ];
}

function word64ToHex(word: Word64): string {
  return `0x${(word[1] >>> 0).toString(16).padStart(8, '0')}${(word[0] >>> 0).toString(16).padStart(8, '0')}`;
}

function add64(a: Word64, b: Word64): Word64 {
  const loSum = (a[0] >>> 0) + (b[0] >>> 0);
  const lo = loSum >>> 0;
  const carry = loSum >= UINT32_MOD ? 1 : 0;
  const hi = ((a[1] >>> 0) + (b[1] >>> 0) + carry) >>> 0;
  return [lo, hi];
}

function xor64(a: Word64, b: Word64): Word64 {
  return [(a[0] ^ b[0]) >>> 0, (a[1] ^ b[1]) >>> 0];
}

function shl64(word: Word64, shift: number): Word64 {
  const k = shift & 63;
  if (k === 0) return [word[0] >>> 0, word[1] >>> 0];
  if (k < 32) {
    const lo = (word[0] << k) >>> 0;
    const hi = ((word[1] << k) | (word[0] >>> (32 - k))) >>> 0;
    return [lo, hi];
  }
  if (k === 32) return [0, word[0] >>> 0];
  return [0, (word[0] << (k - 32)) >>> 0];
}

function shr64(word: Word64, shift: number): Word64 {
  const k = shift & 63;
  if (k === 0) return [word[0] >>> 0, word[1] >>> 0];
  if (k < 32) {
    const lo = ((word[0] >>> k) | (word[1] << (32 - k))) >>> 0;
    const hi = (word[1] >>> k) >>> 0;
    return [lo, hi];
  }
  if (k === 32) return [word[1] >>> 0, 0];
  return [(word[1] >>> (k - 32)) >>> 0, 0];
}

function or64(a: Word64, b: Word64): Word64 {
  return [(a[0] | b[0]) >>> 0, (a[1] | b[1]) >>> 0];
}

function rotl64(word: Word64, shift: number): Word64 {
  const k = shift & 63;
  if (k === 0) return [word[0] >>> 0, word[1] >>> 0];
  return or64(shl64(word, k), shr64(word, 64 - k));
}

function mul64BySmall(word: Word64, multiplier: 5 | 9): Word64 {
  if (multiplier === 5) return add64(shl64(word, 2), word);
  return add64(shl64(word, 3), word);
}

function word64ToUnitFloat(word: Word64): number {
  // Sebastiano Vigna documents the uniform [0,1) conversion for 64-bit outputs as:
  //   (x >>> 11) * 2^-53
  // using the upper 53 bits of each 64-bit word.
  const upper53 = (word[1] >>> 0) * 0x200000 + (word[0] >>> 11);
  return upper53 / TWO_POW_53;
}

function seedXoshiro256ssWords(seed: number | bigint): [Word64, Word64, Word64, Word64] {
  let splitmixState = toUint64Seed(seed);
  const seeded: Word64[] = [];
  for (let i = 0; i < 4; i++) {
    const next = splitmix64Step(splitmixState);
    splitmixState = next[0];
    seeded.push(bigintToWord64(next[1]));
  }
  return seeded as [Word64, Word64, Word64, Word64];
}

function nextXoshiro256ssWords(
  s0: Word64,
  s1: Word64,
  s2: Word64,
  s3: Word64,
): { result: Word64; nextState: [Word64, Word64, Word64, Word64] } {
  const result = mul64BySmall(rotl64(mul64BySmall(s1, 5), 7), 9);
  const t = shl64(s1, 17);

  const nextS2 = xor64(s2, s0);
  const nextS3 = xor64(s3, s1);
  const nextS1 = xor64(s1, nextS2);
  const nextS0 = xor64(s0, nextS3);
  const nextS2Final = xor64(nextS2, t);
  const nextS3Final = rotl64(nextS3, 45);

  return {
    result,
    nextState: [nextS0, nextS1, nextS2Final, nextS3Final],
  };
}

export function serializePrngState(state: PrngStateSnapshot): SerializedPrngState {
  if (typeof state === 'number') return state >>> 0;
  let combined = 0n;
  for (let i = 0; i < state.length; i += 2) {
    const lo = state[i] >>> 0;
    const hi = (state[i + 1] ?? 0) >>> 0;
    combined = (combined << 64n) | (BigInt(hi) << 32n) | BigInt(lo);
  }
  return combined.toString(10);
}

export function mulberry32(seed: number): ShufflePrng {
  let t = seed >>> 0;
  let calls = 0;
  const fn: any = function () {
    t += 0x6D2B79F5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    calls++;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
  fn.__state = () => t >>> 0;
  fn.__calls = () => calls;
  fn.__variant = () => 'mulberry32' as const;
  return fn as ShufflePrng;
}

export function xoshiro256ss(seed: number | bigint): ShufflePrng {
  let [s0, s1, s2, s3] = seedXoshiro256ssWords(seed);
  let calls = 0;

  const nextUint64Word = (): Word64 => {
    const next = nextXoshiro256ssWords(s0, s1, s2, s3);
    [s0, s1, s2, s3] = next.nextState;
    calls++;
    return next.result;
  };

  const fn: any = function () {
    return word64ToUnitFloat(nextUint64Word());
  };
  fn.__state = () => [
    s0[0], s0[1],
    s1[0], s1[1],
    s2[0], s2[1],
    s3[0], s3[1],
  ] as const;
  fn.__calls = () => calls;
  fn.__variant = () => 'xoshiro256ss' as const;
  return fn as ShufflePrng;
}

export function buildShufflePrng(variant: ShufflePrngVariant, seed: number): ShufflePrng {
  if (variant === 'xoshiro256ss') return xoshiro256ss(seed);
  return mulberry32(seed);
}

export function splitmix64SequenceHex(seed: number | bigint, count: number): string[] {
  let state = toUint64Seed(seed);
  const values: string[] = [];
  for (let i = 0; i < count; i++) {
    const next = splitmix64Step(state);
    state = next[0];
    values.push(word64ToHex(bigintToWord64(next[1])));
  }
  return values;
}

export function xoshiro256ssSequenceHex(seed: number | bigint, count: number): string[] {
  const values: string[] = [];
  let [s0, s1, s2, s3] = seedXoshiro256ssWords(seed);
  for (let i = 0; i < count; i++) {
    const next = nextXoshiro256ssWords(s0, s1, s2, s3);
    [s0, s1, s2, s3] = next.nextState;
    values.push(word64ToHex(next.result));
  }
  return values;
}

export function xoshiro256ssFirstFloat(seed: number | bigint): number {
  const [s0, s1, s2, s3] = seedXoshiro256ssWords(seed);
  return word64ToUnitFloat(nextXoshiro256ssWords(s0, s1, s2, s3).result);
}
