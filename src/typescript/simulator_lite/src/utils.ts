/**
 * Utility functions extracted from index.ts for testing
 * Contains pure functions that can be unit tested independently
 */

export type Card = { r: string; v: number };
export type Bucketing = { name: 'RC' | 'TC'; range: { min: number; max: number } };
export type TcDivisorMode = 'full_deck' | 'half_deck' | 'quarter_deck' | 'continuous';
export type TcDivisorBasis = 'cards_remaining' | 'cards_dealt';
export type TcBucketRoundingMode = 'away_from_zero' | 'nearest';
export type AuthoredBetPolicy = {
  version: 'v1';
  mode: 'flat' | 'progression' | 'state_machine';
  name: string;
  key: string;
  table_limits: {
    min_units: number;
    max_units: number;
  };
  on_push: 'no_change' | 'no_advance' | 'reset';
};

export function isTenValued(r: string): boolean {
  return r === 'T' || r === 'J' || r === 'Q' || r === 'K';
}

export function toCountTag(r: string): 'A' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | 'T' {
  return isTenValued(r) ? 'T' : (r as any);
}

// Split legality: two cards of the same rank, or any two ten-valued cards
// (standard rule; N.J.A.C. 13:47-20.22 lists 10-J, J-Q, Q-K explicitly, and
// CVCX/CVBJ model it the same way with no toggle). Pair *classification* for
// strategy lookup stays exact-rank — this governs only whether a split is legal.
export function isSplittablePair(hand: { r: string }[]): boolean {
  return hand.length === 2 &&
    (hand[0].r === hand[1].r || (isTenValued(hand[0].r) && isTenValued(hand[1].r)));
}

export function buildShoe(decks: number, rngFunc?: () => number): Card[] {
  const cards: Card[] = [];
  for (let d = 0; d < decks; d++) {
    for (const r of ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']) {
      const v = (r === 'A') ? 11
        : (r === 'T' || r === 'J' || r === 'Q' || r === 'K') ? 10
          : parseInt(r, 10);
      for (let i = 0; i < 4; i++) cards.push({ r, v });
    }
  }

  // shuffle using provided rng or Math.random
  const shuffleRng = rngFunc || Math.random;
  for (let i = cards.length - 1; i > 0; i--) {
    const j = Math.floor(shuffleRng() * (i + 1));
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  return cards;
}

export function decksRemaining(
  shoe: Card[],
  ptr: number,
  decks: number,
  basis: TcDivisorBasis = 'cards_remaining',
): number {
  const cardsLeft = shoe.length - ptr;
  if (basis === 'cards_dealt') {
    const cardsDealt = shoe.length - cardsLeft;
    const remainingFromDealt = decks - (cardsDealt / 52);
    return Math.max(0.0001, remainingFromDealt);
  }
  return Math.max(0.0001, cardsLeft / 52);
}

export function quantizeDecksRemaining(continuousDecksRemaining: number, mode: TcDivisorMode): number {
  if (mode === 'full_deck') {
    return Math.round(continuousDecksRemaining);
  }
  if (mode === 'half_deck') {
    return Math.round(continuousDecksRemaining * 2) / 2;
  }
  if (mode === 'quarter_deck') {
    return Math.round(continuousDecksRemaining * 4) / 4;
  }
  return continuousDecksRemaining;
}

export function trueCount(
  rc: number,
  shoe: Card[],
  ptr: number,
  decksTotal: number,
  basis: TcDivisorBasis = 'cards_remaining',
): number {
  const dr = decksRemaining(shoe, ptr, decksTotal, basis);
  return rc / (dr || 0.0001);
}

export function deviationPairRankMatches(
  expectedPairRank: string | undefined | null,
  isPairHand: boolean,
  firstCardRank: string,
): boolean {
  if (!expectedPairRank) {
    return true;
  }
  if (!isPairHand) {
    return false;
  }
  if (expectedPairRank === 'T') {
    return isTenValued(firstCardRank);
  }
  return firstCardRank === expectedPairRank;
}

export function calculateBucket(rc: number, shoe: Card[], ptr: number, decks: number, bucketing: Bucketing): number {
  return calculateBucketWithMode(rc, shoe, ptr, decks, bucketing, 'away_from_zero');
}

export function calculateBucketWithMode(
  rc: number,
  shoe: Card[],
  ptr: number,
  decks: number,
  bucketing: Bucketing,
  roundingMode: TcBucketRoundingMode = 'away_from_zero',
): number {
  const roundAwayFromZero = (value: number): number => (value >= 0 ? Math.floor(value + 0.5) : Math.ceil(value - 0.5));
  const roundTcBucketValue = (value: number): number => (
    roundingMode === 'nearest' ? Math.round(value) : roundAwayFromZero(value)
  );
  const name = bucketing.name;
  const raw = name === 'TC'
    ? roundTcBucketValue(trueCount(rc, shoe, ptr, decks))
    : rc;
  // clamp to declared range
  const bmin = bucketing.range.min;
  const bmax = bucketing.range.max;
  return Math.max(bmin, Math.min(bmax, raw));
}

export function isAuthoredBetPolicy(policy: any): policy is AuthoredBetPolicy {
  return policy != null && typeof policy === 'object' && policy.version === 'v1';
}

export function countTag(rankTag: string, cardValues: Record<string, number>): number {
  const tag = toCountTag(rankTag);
  return Number(cardValues[tag] ?? 0);
}
