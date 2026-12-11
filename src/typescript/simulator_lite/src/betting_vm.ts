// betting_vm.ts - Runtime interpreter for Betting VM (BVM)
// Implements the runtime execution engine for BVM objects as specified in betting_vm.v1.json

import { Parser as ExprParser } from 'expr-eval';

export interface BVMExpression {
  var?: string;
  literal?: number;
  sum?: BVMExpression[];
  mul?: BVMExpression[];
  percent?: { of: BVMExpression; pct: number };
  formula?: { expression: string };
  first_plus_last?: { seq?: string };
  array_index?: { array: string; index: BVMExpression };
}

export interface BVMAction {
  assign?: { var: string; expr: BVMExpression };
  append?: { seq: string; expr: BVMExpression };
  remove_ends?: { seq?: string; count?: number };
  remove_first?: { seq?: string; count?: number };
  remove_last?: { seq?: string; count?: number };
  clamp_units?: { var: string; min_units?: number; max_units?: number };
  round_units?: { var: string; mode: 'floor' | 'ceil' | 'nearest'; step_units: number };
  reset?: { vars: string[] };
  advance_step?: { by?: number };
  reset_if_sequence_complete?: { sequence: string; step_var: string };
  // net_adjust (unified-research-engine, 2026-11): update a tracked balance
  // scalar from the just-resolved round net. A win (positive net) reduces the
  // tracked deficit; a loss (negative net) increases it; clamped at >= 0. Used
  // by CLB-style running current-loss-balance. Reads this.state.last_round_net_units.
  net_adjust?: { var: string };
}

export interface BVMState {
  [key: string]: any;
}

export interface BVMContext {
  count?: number;
  true_count?: number;
  running_count?: number;
  bucket_count?: number;
  cards_dealt?: number;
  decks_played?: number;
  decks_remaining?: number;
  total_decks?: number;
  bankroll?: number;
  unit_size?: number;
  betting_unit_size?: number;
  table_min_units?: number;
  table_max_units?: number;
  // Checkpoint snapshots: RC at the moment the Nth card was dealt
  // this shoe. Undefined until cards_dealt >= N. Used by the
  // checkpoint_rc_<N>_le/_ge predicates so a spread or entry policy
  // can express BBII-style "decide once at depth N, lock for rest
  // of shoe" rules.
  checkpoint_rc_78?: number;
  checkpoint_rc_104?: number;
  checkpoint_rc_156?: number;
  checkpoint_rc_208?: number;
  [key: string]: any;
}

export type BetTraceInfo = {
  policy: string;
  units: number;
  unmatched: boolean;
  dimension?: string;
  value?: number;
  bucketLabel?: string;
  rulePath?: string;
};

export class BettingVM {
  private state: BVMState = {};
  private bvm: any;
  private lastTrace: BetTraceInfo | null = null;
  private currentContext: BVMContext = {};
  private formulaParser = new ExprParser();
  private compiledFormulaCache = new Map<string, any>();

  constructor(bvmConfig: any) {
    this.bvm = bvmConfig;
    this.initializeState();
  }
  
  private initializeState() {
    if (this.bvm.kind === 'progression' && this.bvm.progression?.state) {
      // Copy initial state from BVM
      this.state = { ...this.bvm.progression.state };
    } else if (this.bvm.kind === 'state_machine' && this.bvm.state_machine?.initial) {
      // Initialize state machine
      this.state = {
        current_state: this.bvm.state_machine.initial,
        total_loss_units: 0,
        last_bet_units: 0,
        last_round_net_units: 0,
        base_units: this.bvm.defaults?.base_units || 1
      };
    }
  }
  
  // Main entry point: get betting units for current context
  getNextBetUnits(context: BVMContext): number {
    this.currentContext = { ...context };
    this.lastTrace = null;
    const limits = this.bvm.table_limits;
    this.lastTrace = null;

    if (this.bvm.kind === 'flat') {
      const units = this.clamp(this.bvm.flat.units, limits.min_units, limits.max_units);
      this.lastTrace = {
        policy: 'flat',
        units,
        unmatched: false,
      };
      return units;
    }
    else if (this.bvm.kind === 'bucket_spread') {
      return this.getBucketSpreadUnits(context, limits);
    }
    else if (this.bvm.kind === 'progression') {
      const units = this.getProgressionUnits(limits);
      this.lastTrace = {
        policy: 'progression',
        units,
        unmatched: false,
      };
      return units;
    }
    else if (this.bvm.kind === 'state_machine') {
      const units = this.getStateMachineUnits(limits);
      this.lastTrace = {
        policy: 'state_machine',
        units,
        unmatched: false,
      };
      return units;
    }

    // Fallback to min units
    const units = limits.min_units;
    this.lastTrace = {
      policy: 'fallback',
      units,
      unmatched: false,
    };
    return units;
  }
  
  // Handle outcome notification and state updates
  processOutcome(outcome: 'win' | 'loss' | 'push', betUnits: number, roundNetUnits?: number) {
    // Record the just-resolved round's net (in units), so a state-machine or
    // progression formula can press by it on the next bet (e.g. the exact-net
    // one-step paroli: base_units + max(0, last_round_net_units)). This is the
    // bet-policy roundNet (insurance excluded); the caller supplies it. Absent
    // a value (older call sites), default to 0 so max(0, x) yields the base bet.
    this.state.last_round_net_units =
      typeof roundNetUnits === 'number' && Number.isFinite(roundNetUnits) ? roundNetUnits : 0;
    if (this.bvm.kind === 'progression') {
      this.processProgressionOutcome(outcome, betUnits);
    } else if (this.bvm.kind === 'state_machine') {
      this.processStateMachineOutcome(outcome, betUnits);
    }
  }
  
  private getBucketSpreadUnits(context: BVMContext, limits: any): number {
    const bucketSpread = this.bvm.bucket_spread;
    // Multi-axis path. When the BVM was compiled from a spread that
    // uses `all_of` or depth-gated tiers, the runtime evaluates a list
    // of predicate-buckets directly against the live BVMContext
    // (running_count, true_count, cards_dealt, decks_played). Last-
    // matching bucket wins, mirroring the configurator's last-tier-wins
    // semantics. This branch must come BEFORE the single-axis
    // resolution because predicate_buckets has no input_var to read.
    if (Array.isArray(bucketSpread.predicate_buckets)) {
      return this.getPredicateBucketUnits(context, limits);
    }
    const inputVar = bucketSpread.input_var;
    const dimension = this.resolveDimension(inputVar);
    const rawValue = bucketSpread.kelly_mode
      ? context[inputVar]
      : context.bucket_count ?? context[inputVar];
    let inputValue = typeof rawValue === 'number' ? rawValue : Number(rawValue);

    // Apply TKO warm line depth adjustment if configured
    // Formula: effective_threshold = rc_tier + base + (multiplier × decks_played)
    // Implementation: We subtract the adjustment from RC, so higher decks_played = lower effective RC = higher threshold
    if (bucketSpread.depth_adjustment && typeof context.decks_played === 'number') {
      const adj = bucketSpread.depth_adjustment;
      const adjustment = adj.base + (adj.multiplier * context.decks_played);
      inputValue = inputValue - adjustment;
    }

    if (Number.isNaN(inputValue)) {
      const units = this.clamp(limits.min_units, limits.min_units, limits.max_units);
      this.lastTrace = {
        policy: 'bucket_spread',
        units,
        unmatched: true,
        dimension,
        bucketLabel: 'input_missing',
        rulePath: 'input_missing',
      };
      return units;
    }

    // Check if this is a Kelly policy (has kelly_mode flag)
    if (bucketSpread.kelly_mode) {
      return this.calculateKellyUnits(context, limits, dimension, inputValue);
    }

    // Find matching bucket (traditional bucket spread)
    for (const bucket of bucketSpread.buckets) {
      const min = bucket.min;
      const max = bucket.max;

      if ((min === null || inputValue >= min) && (max === null || inputValue <= max)) {
        const units = this.clamp(bucket.units, limits.min_units, limits.max_units);
        const label = this.formatBucketLabel(min, max);
        this.lastTrace = {
          policy: 'bucket_spread',
          units,
          unmatched: false,
          dimension,
          value: inputValue,
          bucketLabel: label,
          rulePath: `match:${this.describeRange(min, max)}→${units}u`,
        };
        return units;
      }
    }

    // Out of range handling
    const outOfRange = bucketSpread.out_of_range;
    if (outOfRange) {
      const firstMin = bucketSpread.buckets[0]?.min;
      const lastMax = bucketSpread.buckets[bucketSpread.buckets.length - 1]?.max;
      if (firstMin !== null && firstMin !== undefined && inputValue < firstMin && outOfRange.below) {
        const units = this.clamp(outOfRange.below, limits.min_units, limits.max_units);
        this.lastTrace = {
          policy: 'bucket_spread',
          units,
          unmatched: false,
          dimension,
          value: inputValue,
          bucketLabel: this.formatBucketLabel(null, firstMin),
          rulePath: `out_of_range:below→${units}u`,
        };
        return units;
      }
      if (lastMax !== null && lastMax !== undefined && inputValue > lastMax && outOfRange.above) {
        const units = this.clamp(outOfRange.above, limits.min_units, limits.max_units);
        this.lastTrace = {
          policy: 'bucket_spread',
          units,
          unmatched: false,
          dimension,
          value: inputValue,
          bucketLabel: this.formatBucketLabel(lastMax, null),
          rulePath: `out_of_range:above→${units}u`,
        };
        return units;
      }
    }

    const units = this.clamp(limits.min_units, limits.min_units, limits.max_units);
    this.lastTrace = {
      policy: 'bucket_spread',
      units,
      unmatched: true,
      dimension,
      value: inputValue,
      bucketLabel: 'unmatched',
      rulePath: 'unmatched',
    };
    return units;
  }

  /**
   * Evaluate a multi-axis bucket spread (`predicate_buckets`).
   *
   * Each entry is `{predicates: [{kind, value}, ...], units: N}`. A
   * bucket matches when ALL its predicates hold against the live
   * BVMContext. We walk the list and return the units of the LAST
   * matching bucket — same last-wins semantics as the single-axis
   * compiler. If no bucket matches we fall back to
   * `out_of_range.below` (we don't distinguish below/above here
   * because there's no single ordered axis).
   *
   * Predicate vocabulary (mirrors betting_to_bvm._normalize_predicate):
   *   tc_ge, tc_le              — true_count >= / <= value
   *   rc_ge, rc_le              — running_count >= / <= value
   *   cards_dealt_ge / lt       — cards_dealt >= / < value
   *   decks_dealt_ge / lt       — decks_played >= / < value (note
   *                               BVMContext field is `decks_played`,
   *                               not `decks_dealt` — same thing, two
   *                               names for clarity in different
   *                               places).
   */
  private getPredicateBucketUnits(context: BVMContext, limits: any): number {
    const bucketSpread = this.bvm.bucket_spread;
    const buckets: Array<any> = bucketSpread.predicate_buckets || [];
    let matchedUnits: number | null = null;
    let matchedIndex = -1;

    for (let i = 0; i < buckets.length; i++) {
      const b = buckets[i];
      if (this.predicatesAllMatch(b.predicates, context)) {
        matchedUnits = b.units;
        matchedIndex = i;
        // Don't break — last-match-wins.
      }
    }

    if (matchedUnits === null) {
      const fallback = bucketSpread.out_of_range?.below ?? limits.min_units;
      const units = this.clamp(fallback, limits.min_units, limits.max_units);
      // Fallback DOES match — we always return out_of_range.below or
      // min_units. Mark unmatched: false so the caller's
      // "BVM bet policy unmatched" guard doesn't fire for legitimate
      // multi-axis spreads where no tier predicate held this round
      // (e.g. ace-ten with RC>=43 pre-wong-out, or in the gap where
      // all explicit tiers fail). The fallback IS the answer; it's
      // not a failure mode.
      this.lastTrace = {
        policy: 'bucket_spread',
        units,
        unmatched: false,
        bucketLabel: 'predicate_fallback',
        rulePath: `predicate_buckets:fallback→${units}u`,
      };
      return units;
    }

    const units = this.clamp(matchedUnits, limits.min_units, limits.max_units);
    this.lastTrace = {
      policy: 'bucket_spread',
      units,
      unmatched: false,
      bucketLabel: `predicate_bucket[${matchedIndex}]`,
      rulePath: `predicate_buckets:[${matchedIndex}]→${units}u`,
    };
    return units;
  }

  /** Check that every predicate in `preds` is satisfied by `ctx`. */
  private predicatesAllMatch(preds: Array<any>, ctx: BVMContext): boolean {
    for (const p of preds) {
      if (!this.predicateMatches(p, ctx)) return false;
    }
    return true;
  }

  /** Single-predicate evaluator. Returns false when the relevant
   *  context field is missing — defensive in case a context is
   *  passed without depth info, e.g. on the very first bet decision
   *  before any cards are dealt.
   *
   *  Checkpoint predicates (`checkpoint_rc_<N>_le/_ge`) read the
   *  *frozen* snapshot of RC taken at the moment cards_dealt reached
   *  N. They return FALSE before that depth (when context.checkpoint
   *  _rc_<N> is undefined), so a checkpoint tier never fires
   *  pre-checkpoint. Once the snapshot is taken, the value is
   *  immutable for the rest of the shoe — that's what gives us the
   *  "decide once at card N, lock for rest of shoe" semantics
   *  required by the BBII H17 ace-ten rule.
   */
  private predicateMatches(p: any, ctx: BVMContext): boolean {
    const v = p.value;
    switch (p.kind) {
      case 'tc_ge':
        return typeof ctx.true_count === 'number' && ctx.true_count >= v;
      case 'tc_le':
        return typeof ctx.true_count === 'number' && ctx.true_count <= v;
      case 'rc_ge':
        return typeof ctx.running_count === 'number' && ctx.running_count >= v;
      case 'rc_le':
        return typeof ctx.running_count === 'number' && ctx.running_count <= v;
      case 'cards_dealt_ge':
        return typeof ctx.cards_dealt === 'number' && ctx.cards_dealt >= v;
      case 'cards_dealt_lt':
        return typeof ctx.cards_dealt === 'number' && ctx.cards_dealt < v;
      case 'decks_dealt_ge':
        return typeof ctx.decks_played === 'number' && ctx.decks_played >= v;
      case 'decks_dealt_lt':
        return typeof ctx.decks_played === 'number' && ctx.decks_played < v;
      case 'checkpoint_rc_78_ge':
        return typeof ctx.checkpoint_rc_78 === 'number' && ctx.checkpoint_rc_78 >= v;
      case 'checkpoint_rc_78_le':
        return typeof ctx.checkpoint_rc_78 === 'number' && ctx.checkpoint_rc_78 <= v;
      case 'checkpoint_rc_104_ge':
        return typeof ctx.checkpoint_rc_104 === 'number' && ctx.checkpoint_rc_104 >= v;
      case 'checkpoint_rc_104_le':
        return typeof ctx.checkpoint_rc_104 === 'number' && ctx.checkpoint_rc_104 <= v;
      case 'checkpoint_rc_156_ge':
        return typeof ctx.checkpoint_rc_156 === 'number' && ctx.checkpoint_rc_156 >= v;
      case 'checkpoint_rc_156_le':
        return typeof ctx.checkpoint_rc_156 === 'number' && ctx.checkpoint_rc_156 <= v;
      case 'checkpoint_rc_208_ge':
        return typeof ctx.checkpoint_rc_208 === 'number' && ctx.checkpoint_rc_208 >= v;
      case 'checkpoint_rc_208_le':
        return typeof ctx.checkpoint_rc_208 === 'number' && ctx.checkpoint_rc_208 <= v;
      default:
        return false;
    }
  }

  private calculateKellyUnits(
    context: BVMContext,
    limits: any,
    dimension: 'RC' | 'TC' | 'RC_per_deck' | undefined,
    inputValue: number,
  ): number {
    const bucketSpread = this.bvm.bucket_spread;
    const kellyParams = bucketSpread.kelly_params;

    if (!kellyParams) {
      const units = this.clamp(limits.min_units, limits.min_units, limits.max_units);
      this.lastTrace = {
        policy: 'bucket_spread',
        units,
        unmatched: true,
        dimension,
        value: inputValue,
        bucketLabel: 'kelly_unconfigured',
        rulePath: 'kelly_unconfigured',
      };
      return units;
    }

    // Use the same input variable as the bucket spread policy
    // This allows Kelly to work with both TC (balanced systems like Hi-Lo)
    // and RC (unbalanced systems like KO)
    const countValue = inputValue;

    // Use bankroll_scale from manifest if provided, otherwise default to 10000
    // Hi-Lo typically uses 1200, KO uses 600 for proper Kelly sizing
    // IMPORTANT: Always use bankrollScale, not the actual player bankroll
    // bankrollScale is a calibrated parameter that produces appropriate bet sizes
    const bankrollScale = kellyParams?.bankroll_scale ?? 10000;
    const bankroll = bankrollScale;

    const dimensionLabel = this.resolveKellyDimension(dimension, bucketSpread.input_var);

    if (!kellyParams) {
      this.recordKellyTrace({
        dimension: dimensionLabel,
        value: countValue,
        bucketLabel: 'kelly_min_bet',
        rulePath: ['kelly', 'missing_params'],
        unmatched: false
      }, limits.min_units);
      return limits.min_units;
    }
    
    // Calculate edge based on the new parameter structure
    let edge = 0;
    
    if (kellyParams.edge_table) {
      // Use table-driven edge model
      edge = this.getEdgeFromTable(countValue, kellyParams.edge_table);
    } else {
      // Use fallback slope+cap model
      const edgeSlope =
        typeof kellyParams.edge_per_tc === 'number'
          ? kellyParams.edge_per_tc
          : typeof kellyParams.edge_slope === 'number'
            ? kellyParams.edge_slope
            : 0.005;
      const edgeCap = kellyParams.edge_cap || 0.025;
      edge = Math.min(Math.max(0, countValue * edgeSlope), edgeCap);
    }
    
    // Calculate variance based on manifest parameters
    // For unbalanced systems, countValue is RC; for balanced systems, it's TC
    const varianceBase =
      typeof kellyParams.variance_base === 'number'
        ? kellyParams.variance_base
        : typeof kellyParams.base_variance === 'number'
          ? kellyParams.base_variance
          : 1.3;
    const varianceTcMultiplier =
      typeof kellyParams.variance_tc_multiplier === 'number'
        ? kellyParams.variance_tc_multiplier
        : 0.02;
    const variance = Math.max(1.0, Math.min(3.0, varianceBase + Math.max(0, countValue) * varianceTcMultiplier));
    
    if (edge <= 0 || variance <= 0) {
      const rulePath = edge <= 0 ? ['kelly', 'edge<=0'] : ['kelly', 'variance<=0'];
      this.recordKellyTrace({
        dimension: dimensionLabel,
        value: countValue,
        bucketLabel: 'kelly_min_bet',
        rulePath,
        unmatched: false
      }, limits.min_units);
      return limits.min_units;
    }
    
    // Kelly criterion: f = edge / variance
    const kellyFraction = edge / variance;
    
    // Apply the fraction from manifest (not hardcoded)
    let fraction = 1.0;
    if (typeof kellyParams.fraction === 'number') {
      fraction = kellyParams.fraction;
    } else if (typeof kellyParams.fractional_kelly === 'number') {
      fraction = kellyParams.fractional_kelly;
    }
    const adjustedKelly = kellyFraction * fraction;
    
    // Calculate units: units = bankroll * f (no unit_size division - units only)
    const rawUnits = bankroll * adjustedKelly;

    // Round and clamp
    const rounded = Math.round(rawUnits);
    const units = this.clamp(rounded, limits.min_units, limits.max_units);
    this.lastTrace = {
      policy: 'bucket_spread',
      units,
      unmatched: false,
      dimension,
      value: countValue,
      bucketLabel: 'kelly',
      rulePath: 'kelly',
    };
    return units;
  }
  
  private getEdgeFromTable(countValue: number, edgeTable: Record<string, number>): number {
    // Convert count to integer index: count_idx = (count >= 0) ? floor(count) : ceil(count)
    // Works for both TC (true count) and RC (running count) depending on input_var
    const countIdx = countValue >= 0 ? Math.floor(countValue) : Math.ceil(countValue);
    const countKey = countIdx.toString();
    
    // Direct lookup if key exists
    if (edgeTable.hasOwnProperty(countKey)) {
      return edgeTable[countKey];
    }
    
    // Find closest lower key (clamping behavior)
    const keys = Object.keys(edgeTable).map(k => parseInt(k)).sort((a, b) => a - b);
    
    if (keys.length === 0) {
      return 0;
    }
    
    // Clamp to nearest key
    if (countIdx <= keys[0]) {
      return edgeTable[keys[0].toString()];
    }
    if (countIdx >= keys[keys.length - 1]) {
      return edgeTable[keys[keys.length - 1].toString()];
    }
    
    // Find closest lower key
    for (let i = keys.length - 1; i >= 0; i--) {
      if (keys[i] <= countIdx) {
        return edgeTable[keys[i].toString()];
      }
    }
    
    return edgeTable[keys[0].toString()]; // Fallback
  }
  
  private getProgressionUnits(limits: any): number {
    const progression = this.bvm.progression;
    
    // Execute pre-round actions
    this.executeActions(progression.pre_round);
    
    // For Martingale-type progressions, calculate based on current_step
    if ('current_step' in this.state && 'base_units' in this.state) {
      const currentStep = this.state.current_step || 0;
      const baseUnits = this.state.base_units || 1;
      
      // Simple doubling progression: 1, 2, 4, 8, 16...
      let units = baseUnits * Math.pow(2, currentStep);
      units = Math.min(units, limits.max_units); // Don't exceed table max
      
      // Store for use by actions
      this.state.next_units = units;
      return this.clamp(units, limits.min_units, limits.max_units);
    }
    
    // Get next_units from state (set by pre_round actions)
    const units = this.state.next_units || limits.min_units;
    return this.clamp(units, limits.min_units, limits.max_units);
  }
  
  private getStateMachineUnits(limits: any): number {
    const stateMachine = this.bvm.state_machine;
    const currentStateName = this.state.current_state;
    const currentState = stateMachine.states[currentStateName];
    
    if (!currentState) {
      return limits.min_units;
    }
    
    // Calculate bet_units from expression
    const units = this.evaluateExpression(currentState.bet_units);
    return this.clamp(units, limits.min_units, limits.max_units);
  }
  
  private processProgressionOutcome(outcome: 'win' | 'loss' | 'push', betUnits: number) {
    const progression = this.bvm.progression;
    const transitions = progression.transitions;

    // Store the bet units for reference
    this.state.last_bet_units = betUnits;
    
    if (outcome === 'win' && transitions.on_win) {
      this.executeActions(transitions.on_win);
    } else if (outcome === 'loss' && transitions.on_loss) {
      this.executeActions(transitions.on_loss);
    } else if (outcome === 'push' && transitions.on_push) {
      this.executeActions(transitions.on_push);
    }
  }
  
  private processStateMachineOutcome(outcome: 'win' | 'loss' | 'push', betUnits: number) {
    const stateMachine = this.bvm.state_machine;
    const currentStateName = this.state.current_state;
    const currentState = stateMachine.states[currentStateName];

    if (!currentState) return;

    this.state.last_bet_units = betUnits;
    
    // Update loss tracking (legacy add-on-loss). A policy that maintains its own
    // running current-loss-balance via an on_outcome net_adjust verb (e.g.
    // clb_model1) manages total_loss_units itself; running this legacy path too
    // would double-count the deficit, so skip it when the just-played state has
    // an on_outcome block. Policies without on_outcome keep the historical
    // behaviour exactly (e.g. clb_strategy, whose loss tracking is driven here
    // and by its transpiled on_entry actions).
    if (!currentState.on_outcome) {
      if (outcome === 'loss') {
        this.state.total_loss_units = (this.state.total_loss_units || 0) + betUnits;
      } else if (outcome === 'win') {
        // Some CLB variants reset loss on win
        const rules = (this.bvm as any).rules;
        if (rules?.reset_loss_on_win && currentStateName === 'W1') {
          this.state.total_loss_units = 0;
        }
      }
    }

    // Execute on_outcome actions for the state that was just PLAYED (before the
    // transition), so a net_adjust verb sees the balance for this state. Opt-in:
    // states without on_outcome are unaffected (historical behaviour).
    // last_round_net_units was stashed in processOutcome() before this call.
    if (currentState.on_outcome) {
      this.executeActions(currentState.on_outcome);
    }

    // Execute on_exit actions
    if (currentState.on_exit) {
      this.executeActions(currentState.on_exit);
    }
    
    // Transition to next state
    const transitions = currentState.transitions;
    if (outcome === 'win' && transitions.win) {
      this.state.current_state = transitions.win;
    } else if (outcome === 'loss' && transitions.loss) {
      this.state.current_state = transitions.loss;
    } else if (outcome === 'push' && transitions.push) {
      this.state.current_state = transitions.push;
    }
    
    // Execute on_entry actions for new state
    const newState = stateMachine.states[this.state.current_state];
    if (newState?.on_entry) {
      this.executeActions(newState.on_entry);
    }
  }
  
  private executeActions(actions: BVMAction[]) {
    for (const action of actions) {
      if (action.net_adjust) {
        // Update a tracked balance scalar from the just-resolved round net.
        // last_round_net_units was stashed in processOutcome(): a win is
        // positive (reduces the deficit), a loss negative (increases it).
        // Clamp at >= 0 so the balance is a non-negative running deficit.
        const v = action.net_adjust.var;
        const prior = typeof this.state[v] === 'number' ? this.state[v] : 0;
        const net = typeof this.state.last_round_net_units === 'number'
          ? this.state.last_round_net_units : 0;
        this.state[v] = Math.max(0, prior - net);
      }
      else if (action.assign) {
        const value = this.evaluateExpression(action.assign.expr);
        this.state[action.assign.var] = value;
      }
      else if (action.append) {
        const value = this.evaluateExpression(action.append.expr);
        if (!this.state[action.append.seq]) {
          this.state[action.append.seq] = [];
        }
        this.state[action.append.seq].push(value);
      }
      else if (action.remove_ends) {
        const seq = action.remove_ends.seq || 'sequence';
        const count = action.remove_ends.count || 1;
        if (this.state[seq] && Array.isArray(this.state[seq])) {
          for (let i = 0; i < count && this.state[seq].length > 0; i++) {
            this.state[seq].shift(); // remove first
            if (this.state[seq].length > 0) {
              this.state[seq].pop(); // remove last
            }
          }
        }
      }
      else if (action.remove_first) {
        const seq = action.remove_first.seq || 'sequence';
        const count = action.remove_first.count || 1;
        if (this.state[seq] && Array.isArray(this.state[seq])) {
          this.state[seq].splice(0, count);
        }
      }
      else if (action.remove_last) {
        const seq = action.remove_last.seq || 'sequence';
        const count = action.remove_last.count || 1;
        if (this.state[seq] && Array.isArray(this.state[seq])) {
          this.state[seq].splice(-count, count);
        }
      }
      else if (action.clamp_units) {
        const value = this.state[action.clamp_units.var];
        if (typeof value === 'number') {
          const min = action.clamp_units.min_units || this.bvm.table_limits.min_units;
          const max = action.clamp_units.max_units || this.bvm.table_limits.max_units;
          this.state[action.clamp_units.var] = this.clamp(value, min, max);
        }
      }
      else if (action.round_units) {
        const value = this.state[action.round_units.var];
        if (typeof value === 'number') {
          const step = action.round_units.step_units;
          let rounded: number;
          if (action.round_units.mode === 'floor') {
            rounded = Math.floor(value / step) * step;
          } else if (action.round_units.mode === 'ceil') {
            rounded = Math.ceil(value / step) * step;
          } else { // nearest
            rounded = Math.round(value / step) * step;
          }
          this.state[action.round_units.var] = Math.max(1, rounded);
        }
      }
      else if (action.reset) {
        for (const varName of action.reset.vars) {
          if (varName === 'current_step') {
            this.state[varName] = 0;
          } else {
            this.state[varName] = 0;
          }
        }
      }
      else if (action.advance_step) {
        const by = action.advance_step.by || 1;
        this.state.current_step = (this.state.current_step || 0) + by;
      }
      else if (action.reset_if_sequence_complete) {
        const sequence = action.reset_if_sequence_complete.sequence;
        const stepVar = action.reset_if_sequence_complete.step_var;
        const arr = this.state[sequence];
        const currentStep = this.state[stepVar] || 0;
        
        // If we've reached or exceeded the sequence length, reset to beginning
        if (Array.isArray(arr) && currentStep >= arr.length) {
          this.state[stepVar] = 0;
        }
      }
    }
  }
  
  private evaluateExpression(expr: BVMExpression): number {
    if (expr.literal !== undefined) {
      return expr.literal;
    }
    if (expr.var) {
      const value = this.resolveVariable(expr.var);
      return typeof value === 'number' ? value : 0;
    }
    if (expr.sum) {
      return expr.sum.reduce((acc, subExpr) => acc + this.evaluateExpression(subExpr), 0);
    }
    if (expr.mul) {
      return expr.mul.reduce((acc, subExpr) => acc * this.evaluateExpression(subExpr), 1);
    }
    if (expr.percent) {
      const base = this.evaluateExpression(expr.percent.of);
      return (base * expr.percent.pct) / 100;
    }
    if (expr.formula) {
      return this.evaluateFormula(expr.formula.expression);
    }
    if (expr.first_plus_last) {
      const seq = expr.first_plus_last.seq || 'sequence';
      const arr = this.state[seq];
      if (Array.isArray(arr) && arr.length > 0) {
        if (arr.length === 1) {
          return arr[0];
        } else {
          return arr[0] + arr[arr.length - 1];
        }
      }
      return 1; // Fallback for empty sequence
    }
    if (expr.array_index) {
      const arrayName = expr.array_index.array;
      const indexValue = this.evaluateExpression(expr.array_index.index);
      const arr = this.state[arrayName];
      
      if (Array.isArray(arr) && indexValue >= 0 && indexValue < arr.length) {
        return arr[Math.floor(indexValue)];
      }
      // Fallback: if index is out of bounds, return the last element or 1
      if (Array.isArray(arr) && arr.length > 0) {
        return arr[arr.length - 1];
      }
      return 1; // Fallback for invalid array or index
    }
    
    return 0; // Default fallback
  }

  private resolveVariable(name: string): unknown {
    if (Object.prototype.hasOwnProperty.call(this.state, name)) {
      return this.state[name];
    }
    if (Object.prototype.hasOwnProperty.call(this.currentContext, name)) {
      return this.currentContext[name];
    }
    return undefined;
  }

  private evaluateFormula(expression: string): number {
    let compiled = this.compiledFormulaCache.get(expression);
    if (!compiled) {
      compiled = this.formulaParser.parse(expression);
      this.compiledFormulaCache.set(expression, compiled);
    }

    const value = compiled.evaluate(this.buildFormulaVariables());
    if (typeof value === 'boolean') {
      return value ? 1 : 0;
    }

    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
      throw new Error(`BVM formula produced non-finite result for expression: ${expression}`);
    }
    return numeric;
  }

  private buildFormulaVariables(): Record<string, unknown> {
    const unitSize = this.getUnitSize();
    const previousBetUnits = typeof this.state.last_bet_units === 'number' ? this.state.last_bet_units : 0;
    const totalLossUnits = typeof this.state.total_loss_units === 'number' ? this.state.total_loss_units : 0;
    const count =
      typeof this.currentContext.count === 'number'
        ? this.currentContext.count
        : typeof this.currentContext.running_count === 'number'
          ? this.currentContext.running_count
          : typeof this.currentContext.true_count === 'number'
            ? this.currentContext.true_count
            : 0;

    return {
      ...this.currentContext,
      ...this.state,
      count,
      previous_bet_units: previousBetUnits,
      previous_bet: previousBetUnits * unitSize,
      last_bet: previousBetUnits * unitSize,
      total_loss_units: totalLossUnits,
      total_loss: totalLossUnits * unitSize,
      betting_unit_size: unitSize,
      unit_size: unitSize,
      progression_cap_units: this.bvm.defaults?.unit_cap ?? this.currentContext.table_max_units ?? 100,
      table_min_units: this.bvm.table_limits?.min_units ?? this.currentContext.table_min_units ?? 1,
      table_max_units: this.bvm.table_limits?.max_units ?? this.currentContext.table_max_units ?? 100,
    };
  }

  private getUnitSize(): number {
    if (typeof this.currentContext.betting_unit_size === 'number') {
      return this.currentContext.betting_unit_size;
    }
    if (typeof this.currentContext.unit_size === 'number') {
      return this.currentContext.unit_size;
    }
    return 1;
  }
  
  private clamp(value: number, min: number, max: number): number {
    return Math.max(min, Math.min(max, value));
  }

  private resolveDimension(inputVar: string | undefined): 'RC' | 'TC' | 'RC_per_deck' | undefined {
    if (!inputVar) return undefined;
    if (inputVar === 'running_count') return 'RC';
    if (inputVar === 'true_count') return 'TC';
    if (inputVar === 'rc_per_deck' || inputVar === 'running_count_per_deck') return 'RC_per_deck';
    return undefined;
  }

  private formatBucketLabel(min: number | null, max: number | null): string {
    const lo = min === null || min === undefined ? '-inf' : min.toString();
    const hi = max === null || max === undefined ? '+inf' : max.toString();
    return `[${lo}, ${hi}]`;
  }

  private describeRange(min: number | null, max: number | null): string {
    const lo = this.valueToken(min, true);
    const hi = this.valueToken(max, false);
    return `${lo}to${hi}`;
  }

  private valueToken(value: number | null | undefined, isLower: boolean): string {
    if (value === null || value === undefined) {
      return isLower ? 'negInf' : 'posInf';
    }
    if (value < 0) return `neg${Math.abs(value)}`;
    return value.toString();
  }

  // Debug/inspection methods
  getState(): BVMState {
    return { ...this.state };
  }

  getKind(): string {
    return this.bvm.kind;
  }

  // Play-permission gate for the CURRENTLY active betting state
  // (unified-research-engine, 2026-11). Returns whether doubling / splitting is
  // permitted while this bet state is active, so the play path can suppress the
  // action (e.g. CLB Model 1 forbids double/split on its highest-exposure bets).
  // Default both true: non-state-machine kinds, and state-machine states without
  // a play_permissions block, permit all actions (the historical behaviour).
  getActivePlayPermissions(): { allow_double: boolean; allow_split: boolean } {
    const DEFAULT = { allow_double: true, allow_split: true };
    if (this.bvm.kind !== 'state_machine') return DEFAULT;
    const sm = this.bvm.state_machine;
    const state = sm?.states?.[this.state.current_state];
    const perms = state?.play_permissions;
    if (!perms || typeof perms !== 'object') return DEFAULT;
    return {
      allow_double: perms.allow_double !== false,
      allow_split: perms.allow_split !== false,
    };
  }

  getLastTrace(): BetTraceInfo | null {
    if (!this.lastTrace) return null;
    return { ...this.lastTrace };
  }

  // Get the input variable used by Kelly (e.g., 'true_count' or 'running_count')
  getKellyInputVar(): string | null {
    if (this.bvm.kind === 'bucket_spread' && this.bvm.bucket_spread?.kelly_mode) {
      return this.bvm.bucket_spread.input_var || null;
    }
    return null;
  }

  // Get depth adjustment parameters for TKO warmline (for binning alignment)
  // Returns null if no depth adjustment is configured
  getDepthAdjustment(): { base: number; multiplier: number } | null {
    if (this.bvm.kind === 'bucket_spread' && this.bvm.bucket_spread?.depth_adjustment) {
      return this.bvm.bucket_spread.depth_adjustment;
    }
    return null;
  }

  private resolveKellyDimension(declaredDimension: unknown, inputVar?: string): string {
    if (typeof declaredDimension === 'string' && declaredDimension.trim().length > 0) {
      return declaredDimension;
    }
    if (declaredDimension && typeof (declaredDimension as { name?: string }).name === 'string') {
      const name = (declaredDimension as { name?: string }).name?.trim();
      if (name) {
        return name;
      }
    }
    if (inputVar === 'true_count') {
      return 'TC_per_deck';
    }
    if (inputVar === 'running_count') {
      return 'RC_per_deck';
    }
    if (typeof inputVar === 'string' && inputVar.trim().length > 0) {
      return inputVar;
    }
    return 'count';
  }

  private resolvePolicyTraceIdentifier(): string {
    const candidates: (unknown)[] = [
      this.bvm?.policy_key,
      this.bvm?.key,
      this.bvm?.name,
      this.bvm?.policy?.key,
      this.bvm?.policy?.name,
      this.bvm?.bucket_spread?.policy_key,
      this.bvm?.bucket_spread?.key
    ];

    for (const candidate of candidates) {
      if (typeof candidate === 'string' && candidate.trim().length > 0) {
        return candidate;
      }
    }

    if (this.bvm?.bucket_spread?.kelly_mode) {
      return 'kelly';
    }

    return this.bvm?.kind || 'unknown';
  }

  private recordKellyTrace(trace: {
    policy?: string;
    dimension: string;
    value: number;
    bucketLabel: string;
    rulePath: string[];
    unmatched?: boolean;
  }, units: number): void {
    const policy = trace.policy && trace.policy.trim().length > 0
      ? trace.policy
      : this.resolvePolicyTraceIdentifier();

    this.lastTrace = {
      policy,
      units,
      dimension: trace.dimension,
      value: trace.value,
      bucketLabel: trace.bucketLabel,
      rulePath: trace.rulePath.join('→'),
      unmatched: trace.unmatched ?? false
    };
  }
}
