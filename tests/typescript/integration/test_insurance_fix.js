/**
 * Integration test to verify the insurance P&L calculation fix
 * 
 * This test verifies that:
 * 1. The corrected formula is used: net = 1.5 * payout - bet
 * 2. The QA block is included with correct values
 * 3. Output version is updated to indicate the fix
 */

const { execSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const repoRoot = path.resolve(__dirname, '../../..');
const simDir = path.join(repoRoot, 'src/typescript/simulator_lite');
const DEFAULT_ROUNDS = Number(process.env.BJW_INSURANCE_FIX_ROUNDS || '1000000');

function createTestManifest() {
  return {
    manifest_version: '2025-09-authoring',
    generated_at: '2025-01-01T00:00:00Z',
    manifest_id: 'insurance_fix_test',
    environment: {
      random_source: {
        type: 'prng',
        seed: 12345,
        shuffle_prng_variant: 'xoshiro256ss',
      },
      ruleset: {
        decks: 6,
        dealer_hits_soft_17: false,
        surrender_allowed: true,
        double_on_any_two: true,
        double_after_split: true,
        resplit_aces: false,
        max_splits: 3,
        dealer_peek_mode: 'A_or_T',
        penetration_pct: 0.75,
      },
    },
    counting: {
      system: 'Hi-Lo Counting Strategy',
      key: 'hilo',
      balanced: true,
      uses_true_count: true,
      card_values: {
        '2': 1,
        '3': 1,
        '4': 1,
        '5': 1,
        '6': 1,
        '7': 0,
        '8': 0,
        '9': 0,
        T: -1,
        J: -1,
        Q: -1,
        K: -1,
        A: -1,
      },
      key_count_by_decks: {},
      starting_count: 0,
      bucketing: {
        name: 'TC',
        range: {
          min: -10,
          max: 10,
        },
      },
    },
    policies: {
      rules: {
        decks: 6,
        dealer_hits_soft_17: false,
        surrender_allowed: true,
        double_on_any_two: true,
        double_after_split: true,
        resplit_aces: false,
        max_splits: 3,
        dealer_peek_mode: 'A_or_T',
      },
      play_policy: {
        base_strategy: {
          hard: {},
          soft: {},
          splits: {},
        },
      },
      insurance_policy: {
        'dealer_upcard:A:ALWAYS': 'take',
      },
      bet_policy: {
        version: 'v1',
        mode: 'flat',
        name: 'Flat Betting',
        key: 'flat_betting',
        base_units: 1,
        table_limits: {
          min_units: 1,
          max_units: 100,
        },
      },
    },
    betting: {
      unit_size: 1.0,
      table_min_units: 1,
      table_max_units: 100,
    },
    payouts: {
      blackjack: 1.5,
      normal: 1.0,
      insurance: 2.0,
    },
  };
}

function runSimulator(manifest, rounds, outFile) {
  const cmd = `cd "${simDir}" && node dist/index.js --manifest "${manifest}" --rounds ${rounds} --workers 8 --out "${outFile}"`;
  
  try {
    execSync(cmd, { encoding: 'utf8', stdio: 'pipe' });
    return JSON.parse(fs.readFileSync(outFile, 'utf8'));
  } catch (error) {
    throw new Error(`Simulation failed: ${error.message}`);
  }
}

function testInsuranceFix() {
  console.log('🧪 Testing insurance P&L calculation fix...');
  
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bjw-insurance-fix-'));
  const manifestPath = path.join(tempDir, 'manifest.json');
  const outputPath = path.join(tempDir, 'result.json');
  fs.writeFileSync(manifestPath, JSON.stringify(createTestManifest(), null, 2));
  
  try {
    console.log('Running simulation with insurance fix...');
    const result = runSimulator(manifestPath, DEFAULT_ROUNDS, outputPath);
    
    // Test 1: Check that output version indicates the fix
    console.log('✅ Test 1: Output version check (expecting lite-telemetry-1.2)');
    if (result.meta.output_version !== 'lite-telemetry-1.2') {
      throw new Error(`Expected output_version to be 'lite-telemetry-1.2', got '${result.meta.output_version}'`);
    }
    if (!result.meta.insurance_fix) {
      throw new Error('Expected insurance_fix field in meta');
    }
    console.log(`   Version: ${result.meta.output_version}`);
    console.log(`   Fix note: ${result.meta.insurance_fix}`);
    
    // Test 2: Check that insurance QA block exists and has correct structure
    console.log('✅ Test 2: Insurance QA block structure');
    const qa = result.debug.insurance_qa;
    if (!qa) {
      throw new Error('Expected insurance_qa block in debug output');
    }
    
    const expectedFields = ['bet_units', 'wins', 'payout_units', 'stake_on_wins', 'net_units', 'effective_p', 'expected_ev_per_unit_at_p'];
    for (const field of expectedFields) {
      if (!(field in qa)) {
        throw new Error(`Expected field '${field}' in insurance_qa block`);
      }
    }
    console.log('   All QA fields present');
    
    // Test 3: Verify the corrected formula is applied
    console.log('✅ Test 3: Corrected formula verification');
    const S = qa.bet_units;
    const P = qa.payout_units;
    const correctedNet = 1.5 * P - S;
    const reportedNet = qa.net_units;
    
    // Should match within floating point precision
    if (Math.abs(correctedNet - reportedNet) > 0.001) {
      throw new Error(`Formula mismatch: calculated ${correctedNet}, reported ${reportedNet}`);
    }
    console.log(`   Bet units (S): ${S}`);
    console.log(`   Payout units (P): ${P}`);  
    console.log(`   Calculated net (1.5*P - S): ${correctedNet}`);
    console.log(`   Reported net: ${reportedNet}`);
    console.log(`   ✓ Formula correct`);
    
    // Test 4: Verify QA field calculations
    console.log('✅ Test 4: QA field calculations');
    const expectedStakeOnWins = P / 2;
    const expectedEffectiveP = S > 0 ? expectedStakeOnWins / S : 0;
    const expectedEV = 3 * expectedEffectiveP - 1;
    
    if (Math.abs(qa.stake_on_wins - expectedStakeOnWins) > 0.001) {
      throw new Error(`stake_on_wins mismatch: expected ${expectedStakeOnWins}, got ${qa.stake_on_wins}`);
    }
    if (Math.abs(qa.effective_p - expectedEffectiveP) > 0.001) {
      throw new Error(`effective_p mismatch: expected ${expectedEffectiveP}, got ${qa.effective_p}`);
    }
    if (Math.abs(qa.expected_ev_per_unit_at_p - expectedEV) > 0.001) {
      throw new Error(`expected_ev_per_unit_at_p mismatch: expected ${expectedEV}, got ${qa.expected_ev_per_unit_at_p}`);
    }
    console.log(`   stake_on_wins: ${qa.stake_on_wins} (expected: ${expectedStakeOnWins}) ✓`);
    console.log(`   effective_p: ${qa.effective_p.toFixed(4)} (expected: ${expectedEffectiveP.toFixed(4)}) ✓`);
    console.log(`   expected_ev_per_unit_at_p: ${qa.expected_ev_per_unit_at_p.toFixed(4)} (expected: ${expectedEV.toFixed(4)}) ✓`);
    
    // Test 5: Verify insurance stats use corrected net
    console.log('✅ Test 5: Insurance stats consistency');
    const statsNet = result.debug.insuranceStats.insuranceNetUnits;
    if (Math.abs(statsNet - reportedNet) > 0.001) {
      throw new Error(`Insurance stats net mismatch: stats=${statsNet}, qa=${reportedNet}`);
    }
    console.log(`   Insurance stats net: ${statsNet}`);
    console.log(`   QA net: ${reportedNet}`);
    console.log(`   ✓ Consistent`);
    
    console.log('\n🎉 All tests passed! Insurance P&L calculation fix is working correctly.');
    
    // Show a before/after comparison
    const oldNet = P - S;
    console.log('\n📊 Before/After Comparison:');
    console.log(`   Old formula (P - S): ${oldNet}`);
    console.log(`   New formula (1.5*P - S): ${correctedNet}`);
    console.log(`   Difference: ${correctedNet - oldNet}`);
    
    return {
      passed: true,
      insuranceStats: result.debug.insuranceStats,
      insuranceQA: result.debug.insurance_qa
    };
  } finally {
    try {
      fs.unlinkSync(manifestPath);
    } catch (e) {
      // Ignore cleanup errors
    }
    try {
      fs.unlinkSync(outputPath);
    } catch (e) {
      // Ignore cleanup errors
    }
    try {
      fs.rmdirSync(tempDir);
    } catch (e) {
      // Ignore cleanup errors
    }
  }
}

if (require.main === module) {
  try {
    testInsuranceFix();
    process.exit(0);
  } catch (error) {
    console.error('❌ Test failed:', error.message);
    process.exit(1);
  }
}

module.exports = { testInsuranceFix };
