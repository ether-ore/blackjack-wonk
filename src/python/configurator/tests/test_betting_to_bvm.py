#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for betting policy to BVM transpiler

Tests each family of betting policies to ensure correct transpilation to BVM format.
"""

import json
import unittest
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from transpilers.betting_to_bvm import transpile_betting_policy_to_bvm


class TestBettingToBVM(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(__file__).parent
        self.goldens_dir = self.test_dir / "goldens"
        self.repo_root = Path(__file__).resolve().parents[4]
        self.rules_dir = self.repo_root / "data" / "rules" / "betting" / "policy"

    def load_policy(self, filename: str):
        """Load a betting policy from the rules directory"""
        with open(self.rules_dir / filename, "r") as f:
            return json.load(f)

    def load_golden(self, filename: str):
        """Load a golden BVM file"""
        with open(self.goldens_dir / filename, "r") as f:
            return json.load(f)

    def save_golden(self, bvm: dict, filename: str):
        """Save a BVM as golden file for reference"""
        self.goldens_dir.mkdir(exist_ok=True)
        with open(self.goldens_dir / filename, "w") as f:
            json.dump(bvm, f, indent=2, sort_keys=True)

    def test_flat_betting_transpile(self):
        """Test flat betting policy transpilation"""
        policy = self.load_policy("flat_betting.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "flat")
        self.assertEqual(bvm["flat"]["units"], 1)
        self.assertEqual(bvm["on_push"], "no_change")

        # Verify table limits
        self.assertEqual(bvm["table_limits"]["min_units"], 1)
        self.assertEqual(bvm["table_limits"]["max_units"], 100)

        # Save as golden for future reference
        self.save_golden(bvm, "flat_betting_bvm.json")

    def test_martingale_transpile(self):
        """Test Martingale policy transpilation"""
        policy = self.load_policy("martingale.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "progression")
        self.assertEqual(bvm["on_push"], "repeat_last")

        # Verify progression structure
        self.assertIn("progression", bvm)
        progression = bvm["progression"]

        # Check state initialization
        self.assertEqual(progression["state"]["base_units"], 1)
        self.assertEqual(progression["state"]["prev_bet"], 0)
        self.assertEqual(progression["state"]["current_step"], 0)

        # Check transitions exist
        self.assertIn("pre_round", progression)
        self.assertIn("transitions", progression)
        self.assertIn("on_win", progression["transitions"])
        self.assertIn("on_loss", progression["transitions"])

        self.save_golden(bvm, "martingale_bvm.json")

    def test_labouchere_transpile(self):
        """Test Labouchere policy transpilation"""
        policy = self.load_policy("labouchere_strategy.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "progression")

        # Verify progression structure
        progression = bvm["progression"]

        # Check sequence initialization
        self.assertEqual(progression["state"]["sequence"], [1, 2, 3, 4])
        self.assertEqual(progression["state"]["max_sequence_length"], 64)

        # Check rounding configuration
        self.assertEqual(bvm["rounding"]["mode"], "ceil")

        self.save_golden(bvm, "labouchere_bvm.json")

    def test_pct_progression_rounding_normalization(self):
        """Percentage progression should normalize rounding configuration."""
        policy = self.load_policy("plus_fifty_percent.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "progression")
        self.assertIn("progression", bvm)
        self.assertEqual(bvm["rounding"]["mode"], "ceil")

        pre_round_actions = bvm["progression"]["pre_round"]
        rounding_actions = [action for action in pre_round_actions if "round_units" in action]
        self.assertTrue(rounding_actions, "Expected a round_units action in pre_round")
        self.assertEqual(rounding_actions[0]["round_units"]["mode"], "ceil")

        policy_without_rounding = dict(policy)
        policy_without_rounding.pop("rounding", None)
        bvm_default_rounding = transpile_betting_policy_to_bvm(policy_without_rounding)

        self.assertEqual(bvm_default_rounding["rounding"]["mode"], "floor")
        default_rounding_actions = [
            action for action in bvm_default_rounding["progression"]["pre_round"] if "round_units" in action
        ]
        self.assertTrue(default_rounding_actions, "Expected a round_units action when rounding omitted")
        self.assertEqual(default_rounding_actions[0]["round_units"]["mode"], "floor")

    def test_clb_state_machine_transpile(self):
        """Test CLB state machine policy transpilation"""
        policy = self.load_policy("clb_strategy.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "state_machine")

        # Verify state machine structure
        state_machine = bvm["state_machine"]
        self.assertEqual(state_machine["initial"], "W1")

        # Check states
        states = state_machine["states"]
        self.assertIn("W1", states)
        self.assertIn("L2", states)
        self.assertIn("W5", states)

        # Check W5 has special clb40 calculation
        w5_state = states["W5"]
        self.assertIn("bet_units", w5_state)
        self.assertEqual(
            w5_state["bet_units"],
            {"formula": {"expression": "total_loss * 0.40 / betting_unit_size"}},
        )

        # Check transitions
        self.assertEqual(w5_state["transitions"]["win"], "W1")
        self.assertEqual(w5_state["transitions"]["loss"], "L2")

        self.save_golden(bvm, "clb_bvm.json")

    def test_wizard_state_machine_transpile(self):
        """Wizard betting should transpile to a generic formula-backed state machine."""
        policy = self.load_policy("ace_five_wizofodds.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "state_machine")

        state_machine = bvm["state_machine"]
        self.assertEqual(state_machine["initial"], "BETTING")
        self.assertEqual(
            state_machine["states"]["BETTING"]["bet_units"],
            {
                "formula": {
                    "expression": "if(count <= 1, 1, min(previous_bet * 2 / betting_unit_size, progression_cap_units))"
                }
            },
        )
        self.assertEqual(state_machine["states"]["BETTING"]["transitions"]["win"], "BETTING")
        self.assertEqual(state_machine["states"]["BETTING"]["transitions"]["loss"], "BETTING")
        self.assertNotIn("defaults", bvm)

    def test_wizard_preset_transpile_carries_internal_cap(self):
        """Named WOO presets should carry a policy-local progression cap into BVM defaults."""
        policy = self.load_policy("ace_five_wizofodds_1to32.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "state_machine")
        self.assertEqual(bvm["defaults"]["unit_cap"], 32)
        self.assertEqual(
            bvm["state_machine"]["states"]["BETTING"]["bet_units"],
            {
                "formula": {
                    "expression": "if(count <= 1, 1, min(previous_bet * 2 / betting_unit_size, progression_cap_units))"
                }
            },
        )

    def test_kelly_placeholder_transpile(self):
        """Test Kelly/count-based policy creates bucket spread placeholder"""
        # Create a mock kelly policy
        kelly_policy = {
            "version": "v1",
            "mode": "kelly_ko",  # Non-standard mode to trigger bucket_spread
            "name": "Kelly KO",
            "key": "kelly_ko",
            "table_limits": {"min_units": 1, "max_units": 100},
        }

        bvm = transpile_betting_policy_to_bvm(kelly_policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "bucket_spread")

        # Verify bucket spread structure
        bucket_spread = bvm["bucket_spread"]
        self.assertEqual(bucket_spread["input_var"], "true_count")

        # Check default bucket
        buckets = bucket_spread["buckets"]
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0]["units"], 1)
        self.assertIsNone(buckets[0]["min"])
        self.assertIsNone(buckets[0]["max"])

        self.save_golden(bvm, "kelly_ko_placeholder_bvm.json")

    def test_kelly_full_transpile(self):
        """Test full Kelly policy transpilation"""
        kelly_policy = {
            "version": "v1",
            "mode": "kelly",
            "name": "Full Kelly Betting",
            "key": "kelly_full",
            "fraction": 1.0,
            "edge_table": {
                "-2": -0.005,
                "-1": -0.002,
                "0": 0.000,
                "1": 0.005,
                "2": 0.010,
                "3": 0.015,
                "4": 0.020,
                "5": 0.025,
                "6": 0.025,
            },
            "rounding": "floor_to_units",
            "table_limits": {"min_units": 1, "max_units": 100},
        }

        bvm = transpile_betting_policy_to_bvm(kelly_policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "bucket_spread")

        # Verify Kelly mode is enabled
        bucket_spread = bvm["bucket_spread"]
        self.assertTrue(bucket_spread["kelly_mode"])

        # Verify Kelly parameters
        kelly_params = bucket_spread["kelly_params"]
        self.assertEqual(kelly_params["fraction"], 1.0)
        self.assertEqual(kelly_params["fractional_kelly"], 1.0)
        self.assertEqual(kelly_params["edge_per_tc"], 0.005)
        self.assertEqual(kelly_params["edge_slope"], 0.005)
        self.assertEqual(kelly_params["base_variance"], 1.3)
        self.assertEqual(kelly_params["variance_tc_multiplier"], 0.02)
        # Verify edge table is present
        self.assertIn("edge_table", kelly_params)

        # Verify input variable is true_count for Kelly
        self.assertEqual(bucket_spread["input_var"], "true_count")

        self.save_golden(bvm, "kelly_full_bvm.json")

    def test_kelly_running_count_input(self):
        """Kelly policies can override the count input variable"""
        kelly_policy = {
            "version": "v1",
            "mode": "kelly",
            "name": "Running Count Kelly",
            "key": "kelly_running_count",
            "fraction": 0.75,
            "kelly_input_var": "running_count",
            "edge_table": {"-1": -0.002, "0": 0.0, "1": 0.006},
            "table_limits": {"min_units": 1, "max_units": 100},
        }

        bvm = transpile_betting_policy_to_bvm(kelly_policy)
        bucket_spread = bvm["bucket_spread"]

        self.assertTrue(bucket_spread["kelly_mode"])
        self.assertEqual(bucket_spread["input_var"], "running_count")
        self.assertEqual(bucket_spread["kelly_params"]["fraction"], 0.75)

    def test_kelly_half_transpile(self):
        """Test half Kelly policy transpilation"""
        kelly_policy = {
            "version": "v1",
            "mode": "kelly",
            "name": "Half Kelly Betting",
            "key": "kelly_half",
            "fraction": 0.5,
            "rounding": "floor_to_units",
            "table_limits": {"min_units": 1, "max_units": 100},
        }

        bvm = transpile_betting_policy_to_bvm(kelly_policy)

        # Verify basic structure
        self.assertEqual(bvm["bvm_version"], "1.0")
        self.assertEqual(bvm["kind"], "bucket_spread")

        # Verify Kelly mode is enabled
        bucket_spread = bvm["bucket_spread"]
        self.assertTrue(bucket_spread["kelly_mode"])

        # Verify Kelly parameters
        kelly_params = bucket_spread["kelly_params"]
        self.assertEqual(kelly_params["fraction"], 0.5)
        self.assertEqual(kelly_params["fractional_kelly"], 0.5)

        self.save_golden(bvm, "kelly_half_bvm.json")

    def test_bvm_schema_validation(self):
        """Test that generated BVM objects validate against schema"""
        try:
            from jsonschema import validate
            import jsonschema
        except ModuleNotFoundError:
            self.skipTest("jsonschema package not available in environment")
            return

        # Load BVM schema
        schema_path = Path(__file__).parent.parent / "schemas" / "betting_vm.v1.json"
        with open(schema_path, "r") as f:
            bvm_schema = json.load(f)

        # Test flat betting BVM validation
        policy = self.load_policy("flat_betting.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        try:
            validate(bvm, bvm_schema)
        except jsonschema.ValidationError as e:
            self.fail(f"Generated flat betting BVM failed schema validation: {e}")

        # Test martingale BVM validation
        policy = self.load_policy("martingale.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        try:
            validate(bvm, bvm_schema)
        except jsonschema.ValidationError as e:
            self.fail(f"Generated martingale BVM failed schema validation: {e}")

        policy = self.load_policy("ace_five_wizofodds.v1.json")
        bvm = transpile_betting_policy_to_bvm(policy)

        try:
            validate(bvm, bvm_schema)
        except jsonschema.ValidationError as e:
            self.fail(f"Generated Wizard BVM failed schema validation: {e}")

if __name__ == "__main__":
    unittest.main()
