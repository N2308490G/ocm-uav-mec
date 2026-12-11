"""Config-only regression tests; no controller or scientific seed execution."""
import unittest
from unittest.mock import patch
from clean_room_ojtrta.config import OJTRTAConfig, ProtocolGateError
from clean_room_ojtrta.protocols import protocol_a
from clean_room_ojtrta.paired_evaluation import run_paired_episode
from clean_room_ojtrta.tests.common import config_dict, formalized_config_dict, ROOT


class AdmissionContract(unittest.TestCase):
    def test_malformed_inputs_fail_at_parse(self):
        cases = [
            (("channel", "common_random_numbers"), "false"),
            (("initialization", "seeds"), [123, 123]),
            (("initialization", "boundary_rule"), "unsupported_fixture"),
            (("cycles_per_bit", "dependence"), "dependent_fixture"),
            (("suav_energy_per_cycle_j",), float("nan")),
            (("initialization", "seeds"), [-1, 2]),
            (("initialization", "seeds"), [1.5, 2]),
            (("initialization", "seeds"), [True, 2]),
            (("initialization", "seeds"), [123]),
            (("initialization", "user_spatial_distribution"), "unsupported"),
            (("initialization", "initial_heading_distribution"), "unsupported"),
            (("cycles_per_bit", "seed"), -1),
            (("cycles_per_bit", "repetitions"), 1.5),
            (("gamma_energy",), float("nan")),
            (("channel", "noise_dbm"), float("inf")),
            (("cycles_per_bit", "provenance", "evidence_sha256"), "z" * 64),
            (("cycles_per_bit", "distribution"), "fixed"),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                data = config_dict()
                target = data
                for part in key[:-1]:
                    target = target[part]
                target[key[-1]] = value
                with self.assertRaises(ValueError):
                    OJTRTAConfig.from_dict(data)

    def test_valid_fixture_still_parses(self):
        cfg = OJTRTAConfig.from_dict(config_dict())
        self.assertEqual(cfg.initialization.seeds, (101, 102))
        self.assertTrue(cfg.channel.common_random_numbers)

    def test_direct_formal_pair_cannot_bypass_gate(self):
        cfg = OJTRTAConfig.from_dict(formalized_config_dict())
        with patch("clean_room_ojtrta.paired_evaluation.assert_formal_execution_allowed", side_effect=ProtocolGateError("test gate")) as guard, patch("clean_room_ojtrta.paired_evaluation.OJTRTASolver") as solver:
            with self.assertRaisesRegex(ProtocolGateError, "test gate"):
                run_paired_episode(cfg, protocol_a(), 40, 101, 20.0, str(ROOT))
            guard.assert_called_once()
            solver.assert_not_called()

    def test_source_gate_pass_alone_not_enough(self):
        cfg = OJTRTAConfig.from_dict(formalized_config_dict())
        with patch("clean_room_ojtrta.paired_evaluation.assert_formal_execution_allowed", return_value={"gate_closed": True}), patch("clean_room_ojtrta.paired_evaluation.OJTRTASolver") as solver:
            with self.assertRaisesRegex(ProtocolGateError, "admission pending"):
                run_paired_episode(cfg, protocol_a(), 40, 101, 20.0, str(ROOT))
            solver.assert_not_called()
