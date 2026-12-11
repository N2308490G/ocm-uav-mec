from __future__ import annotations

import copy
import unittest

from clean_room_ojtrta.config import (
    OJTRTAConfig,
    ProtocolGateError,
    assert_formal_execution_allowed,
)
from clean_room_ojtrta.tests.common import ROOT, config, config_dict, formalized_config_dict
from clean_room_ojtrta.config import load_config


class ConfigGateTests(unittest.TestCase):
    def test_synthetic_config_is_valid_but_not_formal(self) -> None:
        cfg = config()
        self.assertEqual(cfg.execution_mode, "synthetic_unit_test")
        self.assertEqual(cfg.number_suav, 4)
        self.assertAlmostEqual(cfg.suav_energy_per_cycle_j, 8.2e-9)
        with self.assertRaises(ProtocolGateError):
            cfg.assert_publication_provenance()

    def test_wrong_suav_energy_coefficient_is_rejected(self) -> None:
        data = config_dict()
        data["suav_energy_per_cycle_j"] = 8.2e-27
        with self.assertRaises(ValueError):
            OJTRTAConfig.from_dict(data)

    def test_reserved_final_seed_is_rejected(self) -> None:
        data = config_dict()
        data["initialization"]["seeds"] = [86111001]
        with self.assertRaises(ValueError):
            OJTRTAConfig.from_dict(data)

    def test_formal_mode_remains_machine_blocked(self) -> None:
        cfg = OJTRTAConfig.from_dict(formalized_config_dict())
        with self.assertRaises(ProtocolGateError):
            assert_formal_execution_allowed(cfg, ROOT)

    def test_unfilled_formal_template_cannot_parse(self) -> None:
        template = ROOT / "clean_room_ojtrta/configs/ojtrta_formal_confirmed.template.json"
        with self.assertRaises((TypeError, ValueError)):
            load_config(template)


if __name__ == "__main__":
    unittest.main()

