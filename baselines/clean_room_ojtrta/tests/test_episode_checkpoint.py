from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clean_room_ojtrta.episode import run_episode
from clean_room_ojtrta.protocols import EvaluationProtocol
from clean_room_ojtrta.tests.common import SYNTHETIC_CONFIG, config


class EpisodeCheckpointTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_scientific_outputs(self) -> None:
        cfg = config()
        protocol = EvaluationProtocol(
            name="synthetic-two-slot-fixed",
            task_mode="fixed",
            horizon=2,
            data_min_mbit=0.000001,
            data_axis_mbit=0.000001,
        )
        full = run_episode(cfg, SYNTHETIC_CONFIG, protocol, users=3, seed=503)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            partial = run_episode(
                cfg, SYNTHETIC_CONFIG, protocol, users=3, seed=503,
                checkpoint_path=checkpoint, max_new_slots=1,
            )
            self.assertFalse(partial["complete"])
            resumed = run_episode(
                cfg, SYNTHETIC_CONFIG, protocol, users=3, seed=503,
                checkpoint_path=checkpoint,
            )
        self.assertTrue(resumed["complete"])
        for key, value in full["metrics"].items():
            self.assertAlmostEqual(resumed["metrics"][key], value, places=11)
        def scientific_rows(result):
            return [
                {k: v for k, v in row.items() if k not in {"controller_wall_s"}}
                for row in result["rows"]
            ]
        self.assertEqual(scientific_rows(full), scientific_rows(resumed))


if __name__ == "__main__":
    unittest.main()

