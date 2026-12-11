import copy
import unittest
from clean_room_ojtrta.result_provenance import (
    digest, job_binding, seal_result, verify_result, verify_manifest
)

class ResultProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"config_sha256": "config-A", "source_binding": {"files": {"engine": "source-A"}},
                         "phase": "alignment", "seeds": [101]}
        self.protocol = {"name": "fixture", "horizon": 2}
        self.scenario = {"axis": "users", "value": 2}
        self.binding = job_binding(self.manifest, self.protocol, self.scenario, 101)
        self.payload = {"seed": 101, "protocol": self.protocol, "scenario": self.scenario,
                        "metrics": {"cost": 1.25}}
        self.sealed = seal_result(self.payload, self.binding)
    def test_valid_roundtrip(self):
        import json
        verify_result(json.loads(json.dumps(self.sealed)), self.binding)
    def test_legacy_rejected(self):
        with self.assertRaises(ValueError):
            verify_result(self.payload, self.binding)
    def test_changed_source_config_phase_rejected(self):
        for field, value in [("config_sha256","config-B"), ("phase","other"),
                             ("source_binding",{"files":{"engine":"source-B"}})]:
            with self.subTest(field=field):
                m = {**self.manifest, field:value}
                with self.assertRaises(ValueError):
                    verify_result(self.sealed, job_binding(m,self.protocol,self.scenario,101))
    def test_changed_horizon_scenario_seed_rejected(self):
        for p,s,n in [({**self.protocol,"horizon":3},self.scenario,101),
                      (self.protocol,{"axis":"users","value":3},101),
                      (self.protocol,self.scenario,102)]:
            with self.assertRaises(ValueError):
                verify_result(self.sealed,job_binding(self.manifest,p,s,n))
    def test_tampered_payload_rejected(self):
        r=copy.deepcopy(self.sealed); r["metrics"]["cost"]=0.01
        with self.assertRaises(ValueError):
            verify_result(r,self.binding)
    def test_manifest_preserved(self):
        verify_manifest(self.manifest, copy.deepcopy(self.manifest))
        with self.assertRaises(ValueError):
            verify_manifest(self.manifest,{**self.manifest,"phase":"other"})
    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            digest({"cost":float("nan")})
    def test_identity_rejected_even_if_resealed(self):
        r=seal_result({**self.payload,"seed":102},self.binding)
        with self.assertRaises(ValueError):
            verify_result(r,self.binding)
    def test_closed_source_gate_cannot_release_cached_entry(self):
        import tempfile
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from clean_room_ojtrta import formal_60cell
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            manifest=root/"manifest.json"
            manifest.write_text('{"old":"manifest"}')
            cached=root/"manifest_paired_results"
            cached.mkdir()
            result=cached/"fixture.result.json"
            result.write_text('{"old":"result"}')
            args=["formal_60cell","--project-root",td,"--config",str(root/"config.json"),
                  "--manifest",str(manifest),"--execute"]
            with patch.object(sys,"argv",args), patch.object(formal_60cell,"load_config"), \
                 patch.object(formal_60cell,"assert_formal_execution_allowed"), \
                 patch.object(formal_60cell,"run_paired_episode") as solver:
                with self.assertRaisesRegex(RuntimeError,"source-bound RNG"):
                    formal_60cell.main()
                solver.assert_not_called()
            self.assertEqual(manifest.read_text(),'{"old":"manifest"}')
            self.assertEqual(result.read_text(),'{"old":"result"}')

    def test_actual_source_binding_changes_and_missing_file_fails(self):
        import tempfile
        from pathlib import Path
        from clean_room_ojtrta.result_provenance import source_binding
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            names=["clean_room_ojtrta/solver.py",
                   "runs/ocm_v1_fullgrid_dev_20261110_b/source/engine.py",
                   "diagnostics/ocm_core_20261124/ojtrta_protocol_gate.json",
                   "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json",
                   "diagnostics/ocm_core_20261124/validate_ojtrta_protocol_gate.py",
                   "acceptance_contract.json","protocol.json","papers/supp1-3581531.pdf",
                   "config.json"]
            for name in names:
                p=root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(name)
            base=source_binding(root,root/"config.json")
            self.assertEqual(len(base["files"]),8)
            (root/names[0]).write_text("changed")
            self.assertNotEqual(base,source_binding(root,root/"config.json"))
            (root/"papers/supp1-3581531.pdf").unlink()
            with self.assertRaises(FileNotFoundError):
                source_binding(root,root/"config.json")
