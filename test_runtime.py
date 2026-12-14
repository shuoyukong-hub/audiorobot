"""Configuration tests that need no models or local installation."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_local


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).absolute()
        template = run_local.ROOT / "runtime.example.json"
        (self.root / template.name).write_bytes(template.read_bytes())
        for stub in (patch.object(run_local, "ROOT", self.root), patch.dict(os.environ, {}, clear=True)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_sane_defaults_without_private_config(self):
        env = run_local.runtime_environment()
        self.assertEqual(env["COMBOT_HOST"], "127.0.0.1")
        self.assertEqual(env["COMBOT_BIND_HOST"], "127.0.0.1")
        self.assertEqual(env["COMBOT_MEMORY_MODE"], "personal_rag")
        self.assertEqual(env["COMBOT_MEMORY_V2"], "1")
        self.assertEqual(env["COMBOT_TRIPLE_REFINE"], "1")
        for key in run_local.PATH_KEYS:
            self.assertTrue(Path(env[key]).is_relative_to(self.root), key)

    def test_override_precedence(self):
        overrides = {"COMBOT_MEMORY_MODE": "summary", "COMBOT_DATA_DIR": "state"}
        (self.root / "runtime.local.json").write_text(json.dumps(overrides), encoding="utf-8-sig")
        os.environ["COMBOT_MEMORY_MODE"] = "fixed"
        env = run_local.runtime_environment()
        self.assertEqual(env["COMBOT_MEMORY_MODE"], "fixed")
        self.assertEqual(Path(env["COMBOT_DATA_DIR"]), self.root / "state")
        self.assertEqual(Path(env["COMBOT_PROJECT"]), self.root)
        self.assertNotIn("COMBOT_DATA_DIR", os.environ)

    def test_check_does_not_create_state_or_require_disabled_worker(self):
        env = run_local.runtime_environment()
        missed = list(run_local.missing_resources(env))
        self.assertIn(env["COMBOT_MANDARIN_PYTHON"], missed)
        self.assertIn(str(self.root / "vector_db" / "chunks.pkl"), missed)
        env["COMBOT_MANDARIN_ENABLED"] = "0"
        self.assertNotIn(env["COMBOT_MANDARIN_PYTHON"], run_local.missing_resources(env))
        self.assertFalse((self.root / "local_state").exists())
