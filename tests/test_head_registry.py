"""The shipped head registry makes default-on a presence decision, not an env guess.

A fresh checkout has no ``models/`` directory, so every head must stay off
there.  A release with the shipped artifacts must run them without every
caller remembering six `REBAR_*` switches.  These tests pin that contract and
keep the registry the single list of switches and artifact paths.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tool_system"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from organ import head_registry as H  # noqa: E402


def _touch(root: Path, rel: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


class RegistryContractTest(unittest.TestCase):
    def test_every_entry_is_a_shipped_models_artifact(self):
        envs, paths = [], []
        for name, entry in H.HEADS.items():
            self.assertTrue(entry["path"].startswith("models/"), name)
            self.assertTrue(entry["env"], name)
            self.assertTrue((ROOT / entry["organ"]).is_file(), name)
            envs.append(entry["env"])
            paths.append(entry["path"])
        self.assertEqual(len(envs), len(set(envs)))
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn("REBAR_ARG_HEAD", envs)
        self.assertIn("REBAR_NEURAL_ROUTE", envs)
        self.assertIn("REBAR_TOOLSET_SELECT", envs)
        self.assertIn("REBAR_METHOD_SELECT", envs)
        self.assertIn("REBAR_MT_PLANNER", envs)

    def test_missing_checkpoint_keeps_a_head_off(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(H.head_enabled("argument_head", Path(tmp)))
            self.assertFalse(H.shipped_available("argument_head", Path(tmp)))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            _touch(Path(tmp), H.HEADS["argument_head"]["path"])
            self.assertTrue(H.head_enabled("argument_head", Path(tmp)))

    def test_explicit_switch_beats_presence(self):
        with tempfile.TemporaryDirectory() as tmp:
            _touch(Path(tmp), H.HEADS["toolset_selector"]["path"])
            with mock.patch.dict(os.environ,
                                 {"REBAR_TOOLSET_SELECT": "0"}, clear=True):
                self.assertFalse(H.head_enabled("toolset_selector", Path(tmp)))
            with mock.patch.dict(os.environ,
                                 {"REBAR_TOOLSET_SELECT": "off"}, clear=True):
                self.assertFalse(H.head_enabled("toolset_selector", Path(tmp)))
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertTrue(H.head_enabled("toolset_selector", Path(tmp)))
        with mock.patch.dict(os.environ,
                             {"REBAR_MT_PLANNER": "1"}, clear=True):
            # Forcing on is the organ loader's fallback path; it must not be
            # rewritten to off just because no local artifact exists.
            self.assertTrue(H.head_enabled("mt_planner", Path("/nonexistent")))

    def test_method_choice_head_defaults_on_when_shipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            _touch(Path(tmp), H.HEADS["method_choice_head"]["path"])
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertTrue(H.head_enabled("method_choice_head", Path(tmp)))
            env = {}
            H.apply_defaults(env, Path(tmp))
            self.assertEqual(env.get("REBAR_METHOD_CHOICE_HEAD"), "1")

    def test_checkpoint_path_prefers_the_env_override(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ,
                                {"REBAR_ARG_HEAD_WEIGHTS": "/x/y.pt"},
                                clear=True):
            self.assertEqual(H.checkpoint_path("argument_head", Path(tmp)),
                             "/x/y.pt")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                H.checkpoint_path("argument_head", Path(tmp)),
                str(Path(tmp) / H.HEADS["argument_head"]["path"]))

    def test_apply_defaults_enables_only_shipped_and_keeps_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _touch(Path(tmp), H.HEADS["argument_head"]["path"])
            env = {}
            changed = H.apply_defaults(env, Path(tmp))
            self.assertEqual(env.get("BFCL_ARG_HEAD"), "1")
            self.assertEqual(changed["BFCL_ARG_HEAD"], "1")
            self.assertNotIn("REBAR_MT_PLANNER", env)

            env["REBAR_MT_PLANNER"] = "0"
            _touch(Path(tmp), H.HEADS["mt_planner"]["path"])
            H.apply_defaults(env, Path(tmp))
            self.assertEqual(env["REBAR_MT_PLANNER"], "0")

    def test_apply_defaults_is_a_noop_without_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {}
            changed = H.apply_defaults(env, Path(tmp))
            self.assertEqual(env, {})
            self.assertEqual(changed, {})

    def test_mt_planner_default_checkpoint_is_not_a_scratch_path(self):
        from organ.mt_plan import DEFAULT_CKPT
        self.assertEqual(Path(DEFAULT_CKPT).relative_to(ROOT),
                         Path("models/mt_planner/mt_planner.pt"))


if __name__ == "__main__":
    unittest.main()
