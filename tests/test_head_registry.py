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
        self.assertIn("REBAR_BFCL_FUNCTION_PLANNER", envs)
        self.assertIn("BFCL_ARG_HEAD", envs)
        self.assertIn("BFCL_NEURAL_ROUTE", envs)
        self.assertIn("REBAR_TOOLSET_SELECT", envs)
        self.assertIn("REBAR_METHOD_SELECT", envs)
        self.assertIn("REBAR_MT_PLANNER", envs)

    def test_missing_checkpoint_keeps_a_head_off(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(H.head_enabled("function_planner", Path(tmp)))
            self.assertFalse(H.shipped_available("function_planner", Path(tmp)))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            _touch(Path(tmp), H.HEADS["function_planner"]["path"])
            self.assertTrue(H.head_enabled("function_planner", Path(tmp)))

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

    def test_local_decision_heads_are_opt_in_even_when_shipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            local_heads = ("conversation_head",
                           "clause_scope_head", "reference_source_head",
                           "actionability_head")
            for name in local_heads:
                _touch(Path(tmp), H.HEADS[name]["path"])
            with mock.patch.dict(os.environ, {}, clear=True):
                for name in local_heads:
                    self.assertFalse(H.head_enabled(name, Path(tmp)))
            env = {}
            H.apply_defaults(env, Path(tmp))
            for name in local_heads:
                self.assertNotIn(H.HEADS[name]["env"], env)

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
                                {"REBAR_FUNCTION_PLANNER_CKPT": "/x/y.pt"},
                                clear=True):
            self.assertEqual(H.checkpoint_path("function_planner", Path(tmp)),
                             "/x/y.pt")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                H.checkpoint_path("function_planner", Path(tmp)),
                str(Path(tmp) / H.HEADS["function_planner"]["path"]))

    def test_apply_defaults_enables_only_shipped_and_keeps_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _touch(Path(tmp), H.HEADS["function_planner"]["path"])
            _touch(Path(tmp), H.HEADS["argument_head"]["path"])
            env = {}
            changed = H.apply_defaults(env, Path(tmp))
            self.assertEqual(env.get("REBAR_BFCL_FUNCTION_PLANNER"), "1")
            self.assertEqual(env.get("BFCL_ARG_HEAD"), "1")
            self.assertNotIn("REBAR_MT_PLANNER", env)
            self.assertEqual(env.get("REBAR_BFCL_SCHEMA_DECODER_MODE"),
                             "fallback")
            self.assertEqual(changed["REBAR_BFCL_FUNCTION_PLANNER"], "1")

            env["REBAR_MT_PLANNER"] = "0"
            _touch(Path(tmp), H.HEADS["mt_planner"]["path"])
            H.apply_defaults(env, Path(tmp))
            self.assertEqual(env["REBAR_MT_PLANNER"], "0")

            env2 = {"REBAR_BFCL_SCHEMA_DECODER_MODE": "replace"}
            H.apply_defaults(env2, Path(tmp))
            self.assertEqual(env2["REBAR_BFCL_SCHEMA_DECODER_MODE"], "replace")

    def test_apply_defaults_is_a_noop_without_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {}
            changed = H.apply_defaults(env, Path(tmp))
            self.assertEqual(env, {})
            self.assertEqual(changed, {})

    def test_schema_mode_defaults_to_fallback_with_a_planner(self):
        import bfcl_official as O
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(O._schema_call_decoder_mode(), "fallback")
        with mock.patch.dict(os.environ,
                             {"REBAR_BFCL_FUNCTION_PLANNER": "1",
                              "REBAR_BFCL_SCHEMA_DECODER_MODE": "replace"},
                             clear=True):
            self.assertEqual(O._schema_call_decoder_mode(), "replace")

    def test_harness_switches_follow_the_registry(self):
        import bfcl_official as O
        from bfcl_arguments import _argument_head_on
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True), \
                    mock.patch.object(H, "REPO", Path(tmp)):
                self.assertFalse(O._function_planner_on())
                self.assertFalse(O._schema_call_decoder_on())
                self.assertFalse(_argument_head_on())
                for name in ("function_planner", "schema_call_decoder",
                             "argument_head"):
                    _touch(Path(tmp), H.HEADS[name]["path"])
                # main() applies the registry defaults before the run.
                self.assertFalse(O._function_planner_on())
                H.apply_defaults()
                self.assertTrue(O._function_planner_on())
                self.assertTrue(O._schema_call_decoder_on())
                self.assertTrue(_argument_head_on())

    def test_mt_planner_default_checkpoint_is_not_a_scratch_path(self):
        from organ.mt_plan import DEFAULT_CKPT
        self.assertEqual(Path(DEFAULT_CKPT).relative_to(ROOT),
                         Path("models/mt_planner/mt_planner.pt"))


if __name__ == "__main__":
    unittest.main()
