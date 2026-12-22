"""Source setup for the standalone Muse-Glimmer Metal engine."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup
from strata_control import shape_engine


class GlimmerMacSetup(unittest.TestCase):
    @mock.patch.object(setup, "CONTROL", False)
    @mock.patch.object(setup, "move_over_old_layout")
    @mock.patch.object(setup, "mac_setup", side_effect=AssertionError("wrong Mac installer"))
    @mock.patch.object(setup, "mac_glimmer_setup", return_value=0)
    @mock.patch("strata_control.private_files.adopt_user_defaults")
    @mock.patch("strata_control.childenv.quiet_crash_env")
    def test_source_dispatch(self, quiet, defaults, glimmer, legacy, move):
        with mock.patch.object(setup.sys, "platform", "darwin"), \
                mock.patch.object(sys, "argv", ["setup.py", "--family", "glimmer", "--build"]):
            self.assertEqual(setup.main(), 0)
        self.assertTrue(glimmer.call_args.args[0].build)

    def test_standalone_metal_project(self):
        # Stop at configure. No files or compiler are needed.
        class Configured(Exception):
            pass

        with mock.patch.object(setup.sys, "platform", "darwin"), \
                mock.patch.object(setup, "engine_src", return_value=Path("engine")), \
                mock.patch.object(setup, "home", return_value=Path("terminal")), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.object(Path, "mkdir"), \
                mock.patch.object(setup.shutil, "which", side_effect=lambda name: name), \
                mock.patch.object(setup, "run", side_effect=Configured) as run, \
                mock.patch.object(setup, "say"), self.assertRaises(Configured):
            setup.build_shape_engine(shape_engine.GLIMMER_SHAPE, {}, False)
        cmd = run.call_args.args[0]
        self.assertEqual(Path(cmd[cmd.index("-S") + 1]), Path("engine/src/glimmer"))
        self.assertIn("-DSTRATA_ENABLE_METAL=ON", cmd)
