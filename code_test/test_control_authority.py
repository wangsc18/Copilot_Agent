import pathlib
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.control_authority import ControlRuntimeMode


class TestControlAuthority(unittest.TestCase):
    def test_active_is_the_default_architecture_test_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ControlRuntimeMode.from_env(), ControlRuntimeMode.ACTIVE)

    def test_explicit_shadow_mode_is_still_available(self):
        with patch.dict(os.environ, {"COPILOT_CONTROL_MODE": "shadow"}, clear=True):
            self.assertEqual(ControlRuntimeMode.from_env(), ControlRuntimeMode.SHADOW)


if __name__ == "__main__":
    unittest.main()
