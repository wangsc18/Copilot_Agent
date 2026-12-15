import io
import os
import sys
import tempfile
import threading
import traceback
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from external_agent_chat_ui import main


class AgentRunLogTest(unittest.TestCase):
    def test_launch_logs_stdout_worker_stderr_and_startup_exception(self):
        def run():
            print("[jev_route] recorded")
            print("[secret_check] sample-secret-value")

            def worker():
                print("[control_runtime_event] applied \u8bb0\u5f55")
                try:
                    raise RuntimeError("worker error sample")
                except RuntimeError:
                    traceback.print_exc()
                sys.stdout.write("partial line")

            thread = threading.Thread(target=worker, name="test_control")
            thread.start()
            thread.join()

        console = io.StringIO()
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "COPILOT_AGENT_LOG_DIR": directory, "TYPESAFE_API_KEY": "sample-secret-value",
        }), patch("external_agent_chat_ui.load_env_files"), redirect_stdout(console), redirect_stderr(errors):
            with patch("external_agent_chat_ui.ExternalAgentChatApp", return_value=SimpleNamespace(run=run)):
                self.assertEqual(main(), 0)
            with patch("external_agent_chat_ui.ExternalAgentChatApp", side_effect=RuntimeError("startup sample")):
                with self.assertRaisesRegex(RuntimeError, "startup sample"):
                    main()
            paths = list(Path(directory).glob("agent-*.log"))
            self.assertEqual(len(paths), 2)
            contents = "\n".join(path.read_text(encoding="utf-8") for path in paths)
            for message in ("[jev_route]", "[control_runtime_event]", "worker error sample", "startup sample", "partial line", "[test_control]", "\u8bb0\u5f55"):
                self.assertIn(message, contents)
            self.assertNotIn("sample-secret-value", contents)
            self.assertIn("[REDACTED]", contents)
            self.assertIn("[jev_route]", console.getvalue())
            self.assertIn("worker error sample", errors.getvalue())
            self.assertIs(sys.stdout, console)
            self.assertIs(sys.stderr, errors)


if __name__ == "__main__":
    unittest.main()
