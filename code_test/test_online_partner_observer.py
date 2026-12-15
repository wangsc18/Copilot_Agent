import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agent_core.copilot_state_monitor import XPlaneStateReader
from agent_core.partner_observer import PartnerObserver, TASKS
from code_test.test_state_monitor_inputs import FakeClient


class TestOnlineObserver(unittest.TestCase):
    def test_live_window_to_logged_comparison(self):
        xp = FakeClient()
        reader = XPlaneStateReader(xp, observe_partner=True)
        xp.numeric_values.update({"sim/time/paused": 0, "sim/time/is_in_replay": 0,
                                  "sim/aircraft/engine/acf_num_engines": 1})
        end = time.time()
        samples = []
        for i in range(41):
            xp.numeric_values[reader.DREF_ALTITUDE] = 4000 + i
            xp.numeric_values[reader.DREF_PARTNER_ROLL] = i / 100
            xp.numeric_values["sim/cockpit2/engine/actuators/throttle_ratio"] = .5 + i / 100
            reader.read().timestamp_s = end - 10 + i * .25
            samples.append(reader.partner_sample)
        lines = []
        observer = PartnerObserver(lambda seconds: samples, lines.append)
        client = Mock()
        def answer(**payload):
            context = json.loads(payload["messages"][1]["content"])
            self.assertNotIn("expected", context)
            self.assertEqual(context["history_s"], 10)
            self.assertFalse(payload["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            facts = ({"altitude_trend": "increase", "bank_side": "left_bank", "bank_evolution": "small_change",
                      "airspeed_trend": "small_change", "pitch_trend": "small_change"}
                     if "altitude_trend" in payload["extra_body"]["structured_outputs"]["json"]["properties"]["facts"]["properties"]
                     else {"roll_activity": "recorded_change", "bank_response": "small_change",
                           "power_activity": "increase", "joint_observation": "power_increase_during_climb"})
            raw = json.dumps({"status": "known", "answer": "Recorded.", "facts": facts})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw), finish_reason="stop")])
        client.chat.completions.create.side_effect = answer
        for task in TASKS:
            self.assertTrue(observer._probe(client, task))
            item = json.loads(lines[-1].split(" ", 1)[1])
            self.assertTrue(item["correct"], item)
            self.assertEqual(item["evidence"]["roll_input"]["delta"], .4)
            self.assertGreaterEqual(item["age_s"], 0)
        client.chat.completions.create.side_effect = ConnectionError()
        observer._probe(client, TASKS[0])
        self.assertIn('"request_error"', lines[-1])
