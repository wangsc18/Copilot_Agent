import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.utterance_analysis import UtteranceAct, analyze_utterance


class TestUtteranceAnalysis(unittest.TestCase):
    def assert_has(self, text, expected, *, active=False):
        analysis = analyze_utterance(text, has_active_task=active)
        self.assertTrue(
            analysis.has(expected),
            f"{text!r}: expected {expected.value}, got {[item.value for item in analysis.acts]}",
        )
        return analysis

    def test_pure_state_queries_do_not_request_control(self):
        for text in (
            "播报一下现在的高度。",
            "现在多高",
            "请播报当前俯仰",
            "Report the current throttle position",
        ):
            with self.subTest(text=text):
                analysis = self.assert_has(text, UtteranceAct.STATE_QUERY)
                self.assertTrue(analysis.is_pure_state_query)

    def test_non_flight_report_is_not_a_state_query(self):
        analysis = analyze_utterance("报告测试结果")
        self.assertEqual(analysis.acts, frozenset({UtteranceAct.OTHER}))

    def test_navigation_instrument_queries_are_fast_state_queries(self):
        cases = (
            ("请读取 NDB 方位", "adf1"),
            ("Report the current VOR CDI", "vor"),
            ("ILS glideslope status?", "glideslope"),
            ("报告 GPS DME 距离", "gps1"),
            ("当前导航源是什么", "hsi_source"),
            ("What is the OBS course?", "obs"),
            ("NAV receiver signal status?", "nav_receivers"),
        )
        for text, field in cases:
            with self.subTest(text=text):
                analysis = self.assert_has(text, UtteranceAct.STATE_QUERY)
                self.assertTrue(analysis.is_pure_state_query)
                self.assertIn(field, analysis.state_fields)

    def test_localizer_query_is_not_misread_as_aircraft_heading(self):
        analysis = self.assert_has("请读取 ILS 航向道偏差", UtteranceAct.STATE_QUERY)
        self.assertIn("localizer", analysis.state_fields)
        self.assertNotIn("heading_true_deg", analysis.state_fields)

        combined = self.assert_has(
            "报告航向道偏差和当前飞机航向",
            UtteranceAct.STATE_QUERY,
        )
        self.assertIn("localizer", combined.state_fields)
        self.assertIn("heading_true_deg", combined.state_fields)

    def test_control_requests_extract_general_targets(self):
        cases = (
            ("以74节缓慢爬升", "climb", ("airspeed_kts", 74.0)),
            ("爬升并保持80节", "climb", ("airspeed_kts", 80.0)),
            ("到1500英尺就改平", "level_pitch", ("altitude_ft", 1500.0)),
            ("set throttle to 55%", None, ("throttle_ratio", 0.55)),
        )
        for text, goal, target in cases:
            with self.subTest(text=text):
                analysis = self.assert_has(text, UtteranceAct.CONTROL_REQUEST)
                self.assertEqual(analysis.control_goal, goal)
                self.assertIn(target, analysis.targets)

    def test_intent_classification_is_independent_of_target_values(self):
        cases = (
            ("climb while holding 63.5 knots", "airspeed_kts", 63.5),
            ("climb while holding 112 knots", "airspeed_kts", 112.0),
            ("在 2350 英尺改平", "altitude_ft", 2350.0),
            ("maintain 91 knots", "airspeed_kts", 91.0),
            ("set heading 127 degrees", "heading_true_deg", 127.0),
            ("航向调整到 243 度", "heading_true_deg", 243.0),
        )
        for text, field, value in cases:
            with self.subTest(text=text):
                analysis = self.assert_has(text, UtteranceAct.CONTROL_REQUEST)
                self.assertIn((field, value), analysis.targets)

    def test_active_task_turns_corrections_into_updates(self):
        for text in (
            "把目标改成80节",
            "机头太高，稍微压低",
            "不要继续爬升",
            "change the target to 90 knots",
        ):
            with self.subTest(text=text):
                self.assert_has(text, UtteranceAct.CONTROL_UPDATE, active=True)

    def test_explanation_decision_and_negation_never_request_control(self):
        cases = (
            ("我想知道为什么需要压平机头", UtteranceAct.EXPLANATION),
            ("为什么还没到达目标高度？", UtteranceAct.EXPLANATION),
            ("为什么要停止控制？", UtteranceAct.EXPLANATION),
            ("How do I climb?", UtteranceAct.EXPLANATION),
            ("是否应该放起落架", UtteranceAct.DECISION_QUERY),
            ("已经到达目标高度了吗？", UtteranceAct.DECISION_QUERY),
            ("Should I pitch down?", UtteranceAct.DECISION_QUERY),
            ("我不需要压平机头", UtteranceAct.OTHER),
            ("不要放下起落架", UtteranceAct.OTHER),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                analysis = self.assert_has(text, expected, active=True)
                self.assertFalse(analysis.requests_control)

    def test_explanation_containing_cancel_phrase_does_not_cancel(self):
        analysis = analyze_utterance("为什么要停止控制？", has_active_task=True)
        self.assertFalse(analysis.has(UtteranceAct.CANCEL))

    def test_direct_cancel_and_polite_cancel_still_cancel(self):
        for text in ("停止控制", "Can you stop controlling?"):
            with self.subTest(text=text):
                analysis = self.assert_has(text, UtteranceAct.CANCEL, active=True)
                self.assertFalse(analysis.requests_control)

    def test_polite_control_question_remains_a_request(self):
        analysis = self.assert_has("能不能帮我放下起落架", UtteranceAct.CONTROL_REQUEST)
        self.assertIn("set_gear", analysis.control_channels)

    def test_mixed_state_and_control_keeps_both_acts(self):
        analysis = analyze_utterance("报告高度，然后压平机头", has_active_task=True)
        self.assertTrue(analysis.has(UtteranceAct.STATE_QUERY))
        self.assertTrue(analysis.has(UtteranceAct.CONTROL_UPDATE))

    def test_goal_event_requires_an_active_task(self):
        text = "已经到达1500英尺"
        self.assertFalse(analyze_utterance(text).has(UtteranceAct.GOAL_EVENT))
        active = self.assert_has(text, UtteranceAct.GOAL_EVENT, active=True)
        self.assertFalse(active.requests_control)

    def test_goal_event_requires_an_explicit_action_to_update_control(self):
        analysis = analyze_utterance("已经到达1500英尺，请改平", has_active_task=True)
        self.assertTrue(analysis.has(UtteranceAct.GOAL_EVENT))
        self.assertTrue(analysis.has(UtteranceAct.CONTROL_UPDATE))
        self.assertTrue(analysis.requests_control)

    def test_punctuation_and_polite_prefix_do_not_change_control_semantics(self):
        baseline = analyze_utterance("放下起落架")
        polite = analyze_utterance("请帮我放下起落架。")
        self.assertEqual(baseline.control_channels, polite.control_channels)
        self.assertEqual(baseline.requests_control, polite.requests_control)


if __name__ == "__main__":
    unittest.main()
