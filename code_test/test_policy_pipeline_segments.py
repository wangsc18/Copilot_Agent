from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_collection.policy_pipeline.config import PipelineConfig
from data_collection.policy_pipeline.context import build_causal_context
from data_collection.policy_pipeline.schema import (
    CanonicalSession,
    ChannelSpec,
    TimedVectorSample,
)
from data_collection.policy_pipeline.segmenter import (
    build_decision_episodes,
    build_maintenance_candidates,
    detect_decision_boundaries,
)

CONTROL_CHANNELS = (
    ChannelSpec(0, "set_pitch_cmd", "continuous", True),
    ChannelSpec(1, "set_roll_cmd", "continuous", True),
    ChannelSpec(2, "set_gear", "discrete", True),
)
STATE_NAMES = (
    "altitude_ft",
    "airspeed_kts",
    "ground_speed_kts",
    "vertical_speed_fpm",
    "pitch_deg",
    "roll_deg",
    "heading_true_deg",
)
STATE_CHANNELS = tuple(
    ChannelSpec(index, name, "continuous", True)
    for index, name in enumerate(STATE_NAMES)
)


def _sample(seq: int, elapsed_us: int, values: list[float]) -> TimedVectorSample:
    vector = np.asarray(values, dtype=np.float64)
    return TimedVectorSample(
        seq=seq,
        elapsed_us=elapsed_us,
        t_ms=elapsed_us // 1_000,
        values=vector,
        valid=np.ones(vector.shape, dtype=np.bool_),
    )


def _session(
    *,
    duration_s: int = 12,
    changing: bool = True,
    marks: tuple[dict, ...] = (),
    transcript: tuple[dict, ...] = (),
) -> CanonicalSession:
    controls = []
    for seq in range(duration_s * 10 + 1):
        time_s = seq / 10.0
        pitch = 0.4 if changing and time_s >= 3.0 else 0.0
        gear = 0.0 if changing and time_s >= 7.0 else 1.0
        controls.append(_sample(seq, int(time_s * 1_000_000), [pitch, 0.0, gear]))
    states = [
        _sample(
            second,
            second * 1_000_000,
            [
                100.0 + second,
                75.0,
                74.0,
                100.0,
                3.0,
                0.0,
                90.0,
            ],
        )
        for second in range(duration_s + 1)
    ]
    return CanonicalSession(
        session_dir=Path("synthetic-session"),
        session_id="synthetic-session",
        manifest={"task_text": "Maintain a stable climb"},
        summary={},
        setup={"training_subject": "basic attitude flying"},
        control_channels=CONTROL_CHANNELS,
        state_channels=STATE_CHANNELS,
        controls=tuple(controls),
        states=tuple(states),
        instructor_marks=marks,
        transcript=transcript,
    )


class CausalContextTests(unittest.TestCase):
    def test_context_uses_only_information_available_at_decision(self) -> None:
        session = _session(
            marks=(
                {
                    "kind": "event_start",
                    "event_name": "engine_failure",
                    "elapsed_us": 9_000_000,
                    "end_elapsed_us": 12_000_000,
                    "score": 5,
                    "instructor_comment": "future supervision",
                },
            ),
            transcript=(
                {"utterance_id": "past", "end_elapsed_us": 9_500_000, "text": "level off"},
                {"utterance_id": "future", "end_elapsed_us": 11_000_000, "text": "future"},
            ),
        )
        context = build_causal_context(
            session,
            10_000_000,
            previous_policy={
                "elapsed_us": 8_000_000,
                "template_id": "hold_heading",
                "outcome": "future-only",
            },
        )

        self.assertEqual(set(context.state_summaries), {"2s", "5s", "10s", "30s"})
        self.assertEqual(
            context.state_summaries["2s"]["current"]["altitude_ft"],
            110.0,
        )
        self.assertEqual([item["utterance_id"] for item in context.past_dialogue], ["past"])
        self.assertEqual(context.observable_events[0]["status"], "active")
        self.assertNotIn("end_elapsed_us", context.observable_events[0])
        self.assertNotIn("score", context.observable_events[0])
        self.assertNotIn("instructor_comment", context.observable_events[0])
        self.assertEqual(context.task["task_text"], "Maintain a stable climb")
        self.assertEqual(context.task["training_subject"], "basic attitude flying")
        self.assertNotIn("outcome", context.previous_policy or {})

    def test_context_pairs_event_marks_without_leaking_evaluation(self) -> None:
        session = _session(
            marks=(
                {"kind": "session_start", "elapsed_us": 0},
                {
                    "kind": "event_start",
                    "event_id": "engine_failure",
                    "event_instance_id": "event-1",
                    "event_label": "Engine failure",
                    "elapsed_us": 5_000_000,
                },
                {
                    "kind": "event_end",
                    "event_id": "engine_failure",
                    "event_instance_id": "event-1",
                    "elapsed_us": 7_000_000,
                    "score": 2,
                    "incomplete": True,
                },
            )
        )

        active = build_causal_context(session, 6_000_000)
        completed = build_causal_context(session, 8_000_000)

        self.assertEqual(len(active.observable_events), 1)
        self.assertEqual(active.observable_events[0]["status"], "active")
        self.assertNotIn("end_elapsed_us", active.observable_events[0])
        self.assertEqual(len(completed.observable_events), 1)
        self.assertEqual(completed.observable_events[0]["status"], "completed")
        self.assertEqual(completed.observable_events[0]["end_elapsed_us"], 7_000_000)
        self.assertNotIn("score", completed.observable_events[0])
        self.assertNotIn("incomplete", completed.observable_events[0])


class DecisionSegmentationTests(unittest.TestCase):
    def test_boundaries_fuse_marks_dialogue_controls_configuration_and_phase(self) -> None:
        base = _session(
            marks=(
                {
                    "kind": "event_start",
                    "event_name": "engine_failure",
                    "elapsed_us": 5_000_000,
                },
            ),
            transcript=(
                {
                    "utterance_id": "u-1",
                    "speaker": "instructor",
                    "end_elapsed_us": 5_150_000,
                },
            ),
        )
        session = SimpleNamespace(
            **base.__dict__,
            phase_labels=(
                {"elapsed_us": 1_000_000, "phase": "climb"},
                {"elapsed_us": 9_000_000, "phase": "cruise"},
            ),
        )

        boundaries = detect_decision_boundaries(session)
        by_source = {
            source: boundary
            for boundary in boundaries
            for source in boundary.sources
        }
        self.assertIn("continuous_control_change", by_source)
        self.assertIn("configuration_change", by_source)
        self.assertIn("phase_change", by_source)
        self.assertIn("instructor_event_start", by_source)
        self.assertIn("dialogue_end", by_source)
        self.assertIs(
            by_source["instructor_event_start"],
            by_source["dialogue_end"],
        )
        self.assertEqual(by_source["instructor_event_start"].elapsed_us, 5_150_000)

    def test_episodes_are_causal_variable_length_and_bounded(self) -> None:
        config = PipelineConfig(
            max_episode_duration_s=3.0,
            steady_window_s=100.0,
            no_action_min_stable_s=2.0,
        )
        session = _session(duration_s=10, changing=False)
        episodes = build_decision_episodes(session, config=config)

        self.assertEqual(
            [(item.demonstration_start_us, item.demonstration_end_us) for item in episodes],
            [
                (0, 3_000_000),
                (3_000_000, 6_000_000),
                (6_000_000, 9_000_000),
                (9_000_000, 10_000_000),
            ],
        )
        for episode in episodes:
            self.assertEqual(episode.decision_elapsed_us, episode.demonstration_start_us)
            self.assertLessEqual(episode.duration_s, 3.0)
            self.assertGreaterEqual(episode.duration_s, 1.0)
            self.assertLessEqual(episode.context_start_us, episode.decision_elapsed_us)

    def test_stable_windows_propose_no_action_without_assigning_ground_truth(self) -> None:
        config = PipelineConfig(
            max_episode_duration_s=12.0,
            steady_window_s=100.0,
            continuation_candidate_interval_s=4.0,
            no_action_min_stable_s=2.0,
        )
        session = _session(duration_s=12, changing=False)
        episodes = build_decision_episodes(session, config=config)
        candidates = build_maintenance_candidates(session, episodes, config=config)

        self.assertTrue(candidates)
        self.assertTrue(all(item.candidate_kind == "no_action_candidate" for item in candidates))
        self.assertTrue(
            all(item.boundary_sources == ("no_action_candidate",) for item in candidates)
        )


if __name__ == "__main__":
    unittest.main()
