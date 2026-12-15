import json
import pathlib
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agent_core.aircraft_profile import DEFAULT_REACTIVE_POLICY_TUNING
from agent_core.control_sequence import CONTROL_CHANNELS
from agent_core.policy_artifacts import (
    DEFAULT_TEMPLATE_REGISTRY_PATH,
    PolicyTemplateRegistry,
)
from data_collection.policy_pipeline.annotations import load_annotation_bundle
from data_collection.policy_pipeline.dataset import (
    _record_category,
    build_session_dataset,
    qwen_dpo_rows,
    qwen_sft_rows,
)
from data_collection.policy_pipeline.induction import (
    EpisodeDemonstration,
    _causal_baseline_controls,
    _text_target,
    induce_policy_candidates,
)
from data_collection.policy_pipeline.records import (
    CanonicalTrainingRecord,
    PolicyCandidate,
)
from data_collection.policy_pipeline.schema import (
    CanonicalSession,
    ChannelSpec,
    PolicyGrid,
    QualityReport,
    TimedVectorSample,
)
from data_collection.policy_pipeline.segmenter import DecisionEpisode

NO_ACTION = {
    "schema_version": 1,
    "kind": "no_action",
    "reason": "keep the active policy",
}

TEMPLATE = {
    "schema_version": 1,
    "kind": "template",
    "template_id": "hold_wings_level",
    "template_version": 1,
    "parameters": {"duration_s": 8.0},
}

INLINE = {
    "schema_version": 1,
    "kind": "inline",
    "policy": {
        "schema_version": 2,
        "tick_hz": 10,
        "name": "inline_hold",
        "baseline": [0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 1, 0],
        "stages": [
            {
                "name": "hold",
                "controls": {
                    "set_roll_cmd": {
                        "kind": "feedback",
                        "state": "roll_deg",
                        "target": 0.0,
                        "kp": 0.025,
                        "min": -0.2,
                        "max": 0.2,
                    }
                },
                "duration_ticks": 20,
            }
        ],
        "on_complete": [0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 1, 0],
    },
}


def _candidate() -> PolicyCandidate:
    return PolicyCandidate(
        candidate_id="candidate-1",
        template_id="hold_wings_level",
        artifact=TEMPLATE,
        wire_policy=None,
        metrics=None,
        confidence=1.0,
        accepted=True,
    )


def _record(
    record_id: str,
    *,
    category: str,
    target: dict,
    score: float | None,
    comparison_key: str = "same-context",
    registry_id: str = "control-primitives-v1",
    tuning_id: str = "xp11-default-c172sp-reactive-v1",
    compiler_version: str = "policy-compiler-v1",
) -> CanonicalTrainingRecord:
    return CanonicalTrainingRecord(
        record_id=record_id,
        session_id=f"session-{record_id}",
        episode_id=f"episode-{record_id}",
        split="train",
        input={"decision_context": {"phase": "initial_climb"}},
        target=target,
        supervision={"direct_event_score": score},
        quality={"category": category, "comparison_key": comparison_key},
        provenance={
            "template_registry_id": registry_id,
            "reactive_tuning_id": tuning_id,
            "policy_compiler_version": compiler_version,
        },
    )


class AnnotationAlignmentTests(unittest.TestCase):
    def test_media_interval_maps_to_session_time_and_event_score_is_preserved(self) -> None:
        sidecar = {
            "schema_version": "1.2",
            "source_session_id": "session-1",
            "time_base": "media",
            "project_id": "project-1",
            "media": {"duration_seconds": 100.0},
            "participant_metadata": {
                "participant_id": "student-7",
                "instructor_id": "instructor-2",
            },
            "dimension_scores": {
                "communication": {"score": 4, "comment": "clear callouts"}
            },
            "annotations": [
                {
                    "id": "annotation-1",
                    "start_time": 10.0,
                    "end_time": 20.0,
                    "source_event_id": "event-source-1",
                    "competency_flags": {"communication": 1},
                    "video_event": "engine failure response",
                }
            ],
        }
        marks = (
            {
                "kind": "event_start",
                "event_id": "engine_failure",
                "event_instance_id": "event-instance-1",
                "event_label": "Engine failure",
                "elapsed_us": 11_000_000,
            },
            {
                "kind": "event_end",
                "event_id": "engine_failure",
                "event_instance_id": "event-instance-1",
                "source_event_id": "event-source-1",
                "score": 4.5,
                "elapsed_us": 21_000_000,
            },
        )
        session = CanonicalSession(
            session_dir=pathlib.Path("session-1"),
            session_id="session-1",
            manifest={},
            summary={},
            setup={},
            control_channels=(),
            state_channels=(),
            controls=(),
            states=(),
            instructor_marks=marks,
            annotations=(sidecar,),
            metadata={
                "video_manifest": {
                    "start_request_elapsed_us": 1_000_000,
                    "stop_request_elapsed_us": 101_000_000,
                }
            },
        )

        bundle = load_annotation_bundle(session)

        self.assertEqual(bundle.participant_metadata["participant_id"], "student-7")
        self.assertEqual(len(bundle.annotations), 1)
        annotation = bundle.annotations[0]
        self.assertEqual(annotation.start_elapsed_us, 11_000_000)
        self.assertEqual(annotation.end_elapsed_us, 21_000_000)
        self.assertEqual(annotation.alignment_source, "video_manifest")
        self.assertEqual(annotation.alignment_confidence, 0.95)
        self.assertEqual(annotation.competency_flags["communication"], 1)
        self.assertEqual(bundle.instructor_events[0].score, 4.5)
        self.assertEqual(bundle.session_dimension_scores[0]["score"], 4.0)
        self.assertNotIn(
            "annotation_event_alignment_low",
            {issue.code for issue in bundle.issues},
        )


class DatasetGateTests(unittest.TestCase):
    def test_build_report_uses_injected_aircraft_tuning_compatibility(self) -> None:
        raw = json.loads(DEFAULT_TEMPLATE_REGISTRY_PATH.read_text(encoding="utf-8"))
        tuning_id = "test-b738-reactive-v1"
        raw["calibrations"][tuning_id] = raw["calibrations"].pop(
            DEFAULT_REACTIVE_POLICY_TUNING.tuning_id
        )
        raw["tuning_compatibility"] = {
            tuning_id: {"aircraft_icao": ["B738"]}
        }
        registry = PolicyTemplateRegistry(raw)
        tuning = replace(DEFAULT_REACTIVE_POLICY_TUNING, tuning_id=tuning_id)
        session = CanonicalSession(
            session_dir=pathlib.Path("synthetic"),
            session_id="synthetic",
            manifest={"aircraft": {"icao": "b738"}},
            summary={},
            setup={},
            control_channels=(),
            state_channels=(),
            controls=(),
            states=(),
        )

        with (
            patch(
                "data_collection.policy_pipeline.dataset.evaluate_session_quality",
                return_value=QualityReport(trainable=True, issues=()),
            ),
            patch(
                "data_collection.policy_pipeline.dataset.build_policy_grid",
                return_value=object(),
            ),
            patch(
                "data_collection.policy_pipeline.dataset.build_decision_episodes",
                return_value=[],
            ),
        ):
            default_result = build_session_dataset(
                session,
                dataset_salt="test-salt",
                include_maintenance_candidates=False,
            )
            result = build_session_dataset(
                session,
                dataset_salt="test-salt",
                include_maintenance_candidates=False,
                registry=registry,
                tuning=tuning,
            )

        self.assertEqual(result.records, ())
        self.assertFalse(default_result.report["runtime_policy_compatible"])
        self.assertEqual(result.report["aircraft_icao"], "B738")
        self.assertTrue(result.report["runtime_policy_compatible"])
        self.assertEqual(result.report["template_registry_id"], registry.registry_id)
        self.assertEqual(result.report["reactive_tuning_id"], tuning_id)

    def test_runtime_incompatible_aircraft_is_forced_to_review(self) -> None:
        common = {
            "session_trainable": True,
            "annotation_blocked": False,
            "selected": _candidate(),
            "event_incomplete": False,
            "allow_unscored_sft": False,
            "runtime_compatible": False,
        }

        positive_category, positive_reasons = _record_category(
            direct_score=5.0,
            **common,
        )
        negative_category, negative_reasons = _record_category(
            direct_score=1.0,
            **common,
        )

        self.assertEqual(positive_category, "review")
        self.assertEqual(negative_category, "review")
        self.assertIn("policy_runtime_incompatible", positive_reasons)
        self.assertIn("policy_runtime_incompatible", negative_reasons)

    def test_allow_unscored_sft_only_admits_a_missing_score(self) -> None:
        common = {
            "session_trainable": True,
            "annotation_blocked": False,
            "selected": _candidate(),
            "event_incomplete": False,
            "allow_unscored_sft": True,
        }

        missing_category, missing_reasons = _record_category(
            direct_score=None,
            **common,
        )
        neutral_category, neutral_reasons = _record_category(
            direct_score=3.0,
            **common,
        )

        self.assertEqual(missing_category, "sft")
        self.assertNotIn("neutral_instructor_score", missing_reasons)
        self.assertEqual(neutral_category, "review")
        self.assertIn("neutral_instructor_score", neutral_reasons)

        invalid_negative, invalid_reasons = _record_category(
            session_trainable=False,
            annotation_blocked=False,
            selected=_candidate(),
            direct_score=1.0,
            event_incomplete=False,
            allow_unscored_sft=False,
        )
        self.assertEqual(invalid_negative, "review")
        self.assertIn("session_quality_failed", invalid_reasons)
        self.assertIn("low_instructor_score", invalid_reasons)

    def test_sft_export_rejects_invalid_supervision_targets(self) -> None:
        invalid_targets = {
            "inline": INLINE,
            "unresolved": {"schema_version": 1, "kind": "unresolved"},
            "unknown-template": {
                **TEMPLATE,
                "template_id": "unknown_template",
            },
            "wrong-version": {
                **TEMPLATE,
                "template_version": 999,
            },
            "invalid-parameters": {
                **TEMPLATE,
                "parameters": {"duration_s": 99999.0},
            },
        }

        for record_id, target in invalid_targets.items():
            with self.subTest(record_id=record_id):
                record = _record(
                    record_id,
                    category="sft",
                    target=target,
                    score=5.0,
                )
                with self.assertRaisesRegex(ValueError, record_id):
                    list(qwen_sft_rows((record,)))

    def test_sft_export_requires_current_policy_provenance(self) -> None:
        valid = _record("valid", category="sft", target=NO_ACTION, score=5.0)

        rows = list(qwen_sft_rows((valid,)))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["record_id"], "valid")

        stale_records = (
            _record(
                "stale-registry",
                category="sft",
                target=NO_ACTION,
                score=5.0,
                registry_id="obsolete-registry",
            ),
            _record(
                "stale-tuning",
                category="sft",
                target=NO_ACTION,
                score=5.0,
                tuning_id="obsolete-reactive-tuning",
            ),
            _record(
                "stale-compiler",
                category="sft",
                target=NO_ACTION,
                score=5.0,
                compiler_version="obsolete-compiler",
            ),
        )
        for stale in stale_records:
            with self.subTest(record_id=stale.record_id), self.assertRaisesRegex(
                ValueError,
                stale.record_id,
            ):
                list(qwen_sft_rows((stale,)))

    def test_dpo_requires_matching_context_and_sufficient_score_margin(self) -> None:
        chosen = _record(
            "chosen",
            category="sft",
            target=NO_ACTION,
            score=5.0,
        )
        matching_rejected = _record(
            "rejected",
            category="negative",
            target=TEMPLATE,
            score=1.0,
        )
        wrong_context = _record(
            "wrong-context",
            category="negative",
            target=TEMPLATE,
            score=1.0,
            comparison_key="different-context",
        )

        rows = list(qwen_dpo_rows((chosen, matching_rejected, wrong_context)))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["chosen_record_id"], "chosen")
        self.assertEqual(rows[0]["metadata"]["rejected_record_id"], "rejected")

        wrong_tuning = _record(
            "wrong-tuning",
            category="negative",
            target=TEMPLATE,
            score=1.0,
            tuning_id="different-tuning",
        )
        with self.assertRaisesRegex(ValueError, "wrong-tuning"):
            list(qwen_dpo_rows((chosen, wrong_tuning)))

        identical_target = _record(
            "identical-target",
            category="negative",
            target=NO_ACTION,
            score=1.0,
        )
        self.assertEqual(list(qwen_dpo_rows((chosen, identical_target))), [])

        insufficient_margin = _record(
            "neutral-rejected",
            category="negative",
            target=TEMPLATE,
            score=3.0,
        )
        self.assertEqual(list(qwen_dpo_rows((chosen, insufficient_margin))), [])

    def test_dpo_export_rejects_invalid_policy_before_pairing(self) -> None:
        chosen = _record(
            "chosen-valid",
            category="sft",
            target=NO_ACTION,
            score=5.0,
        )
        corrupt = _record(
            "corrupt-negative",
            category="negative",
            target={**TEMPLATE, "parameters": {}},
            score=1.0,
        )

        with self.assertRaisesRegex(ValueError, "corrupt-negative"):
            list(qwen_dpo_rows((chosen, corrupt)))


class PolicyInductionIntegrityTests(unittest.TestCase):
    def test_compound_instruction_targets_do_not_cross_contaminate(self) -> None:
        text = (
            "Climb on heading 090 at 75 knots with 10 degrees of bank "
            "and vertical speed 500 fpm"
        )
        self.assertEqual(_text_target(text, "target_airspeed_kts"), 75.0)
        self.assertEqual(_text_target(text, "target_heading_deg"), 90.0)
        self.assertEqual(_text_target(text, "target_vertical_speed_fpm"), 500.0)

    def test_duration_counts_the_final_control_tick(self) -> None:
        demonstration = EpisodeDemonstration(
            elapsed_us=(0, 100_000, 200_000),
            snapshots=(),
            reference_controls=(),
            raw_controls=(),
            tick_hz=10,
        )
        self.assertEqual(demonstration.duration_s, 0.3)

    def test_causal_baseline_never_uses_future_control_window(self) -> None:
        channels = tuple(
            ChannelSpec(index, name, "continuous", True)
            for index, name in enumerate(CONTROL_CHANNELS)
        )
        before = np.asarray([0.1, -0.2, 0.0, 0.4, 0.0, 0.0, 1.0, 0.0])
        after = np.asarray([0.8, 0.7, 0.0, 0.9, 0.0, 0.0, 1.0, 0.0])
        session = CanonicalSession(
            session_dir=pathlib.Path("synthetic"),
            session_id="synthetic",
            manifest={"sampling": {"control_hz": 20, "max_gap_periods": 3}},
            summary={},
            setup={},
            control_channels=channels,
            state_channels=(),
            controls=(
                TimedVectorSample(
                    seq=0,
                    elapsed_us=0,
                    t_ms=0,
                    values=before,
                    valid=np.ones(before.shape, dtype=np.bool_),
                ),
                TimedVectorSample(
                    seq=1,
                    elapsed_us=50_000,
                    t_ms=50,
                    values=after,
                    valid=np.ones(after.shape, dtype=np.bool_),
                ),
            ),
            states=(),
        )

        baseline_us, baseline = _causal_baseline_controls(session, 25_000)

        self.assertEqual(baseline_us, 0)
        self.assertEqual(baseline["set_pitch_cmd"], 0.1)
        self.assertEqual(baseline["set_roll_cmd"], -0.2)

    def test_excluded_tick_prevents_automatic_no_action_label(self) -> None:
        elapsed_us = np.arange(0, 600_000, 100_000, dtype=np.int64)
        controls = np.tile(
            np.asarray([0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 1.0, 0.0]),
            (len(elapsed_us), 1),
        )
        control_valid = np.ones(controls.shape, dtype=np.bool_)
        control_valid[2, 0] = False
        state_names = (
            "altitude_ft",
            "airspeed_kts",
            "ground_speed_kts",
            "vertical_speed_fpm",
            "pitch_deg",
            "roll_deg",
            "heading_true_deg",
        )
        states = np.tile(
            np.asarray([1000.0, 75.0, 74.0, 0.0, 2.0, 0.0, 90.0]),
            (len(elapsed_us), 1),
        )
        grid = PolicyGrid(
            tick_hz=10,
            elapsed_us=elapsed_us,
            control_names=CONTROL_CHANNELS,
            state_names=state_names,
            controls=controls,
            control_valid=control_valid,
            states=states,
            state_valid=np.ones(states.shape, dtype=np.bool_),
        )
        channel_specs = tuple(
            ChannelSpec(index, name, "continuous", True)
            for index, name in enumerate(CONTROL_CHANNELS)
        )
        raw_baseline = controls[0].copy()
        session = CanonicalSession(
            session_dir=pathlib.Path("synthetic"),
            session_id="synthetic",
            manifest={"sampling": {"control_hz": 20, "max_gap_periods": 3}},
            summary={},
            setup={},
            control_channels=channel_specs,
            state_channels=(),
            controls=(
                TimedVectorSample(
                    seq=0,
                    elapsed_us=0,
                    t_ms=0,
                    values=raw_baseline,
                    valid=np.ones(raw_baseline.shape, dtype=np.bool_),
                ),
            ),
            states=(),
        )
        episode = DecisionEpisode(
            episode_id="episode-1",
            session_id="synthetic",
            decision_elapsed_us=0,
            context_start_us=0,
            demonstration_start_us=0,
            demonstration_end_us=600_000,
            boundary_sources=("no_action_candidate",),
            boundary_confidence=1.0,
            candidate_kind="no_action_candidate",
        )

        result = induce_policy_candidates(
            session,
            grid,
            episode,
            previous_policy=NO_ACTION,
        )

        self.assertIsNone(result.selected)
        self.assertEqual(result.diagnostics["skipped_ticks"], 1)
        self.assertIn("supervision_ticks_excluded", result.candidates[0].rejection_reasons)
        self.assertIn(
            "stateful_policy_continuation_unverified",
            result.candidates[0].rejection_reasons,
        )


if __name__ == "__main__":
    unittest.main()
