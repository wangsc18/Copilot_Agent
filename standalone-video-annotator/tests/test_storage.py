from __future__ import annotations

import hashlib
import io
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.storage import ProjectStore, StorageError

FAKE_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"video-payload" * 20


class ProjectStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProjectStore(Path(self.temporary.name), max_upload_bytes=1024 * 1024)

    def create_project(self, name: str = "演练视频.mp4") -> dict:
        return self.store.create_project(
            io.BytesIO(FAKE_MP4),
            len(FAKE_MP4),
            name,
            "测试项目",
            "video/mp4",
        )

    def test_create_project_records_portable_media_metadata(self) -> None:
        record = self.create_project("../演练视频.mp4")
        project = record["project"]
        video = project["video"]

        self.assertEqual(record["schema_version"], "1.2")
        self.assertEqual(project["source_type"], "uploaded_video")
        self.assertEqual(project["time_base"], "media")
        self.assertEqual(
            project["participant_metadata"],
            {
                "participant_id": "",
                "training_stage": "",
                "experience_level": "",
                "instructor_id": "",
                "crew_role": "",
            },
        )
        self.assertEqual(video["original_name"], "演练视频.mp4")
        self.assertEqual(video["sha256"], hashlib.sha256(FAKE_MP4).hexdigest())
        self.assertTrue(
            (Path(self.temporary.name) / "projects" / project["id"] / "video.mp4").is_file()
        )
        self.assertEqual(self.store.list_projects()[0]["annotation_count"], 0)

    def test_participant_metadata_supports_partial_updates_and_clearing(self) -> None:
        record = self.create_project()
        project_id = record["project"]["id"]

        updated = self.store.update_project(
            project_id,
            {
                "participant_metadata": {
                    "participant_id": "  STU-001  ",
                    "training_stage": "  基础训练  ",
                    "crew_role": " PF ",
                }
            },
        )
        metadata = updated["project"]["participant_metadata"]
        self.assertEqual(metadata["participant_id"], "STU-001")
        self.assertEqual(metadata["training_stage"], "基础训练")
        self.assertEqual(metadata["crew_role"], "PF")
        self.assertEqual(metadata["experience_level"], "")

        updated = self.store.update_project(
            project_id,
            {"participant_metadata": {"experience_level": "80 flight hours"}},
        )
        metadata = updated["project"]["participant_metadata"]
        self.assertEqual(metadata["participant_id"], "STU-001")
        self.assertEqual(metadata["experience_level"], "80 flight hours")

        cleared = self.store.update_project(
            project_id,
            {"participant_metadata": {"training_stage": "  "}},
        )
        self.assertEqual(cleared["project"]["participant_metadata"]["training_stage"], "")

    def test_participant_metadata_validation_is_atomic(self) -> None:
        project_id = self.create_project()["project"]["id"]
        original = self.store.get_project(project_id)

        invalid_payloads = (
            {"participant_metadata": "STU-001"},
            {"participant_metadata": {"unknown": "value"}},
            {"participant_metadata": {"participant_id": 1}},
            {"participant_metadata": {"crew_role": "x" * 101}},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(StorageError):
                self.store.update_project(project_id, payload)
            self.assertEqual(self.store.get_project(project_id), original)

    def test_rejects_spoofed_or_unsupported_video(self) -> None:
        with self.assertRaisesRegex(StorageError, "扩展名"):
            self.store.create_project(io.BytesIO(b"x"), 1, "clip.exe", "x", "video/mp4")
        with self.assertRaisesRegex(StorageError, "内容"):
            self.store.create_project(io.BytesIO(b"not-a-video"), 11, "clip.mp4", "x", "video/mp4")
        project_dirs = list((Path(self.temporary.name) / "projects").iterdir())
        self.assertEqual(project_dirs, [])

    def test_annotation_crud_validates_time_and_flags(self) -> None:
        record = self.create_project()
        project_id = record["project"]["id"]
        self.store.update_project(project_id, {"duration_seconds": 30})
        payload = {
            "start_time": 2.25,
            "end_time": 8.75,
            "competency_flags": {
                "communication": 1,
                "leadership_teamwork": 0,
                "situation_awareness": None,
                "problem_solving": 1,
            },
            "video_event": "出现异常",
            "objective_evidence": "学员主动复述信息",
            "competency_reasoning": "信息闭环完整",
            "ideal_discussion": "继续交叉检查",
            "comment": "兼容字段",
        }
        annotation = self.store.add_annotation(project_id, payload)
        self.assertEqual(annotation["competency_flags"]["communication"], 1)

        updated = self.store.update_annotation(
            project_id,
            annotation["id"],
            {"objective_evidence": "更新后的证据"},
        )
        self.assertEqual(updated["objective_evidence"], "更新后的证据")
        self.assertEqual(updated["start_time"], 2.25)

        with self.assertRaisesRegex(StorageError, "超出视频时长"):
            self.store.add_annotation(project_id, {**payload, "end_time": 31})
        with self.assertRaisesRegex(StorageError, "只能为"):
            self.store.add_annotation(
                project_id,
                {**payload, "competency_flags": {"communication": 2}},
            )

        self.store.delete_annotation(project_id, annotation["id"])
        self.assertEqual(self.store.get_project(project_id)["evaluation"]["annotations"], [])

    def test_concurrent_annotation_writes_do_not_lose_data(self) -> None:
        project_id = self.create_project()["project"]["id"]
        self.store.update_project(project_id, {"duration_seconds": 120})

        def add(index: int) -> None:
            self.store.add_annotation(
                project_id,
                {
                    "start_time": float(index),
                    "end_time": float(index) + 0.5,
                    "competency_flags": {},
                },
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(add, range(24)))

        annotations = self.store.get_project(project_id)["evaluation"]["annotations"]
        self.assertEqual(len(annotations), 24)

    def test_multiple_store_instances_share_an_interprocess_lock(self) -> None:
        project_id = self.create_project()["project"]["id"]
        self.store.update_project(project_id, {"duration_seconds": 120})
        second_store = ProjectStore(Path(self.temporary.name), max_upload_bytes=1024 * 1024)

        def add(index: int) -> None:
            store = self.store if index % 2 == 0 else second_store
            store.add_annotation(
                project_id,
                {
                    "start_time": float(index),
                    "end_time": float(index) + 0.5,
                    "competency_flags": {},
                },
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(add, range(20)))
        self.assertEqual(len(self.store.get_project(project_id)["evaluation"]["annotations"]), 20)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits are not available on Windows")
    def test_project_files_are_private_by_default(self) -> None:
        project_id = self.create_project()["project"]["id"]
        project_dir = Path(self.temporary.name) / "projects" / project_id
        self.assertEqual(project_dir.stat().st_mode & 0o777, 0o700)
        self.assertEqual((project_dir / "video.mp4").stat().st_mode & 0o777, 0o600)
        self.assertEqual((project_dir / "project.json").stat().st_mode & 0o777, 0o600)

    def test_overall_scoring_keeps_annotations(self) -> None:
        project_id = self.create_project()["project"]["id"]
        evaluation = self.store.update_evaluation(
            project_id,
            {
                "instructor_name": "A01",
                "dimension_scores": {
                    "communication": {"score": 4, "comment": "表达清晰"},
                },
                "overall_comment": "表现稳定",
            },
        )
        self.assertEqual(evaluation["dimension_scores"]["communication"]["score"], 4)
        self.assertEqual(evaluation["instructor_name"], "A01")


if __name__ == "__main__":
    unittest.main()
