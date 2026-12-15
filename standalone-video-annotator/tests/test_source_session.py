from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
import uuid
import wave
from pathlib import Path

from app.source_session import (
    SessionValidationError,
    _parse_video_manifest,
    _parse_video_processing,
    parse_source_session,
)
from app.storage import ProjectStore, StorageError

FAKE_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"video" * 20


FAKE_AVI = b'RIFF' + (128).to_bytes(4, 'little') + b'AVI ' + b'video' * 20


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _wav_bytes(frames: int = 160) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(b"\x01\x00" * frames)
    return output.getvalue()


def source_payload(*, include_audio: bool = False) -> tuple[dict, bytes | None]:
    manifest = {
        "schema_version": 1,
        "complete": True,
        "plugin": {"name": "Co-Pilot Adaptive Data Collector", "version": "test"},
        "control_semantics": "profile_ordered_raw_inputs",
        "profile": {"profile_schema_version": 1, "profile_id": "test-profile"},
        "sampling": {"clock": "session_epoch_ms+qpc_elapsed_us"},
        "audio": {"required": False},
        "created_t_ms": 1_800_000_000_000,
    }
    summary = {
        "schema_version": 1,
        "complete": True,
        "collection_valid": True,
        "formal_training_candidate": False,
        "duration_s": 10.0,
    }
    setup = {
        "training_subject_id": "takeoff",
        "training_subject_label": "Takeoff",
        "task_text": "Normal takeoff",
    }
    marks = [
        {"kind": "session_start", "t_ms": 1_800_000_000_000, "elapsed_us": 0, "control_seq": 0},
        {
            "kind": "event_start",
            "event_id": "unstable_roll",
            "event_label": "Unstable roll",
            "t_ms": 1_800_000_001_000,
            "elapsed_us": 1_000_000,
            "control_seq": 20,
        },
        {
            "kind": "event_end",
            "event_id": "unstable_roll",
            "score": 3,
            "incomplete": False,
            "t_ms": 1_800_000_003_000,
            "elapsed_us": 3_000_000,
            "control_seq": 60,
        },
        {
            "kind": "session_end",
            "t_ms": 1_800_000_010_000,
            "elapsed_us": 10_000_000,
            "control_seq": 200,
        },
    ]
    texts = {
        "manifest.json": _json_text(manifest),
        "session_summary.json": _json_text(summary),
        "session_setup_snapshot.json": _json_text(setup),
        "instructor_marks.jsonl": "".join(
            json.dumps(mark, ensure_ascii=False, separators=(",", ":")) + "\n"
            for mark in marks
        ),
    }
    audio_wav: bytes | None = None
    if include_audio:
        frames = 160
        first = 100_000
        last = 110_000
        audio_manifest = {
            "schema_version": 1,
            "capture_valid": True,
            "sample_format": "pcm_s16le",
            "sample_rate_hz": 16_000,
            "channels": 1,
            "frames": frames,
            "duration_us": 10_000,
            "first_elapsed_us": first,
            "last_elapsed_us": last,
            "discontinuities": 0,
            "timestamp_errors": 0,
            "signal_detected": True,
        }
        timing = [
            {"seq": 0, "sample_index": 0, "elapsed_us": first},
            {"seq": 1, "sample_index": frames, "elapsed_us": last},
        ]
        texts["audio_manifest.json"] = _json_text(audio_manifest)
        texts["audio_timing.jsonl"] = "".join(
            json.dumps(item, separators=(",", ":")) + "\n" for item in timing
        )
        audio_wav = _wav_bytes(frames)

    declared = {
        "profile_snapshot.json": "1" * 64,
        "calibration_snapshot.json": "2" * 64,
        "controls.jsonl": "3" * 64,
        "states.jsonl": "4" * 64,
    }
    declared.update(
        {
            filename: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for filename, text in texts.items()
        }
    )
    if audio_wav is not None:
        declared["audio.wav"] = hashlib.sha256(audio_wav).hexdigest()
    checksum_text = "".join(f"{digest}  {name}\n" for name, digest in sorted(declared.items()))
    payload = {
        "session_id": "20260831-220000-000",
        "manifest_text": texts["manifest.json"],
        "session_summary_text": texts["session_summary.json"],
        "session_setup_text": texts["session_setup_snapshot.json"],
        "instructor_marks_text": texts["instructor_marks.jsonl"],
        "checksums_text": checksum_text,
    }
    if include_audio:
        payload["audio_manifest_text"] = texts["audio_manifest.json"]
        payload["audio_timing_text"] = texts["audio_timing.jsonl"]
    return payload, audio_wav


def valid_video_manifest() -> dict:
    return {
        'schema_version': 1,
        'requested': True,
        'capture_valid': True,
        'status': 'attached',
        'stored_filename': 'screen_recording.avi',
        'container': 'avi',
        'file_size_bytes': 1024,
        'integrity': {'method': 'runtime_size_only'},
    }


def linked_session_directory(
    directory: Path,
    *,
    extension: str = '.mp4',
    include_audio: bool = True,
) -> tuple[Path, bytes]:
    directory.mkdir(parents=True)
    payload, audio_wav = source_payload(include_audio=include_audio)
    manifest = json.loads(payload['manifest_text'])
    manifest['video'] = {
        'video_schema_version': 1,
        'alignment': 'visible_sync_marker_manual',
    }
    video_name = f'screen_recording{extension}'
    video_content = FAKE_AVI if extension == '.avi' else FAKE_MP4
    video_manifest = valid_video_manifest()
    video_manifest.update(
        {
            'stored_filename': video_name,
            'container': extension.removeprefix('.'),
            'file_size_bytes': len(video_content),
            'start_request_elapsed_us': 100_000,
            'stop_request_elapsed_us': 9_900_000,
        }
    )
    payload['manifest_text'] = _json_text(manifest)
    payload['video_manifest_text'] = _json_text(video_manifest)

    checksums = {}
    for line in payload['checksums_text'].splitlines():
        digest, name = line.split('  ', 1)
        checksums[name] = digest
    core_contents = {
        'profile_snapshot.json': b'{}\n',
        'calibration_snapshot.json': b'{}\n',
        'controls.jsonl': b'{seq:0}\n',
        'states.jsonl': b'{seq:0}\n',
    }
    for name, content in core_contents.items():
        checksums[name] = hashlib.sha256(content).hexdigest()
    checksums['manifest.json'] = hashlib.sha256(
        payload['manifest_text'].encode('utf-8')
    ).hexdigest()
    checksums['video_manifest.json'] = hashlib.sha256(
        payload['video_manifest_text'].encode('utf-8')
    ).hexdigest()
    payload['checksums_text'] = ''.join(
        f'{digest}  {name}\n' for name, digest in sorted(checksums.items())
    )

    field_names = {
        'manifest_text': 'manifest.json',
        'session_summary_text': 'session_summary.json',
        'session_setup_text': 'session_setup_snapshot.json',
        'instructor_marks_text': 'instructor_marks.jsonl',
        'audio_manifest_text': 'audio_manifest.json',
        'audio_timing_text': 'audio_timing.jsonl',
        'video_manifest_text': 'video_manifest.json',
        'checksums_text': 'checksums.sha256',
    }
    for field, filename in field_names.items():
        if field in payload:
            (directory / filename).write_bytes(payload[field].encode('utf-8'))
    for filename, content in core_contents.items():
        (directory / filename).write_bytes(content)
    (directory / video_name).write_bytes(video_content)
    if audio_wav is not None:
        (directory / 'audio.wav').write_bytes(audio_wav)
    return directory, video_content


class SourceSessionParserTests(unittest.TestCase):
    def test_accepts_audio_manifest_v2_recovery_metrics(self) -> None:
        payload, _ = source_payload(include_audio=True)
        audio = json.loads(payload['audio_manifest_text'])
        audio.update({
            'schema_version': 2,
            'reconnecting': False,
            'header_finalized': True,
            'captured_frames': 160,
            'gap_frames': 0,
            'requested_duration_us': 10_000,
            'actual_duration_us': 10_000,
            'coverage_ratio': 1.0,
            'reconnect_attempts': 1,
            'reconnect_successes': 1,
            'reconnect_failures': 0,
            'reconnect_gap_count': 1,
            'reconnect_gap_duration_us': 1000,
            'last_reconnect_error': '0x88890004',
            'terminal_error': None,
        })
        payload['audio_manifest_text'] = _json_text(audio)
        checksums = {}
        for line in payload['checksums_text'].splitlines():
            digest, name = line.split('  ', 1)
            checksums[name] = digest
        checksums['audio_manifest.json'] = hashlib.sha256(
            payload['audio_manifest_text'].encode('utf-8')
        ).hexdigest()
        payload['checksums_text'] = ''.join(
            f'{digest}  {name}\n' for name, digest in sorted(checksums.items())
        )

        source, _ = parse_source_session(payload)

        self.assertTrue(source['audio']['header_finalized'])
        self.assertEqual(source['audio']['coverage_ratio'], 1.0)
        self.assertIn('reconnect_gaps', source['audio']['warnings'])

    def test_accepts_video_manifest_v3_with_pending_processing(self) -> None:
        processing = _parse_video_processing({
            'schema_version': 1,
            'state': 'transcoding',
            'source_filename': 'screen_recording.avi',
            'source_size_bytes': len(FAKE_AVI),
            'partial_filename': 'screen_recording.transcode.partial.mp4',
            'output_filename': 'screen_recording.mp4',
            'source_deleted': False,
            'error': None,
        })
        manifest = valid_video_manifest()
        manifest.update({
            'schema_version': 3,
            'backend': 'xplane_avi',
            'capture_valid': False,
            'status': 'processing',
            'stored_filename': '',
            'container': '',
            'file_size_bytes': 0,
        })

        parsed = _parse_video_manifest(
            manifest,
            processing=processing,
            video_usable=False,
        )

        self.assertEqual(parsed['processing_status'], 'pending')
        self.assertFalse(parsed['playable'])
        self.assertEqual(parsed['processing']['source_filename'], 'screen_recording.avi')

    def test_rejects_unsafe_processing_filename(self) -> None:
        with self.assertRaises(SessionValidationError) as raised:
            _parse_video_processing({
                'schema_version': 1,
                'state': 'failed',
                'source_filename': '../outside.avi',
                'error': {'code': 'transcode_failed'},
            })
        self.assertEqual(raised.exception.code, 'invalid_video_processing')

    def test_accepts_compressed_video_manifest_schema_two(self) -> None:
        manifest = valid_video_manifest()
        manifest.update({
            'schema_version': 2,
            'backend': 'ffmpeg',
            'stored_filename': 'screen_recording.mp4',
            'container': 'mp4',
        })

        parsed = _parse_video_manifest(manifest)

        self.assertEqual(parsed['schema_version'], 2)
        self.assertEqual(parsed['backend'], 'ffmpeg')
        self.assertEqual(parsed['stored_filename'], 'screen_recording.mp4')

    def test_video_manifest_preserves_capture_request_range(self) -> None:
        manifest = valid_video_manifest()
        manifest['start_request_elapsed_us'] = 224_649
        manifest['stop_request_elapsed_us'] = 38_894_057

        parsed = _parse_video_manifest(manifest)

        self.assertEqual(parsed['start_request_elapsed_us'], 224_649)
        self.assertEqual(parsed['stop_request_elapsed_us'], 38_894_057)

    def test_video_manifest_normalizes_legacy_elapsed_sentinels(self) -> None:
        for start, stop in ((None, None), (0, -1), (-1, 0)):
            with self.subTest(start=start, stop=stop):
                manifest = valid_video_manifest()
                manifest['start_request_elapsed_us'] = start
                manifest['stop_request_elapsed_us'] = stop

                parsed = _parse_video_manifest(manifest)

                self.assertIsNone(parsed['start_request_elapsed_us'])
                self.assertIsNone(parsed['stop_request_elapsed_us'])

    def test_video_manifest_rejects_invalid_or_reversed_elapsed_range(self) -> None:
        for invalid in (-2, 1.5, '100', True):
            with self.subTest(invalid=invalid):
                manifest = valid_video_manifest()
                manifest['start_request_elapsed_us'] = invalid
                with self.assertRaises(SessionValidationError) as raised:
                    _parse_video_manifest(manifest)
                self.assertEqual(raised.exception.code, 'invalid_video_manifest')

        manifest = valid_video_manifest()
        manifest['start_request_elapsed_us'] = 2_000_000
        manifest['stop_request_elapsed_us'] = 1_000_000
        with self.assertRaises(SessionValidationError) as raised:
            _parse_video_manifest(manifest)
        self.assertEqual(raised.exception.code, 'invalid_video_manifest')

    def test_parses_scored_event_and_reports_checksum_scope(self) -> None:
        payload, _ = source_payload()
        source, files = parse_source_session(payload)
        self.assertEqual(source["profile_id"], "test-profile")
        self.assertEqual(source["events"][0]["score"], 3)
        self.assertTrue(source["events"][0]["source_event_id"].startswith("evt-"))
        self.assertEqual(source["checksum_verification"]["scope"], "imported_metadata")
        self.assertIn("manifest.json", files)

    def test_allows_video_stop_requested_after_session_end(self) -> None:
        payload, _ = source_payload()
        trailing_mark = {
            'kind': 'video_stop_requested',
            't_ms': 1_800_000_010_100,
            'elapsed_us': 10_100_000,
            'control_seq': 200,
        }
        requested_marker = {
            'kind': 'sync_marker_requested',
            'marker_id': 'sync-1',
            't_ms': 1_800_000_005_000,
            'elapsed_us': 5_000_000,
            'trigger_elapsed_us': 4_900_000,
            'control_seq': 100,
        }
        mark_lines = payload['instructor_marks_text'].splitlines()
        mark_lines.insert(-1, json.dumps(requested_marker, separators=(',', ':')))
        mark_lines.append(json.dumps(trailing_mark, separators=(',', ':')))
        payload['instructor_marks_text'] = '\n'.join(mark_lines) + '\n'
        checksums = {}
        for line in payload['checksums_text'].splitlines():
            digest, name = line.split('  ', 1)
            checksums[name] = digest
        checksums['instructor_marks.jsonl'] = hashlib.sha256(
            payload['instructor_marks_text'].encode('utf-8')
        ).hexdigest()
        payload['checksums_text'] = ''.join(
            f'{digest}  {name}\n' for name, digest in sorted(checksums.items())
        )

        source, _ = parse_source_session(payload)

        self.assertEqual(source['session_end_elapsed_us'], 10_000_000)
        self.assertEqual(len(source['events']), 1)
        self.assertEqual(source['sync_markers'][0]['elapsed_us'], 4_900_000)

    def test_rejects_checksum_mismatch_and_unbalanced_event(self) -> None:
        payload, _ = source_payload()
        payload["manifest_text"] += " "
        with self.assertRaisesRegex(SessionValidationError, "SHA-256"):
            parse_source_session(payload)

        payload, _ = source_payload()
        lines = payload["instructor_marks_text"].splitlines()
        payload["instructor_marks_text"] = "\n".join(lines[:-2] + [lines[-1]]) + "\n"
        checksums = {}
        for line in payload["checksums_text"].splitlines():
            digest, name = line.split("  ", 1)
            checksums[name] = digest
        checksums["instructor_marks.jsonl"] = hashlib.sha256(
            payload["instructor_marks_text"].encode()
        ).hexdigest()
        payload["checksums_text"] = "".join(
            f"{digest}  {name}\n" for name, digest in sorted(checksums.items())
        )
        with self.assertRaisesRegex(SessionValidationError, "未结束"):
            parse_source_session(payload)


class LinkedSourceSessionStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root / 'data', max_upload_bytes=1024 * 1024)

    def test_rejects_missing_or_tampered_core_training_data(self) -> None:
        missing_session, _ = linked_session_directory(
            self.root / '20260901-missing-core',
            include_audio=False,
        )
        (missing_session / 'controls.jsonl').unlink()
        with self.assertRaises(StorageError) as missing:
            self.store.create_linked_session_project(str(missing_session), '')
        self.assertEqual(missing.exception.code, 'missing_session_files')

        tampered_session, _ = linked_session_directory(
            self.root / '20260901-tampered-core',
            include_audio=False,
        )
        (tampered_session / 'states.jsonl').write_text(
            '{seq:1}\n',
            encoding='utf-8',
        )
        with self.assertRaises(StorageError) as tampered:
            self.store.create_linked_session_project(str(tampered_session), '')
        self.assertEqual(tampered.exception.code, 'checksum_mismatch')

    def test_links_pending_video_session_without_requesting_video(self) -> None:
        session, _ = linked_session_directory(
            self.root / '20260908-pending-video',
            extension='.avi',
            include_audio=True,
        )
        manifest = json.loads((session / 'manifest.json').read_text(encoding='utf-8'))
        manifest['video']['video_schema_version'] = 3
        summary = json.loads(
            (session / 'session_summary.json').read_text(encoding='utf-8')
        )
        summary.update({
            'schema_version': 2,
            'telemetry_usable': True,
            'audio_usable': True,
            'video_usable': False,
            'multimodal_usable': False,
        })
        video_manifest = {
            'schema_version': 3,
            'backend': 'xplane_avi',
            'requested': True,
            'capture_valid': False,
            'status': 'processing',
            'stored_filename': '',
            'container': '',
            'file_size_bytes': 0,
            'integrity': {'method': 'runtime_size_only'},
        }
        processing = {
            'schema_version': 1,
            'state': 'transcoding',
            'source_filename': 'screen_recording.avi',
            'source_size_bytes': len(FAKE_AVI),
            'partial_filename': 'screen_recording.transcode.partial.mp4',
            'output_filename': 'screen_recording.mp4',
            'source_deleted': False,
            'error': None,
        }
        changed = {
            'manifest.json': _json_text(manifest),
            'session_summary.json': _json_text(summary),
            'video_manifest.json': _json_text(video_manifest),
        }
        for name, text in changed.items():
            (session / name).write_bytes(text.encode('utf-8'))
        (session / 'video_processing.json').write_bytes(
            _json_text(processing).encode('utf-8')
        )
        checksums = {}
        for line in (session / 'checksums.sha256').read_text(encoding='utf-8').splitlines():
            digest, name = line.split('  ', 1)
            checksums[name] = digest
        for name, text in changed.items():
            checksums[name] = hashlib.sha256(text.encode('utf-8')).hexdigest()
        (session / 'checksums.sha256').write_bytes(
            ''.join(
                f'{digest}  {name}\n' for name, digest in sorted(checksums.items())
            ).encode('utf-8')
        )

        record = self.store.create_linked_session_project(
            str(session), '', allow_video_transcode=False
        )

        self.assertEqual(record['project']['video']['status'], 'source_processing')
        self.assertTrue(record['source_session']['telemetry_usable'])
        self.assertTrue(record['source_session']['audio']['uploaded'])
        self.assertEqual(len(record['source_session']['events']), 1)
        with self.assertRaises(StorageError) as raised:
            self.store.video_path(record['project']['id'])
        self.assertEqual(raised.exception.code, 'video_not_ready')

        (session / 'screen_recording.mp4').write_bytes(FAKE_MP4)
        processing.update({
            'state': 'completed',
            'duration_us': 10_000_000,
            'black_duration_us': 0,
        })
        (session / 'video_processing.json').write_bytes(
            _json_text(processing).encode('utf-8')
        )

        refreshed = self.store.get_project(record['project']['id'])
        self.assertEqual(refreshed['project']['video']['status'], 'ready')
        self.assertEqual(refreshed['project']['video']['duration_seconds'], 10.0)
        video_path, content_type, _ = self.store.video_path(record['project']['id'])
        self.assertEqual(video_path, (session / 'screen_recording.mp4').resolve())
        self.assertEqual(content_type, 'video/mp4')

    def test_references_original_media_and_writes_annotation_sidecars(self) -> None:
        session, video_content = linked_session_directory(
            self.root / '20260901-001036-115',
            include_audio=True,
        )

        record = self.store.create_linked_session_project(str(session), '')
        project_id = record['project']['id']
        self.assertEqual(record['project']['title'], session.name)
        self.assertEqual(record['project']['storage_mode'], 'linked_session')
        self.assertNotIn('_linked_session', record)
        self.assertNotIn(str(session.resolve()), repr(record))

        video_path, video_type, _ = self.store.video_path(project_id)
        self.assertEqual(video_path, (session / 'screen_recording.mp4').resolve())
        self.assertEqual(video_path.read_bytes(), video_content)
        self.assertEqual(video_type, 'video/mp4')
        audio_path, audio_type, _ = self.store.source_audio_path(project_id)
        self.assertEqual(audio_path, (session / 'audio.wav').resolve())
        self.assertEqual(audio_type, 'audio/wav')
        timing = self.store.source_audio_timing(project_id)
        self.assertEqual(timing['anchors'][-1]['sample_index'], 160)

        internal = self.root / 'data' / 'projects' / project_id
        self.assertEqual({path.name for path in internal.iterdir()}, {'project.json'})
        sidecar = session / '.copilot-annotations' / project_id
        self.assertTrue((sidecar / 'annotations.json').is_file())
        self.assertTrue((sidecar / 'annotations.csv').is_file())

        annotation = self.store.add_annotation(
            project_id,
            {
                'start_time': 1,
                'end_time': 2,
                'competency_flags': {'communication': 1},
                'video_event': '=unsafe-formula',
            },
        )
        exported = json.loads((sidecar / 'annotations.json').read_text(encoding='utf-8'))
        self.assertEqual(exported['project_title'], session.name)
        self.assertEqual(exported['annotations'][0]['id'], annotation['id'])
        updated = self.store.update_project(project_id, {'title': 'Takeoff Lesson 01'})
        self.assertEqual(updated['project']['title'], 'Takeoff Lesson 01')
        updated = self.store.update_project(
            project_id,
            {
                'participant_metadata': {
                    'participant_id': '=STU-001',
                    'training_stage': 'Basic',
                    'experience_level': '80 hours',
                    'instructor_id': 'INS-003',
                    'crew_role': 'PF',
                }
            },
        )
        self.assertEqual(updated['project']['title'], 'Takeoff Lesson 01')
        self.assertEqual(
            updated['source_session']['session_id'],
            record['source_session']['session_id'],
        )
        exported = json.loads((sidecar / 'annotations.json').read_text(encoding='utf-8'))
        self.assertEqual(exported['project_title'], 'Takeoff Lesson 01')
        self.assertEqual(exported['participant_metadata']['training_stage'], 'Basic')
        with (sidecar / 'annotations.csv').open(
            encoding='utf-8-sig', newline=''
        ) as source:
            row = next(csv.DictReader(source))
        self.assertEqual(row['participant_id'], chr(39) + '=STU-001')
        self.assertEqual(row['video_event'], chr(39) + '=unsafe-formula')

        original_audio = (session / 'audio.wav').read_bytes()
        with self.assertRaises(StorageError) as delete_audio:
            self.store.delete_source_audio(project_id)
        self.assertEqual(delete_audio.exception.code, 'linked_session_managed_in_place')
        self.assertEqual((session / 'audio.wav').read_bytes(), original_audio)
        with self.assertRaises(StorageError) as delete_session:
            self.store.delete_source_session(project_id)
        self.assertEqual(delete_session.exception.code, 'linked_session_managed_in_place')
        loaded = self.store.get_project(project_id)
        self.assertEqual(
            loaded['source_session']['session_id'],
            record['source_session']['session_id'],
        )

    def test_avi_transcodes_from_original_into_linked_sidecar(self) -> None:
        session, source_content = linked_session_directory(
            self.root / '20260901-avi',
            extension='.avi',
            include_audio=False,
        )

        record = self.store.create_linked_session_project(str(session), 'AVI Session')
        project_id = record['project']['id']
        self.assertEqual(record['project']['video']['status'], 'queued')
        source, output, log_path = self.store.import_paths(project_id)
        self.assertEqual(source, (session / 'screen_recording.avi').resolve())
        self.assertEqual(
            output.parent,
            (session / '.copilot-annotations' / project_id).resolve(),
        )
        self.assertEqual(log_path.parent, output.parent)
        self.assertFalse((self.root / 'data' / 'projects' / project_id / 'source.avi').exists())

        output.write_bytes(FAKE_MP4)
        job_id = str(uuid.uuid4())
        self.store.set_import_job(project_id, job_id, 'running')
        completed = self.store.complete_import(
            project_id,
            output,
            {
                'duration_seconds': 10.0,
                'codec_name': 'h264',
                'width': 1280,
                'height': 720,
            },
            job_id,
        )
        self.assertEqual(completed['project']['video']['status'], 'succeeded')
        video_path, _, _ = self.store.video_path(project_id)
        self.assertEqual(video_path, output.parent / 'video.mp4')
        self.assertEqual(video_path.read_bytes(), FAKE_MP4)
        self.assertEqual((session / 'screen_recording.avi').read_bytes(), source_content)

    def test_rejects_tampered_linked_path_outside_session(self) -> None:
        session, _ = linked_session_directory(
            self.root / '20260901-path',
            include_audio=False,
        )
        record = self.store.create_linked_session_project(str(session), '')
        project_id = record['project']['id']
        project_file = self.root / 'data' / 'projects' / project_id / 'project.json'
        private = json.loads(project_file.read_text(encoding='utf-8'))
        private['_linked_session']['video_source'] = '../outside.mp4'
        project_file.write_text(json.dumps(private), encoding='utf-8')

        with self.assertRaises(StorageError) as raised:
            self.store.video_path(project_id)
        self.assertEqual(raised.exception.code, 'invalid_linked_path')


class SourceSessionStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProjectStore(Path(self.temporary.name), max_upload_bytes=1024 * 1024)
        record = self.store.create_project(
            io.BytesIO(FAKE_MP4), len(FAKE_MP4), "flight.mp4", "Flight", "video/mp4"
        )
        self.project_id = record["project"]["id"]
        self.store.update_project(self.project_id, {"duration_seconds": 12})

    def test_links_alignment_and_annotation_to_source_event(self) -> None:
        payload, _ = source_payload()
        source = self.store.put_source_session(self.project_id, payload)
        source_event_id = source["events"][0]["source_event_id"]
        alignment = self.store.update_alignment(
            self.project_id,
            {
                "confirm": True,
                "anchors": [
                    {"source_kind": "manual", "session_elapsed_us": 0, "media_seconds": 1},
                    {
                        "source_kind": "manual",
                        "session_elapsed_us": 10_000_000,
                        "media_seconds": 11,
                    },
                ],
            },
        )
        self.assertEqual(alignment["scale"], 1.0)
        linked = self.store.get_source_session(self.project_id)
        self.assertEqual(linked["events"][0]["media_start_seconds"], 2.0)
        annotation = self.store.add_annotation(
            self.project_id,
            {
                "start_time": 2,
                "end_time": 4,
                "competency_flags": {},
                "source_event_id": source_event_id,
            },
        )
        self.assertEqual(annotation["source_event_id"], source_event_id)
        with self.assertRaisesRegex(StorageError, "不存在"):
            self.store.add_annotation(
                self.project_id,
                {
                    "start_time": 5,
                    "end_time": 6,
                    "competency_flags": {},
                    "source_event_id": "evt-missing",
                },
            )

    def test_wav_upload_is_checked_and_exposes_timing(self) -> None:
        payload, wav_content = source_payload(include_audio=True)
        source = self.store.put_source_session(self.project_id, payload)
        self.assertFalse(source["audio"]["uploaded"])
        assert wav_content is not None
        audio = self.store.put_source_audio(
            self.project_id, io.BytesIO(wav_content), len(wav_content)
        )
        self.assertTrue(audio["uploaded"])
        path, content_type, _ = self.store.source_audio_path(self.project_id)
        self.assertEqual(path.read_bytes(), wav_content)
        self.assertEqual(content_type, "audio/wav")
        timing = self.store.source_audio_timing(self.project_id)
        self.assertEqual(timing["anchors"][-1]["sample_index"], 160)

    def test_reads_legacy_schemas_and_migrates_on_next_write(self) -> None:
        project_path = (
            Path(self.temporary.name) / "projects" / self.project_id / "project.json"
        )
        for legacy_version in ("1.0", "1.1"):
            with self.subTest(legacy_version=legacy_version):
                record = json.loads(project_path.read_text(encoding="utf-8"))
                record["schema_version"] = legacy_version
                record["project"].pop("participant_metadata", None)
                if legacy_version == "1.0":
                    record.pop("source_session", None)
                    record["project"]["video"].pop("status", None)
                project_path.write_text(json.dumps(record), encoding="utf-8")

                loaded = self.store.get_project(self.project_id)
                self.assertEqual(loaded["schema_version"], "1.2")
                self.assertEqual(loaded["project"]["video"]["status"], "ready")
                self.assertEqual(
                    loaded["project"]["participant_metadata"]["participant_id"],
                    "",
                )
                self.store.update_project(
                    self.project_id,
                    {"title": f"Migrated {legacy_version}"},
                )
                persisted = json.loads(project_path.read_text(encoding="utf-8"))
                self.assertEqual(persisted["schema_version"], "1.2")
                self.assertIn("participant_metadata", persisted["project"])


if __name__ == "__main__":
    unittest.main()
