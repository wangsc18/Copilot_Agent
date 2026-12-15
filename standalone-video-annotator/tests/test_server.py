from __future__ import annotations

import csv
import http.client
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import urlencode

from app.server import STATIC_DIR, AnnotationRequestHandler, create_server

FAKE_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"video-payload" * 20


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.server = create_server(
            "127.0.0.1",
            0,
            Path(self.temporary.name),
            max_upload_gb=0.01,
            static_dir=STATIC_DIR,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.project_id = self._upload_project()

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(
        self,
        method: str,
        path: str,
        body: bytes | str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=5
        )
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        connection.close()
        return response.status, response_headers, payload

    def json_request(
        self, method: str, path: str, payload: dict
    ) -> tuple[int, dict, dict[str, str]]:
        status, headers, body = self.request(
            method,
            path,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        return status, json.loads(body) if body else {}, headers

    def _upload_project(self) -> str:
        query = urlencode({"filename": "训练 01.mp4", "title": "HTTP 测试"})
        status, _, body = self.request(
            "POST",
            f"/api/projects?{query}",
            FAKE_MP4,
            {"Content-Type": "video/mp4"},
        )
        self.assertEqual(status, 201)
        return json.loads(body)["project"]["id"]

    def test_static_page_and_security_headers(self) -> None:
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("视频胜任力标注台".encode(), body)
        self.assertEqual(headers["x-frame-options"], "DENY")
        self.assertIn("default-src 'self'", headers["content-security-policy"])

        status, headers, _ = self.request("GET", "/app.js")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/javascript; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-cache")

    def test_health_identifies_the_application_and_version(self) -> None:
        status, _, body = self.request("GET", "/api/health")
        payload = json.loads(body)

        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["application"], "copilot-video-annotator")
        self.assertEqual(payload["version"], "1.1.3")

    def test_video_supports_byte_ranges(self) -> None:
        status, headers, body = self.request(
            "GET",
            f"/api/projects/{self.project_id}/video",
            headers={"Range": "bytes=4-11"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(headers["content-range"], f"bytes 4-11/{len(FAKE_MP4)}")
        self.assertEqual(body, FAKE_MP4[4:12])

        status, headers, body = self.request(
            "GET",
            f"/api/projects/{self.project_id}/video",
            headers={"Range": "bytes=999999-1000000"},
        )
        self.assertEqual(status, 416)
        self.assertEqual(headers["content-range"], f"bytes */{len(FAKE_MP4)}")
        self.assertEqual(body, b"")

    def test_rejects_untrusted_host_and_cross_origin_writes(self) -> None:
        status, _, body = self.request("GET", "/api/projects", headers={"Host": "evil.example"})
        self.assertEqual(status, 421)
        self.assertEqual(json.loads(body)["error"]["code"], "invalid_host")

        payload = json.dumps({"duration_seconds": 10}).encode("utf-8")
        status, _, body = self.request(
            "PATCH",
            f"/api/projects/{self.project_id}",
            payload,
            {
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["error"]["code"], "origin_mismatch")

        status, _, _ = self.request(
            "PATCH",
            f"/api/projects/{self.project_id}",
            payload,
            {
                "Content-Type": "application/json",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        self.assertEqual(status, 403)

    def test_annotation_export_is_original_schema_compatible(self) -> None:
        status, updated, _ = self.json_request(
            "PATCH",
            f"/api/projects/{self.project_id}",
            {
                "duration_seconds": 20,
                "participant_metadata": {
                    "participant_id": " =STU-001 ",
                    "training_stage": "Basic",
                    "experience_level": "80 hours",
                    "instructor_id": "INS-003",
                    "crew_role": "PF",
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            updated["project"]["participant_metadata"]["participant_id"],
            "=STU-001",
        )
        status, annotation, _ = self.json_request(
            "POST",
            f"/api/projects/{self.project_id}/annotations",
            {
                "start_time": 1,
                "end_time": 3.5,
                "competency_flags": {"communication": 1},
                "video_event": "=2+2",
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(annotation["competency_flags"]["problem_solving"], None)

        status, _, body = self.request("GET", f"/api/projects/{self.project_id}/export.json")
        exported = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("annotations", exported)
        self.assertNotIn("evaluation", exported)
        self.assertEqual(exported["time_base"], "media")
        self.assertEqual(exported["schema_version"], "1.2")
        self.assertEqual(exported["participant_metadata"]["training_stage"], "Basic")
        self.assertEqual(exported["annotations"][0]["id"], annotation["id"])

        status, _, csv_body = self.request("GET", f"/api/projects/{self.project_id}/export.csv")
        self.assertEqual(status, 200)
        row = next(csv.DictReader(io.StringIO(csv_body.decode("utf-8-sig"))))
        self.assertEqual(row["participant_id"], "'=STU-001")
        self.assertEqual(row["training_stage"], "Basic")
        self.assertEqual(row["video_event"], "'=2+2")

    def test_invalid_participant_metadata_is_rejected_without_partial_write(self) -> None:
        status, _, body = self.request("GET", f"/api/projects/{self.project_id}")
        original = json.loads(body)
        self.assertEqual(status, 200)
        status, error, _ = self.json_request(
            "PATCH",
            f"/api/projects/{self.project_id}",
            {
                "title": "Must not persist",
                "participant_metadata": {"participant_id": 10},
            },
        )
        self.assertEqual(status, 422)
        self.assertEqual(error["error"]["code"], "invalid_text")
        status, _, body = self.request("GET", f"/api/projects/{self.project_id}")
        current = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(current, original)

    def test_invalid_json_and_unknown_route_fail_safely(self) -> None:
        status, _, body = self.request(
            "POST",
            f"/api/projects/{self.project_id}/annotations",
            b"not-json",
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["code"], "invalid_json")

        status, _, body = self.request(
            "POST",
            f"/api/projects/{self.project_id}/annotations",
            b"\xff\xfe",
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["code"], "invalid_encoding")

        status, _, _ = self.request("GET", "/does-not-exist")
        self.assertEqual(status, 404)


class RequestDisconnectTests(unittest.TestCase):
    def test_client_abort_does_not_attempt_a_second_response(self) -> None:
        handler = AnnotationRequestHandler.__new__(AnnotationRequestHandler)
        responses: list[tuple] = []

        def abort_request(_method: str) -> None:
            raise ConnectionAbortedError(10053, "client cancelled the request")

        handler._validate_request_source = abort_request
        handler._send_error = lambda *args: responses.append(args)

        handler._dispatch("GET")

        self.assertEqual(responses, [])


if __name__ == "__main__":
    unittest.main()
