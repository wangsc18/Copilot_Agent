from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

from app.server import STATIC_DIR, create_server
from tests.test_source_session import FAKE_MP4, source_payload


class ExtendedServerTests(unittest.TestCase):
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
        self.addCleanup(self._stop)
        query = urlencode({"filename": "flight.mp4", "title": "Flight"})
        status, _, body = self.request(
            "POST", f"/api/projects?{query}", FAKE_MP4, {"Content-Type": "video/mp4"}
        )
        self.assertEqual(status, 201)
        self.project_id = json.loads(body)["project"]["id"]
        self.json_request(
            "PATCH", f"/api/projects/{self.project_id}", {"duration_seconds": 12}
        )

    def _stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=10
        )
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        content = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        connection.close()
        return response.status, response_headers, content

    def json_request(self, method: str, path: str, payload: dict) -> tuple[int, dict]:
        status, _, body = self.request(
            method,
            path,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        return status, json.loads(body) if body else {}

    def test_source_session_alignment_and_wav_range_routes(self) -> None:
        payload, wav_content = source_payload(include_audio=True)
        status, body = self.json_request(
            "PUT", f"/api/projects/{self.project_id}/source-session", payload
        )
        self.assertEqual(status, 200, body)
        source = body["source_session"]
        self.assertEqual(source["events"][0]["event_id"], "unstable_roll")

        status, body = self.json_request(
            "PATCH",
            f"/api/projects/{self.project_id}/source-session/alignment",
            {
                "confirm": True,
                "anchors": [
                    {"source_kind": "manual", "session_elapsed_us": 0, "media_seconds": 1}
                ],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["alignment"]["offset_seconds"], 1.0)

        assert wav_content is not None
        status, _, body = self.request(
            "PUT",
            f"/api/projects/{self.project_id}/source-session/audio",
            wav_content,
            {"Content-Type": "audio/wav"},
        )
        self.assertEqual(status, 200, body)
        status, headers, chunk = self.request(
            "GET",
            f"/api/projects/{self.project_id}/source-session/audio",
            headers={"Range": "bytes=4-15"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(chunk, wav_content[4:16])
        self.assertEqual(headers["content-range"], f"bytes 4-15/{len(wav_content)}")

        status, _, timing_body = self.request(
            "GET", f"/api/projects/{self.project_id}/source-session/audio/timing"
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(timing_body)["anchors"][-1]["sample_index"], 160)

    def test_local_session_selection_is_same_origin_and_single_use(self) -> None:
        session_root = Path(self.temporary.name) / '20260901-001036-115'
        session_root.mkdir()
        origin = f'http://127.0.0.1:{self.server.server_address[1]}'
        json_body = b'{}'

        status, _, body = self.request(
            'POST',
            '/api/local-session-selections',
            json_body,
            {'Content-Type': 'application/json', 'Origin': origin},
        )
        self.assertEqual(status, 403, body)

        with patch('app.server.choose_local_directory', return_value=str(session_root)):
            status, _, body = self.request(
                'POST',
                '/api/local-session-selections',
                json_body,
                {
                    'Content-Type': 'application/json',
                    'Origin': origin,
                    'X-CoPilot-Local-Action': '1',
                },
            )
        self.assertEqual(status, 200, body)
        selection = json.loads(body)
        self.assertEqual(selection['folder_name'], session_root.name)
        self.assertNotIn(str(session_root), body.decode('utf-8'))

        captured: list[Path] = []

        def submit_linked(selected: Path, title: str) -> tuple[dict, None]:
            captured.append(selected)
            return {'project': {'id': self.project_id, 'title': title}}, None

        request_body = json.dumps(
            {'selection_id': selection['selection_id'], 'title': session_root.name}
        ).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'Origin': origin,
            'X-CoPilot-Local-Action': '1',
        }
        with patch.object(
            self.server.import_jobs,
            'submit_linked_session',
            side_effect=submit_linked,
        ):
            status, _, body = self.request(
                'POST', '/api/linked-session-projects', request_body, headers
            )
            self.assertEqual(status, 201, body)
            status, _, replay_body = self.request(
                'POST', '/api/linked-session-projects', request_body, headers
            )

        self.assertEqual(captured, [session_root.resolve()])
        self.assertEqual(status, 410, replay_body)

    def test_import_capability_is_explicit_when_tools_are_absent(self) -> None:
        status, _, body = self.request("GET", "/api/import-capabilities")
        self.assertEqual(status, 200)
        capability = json.loads(body)
        self.assertIn("available", capability)
        self.assertEqual(capability["input_extensions"], [".avi"])
        if not capability["available"]:
            self.assertTrue(capability["reason"])


if __name__ == "__main__":
    unittest.main()
