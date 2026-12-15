import unittest
import struct
import json
from types import SimpleNamespace

from voice_agent import VoiceConfig, VoiceEventType, VoiceOrchestrator
from voice_agent.session import VolcengineBinaryProtocol, VolcengineRealtimeSession


class TestVolcengineSessionSmoke(unittest.TestCase):
    def test_ptt_interrupts_playback_without_blocking_asr(self):
        config = VoiceConfig(enabled=True, providers=("volcengine",))
        orchestrator = VoiceOrchestrator(config)
        session = VolcengineRealtimeSession(config, orchestrator)
        session._ws = object()
        session._protocol.session_id = "test-ptt"
        sent = []
        session._send_binary = sent.append
        session.set_push_to_talk(True)
        self.assertTrue(session.speak_text("A pending announcement."))
        audio = b"\x00\x00" * config.tts_sample_rate_hz
        session._queue_tts_audio(audio)
        generation, chunk = session._play_queue.get_nowait()
        session._queue_tts_audio(audio)
        played = []

        def write(frame):
            played.append(frame)
            session.set_push_to_talk_pressed(True)

        session._play_audio_chunk(SimpleNamespace(write=write), generation, chunk)
        self.assertEqual(len(played), 1)
        self.assertTrue(session._play_queue.empty())
        self.assertFalse(session.speak_text("Do not interrupt the pilot."))
        session._handle_packet({"message_type": VolcengineBinaryProtocol.MSG_SERVER_AUDIO_ONLY,
                               "payload_audio": audio})
        self.assertTrue(session._play_queue.empty())
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_ASR_RESPONSE,
                               "payload_msg": {"results": [{"text": "Maintain altitude", "is_interim": False}]}})
        self.assertTrue(any(e.type == VoiceEventType.ASR_FINAL and e.payload.get("role") == "pilot"
                            for e in orchestrator.drain_events()))
        session.set_push_to_talk_pressed(False)
        self.assertEqual(session._protocol.decode(sent[-1])["event"], VolcengineBinaryProtocol.EVENT_END_ASR)
        self.assertFalse(session._queue_tts_audio(audio))  # Old response remains muted after key release.
        self.assertTrue(session.speak_text("New backend reply."))
        self.assertFalse(session._queue_tts_audio(audio))  # Still receiving the old synthesis.
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_ENDED, "payload_msg": {}})
        self.assertTrue(session._queue_tts_audio(audio))
        self.assertNotEqual(session._play_queue.get_nowait()[0], generation)

    def test_latest_reply_replaces_audio_and_pending_text_without_retagging_old_chunks(self):
        config = VoiceConfig(enabled=True, providers=("volcengine",))
        session = VolcengineRealtimeSession(config, VoiceOrchestrator(config))
        session._ws = object()
        session._protocol.session_id = "test-latest"
        sent = []
        session._send_binary = sent.append
        self.assertTrue(session.speak_text("Old state report."))
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_SENTENCE_START,
                               "payload_msg": {"tts_type": "chat_tts_text", "reply_id": "old"}})
        audio = b"\x00\x00" * config.tts_sample_rate_hz
        self.assertTrue(session._queue_tts_audio(audio))
        old_generation, chunk = session._play_queue.get_nowait()
        session._queue_tts_audio(audio)
        played = []

        def write(frame):
            played.append(frame)
            session.speak_text("Intermediate report that is already obsolete.")
            session.speak_text("Latest state and advice.")

        session._play_audio_chunk(SimpleNamespace(write=write), old_generation, chunk)
        self.assertEqual(len(played), 1)
        self.assertTrue(session._play_queue.empty())
        self.assertEqual(len(sent), 2)  # Only the old request is in flight, not three remote requests.
        self.assertFalse(session._queue_tts_audio(audio))
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_ENDED,
                               "payload_msg": {"reply_id": "gateway-not-the-backend"}})
        self.assertEqual(len(sent), 2)
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_ENDED,
                               "payload_msg": {"reply_id": "old"}})
        texts = [session._protocol.decode(frame)["payload_msg"]["content"] for frame in sent]
        self.assertEqual(texts, ["Old state report.", "", "Latest state and advice.", ""])
        self.assertIsNone(session._pending_tts)
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_SENTENCE_START,
                               "payload_msg": {"tts_type": "chat_tts_text", "reply_id": "latest"}})
        session._handle_packet({"event": VolcengineBinaryProtocol.EVENT_TTS_ENDED,
                               "payload_msg": {"reply_id": "old"}})
        self.assertTrue(session._queue_tts_audio(audio))
        self.assertNotEqual(session._play_queue.get_nowait()[0], old_generation)
        session._play_audio_chunk(SimpleNamespace(write=played.append), old_generation, chunk)
        self.assertEqual(len(played), 1)  # A previously dequeued old chunk cannot resume.

    def test_decode_supports_extended_header_words(self):
        p = VolcengineBinaryProtocol()
        option = {"event": VolcengineBinaryProtocol.EVENT_SESSION_STARTED, "session_id": "sid-1", "sequence": 1}
        option_raw = json.dumps(option, separators=(",", ":")).encode("utf-8")
        payload_raw = b""
        header = bytes(
            [
                (VolcengineBinaryProtocol.VERSION << 4) | 2,
                (VolcengineBinaryProtocol.MSG_SERVER_FULL << 4) | 0,
                (VolcengineBinaryProtocol.SERIALIZATION_JSON << 4) | VolcengineBinaryProtocol.COMPRESSION_NONE,
                0,
                0,
                0,
                0,
                0,
            ]
        )
        frame = b"".join([header, struct.pack(">I", len(option_raw)), option_raw, struct.pack(">I", len(payload_raw)), payload_raw])
        packet = p.decode(frame)
        self.assertEqual(packet["event"], VolcengineBinaryProtocol.EVENT_SESSION_STARTED)
        self.assertEqual(packet["session_id"], "sid-1")

    def test_start_session_uses_configured_sample_rate(self):
        cfg = VoiceConfig(enabled=True, providers=("volcengine", "mock"), sample_rate_hz=24000)
        orch = VoiceOrchestrator(cfg)
        session = VolcengineRealtimeSession(cfg, orch)
        sent: list[bytes] = []
        session._send_binary = sent.append  # type: ignore[method-assign]
        session._send_start_session()
        packet = session._protocol.decode(sent[0])
        asr_info = packet["payload_msg"]["asr"]["audio_info"]
        self.assertEqual(asr_info["sample_rate"], 24000)

    def test_default_asr_and_tts_rates_match_gateway_contract(self):
        cfg = VoiceConfig()
        self.assertEqual(cfg.sample_rate_hz, 16000)
        self.assertEqual(cfg.tts_sample_rate_hz, 24000)

    def test_handle_session_and_transcript_events(self):
        cfg = VoiceConfig(enabled=True, providers=("volcengine", "mock"))
        orch = VoiceOrchestrator(cfg)
        logs: list[str] = []
        session = VolcengineRealtimeSession(cfg, orch, log_fn=logs.append)
        p = VolcengineBinaryProtocol()

        session._handle_packet(
            {
                "message_type": VolcengineBinaryProtocol.MSG_SERVER_FULL,
                "event": VolcengineBinaryProtocol.EVENT_SESSION_STARTED,
                "payload_msg": {},
            }
        )
        self.assertTrue(session._session_started.is_set())
        self.assertTrue(any("Session Started" in x for x in logs))

        session._handle_packet(
            {
                "message_type": VolcengineBinaryProtocol.MSG_SERVER_FULL,
                "event": VolcengineBinaryProtocol.EVENT_ASR_RESPONSE,
                "payload_msg": {"results": [{"text": "hello", "is_interim": True}]},
            }
        )
        session.allow_gateway_tts(True)
        session._handle_packet(
            {
                "message_type": VolcengineBinaryProtocol.MSG_SERVER_FULL,
                "event": VolcengineBinaryProtocol.EVENT_CHAT_ENDED,
                "payload_msg": {"content": "done"},
            }
        )

        events = orch.drain_events()
        self.assertTrue(any(e.type == VoiceEventType.ASR_PARTIAL and e.payload.get("text") == "hello" for e in events))
        self.assertTrue(any(e.type == VoiceEventType.ASR_FINAL and e.payload.get("text") == "done" for e in events))


if __name__ == "__main__":
    unittest.main()
