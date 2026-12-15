"""Small local ASR review of training-source audio, with recorded clock alignment."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.joint_observation import ControlHistory, ObservationConfig
from data_collection.prepare_partner_understanding import BuildConfig, StateHistory, make_observation


SELECTION = (
    ("20260918-092754-544", "20260918-092754-544-clip-010"),
    ("20261013-101118-186", "20261013-101118-186-clip-008"),
)
EXCERPT_SECONDS = 90
EXCERPTS_PER_SESSION = 2
STRIDE_SECONDS = 15


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def append_json(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


class AudioClock:
    def __init__(self, rows, rate):
        self.rows = rows
        self.samples = np.asarray([r["sample_index"] for r in rows], dtype=float)
        self.elapsed = np.asarray([r["elapsed_us"] / 1e6 for r in rows], dtype=float)
        self.rate = rate
        if len(rows) < 2 or np.any(np.diff(self.samples) <= 0) or np.any(np.diff(self.elapsed) <= 0):
            raise ValueError("Audio timing requires increasing sample and session positions")

    def sample_at(self, elapsed):
        if not self.elapsed[0] <= elapsed <= self.elapsed[-1]:
            raise ValueError("Requested audio time is outside recorded clock anchors")
        return int(round(float(np.interp(elapsed, self.elapsed, self.samples))))

    def elapsed_at(self, sample):
        if not self.samples[0] <= sample <= self.samples[-1]:
            raise ValueError("Audio sample is outside clock anchors")
        return float(np.interp(sample, self.samples, self.elapsed))

    def diagnostics(self, start, end):
        left = max(0, bisect_right(self.elapsed, start) - 1)
        right = min(len(self.elapsed), bisect_right(self.elapsed, end) + 1)
        samples, elapsed = self.samples[left:right], self.elapsed[left:right]
        errors = np.abs(np.diff(elapsed) - np.diff(samples) / self.rate)
        return {"method": "piecewise_linear_recorded_sample_index_to_elapsed_us",
                "anchors": right - left,
                "max_clock_interval_s": float(max(np.diff(elapsed))),
                "max_audio_vs_clock_interval_difference_s": float(max(errors)),
                "flags_inside_excerpt": [r for r in self.rows[left:right] if r.get("flags") and start <= r["elapsed_us"] / 1e6 <= end],
                "accuracy_limit": "recorded clock mapping; ASR boundaries and acoustic/device latency are not independently verified"}


def select_excerpts(source, clip, output):
    with wave.open(str(source / "audio.wav"), "rb") as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if width != 2:
            raise ValueError("This local review expects recorded PCM16 audio")
        clock = AudioClock(read_rows(source / "audio_timing.jsonl"), rate)
        start = max(clip["source_start_s"] + 15, clock.elapsed[0])
        end = min(clip["source_end_s"] - 5, clock.elapsed[-1])
        first, last = clock.sample_at(start), clock.sample_at(end)
        wav.setpos(first)
        raw = wav.readframes(last - first)
        samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
        mono = samples.astype(np.float32).mean(axis=1) / 32768
        energy = np.concatenate(([0.0], np.cumsum(mono.astype(float) ** 2)))
        proposals = []
        for t in np.arange(start, end - EXCERPT_SECONDS, STRIDE_SECONDS):
            a, b = clock.sample_at(float(t)), clock.sample_at(float(t + EXCERPT_SECONDS))
            rms = float(np.sqrt((energy[b - first] - energy[a - first]) / (b - a)))
            proposals.append({"start_sample": a, "end_sample": b, "rms": rms})
        chosen = []
        for item in sorted(proposals, key=lambda p: p["rms"], reverse=True):
            if any(not (item["end_sample"] + rate * 15 <= p["start_sample"] or item["start_sample"] >= p["end_sample"] + rate * 15) for p in chosen):
                continue
            chosen.append(item)
            if len(chosen) == EXCERPTS_PER_SESSION:
                break
        if len(chosen) != EXCERPTS_PER_SESSION:
            raise ValueError("Not enough non-overlapping audio for the review")
        results = []
        for index, item in enumerate(sorted(chosen, key=lambda p: p["start_sample"]), 1):
            path = output / f"excerpt_{index:02d}.wav"
            a, b = item["start_sample"], item["end_sample"]
            with wave.open(str(path), "wb") as dest:
                dest.setnchannels(channels)
                dest.setsampwidth(width)
                dest.setframerate(rate)
                dest.writeframes(raw[(a - first) * channels * width:(b - first) * channels * width])
            t0, t1 = clock.elapsed_at(a), clock.elapsed_at(b)
            results.append({**item, "excerpt": path.name, "source_start_s": t0, "source_end_s": t1,
                            "wav_start_s": a / rate, "wav_end_s": b / rate,
                            "duration_s": (b - a) / rate, "sample_rate_hz": rate,
                            "channels": channels, "alignment": clock.diagnostics(t0, t1),
                            "selection": "two non-overlapping high-RMS windows within one retained training clip; not a random or representative sample"})
        return clock, results


def timestamp(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def srt_time(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        raise ValueError("Use a new review directory; do not overwrite earlier transcripts")
    from faster_whisper import WhisperModel
    started = time.monotonic()
    model = WhisperModel(str(args.model_path), device="cpu", compute_type="int8", cpu_threads=4,
                         num_workers=1, local_files_only=True)
    library_path = ROOT / "outputs/trajectory_library/vr_v2"
    library = json.loads((library_path / "library.json").read_text("utf-8"))
    args.output.mkdir(parents=True, exist_ok=args.resume)
    run = {"engine": "faster-whisper", "model_path": str(args.model_path), "device": "cpu", "compute_type": "int8",
           "language": "zh", "beam_size": 5, "temperature": 0, "condition_on_previous_text": False,
           "vad_filter": True, "vad_min_silence_ms": 500, "cpu_threads": 4,
           "audio_uploaded": False, "speaker_diarization": False,
           "status": "running", "resumed": args.resume, "selection": [list(s) for s in SELECTION]}
    save(args.output / "run.json", run)
    session_results = []
    for sid, clip_id in SELECTION:
        session = next(s for s in library["sessions"] if s["session_id"] == sid)
        clip = next(c for c in session["clips"] if c["clip_id"] == clip_id)
        source = Path(session["source_directory"])
        dest = args.output / sid
        dest.mkdir(exist_ok=args.resume)
        if args.resume and (dest / "excerpts_manifest.json").exists():
            excerpts = json.loads((dest / "excerpts_manifest.json").read_text("utf-8"))["excerpts"]
            clock = AudioClock(read_rows(source / "audio_timing.jsonl"), excerpts[0]["sample_rate_hz"])
        else:
            clock, excerpts = select_excerpts(source, clip, dest)
        save(dest / "excerpts_manifest.json", {"session_id": sid, "clip_id": clip_id,
             "source_directory": str(source), "excerpts": excerpts})
        manifest = json.loads((library_path / "sessions" / sid / "source_manifest.json").read_text("utf-8-sig"))
        states = StateHistory(read_rows(library_path / clip["state_file"]), manifest["state_channels"])
        controls = ControlHistory(read_rows(library_path / clip["control_file"]), manifest["control_channels"], ObservationConfig(history_s=10))
        transcripts = read_rows(dest / "asr_segments.jsonl") if args.resume and (dest / "asr_segments.jsonl").exists() else []
        completed_records = {(r["excerpt"], r["segment_index"]) for r in transcripts}
        for excerpt in excerpts:
            if args.resume and (dest / excerpt["excerpt"].replace(".wav", ".srt")).exists():
                continue
            print(f"Transcribing {sid} {excerpt['excerpt']}: session {timestamp(excerpt['source_start_s'])}-{timestamp(excerpt['source_end_s'])}", flush=True)
            segments, info = model.transcribe(str(dest / excerpt["excerpt"]), language="zh", beam_size=5,
                temperature=0.0, condition_on_previous_text=False, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500})
            subtitle = []
            for index, segment in enumerate(segments, 1):
                start_sample = excerpt["start_sample"] + segment.start * clock.rate
                end_sample = min(excerpt["end_sample"], excerpt["start_sample"] + segment.end * clock.rate)
                t0, t1 = clock.elapsed_at(start_sample), clock.elapsed_at(end_sample)
                flags = []
                if segment.avg_logprob < -1:
                    flags.append("low_avg_logprob")
                if segment.no_speech_prob > .6:
                    flags.append("high_no_speech_probability")
                if segment.compression_ratio > 2.4:
                    flags.append("repetition_risk")
                record = {"session_id": sid, "clip_id": clip_id, "excerpt": excerpt["excerpt"],
                          "segment_index": index, "excerpt_start_s": segment.start, "excerpt_end_s": segment.end,
                          "start_elapsed_us": round(t0 * 1e6), "end_elapsed_us": round(t1 * 1e6),
                          "available_elapsed_us": round(t1 * 1e6), "original_wav_start_s": start_sample / clock.rate,
                          "original_wav_end_s": end_sample / clock.rate,
                          "text": segment.text.strip(), "speaker": "unknown", "role": "unknown",
                          "asr_reviewed": False, "avg_logprob": segment.avg_logprob,
                          "no_speech_prob": segment.no_speech_prob, "compression_ratio": segment.compression_ratio,
                          "quality_flags": flags}
                subtitle.extend([str(index), f"{srt_time(segment.start)} --> {srt_time(segment.end)}", record["text"], ""])
                if (excerpt["excerpt"], index) in completed_records:
                    continue
                transcripts.append(record)
                append_json(dest / "asr_segments.jsonl", record)
                state_index = bisect_right(states.times, t1) - 1
                observation, issue = make_observation(states, controls, state_index, BuildConfig())
                append_json(dest / "aligned_context.jsonl", {"utterance": record,
                    "context_available_at_s": t1, "latest_state_at_s": states.times[state_index],
                    "state_age_s": t1 - states.times[state_index],
                    "context_issue": issue, "observation": observation["context"] if observation else None,
                    "usage": "review only; not an intent/assistance ground-truth label"})
                print(f"  {timestamp(t0)}-{timestamp(t1)} {record['text']} [logp={segment.avg_logprob:.2f}]", flush=True)
            (dest / excerpt["excerpt"].replace(".wav", ".srt")).write_text("\n".join(subtitle), encoding="utf-8")
            excerpt["vad_audio_s"] = info.duration_after_vad
            excerpt["asr_language_probability"] = info.language_probability
        save(dest / "excerpts_manifest.json", {"session_id": sid, "clip_id": clip_id,
             "source_directory": str(source), "excerpts": excerpts, "transcribed_segments": len(transcripts)})
        lines = [f"# {sid}: 音频对齐与初步转写", "", "仅对选定片段转写。文本为本地 ASR 原始输出，未人工逐句听写，不作为已确认意图标签；说话者/角色未知。",
                 "", "时间是源 session 的 elapsed_us，不是节选 WAV 的播放时间。每段字幕 SRT 使用对应节选 WAV 的播放时间。", ""]
        for r in transcripts:
            lines.append(f"- [{timestamp(r['start_elapsed_us']/1e6)}–{timestamp(r['end_elapsed_us']/1e6)}] {r['text']}  （logp={r['avg_logprob']:.2f}；{'、'.join(r['quality_flags']) or '未触发ASR数值预警'}）")
        (dest / "transcript.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        session_results.append({"session_id": sid, "clip_id": clip_id, "audio_seconds": sum(x["duration_s"] for x in excerpts),
                                "segments": len(transcripts), "flagged_segments": sum(bool(r["quality_flags"]) for r in transcripts)})
    run.update(status="complete", elapsed_s=time.monotonic() - started, sessions=session_results)
    save(args.output / "run.json", run)
    print(json.dumps(run["sessions"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
