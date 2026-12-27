from __future__ import annotations

import json
import math
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Optional

import edge_tts
import numpy as np
from groq import Groq

from engine import AudioPackage, BeatTiming, ScriptBeat, ViralScript, WordTimestamp
from engine.config import CHANNELS, GROQ_WHISPER_MODEL, PHONETIC_MAP_BHARAT
from engine.voiceover_analyzer import analyze_and_remediate_voiceover, analyze_voiceover

SAMPLE_RATE = 48000
_KOKORO_PIPELINE = None
_CHATTERBOX_MLX_MODELS: dict[str, object] = {}


def apply_phonetic_map(text: str, channel_key: str) -> str:
    if channel_key != "bharat":
        return text
    out = text
    for term in sorted(PHONETIC_MAP_BHARAT.keys(), key=len, reverse=True):
        replacement = PHONETIC_MAP_BHARAT[term]
        out = re.sub(rf"\b{re.escape(term)}\b", replacement, out, flags=re.IGNORECASE)
    return out


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd[:4])}): {proc.stderr[-800:]}")
    return proc.stdout.strip()


def probe_duration(path: str) -> float:
    out = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ]
    )
    return float(out)


def _get_kokoro_pipeline():
    global _KOKORO_PIPELINE
    if _KOKORO_PIPELINE is None:
        from kokoro import KPipeline

        _KOKORO_PIPELINE = KPipeline(lang_code="a")
    return _KOKORO_PIPELINE


def _get_chatterbox_mlx_model(model_id: str):
    if model_id not in _CHATTERBOX_MLX_MODELS:
        from mlx_audio.tts.utils import load_model

        _CHATTERBOX_MLX_MODELS[model_id] = load_model(model_id)
    return _CHATTERBOX_MLX_MODELS[model_id]


def _normalize_spoken_for_clone(text: str) -> str:
    t = (text or "").replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    t = re.sub(r"(\d+)\s*-\s*(\d+)\s*%", r"\1 to \2 percent", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", t)
    t = re.sub(r"\bkg[\s-]*force\b", "kilogram-force", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*kN\b", r"\1 kilonewtons", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*kg\b", r"\1 kilograms", t)
    return re.sub(r"\s+", " ", t).strip()


def _strip_dead_air(in_wav: str, out_wav: str, preserve_internal_pauses: bool = False) -> float:
    if preserve_internal_pauses:
        afilter = (
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-44dB:detection=peak,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-44dB:detection=peak,"
            "afade=t=in:st=0:d=0.01,"
            "areverse,"
            "afade=t=in:st=0:d=0.01"
        )
    else:
        afilter = (
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB:detection=peak,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB:detection=peak,"
            "afade=t=in:st=0:d=0.01,"
            "areverse,"
            "silenceremove=stop_periods=-1:stop_duration=0.15:stop_threshold=-42dB:detection=peak,"
            "afade=t=in:st=0:d=0.01"
        )
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            in_wav,
            "-af",
            afilter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_wav,
        ]
    )
    dur = probe_duration(out_wav)
    if dur < 0.12:
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                in_wav,
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                out_wav,
            ]
        )
        dur = probe_duration(out_wav)
    return dur


async def synthesize_beat_wav(
    beat: ScriptBeat,
    channel_key: str,
    beat_idx: int,
    work_dir: Path,
) -> tuple[str, float]:
    cfg = CHANNELS[channel_key]
    prosody = cfg["beat_prosody"].get(beat.beat_type, cfg["beat_prosody"]["mechanism"])
    tts_text = apply_phonetic_map(beat.display_text, channel_key)

    raw_wav = str(work_dir / f"beat_{beat_idx:02d}_raw.wav")
    clean_wav = str(work_dir / f"beat_{beat_idx:02d}_clean.wav")

    synthesized_chatterbox = False
    if cfg["tts_engine"] == "chatterbox_mlx":
        ref_path = Path(os.getenv("VOICE_REF_PATH", cfg.get("voice_ref_path", ""))).expanduser()
        if ref_path.exists():
            try:
                import soundfile as sf

                model_id = cfg.get("chatterbox_model", "mlx-community/chatterbox-fp16")
                model = _get_chatterbox_mlx_model(model_id)
                model_sr = int(getattr(model, "sample_rate", 24000))
                spoken = _normalize_spoken_for_clone(tts_text)
                gen_kwargs = {
                    "text": spoken,
                    "ref_audio": str(ref_path),
                    "lang_code": "en",
                    "exaggeration": float(prosody.get("exaggeration", 0.52)),
                    "cfg_weight": float(prosody.get("cfg_weight", 0.64)),
                }
                try:
                    results = model.generate(**gen_kwargs)
                except TypeError:
                    results = model.generate(text=spoken, ref_audio=str(ref_path), lang_code="en")

                chunks = [
                    np.asarray(res.audio, dtype=np.float32).reshape(-1)
                    for res in results
                    if np.asarray(res.audio).size > 0
                ]
                if not chunks:
                    raise RuntimeError("Chatterbox MLX returned empty audio.")
                cb_wav = str(work_dir / f"beat_{beat_idx:02d}_cb.wav")
                sf.write(cb_wav, np.concatenate(chunks), model_sr)
                # Gentle broadcast vocal chain (Master QA standard): natural pace, mild noise control
                # without gate pumping/watery artifacts, light mud trim, subtle presence lift, controlled de-ess.
                af_parts = [
                    "atempo=0.90",
                    "highpass=f=85",
                    "afftdn=nf=-20",
                    "equalizer=f=260:t=q:w=1.4:g=-2.0",
                    "equalizer=f=3000:t=q:w=1.4:g=1.8",
                    "equalizer=f=6800:t=q:w=2.0:g=-3.0",
                    "lowpass=f=11500",
                    "acompressor=threshold=-20dB:ratio=2.2:attack=12:release=90:makeup=1.5",
                ]
                if beat.beat_type == "pattern_break" or beat.bgm_mute_drop:
                    af_parts.append("volume=-1.5dB")
                _run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        cb_wav,
                        "-af",
                        ",".join(af_parts),
                        "-ar",
                        str(SAMPLE_RATE),
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        raw_wav,
                    ]
                )
                synthesized_chatterbox = True
            except Exception as exc:
                print(f"[Audio] Chatterbox MLX unavailable on beat {beat_idx} ({exc}); falling back.")
        else:
            print(f"[Audio] Voice reference missing at {ref_path}; falling back from Chatterbox MLX.")

    if synthesized_chatterbox:
        pass
    elif cfg["tts_engine"] == "edge":
        tmp_mp3 = str(work_dir / f"beat_{beat_idx:02d}.mp3")
        comm = edge_tts.Communicate(
            text=tts_text,
            voice=cfg["voice"],
            rate=prosody["rate"],
            pitch=prosody["pitch"],
        )
        await comm.save(tmp_mp3)
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                tmp_mp3,
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                raw_wav,
            ]
        )
    else:
        try:
            import soundfile as sf

            pipeline = _get_kokoro_pipeline()
            speed = float(prosody["speed"])
            pitch_factor = float(prosody["pitch_factor"])
            chunks = [audio for _, _, audio in pipeline(tts_text, voice=cfg["voice"], speed=speed)]
            if not chunks:
                raise RuntimeError("Kokoro returned empty audio.")
            full_audio = np.concatenate(chunks)
            kokoro_wav = str(work_dir / f"beat_{beat_idx:02d}_k24.wav")
            sf.write(kokoro_wav, full_audio, 24000)

            if abs(pitch_factor - 1.0) > 1e-4:
                af = f"asetrate={24000 * pitch_factor:.2f},aresample={SAMPLE_RATE},atempo={1.0 / pitch_factor:.4f}"
            else:
                af = f"aresample={SAMPLE_RATE}"

            _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    kokoro_wav,
                    "-af",
                    af,
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    raw_wav,
                ]
            )
        except Exception as exc:
            print(f"[Audio] Kokoro failed on beat {beat_idx} ({exc}); falling back to edge-tts.")
            tmp_mp3 = str(work_dir / f"beat_{beat_idx:02d}_fb.mp3")
            rate_pct = int(round((float(prosody.get("speed", 1.0)) - 1.0) * 100))
            pitch_hz = int(round((float(prosody.get("pitch_factor", 1.0)) - 1.0) * 100))
            comm = edge_tts.Communicate(
                text=tts_text,
                voice="en-US-ChristopherNeural",
                rate=f"{rate_pct:+d}%",
                pitch=f"{pitch_hz:+d}Hz",
            )
            await comm.save(tmp_mp3)
            _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    tmp_mp3,
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    raw_wav,
                ]
            )

    dur = _strip_dead_air(raw_wav, clean_wav, preserve_internal_pauses=synthesized_chatterbox)
    return clean_wav, dur


def _write_silence_wav(path: str, duration_sec: float) -> None:
    n_samples = max(1, int(round(duration_sec * SAMPLE_RATE)))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"\x00\x00" * n_samples)


def concatenate_beats_with_contrast_gaps(
    beats: list[ScriptBeat],
    beat_wavs: list[tuple[str, float]],
    work_dir: Path,
) -> tuple[str, list[BeatTiming], float]:
    concat_items: list[str] = []
    timings: list[BeatTiming] = []
    cursor = 0.0

    for idx, (beat, (wav_path, dur)) in enumerate(zip(beats, beat_wavs)):
        if idx > 0:
            prev_beat = beats[idx - 1]
            if beat.beat_type == "pattern_break":
                gap_sec = 0.38
            elif prev_beat.beat_type == "pattern_break":
                gap_sec = 0.28
            else:
                gap_sec = 0.22

            gap_wav = str(work_dir / f"gap_{idx:02d}.wav")
            _write_silence_wav(gap_wav, gap_sec)
            concat_items.append(gap_wav)
            cursor += gap_sec

        start_t = cursor
        end_t = cursor + dur
        timings.append(
            BeatTiming(
                beat_index=idx,
                beat_type=beat.beat_type,
                display_text=beat.display_text,
                start=round(start_t, 4),
                end=round(end_t, 4),
                bgm_mute_drop=beat.bgm_mute_drop,
            )
        )
        concat_items.append(wav_path)
        cursor = end_t

    list_file = work_dir / "voice_concat.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for item in concat_items:
            safe_path = item.replace("'", "'\\''")
            f.write(f"file '{safe_path}'\n")

    voice_only_wav = str(work_dir / "voice_only.wav")
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            voice_only_wav,
        ]
    )
    total_dur = probe_duration(voice_only_wav)
    return voice_only_wav, timings, total_dur


def transcribe_with_whisper(voice_wav: str, display_prompt: str, work_dir: Path) -> list[WordTimestamp]:
    upload_mp3 = str(work_dir / "voice_whisper.mp3")
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            voice_wav,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "64k",
            upload_mp3,
        ]
    )
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    with open(upload_mp3, "rb") as audio_file:
        resp = client.audio.transcriptions.create(
            file=(Path(upload_mp3).name, audio_file.read()),
            model=GROQ_WHISPER_MODEL,
            response_format="verbose_json",
            timestamp_granularities=["word"],
            language="en",
            prompt=display_prompt[:800],
        )

    raw_words = getattr(resp, "words", None) or []
    words: list[WordTimestamp] = []
    for item in raw_words:
        if isinstance(item, dict):
            w_text = str(item.get("word", "")).strip()
            w_start = float(item.get("start", 0.0))
            w_end = float(item.get("end", w_start))
        else:
            w_text = str(getattr(item, "word", "")).strip()
            w_start = float(getattr(item, "start", 0.0))
            w_end = float(getattr(item, "end", w_start))
        if w_text:
            words.append(WordTimestamp(word=w_text, start=round(w_start, 4), end=round(w_end, 4)))
    print(f"[Audio] Groq {GROQ_WHISPER_MODEL} aligned {len(words)} words.")
    return words


def _norm_token(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def locate_pattern_break_timing(
    beat_timings: list[BeatTiming],
    words: list[WordTimestamp],
    total_duration: float,
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    pb_beat = next((bt for bt in beat_timings if bt.bgm_mute_drop or bt.beat_type == "pattern_break"), None)
    if pb_beat is None:
        return None, None

    next_beat = next((bt for bt in beat_timings if bt.beat_index == pb_beat.beat_index + 1), None)

    pb_start = pb_beat.start
    pb_end = pb_beat.end
    impact_time = next_beat.start if next_beat is not None else None

    if words:
        target_tokens = [_norm_token(t) for t in pb_beat.display_text.split() if _norm_token(t)]
        window_indices = [
            i
            for i, w in enumerate(words)
            if (pb_beat.start - 0.40) <= w.start <= (pb_beat.end + 0.40)
        ]

        matched_indices: list[int] = []
        if target_tokens and window_indices:
            for pos in range(len(window_indices)):
                idx0 = window_indices[pos]
                cand = [_norm_token(words[idx0 + k].word) for k in range(len(target_tokens)) if idx0 + k < len(words)]
                if cand == target_tokens:
                    matched_indices = [idx0 + k for k in range(len(target_tokens))]
                    break

        if not matched_indices and window_indices:
            matched_indices = [
                i for i in window_indices if (pb_beat.start - 0.12) <= w_mid(words[i]) <= (pb_beat.end + 0.12)
            ]

        if matched_indices:
            pb_start = words[matched_indices[0]].start
            pb_end = words[matched_indices[-1]].end
            next_word_idx = matched_indices[-1] + 1
            if next_word_idx < len(words):
                impact_time = words[next_word_idx].start

    mute_start = round(max(0.0, pb_start - 0.150), 4)
    mute_end = round(min(total_duration, pb_end + 0.200), 4)
    if impact_time is not None:
        impact_time = round(max(mute_end - 0.03, min(total_duration - 0.05, impact_time)), 4)

    return (mute_start, mute_end), impact_time


def w_mid(w: WordTimestamp) -> float:
    return (w.start + w.end) / 2.0


def synthesize_impact_sfx(out_wav: str) -> str:
    dur = 0.42
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False, dtype=np.float64)
    freq = 36.0 + (62.0 * np.exp(-t * 14.0))
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    sub_body = np.sin(phase) * np.exp(-t * 7.5)

    rng = np.random.default_rng(42)
    click = rng.normal(0.0, 1.0, size=t.shape) * np.exp(-t * 140.0) * 0.28

    sig = sub_body + click
    attack = np.minimum(1.0, t / 0.004)
    sig *= attack
    peak = np.max(np.abs(sig)) or 1.0
    pcm = np.clip((sig / peak) * 0.85 * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return out_wav


def ensure_bgm_wav(channel_key: str, duration_sec: float, work_dir: Path) -> str:
    mood = CHANNELS[channel_key]["bgm_mood"]
    for ext in ("mp3", "wav", "m4a"):
        candidate = Path("assets") / f"bgm_{mood}.{ext}"
        if candidate.exists():
            out_wav = str(work_dir / "bgm_source.wav")
            _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(candidate),
                    "-t",
                    f"{duration_sec:.3f}",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    out_wav,
                ]
            )
            return out_wav

    dur = max(1.0, duration_sec + 0.5)
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False, dtype=np.float64)

    if mood == "ancient":
        lfo = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.18 * t)
        bed = (
            0.50 * np.sin(2.0 * math.pi * 73.42 * t)
            + 0.30 * np.sin(2.0 * math.pi * 110.00 * t)
            + 0.16 * np.sin(2.0 * math.pi * 146.83 * t)
            + 0.08 * np.sin(2.0 * math.pi * 220.00 * t)
        ) * lfo
    else:
        pulse = 0.72 + 0.28 * (0.5 + 0.5 * np.sin(2.0 * math.pi * (110.0 / 60.0) * t)) ** 3
        bed = (
            0.52 * np.sin(2.0 * math.pi * 65.41 * t)
            + 0.28 * np.sin(2.0 * math.pi * 98.00 * t)
            + 0.16 * np.sin(2.0 * math.pi * 130.81 * t)
            + 0.06 * np.sin(2.0 * math.pi * 196.00 * t)
        ) * pulse

    peak = np.max(np.abs(bed)) or 1.0
    pcm = np.clip((bed / peak) * 0.5 * 32767.0, -32768, 32767).astype(np.int16)
    out_wav = str(work_dir / "bgm_procedural.wav")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return out_wav


def mix_audio_with_mute_drop(
    voice_wav: str,
    bgm_wav: str,
    impact_sfx_wav: str,
    duration_sec: float,
    mute_drop_window: Optional[tuple[float, float]],
    impact_sfx_time: Optional[float],
    out_master_wav: str,
    extra_mute_windows: Optional[list[tuple[float, float]]] = None,
) -> str:
    bgm_filters = [
        f"atrim=0:{duration_sec:.4f}",
        "asetpts=PTS-STARTPTS",
        "loudnorm=I=-15:TP=-2:LRA=7,volume=-20dB",
    ]
    mute_windows: list[tuple[float, float]] = []
    if mute_drop_window is not None:
        mute_windows.append(mute_drop_window)
    for win in extra_mute_windows or []:
        if win is not None and win[1] > win[0]:
            mute_windows.append(win)
    for m_start, m_end in mute_windows:
        s = max(0.0, float(m_start))
        e = min(duration_sec, float(m_end))
        if e > s:
            bgm_filters.append(f"volume=0:enable='between(t,{s:.4f},{e:.4f})'")

    bgm_chain = ",".join(bgm_filters)

    # Single-pass mastering loudnorm (avoid double-loudnorm flattening of vocal LRA)
    if impact_sfx_time is not None:
        delay_ms = max(0, int(round(impact_sfx_time * 1000)))
        filter_complex = (
            f"[0:a]atrim=0:{duration_sec:.4f},asetpts=PTS-STARTPTS[v_clean];"
            f"[1:a]{bgm_chain}[bgm_ducked];"
            f"[2:a]volume=0.55,adelay={delay_ms}|{delay_ms}[sfx_hit];"
            f"[v_clean][bgm_ducked][sfx_hit]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11,"
            f"atrim=0:{duration_sec:.4f},asetpts=PTS-STARTPTS[master]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            voice_wav,
            "-i",
            bgm_wav,
            "-i",
            impact_sfx_wav,
            "-filter_complex",
            filter_complex,
            "-map",
            "[master]",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_master_wav,
        ]
    else:
        filter_complex = (
            f"[0:a]atrim=0:{duration_sec:.4f},asetpts=PTS-STARTPTS[v_clean];"
            f"[1:a]{bgm_chain}[bgm_ducked];"
            f"[v_clean][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11,"
            f"atrim=0:{duration_sec:.4f},asetpts=PTS-STARTPTS[master]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            voice_wav,
            "-i",
            bgm_wav,
            "-filter_complex",
            filter_complex,
            "-map",
            "[master]",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_master_wav,
        ]

    _run_cmd(cmd)
    return out_master_wav


VOICEOVER_DIR = Path("voiceovers")
VOICEOVER_EXTS = (".wav", ".m4a", ".mp3", ".aac", ".flac", ".ogg")


def find_human_voiceover(
    topic_slug: str,
    explicit_path: Optional[str] = None,
    voiceover_dir: Path = VOICEOVER_DIR,
) -> Optional[Path]:
    """Locate a human voiceover recording by explicit path, VOICEOVER_PATH env, or voiceovers/<slug>.*."""
    candidate_raw = (explicit_path or os.getenv("VOICEOVER_PATH", "")).strip()
    if candidate_raw:
        p = Path(candidate_raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Human voiceover not found at {p}")
        return p

    if topic_slug and voiceover_dir.exists():
        for ext in VOICEOVER_EXTS:
            p = voiceover_dir / f"{topic_slug}{ext}"
            if p.exists():
                return p
    return None


def clean_human_voiceover(in_audio: str, out_wav: str) -> float:
    """Convert any Mac/phone voice recording (.m4a/.wav/.mp3) to clean 48kHz mono PCM."""
    afilter = (
        "highpass=f=85,"
        "afftdn=nf=-20,"
        "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB:detection=peak,"
        "afade=t=in:st=0:d=0.01,"
        "areverse,"
        "afade=t=in:st=0:d=0.01"
    )
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            in_audio,
            "-af",
            afilter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_wav,
        ]
    )
    dur = probe_duration(out_wav)
    if dur < 0.5:
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                in_audio,
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                out_wav,
            ]
        )
        dur = probe_duration(out_wav)
    return dur


def align_beats_to_words(
    beats: list[ScriptBeat],
    words: list[WordTimestamp],
    total_duration: float,
) -> list[BeatTiming]:
    """Align script beats monotonically onto Whisper word timestamps for a continuous human voiceover."""
    if not beats:
        return []

    word_counts = [
        max(1, len([t for t in beat.display_text.split() if _norm_token(t)]))
        for beat in beats
    ]
    total_script_words = sum(word_counts)

    if not words:
        timings: list[BeatTiming] = []
        cursor = 0.0
        for idx, (beat, wc) in enumerate(zip(beats, word_counts)):
            share = total_duration * (wc / total_script_words)
            end_t = total_duration if idx == len(beats) - 1 else min(total_duration, cursor + share)
            timings.append(
                BeatTiming(
                    beat_index=idx,
                    beat_type=beat.beat_type,
                    display_text=beat.display_text,
                    start=round(cursor, 4),
                    end=round(max(cursor + 0.05, end_t), 4),
                    bgm_mute_drop=beat.bgm_mute_drop,
                )
            )
            cursor = end_t
        return timings

    n_words = len(words)
    norm_words = [_norm_token(w.word) for w in words]
    beat_start_word_idx: list[int] = [0]
    cum_script_words = 0

    for idx in range(1, len(beats)):
        cum_script_words += word_counts[idx - 1]
        expected_idx = int(round((cum_script_words / total_script_words) * n_words))
        min_idx = min(n_words - 1, beat_start_word_idx[-1] + 1)
        max_idx = max(min_idx, n_words - (len(beats) - idx))
        expected_idx = max(min_idx, min(max_idx, expected_idx))

        beat_tokens = [_norm_token(t) for t in beats[idx].display_text.split() if _norm_token(t)]
        probe_tokens = beat_tokens[:3]
        best_idx = expected_idx
        best_score = -1.0

        search_lo = max(min_idx, expected_idx - 10)
        search_hi = min(max_idx, expected_idx + 10)
        if probe_tokens:
            for cand in range(search_lo, search_hi + 1):
                matches = sum(
                    1
                    for k, tok in enumerate(probe_tokens)
                    if cand + k < n_words and norm_words[cand + k] == tok
                )
                if matches > 0:
                    dist_penalty = abs(cand - expected_idx) * 0.05
                    score = matches - dist_penalty
                    if score > best_score:
                        best_score = score
                        best_idx = cand
        beat_start_word_idx.append(best_idx)

    timings = []
    for idx, beat in enumerate(beats):
        w_start_i = beat_start_word_idx[idx]
        w_end_i = (beat_start_word_idx[idx + 1] - 1) if idx + 1 < len(beats) else (n_words - 1)
        w_end_i = max(w_start_i, min(n_words - 1, w_end_i))

        start_t = 0.0 if idx == 0 else words[w_start_i].start
        if idx + 1 < len(beats):
            next_start = words[beat_start_word_idx[idx + 1]].start
            end_t = max(words[w_end_i].end, next_start)
        else:
            end_t = total_duration

        start_t = max(0.0, min(total_duration, start_t))
        end_t = max(start_t + 0.05, min(total_duration, end_t))
        timings.append(
            BeatTiming(
                beat_index=idx,
                beat_type=beat.beat_type,
                display_text=beat.display_text,
                start=round(start_t, 4),
                end=round(end_t, 4),
                bgm_mute_drop=beat.bgm_mute_drop,
            )
        )
    return timings


async def build_audio_package(
    script: ViralScript,
    channel_key: str,
    work_dir: Path,
    voiceover_path: Optional[str] = None,
) -> AudioPackage:
    work_dir.mkdir(parents=True, exist_ok=True)
    human_vo = find_human_voiceover(script.topic_slug, explicit_path=voiceover_path)

    if human_vo is not None:
        print(f"[Audio] Using human voiceover '{human_vo}' for '{CHANNELS[channel_key]['name']}'...")
        voice_only_wav = str(work_dir / "voice_only.wav")
        total_dur = clean_human_voiceover(str(human_vo), voice_only_wav)
        words = transcribe_with_whisper(voice_only_wav, script.full_display_text, work_dir)
        beat_timings = align_beats_to_words(script.beats, words, total_dur)
        for bt in beat_timings:
            print(f"  [Beat {bt.beat_index} | {bt.beat_type}] {bt.start:.2f}s->{bt.end:.2f}s — {bt.display_text}")
    else:
        beat_wavs: list[tuple[str, float]] = []

        print(f"[Audio] Synthesizing {len(script.beats)} beats individually for '{CHANNELS[channel_key]['name']}'...")
        for idx, beat in enumerate(script.beats):
            wav_path, dur = await synthesize_beat_wav(beat, channel_key, idx, work_dir)
            beat_wavs.append((wav_path, dur))
            print(f"  [Beat {idx} | {beat.beat_type}] {dur:.2f}s — {beat.display_text}")

        voice_only_wav, beat_timings, total_dur = concatenate_beats_with_contrast_gaps(
            script.beats, beat_wavs, work_dir
        )
        words = transcribe_with_whisper(voice_only_wav, script.full_display_text, work_dir)

    # Analyze and automatically remediate fixable voice-over defects BEFORE mixing & rendering
    voice_only_wav, words, beat_timings, total_dur, voice_report = analyze_and_remediate_voiceover(
        voice_wav=voice_only_wav,
        script=script,
        words=words,
        beat_timings=beat_timings,
        work_dir=work_dir,
        retranscribe_fn=lambda p: transcribe_with_whisper(p, script.full_display_text, work_dir),
        realign_beats_fn=align_beats_to_words,
    )

    mute_window, impact_time = locate_pattern_break_timing(beat_timings, words, total_dur)

    bgm_wav = ensure_bgm_wav(channel_key, total_dur, work_dir)
    impact_sfx_wav = synthesize_impact_sfx(str(work_dir / "impact_sfx.wav"))
    master_wav = str(work_dir / "master_audio.wav")

    mix_audio_with_mute_drop(
        voice_wav=voice_only_wav,
        bgm_wav=bgm_wav,
        impact_sfx_wav=impact_sfx_wav,
        duration_sec=total_dur,
        mute_drop_window=mute_window,
        impact_sfx_time=impact_time,
        out_master_wav=master_wav,
    )

    master_report = analyze_voiceover(
        master_wav,
        script=script,
        words=words,
        beat_timings=beat_timings,
        stage="master",
        voice_only_lufs=voice_report.metrics.integrated_lufs,
        work_dir=work_dir,
    )
    combined_passed = voice_report.passed and master_report.passed
    status = "PASS" if combined_passed else "FAIL"
    print(
        f"[Audio QC {status}] Score: {master_report.score}/100 (VO: {voice_report.score}/100) | "
        f"Integrated: {master_report.metrics.integrated_lufs} LUFS | "
        f"LRA: {master_report.metrics.lra_lu} LU | True Peak: {master_report.metrics.true_peak_dbtp} dBTP | "
        f"{master_report.metrics.sample_rate} Hz {master_report.metrics.channels}ch ({total_dur:.2f}s) | "
        f"BGM Mute-Drop: {mute_window} | Impact SFX: {impact_time}s"
    )
    for issue in list(dict.fromkeys(voice_report.critical_defects + master_report.critical_defects)):
        print(f"[Audio QC CRITICAL] {issue}")
    for warn in list(dict.fromkeys(voice_report.warnings + master_report.warnings)):
        print(f"[Audio QC WARN] {warn}")

    qa_payload = {
        "passed": combined_passed,
        "score": min(voice_report.score, master_report.score),
        "critical_defects": list(dict.fromkeys(voice_report.critical_defects + master_report.critical_defects)),
        "warnings": list(dict.fromkeys(voice_report.warnings + master_report.warnings)),
        "voice_only": voice_report.model_dump(),
        "master": master_report.model_dump(),
    }
    return AudioPackage(
        master_audio_path=master_wav,
        voice_only_path=voice_only_wav,
        duration_sec=round(total_dur, 4),
        words=words,
        beat_timings=beat_timings,
        mute_drop_window=mute_window,
        impact_sfx_time=impact_time,
        qa_report=qa_payload,
    )


def measure_audio_qc(audio_path: str) -> dict:
    """Measure real BS.1770 loudness, LRA, True Peak (dBTP), sample rate, and channels via FFmpeg."""
    probe_raw = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels:format=duration",
            "-of",
            "json",
            audio_path,
        ]
    )
    probe = json.loads(probe_raw)
    stream = (probe.get("streams") or [{}])[0]
    sample_rate = int(stream.get("sample_rate", 0) or 0)
    channels = int(stream.get("channels", 0) or 0)
    duration_sec = float((probe.get("format") or {}).get("duration", 0.0) or 0.0)

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            audio_path,
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg ebur128 QC failed: {proc.stderr[-600:]}")

    stderr = proc.stderr
    summary = stderr.split("Summary:")[-1] if "Summary:" in stderr else stderr

    m_i = re.search(r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", summary)
    m_lra = re.search(r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", summary)
    m_tp = re.search(r"True peak:\s*(?:\n|\r\n)?\s*Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", summary)

    integrated_lufs = float(m_i.group(1)) if m_i else None
    lra_lu = float(m_lra.group(1)) if m_lra else None
    true_peak_dbtp = float(m_tp.group(1)) if m_tp else None

    issues: list[str] = []
    warnings: list[str] = []

    if duration_sec <= 0.1:
        issues.append(f"Invalid or silent duration: {duration_sec:.3f}s")
    if sample_rate != SAMPLE_RATE:
        issues.append(f"Sample rate {sample_rate} Hz does not match required {SAMPLE_RATE} Hz")
    if true_peak_dbtp is None:
        issues.append("Could not measure BS.1770 True Peak (dBTP)")
    elif true_peak_dbtp > -1.0:
        issues.append(f"True Peak {true_peak_dbtp:.1f} dBTP exceeds -1.0 dBTP safety ceiling (clipping risk)")

    if integrated_lufs is not None and not (-17.0 <= integrated_lufs <= -12.5):
        warnings.append(
            f"Integrated loudness {integrated_lufs:.1f} LUFS is outside YouTube Shorts practical target (-16 to -14 LUFS)"
        )
    if lra_lu is not None and lra_lu < 2.0:
        warnings.append(f"LRA {lra_lu:.1f} LU is overly flat/compressed (target natural factual dialogue <= 6 LU)")
    elif lra_lu is not None and lra_lu > 8.0:
        warnings.append(f"LRA {lra_lu:.1f} LU may have too much dynamic swing for mobile Shorts playback")

    return {
        "path": audio_path,
        "duration_sec": round(duration_sec, 4),
        "sample_rate": sample_rate,
        "channels": channels,
        "integrated_lufs": integrated_lufs,
        "lra_lu": lra_lu,
        "true_peak_dbtp": true_peak_dbtp,
        "issues": issues,
        "warnings": warnings,
        "passed": len(issues) == 0,
    }
