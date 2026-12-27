from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from pydantic import BaseModel, Field

from engine import BeatTiming, ScriptBeat, ViralScript, WordTimestamp

SAMPLE_RATE = 48000

# Master Prompt + YouTube Shorts / Neural-TTS thresholds
TARGET_WPM_MIN = 115.0
TARGET_WPM_MAX = 170.0
CRITICAL_WPM_MAX = 195.0
CRITICAL_WPM_MIN = 85.0
MAX_HOOK_LATENCY_SEC = 0.25
MAX_SHORTS_DURATION_SEC = 58.0
MAX_MID_PAUSE_SEC = 1.15
MIN_WORD_ACCURACY_WARN = 0.85
MIN_WORD_ACCURACY_CRIT = 0.68
MIN_PASS_SCORE = 70

_FILLER_TOKENS = {"um", "umm", "uh", "uhh", "ah", "ahh", "er", "erm"}


class VoiceoverMetrics(BaseModel):
    duration_sec: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    integrated_lufs: Optional[float] = None
    lra_lu: Optional[float] = None
    true_peak_dbtp: Optional[float] = None
    wpm: float = 0.0
    max_beat_wpm: float = 0.0
    hook_start_sec: float = 0.0
    max_internal_pause_sec: float = 0.0
    word_accuracy: float = 1.0
    filler_count: int = 0
    repetition_count: int = 0
    click_events_per_min: float = 0.0
    plosive_bursts: int = 0
    sub_bass_ratio: float = 0.0
    mud_ratio: float = 0.0
    presence_ratio: float = 0.0
    sibilance_ratio: float = 0.0
    high_fizz_ratio: float = 0.0
    noise_floor_dbfs: float = -60.0
    snr_db: float = 35.0
    clipped_samples: int = 0
    dc_offset: float = 0.0
    dropout_count: int = 0
    pitch_cv: Optional[float] = None
    voice_to_master_delta_lu: Optional[float] = None


class VoiceoverAnalysisReport(BaseModel):
    stage: str = "voice_only"
    score: int = Field(ge=0, le=100)
    category_scores: dict[str, int] = Field(default_factory=dict)
    passed: bool = True
    critical_defects: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    remediation_actions: list[str] = Field(default_factory=list)
    metrics: VoiceoverMetrics = Field(default_factory=VoiceoverMetrics)


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd[:4])}): {proc.stderr[-800:]}")
    return proc.stdout.strip()


def _norm_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", (text or "").lower())
    return [w.strip("'") for w in cleaned.split() if w.strip("'")]


def _read_mono_pcm(audio_path: str, work_dir: Optional[Path] = None) -> tuple[np.ndarray, int]:
    """Load audio as float32 mono array in [-1.0, 1.0]. Converts via FFmpeg if not 16-bit mono WAV."""
    p = Path(audio_path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2 and n_ch == 1:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                return arr, sr
        except Exception:
            pass

    tmp_wav = str((work_dir or p.parent) / f".{p.stem}_analyze_tmp.wav")
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(p),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            tmp_wav,
        ]
    )
    try:
        with wave.open(tmp_wav, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return arr, sr
    finally:
        Path(tmp_wav).unlink(missing_ok=True)


def _measure_ebur128(audio_path: str) -> dict:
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
        raise RuntimeError(f"FFmpeg ebur128 failed: {proc.stderr[-600:]}")

    summary = proc.stderr.split("Summary:")[-1] if "Summary:" in proc.stderr else proc.stderr
    m_i = re.search(r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", summary)
    m_lra = re.search(r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", summary)
    m_tp = re.search(r"True peak:\s*(?:\n|\r\n)?\s*Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", summary)

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_sec": round(duration_sec, 4),
        "integrated_lufs": float(m_i.group(1)) if m_i else None,
        "lra_lu": float(m_lra.group(1)) if m_lra else None,
        "true_peak_dbtp": float(m_tp.group(1)) if m_tp else None,
    }


def _estimate_pitch_cv(samples: np.ndarray, sr: int) -> Optional[float]:
    """Estimate coefficient of variation of voiced pitch (F0) to flag monotony or erratic jumps."""
    if len(samples) < sr * 0.5:
        return None
    frame_len = int(0.03 * sr)
    hop = int(0.02 * sr)
    min_lag = max(1, int(sr / 300.0))  # 300 Hz max
    max_lag = max(min_lag + 1, int(sr / 75.0))  # 75 Hz min
    if frame_len <= max_lag:
        return None

    rms_all = float(np.sqrt(np.mean(samples**2)) + 1e-9)
    thresh = rms_all * 0.65
    f0s: list[float] = []
    # Cap analyzed frames for speed
    step = max(hop, len(samples) // 400)
    for start in range(0, len(samples) - frame_len, step):
        seg = samples[start : start + frame_len]
        if float(np.sqrt(np.mean(seg**2))) < thresh:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8:
            continue
        window = ac[min_lag:max_lag]
        if window.size == 0:
            continue
        peak_idx = int(np.argmax(window))
        if window[peak_idx] / ac[0] > 0.45:
            lag = min_lag + peak_idx
            f0s.append(sr / float(lag))
    if len(f0s) < 8:
        return None
    arr = np.asarray(f0s, dtype=np.float64)
    med = float(np.median(arr))
    if med <= 0:
        return None
    # Trim extreme octave-error outliers
    inliers = arr[(arr >= med * 0.65) & (arr <= med * 1.45)]
    if len(inliers) < 6:
        return None
    return round(float(np.std(inliers) / np.mean(inliers)), 4)


def _analyze_signal_features(samples: np.ndarray, sr: int) -> dict:
    """Compute spectral balance, mouth/saliva click density, plosives, noise floor, SNR, clipping, dropouts."""
    n = len(samples)
    if n < max(256, int(0.05 * sr)):
        return {
            "click_events_per_min": 0.0,
            "plosive_bursts": 0,
            "sub_bass_ratio": 0.0,
            "mud_ratio": 0.0,
            "presence_ratio": 0.0,
            "sibilance_ratio": 0.0,
            "high_fizz_ratio": 0.0,
            "noise_floor_dbfs": -90.0,
            "snr_db": 0.0,
            "clipped_samples": 0,
            "dc_offset": 0.0,
            "dropout_count": 0,
            "pitch_cv": None,
        }

    dc_offset = float(np.mean(samples))
    x = samples - dc_offset
    clipped_samples = int(np.sum(np.abs(samples) >= 0.998))

    # 20ms frame RMS for noise floor, SNR, and mid-speech dropout detection
    frame_20 = max(64, int(0.020 * sr))
    n_frames = n // frame_20
    frames = x[: n_frames * frame_20].reshape(n_frames, frame_20)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)

    noise_floor_dbfs = float(np.percentile(frame_db, 10))
    speech_level_dbfs = float(np.percentile(frame_db, 90))
    snr_db = max(0.0, speech_level_dbfs - noise_floor_dbfs)

    # Detect sudden digital dropouts (exact near-zero frames >= 40ms inside active speech)
    active_mask = frame_db > (speech_level_dbfs - 24.0)
    dropout_count = 0
    if np.any(active_mask):
        first_act = int(np.argmax(active_mask))
        last_act = n_frames - 1 - int(np.argmax(active_mask[::-1]))
        zero_frames = frame_rms < 1e-6
        run = 0
        for idx in range(first_act, last_act + 1):
            if zero_frames[idx]:
                run += 1
            else:
                if run >= 2 and run <= 12:  # 40ms-240ms sudden dead-zero glitch
                    dropout_count += 1
                run = 0

    # Spectral band energy ratios across voiced/active frames (Welch-like averaged FFT)
    fft_len = 2048
    hop = 1024
    win = np.hanning(fft_len).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / sr)
    active_thresh = float(10.0 ** ((speech_level_dbfs - 22.0) / 20.0))

    psd_acc = np.zeros_like(freqs, dtype=np.float64)
    active_fft_count = 0
    plosive_bursts = 0
    sub_mask = (freqs >= 20.0) & (freqs < 85.0)
    speech_core_mask = (freqs >= 120.0) & (freqs <= 4000.0)

    for start in range(0, n - fft_len, hop):
        seg = x[start : start + fft_len]
        rms_s = float(np.sqrt(np.mean(seg**2)))
        if rms_s < active_thresh:
            continue
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        psd_acc += spec
        active_fft_count += 1
        sub_e = float(np.sum(spec[sub_mask]))
        core_e = float(np.sum(spec[speech_core_mask])) + 1e-12
        if sub_e / core_e > 0.45 and rms_s > active_thresh * 2.0:
            plosive_bursts += 1

    if active_fft_count > 0:
        total_e = float(np.sum(psd_acc[(freqs >= 20.0) & (freqs <= min(16000.0, sr / 2.0))])) + 1e-12
        sub_bass_ratio = float(np.sum(psd_acc[(freqs >= 20.0) & (freqs < 85.0)]) / total_e)
        mud_ratio = float(np.sum(psd_acc[(freqs >= 180.0) & (freqs < 400.0)]) / total_e)
        presence_ratio = float(np.sum(psd_acc[(freqs >= 2000.0) & (freqs < 4500.0)]) / total_e)
        sibilance_ratio = float(np.sum(psd_acc[(freqs >= 5500.0) & (freqs < 9000.0)]) / total_e)
        high_fizz_ratio = float(np.sum(psd_acc[(freqs >= 11000.0) & (freqs <= min(16000.0, sr / 2.0))]) / total_e)
    else:
        sub_bass_ratio = mud_ratio = presence_ratio = sibilance_ratio = high_fizz_ratio = 0.0

    # Microscopic mouth / saliva click detector:
    # First-order difference emphasizes >3.5kHz transients; check 5ms sub-frames for sharp impulsive spikes
    # in quiet/inter-word regions or extreme crest factor bursts.
    hf = np.diff(x, prepend=x[0])
    sub_win = max(16, int(0.005 * sr))
    n_sub = len(hf) // sub_win
    hf_frames = hf[: n_sub * sub_win].reshape(n_sub, sub_win)
    hf_peak = np.max(np.abs(hf_frames), axis=1)
    hf_rms = np.sqrt(np.mean(hf_frames**2, axis=1) + 1e-12)
    crest = hf_peak / hf_rms
    med_hf = float(np.median(hf_rms)) + 1e-9
    # Saliva/mouth click signature: sharp impulsive crest > 5.8 with noticeable HF peak above floor
    click_mask = (crest > 5.8) & (hf_peak > max(0.035, med_hf * 6.0))
    # Count isolated click clusters (debounce adjacent 5ms windows)
    click_events = 0
    in_click = False
    for flag in click_mask:
        if flag and not in_click:
            click_events += 1
            in_click = True
        elif not flag:
            in_click = False
    dur_min = max(1.0 / 60.0, n / float(sr) / 60.0)
    click_events_per_min = click_events / dur_min

    pitch_cv = _estimate_pitch_cv(x, sr)

    return {
        "click_events_per_min": round(click_events_per_min, 2),
        "plosive_bursts": int(plosive_bursts),
        "sub_bass_ratio": round(sub_bass_ratio, 4),
        "mud_ratio": round(mud_ratio, 4),
        "presence_ratio": round(presence_ratio, 4),
        "sibilance_ratio": round(sibilance_ratio, 4),
        "high_fizz_ratio": round(high_fizz_ratio, 4),
        "noise_floor_dbfs": round(noise_floor_dbfs, 2),
        "snr_db": round(snr_db, 2),
        "clipped_samples": clipped_samples,
        "dc_offset": round(dc_offset, 5),
        "dropout_count": dropout_count,
        "pitch_cv": pitch_cv,
    }


def analyze_voiceover(
    audio_path: str,
    script: Optional[ViralScript] = None,
    words: Optional[list[WordTimestamp]] = None,
    beat_timings: Optional[list[BeatTiming]] = None,
    stage: str = "voice_only",
    voice_only_lufs: Optional[float] = None,
    work_dir: Optional[Path] = None,
) -> VoiceoverAnalysisReport:
    """
    Comprehensive Master-Prompt + YouTube Shorts voice-over analyzer.
    Returns a 0-100 scored report with critical defects, warnings, and concrete remediation actions.
    """
    ebu = _measure_ebur128(audio_path)
    samples, sr = _read_mono_pcm(audio_path, work_dir=work_dir)
    sig = _analyze_signal_features(samples, sr)

    dur = ebu["duration_sec"]
    words_list = words or []
    script_tokens = _norm_words(script.full_display_text) if script is not None else []
    heard_tokens = _norm_words(" ".join(w.word for w in words_list)) if words_list else []

    # 1. Pace, rhythm, hook start
    if words_list and dur > 0.2:
        active_span = max(0.5, words_list[-1].end - words_list[0].start)
        wpm = (len(words_list) / active_span) * 60.0
        hook_start_sec = float(words_list[0].start)
        gaps = [
            words_list[i].start - words_list[i - 1].end
            for i in range(1, len(words_list))
            if words_list[i].start > words_list[i - 1].end
        ]
        max_pause = max(gaps) if gaps else 0.0
    elif script_tokens and dur > 0.2:
        wpm = (len(script_tokens) / dur) * 60.0
        hook_start_sec = 0.0
        max_pause = 0.0
    else:
        wpm = 0.0
        hook_start_sec = 0.0
        max_pause = 0.0

    max_beat_wpm = wpm
    if beat_timings:
        beat_wpms: list[float] = []
        for bt in beat_timings:
            b_dur = max(0.25, bt.end - bt.start)
            b_wc = len(_norm_words(bt.display_text))
            if b_wc >= 4:
                beat_wpms.append((b_wc / b_dur) * 60.0)
        if beat_wpms:
            max_beat_wpm = max(beat_wpms)

    # 2. Pronunciation / script fidelity / fillers / TTS stutters
    if script_tokens and heard_tokens:
        word_accuracy = float(SequenceMatcher(None, script_tokens, heard_tokens).ratio())
    else:
        word_accuracy = 1.0

    filler_count = sum(1 for tok in heard_tokens if tok in _FILLER_TOKENS)
    repetition_count = sum(
        1 for i in range(1, len(heard_tokens)) if heard_tokens[i] == heard_tokens[i - 1] and len(heard_tokens[i]) > 1
    )

    voice_to_master_delta = None
    if stage == "master" and voice_only_lufs is not None and ebu["integrated_lufs"] is not None:
        voice_to_master_delta = round(ebu["integrated_lufs"] - voice_only_lufs, 2)

    metrics = VoiceoverMetrics(
        duration_sec=dur,
        sample_rate=ebu["sample_rate"],
        channels=ebu["channels"],
        integrated_lufs=ebu["integrated_lufs"],
        lra_lu=ebu["lra_lu"],
        true_peak_dbtp=ebu["true_peak_dbtp"],
        wpm=round(wpm, 1),
        max_beat_wpm=round(max_beat_wpm, 1),
        hook_start_sec=round(hook_start_sec, 3),
        max_internal_pause_sec=round(max_pause, 3),
        word_accuracy=round(word_accuracy, 3),
        filler_count=filler_count,
        repetition_count=repetition_count,
        voice_to_master_delta_lu=voice_to_master_delta,
        **sig,
    )

    critical: list[str] = []
    warnings: list[str] = []
    remediations: list[str] = []

    # --- Category 1: Delivery, Pace & Rhythm (20 pts) ---
    s_pace = 20
    if wpm > 0:
        if wpm > CRITICAL_WPM_MAX:
            critical.append(f"Speaking pace is far too fast ({wpm:.0f} WPM > {CRITICAL_WPM_MAX:.0f} WPM).")
            remediations.append("slow_tempo")
            s_pace -= 12
        elif wpm > TARGET_WPM_MAX:
            warnings.append(f"Speaking pace is slightly fast ({wpm:.0f} WPM; target {TARGET_WPM_MIN:.0f}-{TARGET_WPM_MAX:.0f} WPM).")
            remediations.append("slow_tempo")
            s_pace -= 5
        elif wpm < CRITICAL_WPM_MIN:
            warnings.append(f"Speaking pace is unusually slow ({wpm:.0f} WPM).")
            remediations.append("speed_tempo")
            s_pace -= 6
        elif wpm < TARGET_WPM_MIN:
            warnings.append(f"Speaking pace is slightly slow ({wpm:.0f} WPM).")
            s_pace -= 3

    if max_beat_wpm > 205.0 and "slow_tempo" not in remediations:
        warnings.append(f"Peak beat pace is rushed ({max_beat_wpm:.0f} WPM).")
        remediations.append("slow_tempo")
        s_pace -= 4

    if hook_start_sec > MAX_HOOK_LATENCY_SEC:
        warnings.append(f"Opening dead air ({hook_start_sec:.2f}s > {MAX_HOOK_LATENCY_SEC:.2f}s) hurts Shorts hook retention.")
        remediations.append("trim_edges")
        s_pace -= 3

    if max_pause > MAX_MID_PAUSE_SEC:
        warnings.append(f"Long internal pause detected ({max_pause:.2f}s).")
        s_pace -= 3

    if metrics.pitch_cv is not None and metrics.pitch_cv < 0.055:
        warnings.append(f"Vocal pitch variation is very flat/monotone (CV={metrics.pitch_cv:.3f}).")
        s_pace -= 3

    # --- Category 2: Pronunciation & Script Fidelity (20 pts) ---
    s_pron = 20
    if script_tokens and heard_tokens:
        if word_accuracy < MIN_WORD_ACCURACY_CRIT:
            critical.append(
                f"Severe pronunciation/intelligibility mismatch (Whisper match {word_accuracy*100:.1f}% < {MIN_WORD_ACCURACY_CRIT*100:.0f}%)."
            )
            s_pron -= 14
        elif word_accuracy < MIN_WORD_ACCURACY_WARN:
            warnings.append(
                f"Moderate script-to-speech mismatch (Whisper match {word_accuracy*100:.1f}% < {MIN_WORD_ACCURACY_WARN*100:.0f}%)."
            )
            s_pron -= 6
    if filler_count > 0:
        warnings.append(f"Detected {filler_count} filler utterance(s) in transcript.")
        s_pron -= min(5, filler_count * 2)
    if repetition_count > 0:
        warnings.append(f"Detected {repetition_count} unintended word repetition/stutter(s).")
        s_pron -= min(6, repetition_count * 3)

    # --- Category 3: Mouth, Saliva & Breath Cleanliness (15 pts) ---
    s_mouth = 15
    if metrics.click_events_per_min > 35.0:
        warnings.append(
            f"High mouth/saliva click transient density ({metrics.click_events_per_min:.1f}/min)."
        )
        remediations.append("declick")
        s_mouth -= 8
    elif metrics.click_events_per_min > 18.0:
        warnings.append(
            f"Elevated mouth/saliva click density ({metrics.click_events_per_min:.1f}/min)."
        )
        remediations.append("declick")
        s_mouth -= 4

    if metrics.plosive_bursts > 8:
        warnings.append(f"Detected {metrics.plosive_bursts} low-frequency plosive/wind bursts.")
        remediations.append("highpass")
        s_mouth -= 4

    # --- Category 4: Spectral Balance & Sibilance (15 pts) ---
    s_spec = 15
    if metrics.sibilance_ratio > 0.14:
        warnings.append(f"Excessive sibilance / wet 5.5-9 kHz energy ({metrics.sibilance_ratio*100:.1f}%).")
        remediations.append("deess")
        s_spec -= 6
    if metrics.mud_ratio > 0.36:
        warnings.append(f"Boxy/muddy low-mid buildup at 180-400 Hz ({metrics.mud_ratio*100:.1f}%).")
        remediations.append("trim_mud")
        s_spec -= 4
    if metrics.sub_bass_ratio > 0.05:
        warnings.append(f"Sub-bass rumble below 85 Hz ({metrics.sub_bass_ratio*100:.1f}%).")
        remediations.append("highpass")
        s_spec -= 3
    if metrics.presence_ratio < 0.06 and dur > 1.0:
        warnings.append(f"Weak vocal presence at 2-4.5 kHz ({metrics.presence_ratio*100:.1f}%).")
        remediations.append("lift_presence")
        s_spec -= 3
    if metrics.high_fizz_ratio > 0.04:
        warnings.append(f"Excessive >11 kHz hiss/fizz ({metrics.high_fizz_ratio*100:.1f}%).")
        remediations.append("lowpass")
        s_spec -= 2

    # --- Category 5: Signal Integrity & Noise Floor (15 pts) ---
    s_sig = 15
    if metrics.clipped_samples > 25:
        critical.append(f"Digital clipping detected ({metrics.clipped_samples} full-scale samples).")
        remediations.append("limit_peaks")
        s_sig -= 10
    elif metrics.clipped_samples > 0:
        warnings.append(f"Minor sample peaks at 0 dBFS ({metrics.clipped_samples} samples).")
        remediations.append("limit_peaks")
        s_sig -= 3

    if abs(metrics.dc_offset) > 0.008:
        warnings.append(f"Noticeable DC offset ({metrics.dc_offset:+.4f}).")
        remediations.append("highpass")
        s_sig -= 2

    if metrics.noise_floor_dbfs > -40.0 and metrics.snr_db < 22.0:
        warnings.append(f"Elevated noise floor ({metrics.noise_floor_dbfs:.1f} dBFS, SNR {metrics.snr_db:.1f} dB).")
        remediations.append("mild_denoise")
        s_sig -= 5

    if metrics.dropout_count > 2:
        warnings.append(f"Detected {metrics.dropout_count} brief digital silence dropout(s) mid-speech.")
        s_sig -= 3

    # --- Category 6: Loudness & Shorts Technical Compliance (15 pts) ---
    s_comp = 15
    if dur <= 0.2:
        critical.append(f"Invalid or silent duration ({dur:.3f}s).")
        s_comp -= 15
    elif dur > MAX_SHORTS_DURATION_SEC:
        warnings.append(f"Duration {dur:.1f}s approaches/exceeds 58s Shorts ceiling.")
        s_comp -= 4

    if ebu["sample_rate"] != SAMPLE_RATE:
        critical.append(f"Sample rate {ebu['sample_rate']} Hz != required {SAMPLE_RATE} Hz.")
        s_comp -= 6

    tp = ebu["true_peak_dbtp"]
    if tp is None:
        critical.append("Could not measure BS.1770 True Peak (dBTP).")
        s_comp -= 6
    elif tp > -1.0:
        critical.append(f"True Peak {tp:.1f} dBTP exceeds -1.0 dBTP ceiling (clipping risk).")
        remediations.append("limit_peaks")
        s_comp -= 8

    lufs = ebu["integrated_lufs"]
    if stage == "master" and lufs is not None and not (-17.0 <= lufs <= -12.5):
        warnings.append(f"Master loudness {lufs:.1f} LUFS is outside YouTube Shorts target (-16 to -14 LUFS).")
        s_comp -= 4

    lra = ebu["lra_lu"]
    if lra is not None and lra < 2.0:
        warnings.append(f"LRA {lra:.1f} LU is overly flat/compressed (target factual dialogue <= 6 LU).")
        s_comp -= 2
    elif lra is not None and lra > 8.0:
        warnings.append(f"LRA {lra:.1f} LU is wide for mobile Shorts playback.")
        s_comp -= 2

    cat_scores = {
        "delivery_and_pace": max(0, s_pace),
        "pronunciation_fidelity": max(0, s_pron),
        "mouth_and_breath_cleanliness": max(0, s_mouth),
        "spectral_balance": max(0, s_spec),
        "signal_integrity": max(0, s_sig),
        "loudness_and_compliance": max(0, s_comp),
    }
    total_score = max(0, min(100, sum(cat_scores.values())))
    # Preserve insertion order without duplicates
    unique_remediations = list(dict.fromkeys(remediations))
    passed = (len(critical) == 0) and (total_score >= MIN_PASS_SCORE)

    return VoiceoverAnalysisReport(
        stage=stage,
        score=total_score,
        category_scores=cat_scores,
        passed=passed,
        critical_defects=critical,
        warnings=warnings,
        remediation_actions=unique_remediations,
        metrics=metrics,
    )


def remediate_voiceover_wav(
    in_wav: str,
    out_wav: str,
    report: VoiceoverAnalysisReport,
) -> tuple[bool, list[str], bool]:
    """
    Apply targeted, gentle FFmpeg corrections driven strictly by measured analyzer defects.
    Returns (modified: bool, applied_filters: list[str], timing_changed: bool).
    """
    actions = report.remediation_actions
    if not actions:
        return False, [], False

    af: list[str] = []
    applied: list[str] = []
    timing_changed = False

    # 1. Pace correction (clamped to natural range without pitch distortion)
    if "slow_tempo" in actions and report.metrics.wpm > TARGET_WPM_MAX:
        target_wpm = 152.0
        ratio = max(0.86, min(0.96, target_wpm / max(report.metrics.wpm, 1.0)))
        af.append(f"atempo={ratio:.3f}")
        applied.append(f"atempo={ratio:.3f}")
        timing_changed = True
    elif "speed_tempo" in actions and 0 < report.metrics.wpm < CRITICAL_WPM_MIN:
        ratio = 1.08
        af.append(f"atempo={ratio:.3f}")
        applied.append(f"atempo={ratio:.3f}")
        timing_changed = True

    # 2. High-pass / sub-bass rumble / DC offset / plosive protection
    if "highpass" in actions:
        af.append("highpass=f=90:poles=2")
        applied.append("highpass=90Hz")

    # 3. Mouth / saliva click removal via FFmpeg's impulsive declicker (no gate pumping)
    if "declick" in actions:
        af.append("adeclick=window=55:overlap=75:threshold=2.0")
        applied.append("adeclick")

    # 4. Mild spectral denoise only if noise floor actually failed
    if "mild_denoise" in actions:
        af.append("afftdn=nf=-22")
        applied.append("afftdn=-22")

    # 5. Targeted EQ fixes (never blind EQ)
    if "trim_mud" in actions:
        af.append("equalizer=f=260:t=q:w=1.5:g=-2.5")
        applied.append("eq_mud_-2.5dB")
    if "lift_presence" in actions:
        af.append("equalizer=f=3100:t=q:w=1.5:g=2.0")
        applied.append("eq_presence_+2.0dB")
    if "deess" in actions:
        af.append("equalizer=f=6600:t=q:w=2.4:g=-3.0")
        af.append("equalizer=f=7800:t=q:w=2.6:g=-2.5")
        applied.append("deess_6.6k_7.8k")
    if "lowpass" in actions:
        af.append("lowpass=f=11500")
        applied.append("lowpass=11.5kHz")

    # 6. Trim opening/trailing dead air with 10ms anti-click micro-fades
    if "trim_edges" in actions:
        af.extend(
            [
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-44dB:detection=peak",
                "areverse",
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-44dB:detection=peak",
                "afade=t=in:st=0:d=0.01",
                "areverse",
                "afade=t=in:st=0:d=0.01",
            ]
        )
        applied.append("trim_edges_10ms_fade")
        timing_changed = True
    else:
        # Always protect edges against clicks after filtering
        af.extend(["afade=t=in:st=0:d=0.01", "areverse", "afade=t=in:st=0:d=0.01", "areverse"])

    # 7. True-peak / clipping safety limiter
    if "limit_peaks" in actions:
        af.append("alimiter=limit=-1.5dB:attack=5:release=50:level=disabled")
        applied.append("alimiter=-1.5dB")

    if not applied:
        return False, [], False

    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            in_wav,
            "-af",
            ",".join(af),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            out_wav,
        ]
    )
    return True, applied, timing_changed


def analyze_and_remediate_voiceover(
    voice_wav: str,
    script: ViralScript,
    words: list[WordTimestamp],
    beat_timings: list[BeatTiming],
    work_dir: Path,
    retranscribe_fn: Optional[Callable[[str], list[WordTimestamp]]] = None,
    realign_beats_fn: Optional[Callable[[list[ScriptBeat], list[WordTimestamp], float], list[BeatTiming]]] = None,
    max_passes: int = 2,
) -> tuple[str, list[WordTimestamp], list[BeatTiming], float, VoiceoverAnalysisReport]:
    """
    Inspect `voice_wav`, automatically modify it when fixable defects are found (up to `max_passes`),
    re-align timestamps if duration/tempo changed, and keep the highest-scoring clean version.
    """
    current_wav = voice_wav
    current_words = words
    current_beats = beat_timings
    report = analyze_voiceover(
        current_wav,
        script=script,
        words=current_words,
        beat_timings=current_beats,
        stage="voice_only",
        work_dir=work_dir,
    )
    print(
        f"[VO Analyzer] Initial voice_only score={report.score}/100 | "
        f"WPM={report.metrics.wpm} | Match={report.metrics.word_accuracy*100:.1f}% | "
        f"Clicks={report.metrics.click_events_per_min}/min | "
        f"Sib={report.metrics.sibilance_ratio*100:.1f}% | "
        f"TP={report.metrics.true_peak_dbtp} dBTP"
    )

    for pass_idx in range(1, max_passes + 1):
        if not report.remediation_actions or (report.passed and report.score >= 90):
            break

        cand_wav = str(work_dir / f"voice_remediated_p{pass_idx}.wav")
        modified, applied, timing_changed = remediate_voiceover_wav(current_wav, cand_wav, report)
        if not modified:
            break

        print(f"[VO Remediator] Pass {pass_idx} applied: {', '.join(applied)}")
        cand_words = current_words
        cand_beats = current_beats
        cand_dur = _measure_ebur128(cand_wav)["duration_sec"]

        if timing_changed:
            if retranscribe_fn is not None:
                try:
                    cand_words = retranscribe_fn(cand_wav)
                except Exception as exc:
                    print(f"[VO Remediator] Re-transcription skipped ({exc}); scaling timestamps proportionally.")
                    scale = cand_dur / max(0.1, report.metrics.duration_sec)
                    cand_words = [
                        WordTimestamp(word=w.word, start=round(w.start * scale, 4), end=round(w.end * scale, 4))
                        for w in current_words
                    ]
            else:
                scale = cand_dur / max(0.1, report.metrics.duration_sec)
                cand_words = [
                    WordTimestamp(word=w.word, start=round(w.start * scale, 4), end=round(w.end * scale, 4))
                    for w in current_words
                ]

            if realign_beats_fn is not None:
                cand_beats = realign_beats_fn(script.beats, cand_words, cand_dur)
            else:
                scale = cand_dur / max(0.1, report.metrics.duration_sec)
                cand_beats = [
                    BeatTiming(
                        beat_index=bt.beat_index,
                        beat_type=bt.beat_type,
                        display_text=bt.display_text,
                        start=round(bt.start * scale, 4),
                        end=round(bt.end * scale, 4),
                        bgm_mute_drop=bt.bgm_mute_drop,
                    )
                    for bt in current_beats
                ]

        cand_report = analyze_voiceover(
            cand_wav,
            script=script,
            words=cand_words,
            beat_timings=cand_beats,
            stage="voice_only",
            work_dir=work_dir,
        )
        print(
            f"[VO Analyzer] Post-remediation pass {pass_idx} score={cand_report.score}/100 "
            f"(was {report.score}/100) | WPM={cand_report.metrics.wpm} | "
            f"Clicks={cand_report.metrics.click_events_per_min}/min | "
            f"Sib={cand_report.metrics.sibilance_ratio*100:.1f}%"
        )

        # Keep remediation only if it improved score or resolved critical/warning defects
        improved = (
            cand_report.score > report.score
            or len(cand_report.critical_defects) < len(report.critical_defects)
            or (cand_report.score == report.score and len(cand_report.warnings) < len(report.warnings))
        )
        if improved:
            shutil.copy2(cand_wav, voice_wav)
            current_wav = voice_wav
            current_words = cand_words
            current_beats = cand_beats
            report = cand_report
        else:
            print(f"[VO Remediator] Pass {pass_idx} did not improve metrics; keeping previous clean take.")
            break

    final_dur = report.metrics.duration_sec
    return current_wav, current_words, current_beats, final_dur, report
