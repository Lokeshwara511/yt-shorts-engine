# YouTube Shorts Voice-Over & Audio QA Standard

Reference standard for `yt_shorts_engine` (Engineered Truth & Bharat channels), grounded in EBU R 128 / ITU-R BS.1770 measurement and consumer mobile playback checks.

## 1. Non-Negotiable Quality Rules
- Never approve defective audio just because it sounds passable on casual listening.
- Preserve the speaker's natural vocal identity and accent; target intelligibility, not accent elimination.
- Never apply aggressive noise gates (`agate`), heavy noise reduction (`afftdn`), or double-`loudnorm` flattening that cause pumping, watery artifacts, or crushed vocal dynamics.
- Never invent measurements, timestamps, or defects; always measure with FFmpeg `ebur128=peak=true` and `ffprobe`.

## 2. Pipeline Processing Targets (`engine/audio_engine.py`)
- **Sample Rate & Format**: `48000 Hz`, mono (`1 ch`), `pcm_s16le` intermediate master.
- **Pacing & Rhythm (Chatterbox MLX)**: `atempo=0.90`, `preserve_internal_pauses=True`, natural beat gaps (`0.22s` standard, `0.38s` before `pattern_break`, `0.28s` after `pattern_break`).
- **Vocal Cleanup Chain**:
  - `highpass=f=85` (remove sub-rumble/proximity boom)
  - `afftdn=nf=-20` (mild noise reduction without watery artifacts)
  - `equalizer=f=260:t=q:w=1.4:g=-2.0` (gentle mud reduction)
  - `equalizer=f=3000:t=q:w=1.4:g=1.8` (subtle consonant intelligibility lift)
  - `equalizer=f=6800:t=q:w=2.0:g=-3.0` (controlled sibilance / wet-click taming)
  - `lowpass=f=11500` (remove harsh high-frequency fizz)
  - `acompressor=threshold=-20dB:ratio=2.2:attack=12:release=90:makeup=1.5` (gentle dynamic control)
  - `10 ms` micro-fades (`afade=t=in:st=0:d=0.01`) on both ends of every beat to prevent edit-boundary clicks.
- **Mixing & Mastering**:
  - Single-pass `loudnorm=I=-14:TP=-1.5:LRA=11` on the final mix (no double `loudnorm`).
  - BGM ducked at `-20 dB` relative to normalized bed (keeping dialogue-to-background separation well above `4 LU`).

## 3. Loudness & Technical Benchmarks
| Metric | Broadcast Reference (EBU R 128 / NRK) | YouTube Shorts Target (`yt_shorts_engine`) | Automatic QC Gate (`measure_audio_qc`) |
|---|---|---|---|
| Integrated Loudness | `-23.0 LUFS` | `-16.0` to `-14.0 LUFS` | Warn if `< -17.0` or `> -12.5 LUFS` |
| True Peak | `<= -1.0 dBTP` (NRK rec. `-3.0 dBTP`) | `<= -1.5 dBTP` | **FAIL** if `> -1.0 dBTP` |
| Loudness Range (LRA) | Factual dialogue `<= 6.0 LU` | `2.0` to `6.0 LU` | Warn if `< 2.0 LU` (flat) or `> 8.0 LU` |
| Sample Rate | `48 kHz` | `48 kHz` | **FAIL** if `!= 48000 Hz` |

## 4. Pre-Upload Human Review Checklist (Mandatory `DRY_RUN=1` Preview)
Listen on phone speaker + earphones before live upload:
1. **Vocal Delivery & Pace**: Natural, confident, relaxed; no rushed syllables, robotic cadence, or unnatural pauses.
2. **Pronunciation & Articulation**: Clear technical terms, numbers, acronyms, and consonants (`P, B, T, D, K, G, F, V, S, Z, SH, CH, J, R, L, M, N, TH`).
3. **Mouth & Breath Cleanliness**: Zero saliva/wet clicks, lip smacks, harsh plosives, or distracting gasps.
4. **Edit & Mix Integrity**: Clean beat transitions (no clicks/pops), voice clearly ahead of BGM on phone speakers, no distortion or pumping.

## 5. Approval Gate
- **CRITICAL FAIL (Block Upload)**: True Peak `> -1.0 dBTP`, clipping/distortion, audible wet/saliva mouth clicks, rushed unintelligible speech, or wrong sample rate.
- **PASS**: Clean human listening check on `output/<slug>_preview.mp4` + `[Audio QC PASS]` from `measure_audio_qc()`.
