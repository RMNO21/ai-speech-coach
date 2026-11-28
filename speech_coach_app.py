"""
AI Speech Coach — Hybrid Persian & English Presentation Speech Analytics
------------------------------------------------------------------------
- Primary ASR (Online): Google Speech-to-Text (fa-IR / en-US) via SpeechRecognition (~95% Persian accuracy, 1-2s)
- Offline Fallback: Local multilingual OpenAI Whisper (small) + NumPy acoustic prosody
- Live Microphone Coaching: Real-time waveform, timer, & live pause/silence warnings
- Actionable Coaching Feedback: Specific Persian/English advice on speed (WPM), pauses, fillers, & pitch variety
"""

import datetime
import json
import os
import re
import shutil
import uuid

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import subprocess
import sys
import tempfile
import threading
import wave
import webbrowser
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import speech_recognition as sr_lib
from faster_whisper import WhisperModel

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ASSETS_DIR = BASE_DIR / "assets"
HISTORY_DIR = Path(__file__).resolve().parent / "history"
HISTORY_AUDIO_DIR = HISTORY_DIR / "audio"
HISTORY_FILE = HISTORY_DIR / "records.json"
HISTORY_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
PENDING_SESSIONS = {}

EN_FILLERS = {"um", "uh", "like", "basically", "actually", "literally", "right", "so", "well"}
EN_FILLER_PHRASES = ["you know", "i mean", "kind of", "sort of"]
EN_WEAK_WORDS = {"thing", "things", "stuff", "very", "really", "nice", "good", "bad"}

FA_FILLERS = {
    "خب", "خوب", "یعنی", "مثلاً", "مثلا", "اصلاً", "اصلا", "واقعاً", "واقعا",
    "چیزه", "ببینید", "ببین", "آره", "حالا", "خلاصه", "تقریباً", "تقریبا",
    "اینا", "اونوقت", "بعدش", "البته", "میدونید", "می‌دونید",
}
FA_FILLER_PHRASES = [
    "در واقع", "عرض کنم", "به اصطلاح", "یه جورایی", "به هر حال",
    "به نوعی", "میشه گفت", "می‌شه گفت", "به قول معروف", "در کل",
]
FA_WEAK_WORDS = {"چیز", "چیزا", "خیلی", "کلی", "قشنگ", "جالب", "خفن", "عالی", "یهو"}

FA_INITIAL_PROMPT = (
    "ارائه مطالب علمی و فنی. سلام خدمت استاد و دانشجویان عزیز. "
    "در این ارائه به بررسی موضوع، روش‌شناسی، پیاده‌سازی، نتایج آزمایشی و جمع‌بندی می‌پردازیم."
)


def normalize_fa_phonetic(text: str) -> str:
    """Normalize Persian homophone letters & diacritics for robust filler/weak-word matching."""
    t = re.sub(r"[\u064B-\u065F\u0670\u200c]", "", text.strip().lower())
    t = re.sub(r"[^\w\u0600-\u06FF\s]", "", t)
    trans = str.maketrans({
        "ح": "ه", "ة": "ه",
        "ص": "س", "ث": "س",
        "ذ": "ز", "ض": "ز", "ظ": "ز",
        "ط": "ت",
        "غ": "ق",
        "آ": "ا", "أ": "ا", "إ": "ا",
        "ي": "ی", "ك": "ک",
    })
    return t.translate(trans)


EN_FILLER_SET = {w.lower() for w in EN_FILLERS}
FA_FILLER_PHONETIC = {normalize_fa_phonetic(w) for w in FA_FILLERS}
FA_PHRASE_PHONETIC = {normalize_fa_phonetic(p) for p in FA_FILLER_PHRASES}
FA_WEAK_PHONETIC = {normalize_fa_phonetic(w) for w in FA_WEAK_WORDS}

LOCAL_MODEL_DIR = BASE_DIR / "models" / "small"
MODEL_NAME = os.environ.get("WHISPER_MODEL", str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else "small")
print(f"Loading offline fallback Whisper model ({MODEL_NAME})...")
WHISPER_MODEL = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=4)
print("Hybrid Engine Ready (Google Speech-to-Text + Offline Whisper Fallback)!")


def convert_to_16k_wav(input_bytes: bytes, ext: str = ".wav") -> Path:
    """Convert uploaded/recorded audio bytes to clean, denoised 16kHz mono PCM WAV via ffmpeg."""
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp_in.write(input_bytes)
    tmp_in.close()
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp_wav.close()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", tmp_in.name,
            "-af", "highpass=f=80,lowpass=f=7600,afftdn=nf=-25,loudnorm",
            "-ac", "1", "-ar", "16000", "-f", "wav", tmp_wav.name,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.unlink(tmp_in.name)
    return Path(tmp_wav.name)


def load_wav_mono(path: Path):
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return y, sr


def clean_token(tok: str) -> str:
    return re.sub(r"[^\w'\u0600-\u06FF]", "", tok.strip().lower()).replace("\u200c", "")


def get_speech_segments(y: np.ndarray, sr: int, min_silence_s: float = 0.40, max_seg_s: float = 9.0):
    """Split audio into natural speech phrases using RMS energy pauses."""
    frame_len, hop_len = 1024, 256
    n_frames = 1 + max(0, (len(y) - frame_len) // hop_len)
    rms = np.array([
        float(np.sqrt(np.mean(y[i * hop_len : i * hop_len + frame_len] ** 2)))
        for i in range(n_frames)
    ], dtype=np.float32)
    times = (np.arange(n_frames) * hop_len) / sr
    is_speech = rms >= 0.012

    # Bridge short silences (< min_silence_s)
    min_sil_frames = int((min_silence_s * sr) / hop_len)
    sil_count = 0
    last_speech = -1
    for i in range(len(is_speech)):
        if is_speech[i]:
            if last_speech >= 0 and 0 < (i - last_speech - 1) < min_sil_frames:
                is_speech[last_speech + 1 : i] = True
            last_speech = i

    segs = []
    in_seg, s_t = False, 0.0
    for i, sp in enumerate(is_speech):
        if sp and not in_seg:
            in_seg, s_t = True, float(times[i])
        elif not sp and in_seg:
            in_seg = False
            e_t = float(times[i])
            if e_t - s_t >= 0.35:
                segs.append((s_t, e_t))
    if in_seg:
        e_t = float(len(y) / sr)
        if e_t - s_t >= 0.35:
            segs.append((s_t, e_t))

    # Split any overly long segment (> max_seg_s) evenly
    final_segs = []
    for s_t, e_t in segs:
        if e_t - s_t <= max_seg_s:
            final_segs.append((s_t, e_t))
        else:
            n_parts = int(np.ceil((e_t - s_t) / max_seg_s))
            step = (e_t - s_t) / n_parts
            for k in range(n_parts):
                final_segs.append((s_t + k * step, s_t + (k + 1) * step))
    return final_segs


def transcribe_google(wav_path: Path, y: np.ndarray, sr: int, language: str, duration: float):
    """Use Google Speech Recognition (fa-IR / en-US) on grouped speech phrases with retries."""
    recognizer = sr_lib.Recognizer()
    lang_code = "en-US" if language == "en" else "fa-IR"
    raw_segs = get_speech_segments(y, sr, min_silence_s=0.45, max_seg_s=12.0)
    if not raw_segs:
        raw_segs = [(0.0, duration)]

    # Group tiny adjacent segments into ~8-14s phrase chunks so we make fewer, cleaner API calls
    segs = []
    cur_s, cur_e = raw_segs[0]
    for s_t, e_t in raw_segs[1:]:
        if (e_t - cur_s) <= 13.0:
            cur_e = e_t
        else:
            segs.append((cur_s, cur_e))
            cur_s, cur_e = s_t, e_t
    segs.append((cur_s, cur_e))

    all_words = []
    any_success = False
    for s_t, e_t in segs:
        dur = e_t - s_t
        if dur < 0.35:
            continue
        pad_s = max(0.0, s_t - 0.1)
        pad_e = min(duration, e_t + 0.1)
        seg_y = y[int(pad_s * sr) : int(pad_e * sr)]
        pcm = (np.clip(seg_y, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        audio_data = sr_lib.AudioData(pcm, sr, 2)

        text = ""
        for attempt in range(3):
            try:
                text = recognizer.recognize_google(audio_data, language=lang_code)
                any_success = True
                break
            except sr_lib.UnknownValueError:
                any_success = True
                text = ""
                break
            except Exception as err:
                if attempt == 2 and not any_success:
                    raise err
                import time
                time.sleep(0.4)

        tokens = [t for t in text.strip().split() if t]
        if tokens:
            # Distribute tokens across actual sub-phrases inside [s_t, e_t]
            sub_segs = [(a, b) for (a, b) in raw_segs if a >= s_t - 0.05 and b <= e_t + 0.05]
            speech_dur = sum(b - a for a, b in sub_segs) if sub_segs else dur
            weights = [max(2, len(t)) for t in tokens]
            total_w = sum(weights)
            cur_t = s_t
            for tok, w_len in zip(tokens, weights):
                w_dur = dur * (w_len / total_w)
                clean = clean_token(tok)
                t_s = round(cur_t, 2)
                t_e = round(cur_t + w_dur, 2)
                cur_t += w_dur
                if not clean:
                    continue
                phon = normalize_fa_phonetic(clean)
                all_words.append({
                    "word": tok,
                    "clean": clean,
                    "phon": phon,
                    "start": t_s,
                    "end": t_e,
                    "is_filler": (clean in EN_FILLER_SET) or (phon in FA_FILLER_PHONETIC),
                    "is_weak": (clean in EN_WEAK_WORDS) or (phon in FA_WEAK_PHONETIC),
                })

    if not any_success:
        raise RuntimeError("Google ASR failed on all chunks")
    return all_words, ("fa" if language != "en" else "en")


def transcribe_whisper(y: np.ndarray, language: str):
    """Offline fallback via local Whisper small model."""
    lang_arg = None if language in ("auto", "", None) else language
    prompt_arg = FA_INITIAL_PROMPT if lang_arg == "fa" else None
    segments, info = WHISPER_MODEL.transcribe(
        y,
        language=lang_arg,
        initial_prompt=prompt_arg,
        beam_size=2,
        temperature=0.0,
        condition_on_previous_text=True,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
    )
    detected_lang = getattr(info, "language", lang_arg or "unknown")
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                clean = clean_token(w.word)
                if not clean:
                    continue
                phon = normalize_fa_phonetic(clean)
                words.append({
                    "word": w.word.strip(),
                    "clean": clean,
                    "phon": phon,
                    "start": round(float(w.start), 2),
                    "end": round(float(w.end), 2),
                    "is_filler": (clean in EN_FILLER_SET) or (phon in FA_FILLER_PHONETIC),
                    "is_weak": (clean in EN_WEAK_WORDS) or (phon in FA_WEAK_PHONETIC),
                })
    return words, detected_lang


def build_coaching_tips(overall_wpm, filler_count, filler_counts, long_pauses, pitch_std, total_words, language="fa"):
    """Generate formal, emoji-free coaching feedback in the selected language (fa or en)."""
    if language == "en":
        if total_words == 0:
            return ["No speech detected. Verify microphone input and audio levels."]
        tips = []
        if overall_wpm < 115:
            tips.append(f"Speaking rate is below target ({overall_wpm} WPM). Increase pacing toward the 120-160 WPM academic range.")
        elif overall_wpm > 165:
            tips.append(f"Speaking rate exceeds target ({overall_wpm} WPM). Reduce pacing to improve audience comprehension.")
        else:
            tips.append(f"Speaking rate is within the standard academic range ({overall_wpm} WPM).")

        if len(long_pauses) > 0:
            tips.append(f"{len(long_pauses)} extended pause(s) (>= 1.2s) detected. Maintain continuity and shorten transition gaps.")
        else:
            tips.append("Pause control is optimal; no extended hesitations detected.")

        if filler_count > 0:
            fl_str = ", ".join(f"{k} ({v})" for k, v in filler_counts.items())
            tips.append(f"{filler_count} filler word(s) detected ({fl_str}). Replace crutch words with brief 0.5s silent pauses.")
        else:
            tips.append("No filler words detected.")

        if pitch_std < 15:
            tips.append(f"Vocal pitch variation is low (SD: {pitch_std} Hz). Apply tonal emphasis on key technical terms.")
        else:
            tips.append(f"Vocal pitch variety is within an expressive range (SD: {pitch_std} Hz).")
        return tips

    # Formal Persian feedback (no emojis)
    if total_words == 0:
        return ["گفتاری شناسایی نشد. ورودی میکروفون و سطح صدای فایل را بررسی کنید."]
    tips = []
    if overall_wpm < 115:
        tips.append(f"سرعت گفتار پایین‌تر از حد مطلوب است ({overall_wpm} WPM). توصیه می‌شود نرخ بیان را به محدوده ۱۲۰ تا ۱۶۰ کلمه در دقیقه افزایش دهید.")
    elif overall_wpm > 165:
        tips.append(f"سرعت گفتار بیش از حد مجاز است ({overall_wpm} WPM). توصیه می‌شود ریتم بیان را برای درک بهتر مخاطب کاهش دهید.")
    else:
        tips.append(f"سرعت گفتار در محدوده استاندارد آکادمیک قرار دارد ({overall_wpm} WPM).")

    if len(long_pauses) > 0:
        tips.append(f"تعداد {len(long_pauses)} مکث طولانی (بیش از ۱.۲ ثانیه) ثبت شد. لازم است پیوستگی بیان حفظ و زمان مکث‌ها کاهش یابد.")
    else:
        tips.append("کنترل مکث‌ها مطلوب است و وقفه غیرعادی مشاهده نشد.")

    if filler_count > 0:
        fl_str = "، ".join(f"{k} ({v})" for k, v in filler_counts.items())
        tips.append(f"تعداد {filler_count} واژه پرکننده ({fl_str}) شناسایی شد. جایگزینی این واژگان با مکث کوتاه ۰.۵ ثانیه‌ای توصیه می‌شود.")
    else:
        tips.append("هیچ واژه پرکننده‌ای در گفتار شناسایی نشد.")

    if pitch_std < 15:
        tips.append(f"تنوع زیر و بمی صدا پایین است (انحراف معیار: {pitch_std} Hz). تأکید صوتی روی مفاهیم کلیدی توصیه می‌شود.")
    else:
        tips.append(f"تنوع لحن و فرکانس پایه صوتی در سطح مطلوب قرار دارد (انحراف معیار: {pitch_std} Hz).")
    return tips


def load_history():
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history_list(records):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def run_analysis(wav_path: Path, filename: str, language: str = "fa"):
    y, sr = load_wav_mono(wav_path)
    duration = float(len(y) / sr)

    engine_used = "Google Speech-to-Text (High-Accuracy Online)"
    try:
        words, detected_lang = transcribe_google(wav_path, y, sr, language, duration)
    except Exception as e:
        print(f"Google ASR unavailable ({e}), switching to Offline Whisper fallback...")
        words, detected_lang = transcribe_whisper(y, language)
        engine_used = "Whisper Small (Offline Fallback)"

    total_words = len(words)
    overall_wpm = round((total_words / duration) * 60, 1) if duration > 0 else 0.0

    # Rolling WPM
    wpm_timeline = []
    t = 0.0
    while t < duration:
        t_end = min(t + 6.0, duration)
        if t_end - t >= 2.0:
            cnt = sum(1 for w in words if t <= (w["start"] + w["end"]) / 2 < t_end)
            wpm_timeline.append({"t": round((t + t_end) / 2, 1), "wpm": round((cnt / (t_end - t)) * 60, 1)})
        t += 2.0

    # Filler & weak word summary
    detected_fillers = []
    detected_weak = {}
    for i, w in enumerate(words):
        if w["is_filler"]:
            detected_fillers.append({"filler": w["clean"], "time": w["start"]})
        if w["is_weak"]:
            detected_weak[w["clean"]] = detected_weak.get(w["clean"], 0) + 1
        if i + 1 < len(words):
            bg_clean = f"{w['clean']} {words[i+1]['clean']}"
            bg_phon = f"{w['phon']} {words[i+1]['phon']}"
            if bg_clean in EN_FILLER_PHRASES or bg_phon in FA_PHRASE_PHONETIC:
                words[i]["is_filler"] = True
                words[i + 1]["is_filler"] = True
                detected_fillers.append({"filler": bg_clean, "time": w["start"]})

    filler_counts = {}
    for f in detected_fillers:
        filler_counts[f["filler"]] = filler_counts.get(f["filler"], 0) + 1

    # Acoustics: RMS, F0, pauses
    frame_len, hop_len = 2048, 512
    n_frames = 1 + max(0, (len(y) - frame_len) // hop_len)
    rms = np.zeros(n_frames, dtype=np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    times = (np.arange(n_frames) * hop_len + frame_len / 2) / sr
    min_lag, max_lag = int(sr / 280.0), int(sr / 75.0)
    hann = np.hanning(frame_len)

    for i in range(n_frames):
        s = i * hop_len
        frame = y[s : s + frame_len]
        if len(frame) < frame_len:
            continue
        rms[i] = float(np.sqrt(np.mean(frame ** 2)))
        if rms[i] > 0.015:
            win = (frame - np.mean(frame)) * hann
            ac = np.correlate(win, win, mode="full")[frame_len - 1 :]
            if ac[0] > 0:
                ac_norm = ac / ac[0]
                seg = ac_norm[min_lag : max_lag + 1]
                best = int(np.argmax(seg))
                if seg[best] > 0.35:
                    f0[i] = float(sr / (min_lag + best))

    silent_frames = rms < 0.012
    silence_ratio = round(float(np.mean(silent_frames)) * 100, 1) if n_frames else 0.0
    long_pauses = []
    in_sil, sil_start = False, 0.0
    for i, is_sil in enumerate(silent_frames):
        if is_sil and not in_sil:
            in_sil, sil_start = True, float(times[i])
        elif not is_sil and in_sil:
            in_sil = False
            dur = float(times[i]) - sil_start
            if dur >= 1.2:
                long_pauses.append({"start": round(sil_start, 2), "duration": round(dur, 2)})

    voiced_mask = (rms > 0.015) & (f0 > 75) & (f0 < 280)
    voiced_f0 = f0[voiced_mask]
    pitch_mean = round(float(np.mean(voiced_f0)), 1) if len(voiced_f0) else 0.0
    pitch_std = round(float(np.std(voiced_f0)), 1) if len(voiced_f0) else 0.0

    pace_score = max(0, 100 - abs(overall_wpm - 140) * 1.1) if total_words > 0 else 0
    filler_rate = (len(detected_fillers) / duration) * 60 if duration > 0 else 0
    filler_score = max(0, 100 - filler_rate * 7.5)
    variety_score = min(100, max(40, (pitch_std / 28.0) * 100)) if pitch_std > 0 else 40
    pause_score = max(50, 100 - len(long_pauses) * 12)
    overall_score = round(0.30 * pace_score + 0.30 * filler_score + 0.25 * variety_score + 0.15 * pause_score, 1)

    tips = build_coaching_tips(overall_wpm, len(detected_fillers), filler_counts, long_pauses, pitch_std, total_words, language=language)

    return {
        "audio_file": filename,
        "engine_used": engine_used,
        "detected_language": detected_lang,
        "duration_sec": round(duration, 2),
        "total_words": total_words,
        "overall_wpm": overall_wpm,
        "filler_count": len(detected_fillers),
        "filler_rate_per_min": round(filler_rate, 1),
        "filler_counts": filler_counts,
        "weak_words": detected_weak,
        "silence_ratio_pct": silence_ratio,
        "long_pauses": long_pauses,
        "pitch_mean_hz": pitch_mean,
        "pitch_std_hz": pitch_std,
        "coaching_tips": tips,
        "scores": {
            "overall": overall_score,
            "pace": round(pace_score, 1),
            "fluency_fillers": round(filler_score, 1),
            "vocal_variety": round(variety_score, 1),
            "pauses": round(pause_score, 1),
        },
        "words": words,
        "wpm_timeline": wpm_timeline,
    }


APP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AI Speech Coach — Hybrid Persian & English Analytics</title>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', Tahoma, system-ui, sans-serif; }
  body { margin: 0; background: #F1F5F9; color: #0F172A; padding: 24px; }
  .wrap { max-width: 1140px; margin: 0 auto; }
  .topbar { background: #0F172A; color: #fff; padding: 20px 28px; border-radius: 14px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
  .topbar h1 { margin: 0; font-size: 21px; }
  .topbar p { margin: 4px 0 0; color: #94A3B8; font-size: 13px; }
  .badge { font-size: 12px; background: #1E293B; padding: 8px 14px; border-radius: 8px; color: #38BDF8; font-weight: 700; }
  .controls { background: #fff; padding: 18px 22px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
  select, input[type=file] { font-size: 13px; padding: 8px 10px; border: 1px solid #CBD5E1; border-radius: 8px; background: #F8FAFC; }
  button { background: #2563EB; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; }
  button:hover { background: #1D4ED8; }
  button.rec { background: #EF4444; }
  button.rec.active { background: #B91C1C; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.5); } 50% { box-shadow: 0 0 0 8px rgba(239,68,68,0); } }
  .live-panel { background: #0F172A; color: #fff; padding: 16px 22px; border-radius: 12px; margin-bottom: 14px; display: none; flex-direction: column; gap: 10px; }
  .live-top { display: flex; align-items: center; gap: 16px; }
  .live-panel .timer { font-size: 22px; font-weight: 800; color: #F87171; min-width: 72px; font-variant-numeric: tabular-nums; }
  .live-panel canvas { flex: 1; height: 64px; background: #1E293B; border-radius: 8px; }
  .mic-level { font-size: 13px; color: #34D399; font-weight: 700; min-width: 170px; text-align: right; }
  .live-nudge { font-size: 14px; font-weight: 700; color: #FDE047; background: #1E293B; padding: 8px 14px; border-radius: 8px; text-align: right; direction: rtl; }
  .preview-panel { background: #fff; padding: 14px 20px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 14px; display: none; align-items: center; gap: 14px; border-left: 4px solid #10B981; flex-wrap: wrap; }
  .preview-panel audio { flex: 1; height: 36px; min-width: 240px; }
  button.save-btn { background: #059669; }
  button.save-btn:hover { background: #047857; }
  button.del-btn { background: #DC2626; padding: 6px 12px; font-size: 12px; }
  button.del-btn:hover { background: #B91C1C; }
  button.load-btn { background: #2563EB; padding: 6px 12px; font-size: 12px; }
  .history-section { margin-top: 22px; background: #fff; padding: 20px 22px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .history-section h2 { margin: 0 0 14px; font-size: 16px; border-bottom: 1px solid #E2E8F0; padding-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  .hist-item { border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; background: #F8FAFC; }
  .hist-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
  .hist-meta { font-size: 13px; color: #334155; }
  .hist-actions { display: flex; gap: 8px; align-items: center; }
  .hist-item audio { width: 100%; height: 34px; }
  .progress-wrap { background: #fff; padding: 14px 20px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 14px; display: none; }
  .progress-bar-bg { width: 100%; height: 10px; background: #E2E8F0; border-radius: 999px; overflow: hidden; margin-top: 8px; }
  .progress-bar { height: 100%; width: 0%; background: linear-gradient(90deg, #2563EB, #0EA5E9); transition: width 0.35s ease; }
  .status-txt { font-size: 13px; font-weight: 700; color: #1E293B; }
  .kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }
  .kpi { background: #fff; padding: 16px; border-radius: 12px; border-top: 4px solid #2563EB; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .kpi .lbl { font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase; }
  .kpi .val { font-size: 23px; font-weight: 800; margin: 6px 0 2px; }
  .kpi .sub { font-size: 12px; color: #475569; }
  .coach-card { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px; padding: 16px 22px; margin-bottom: 16px; direction: rtl; text-align: right; }
  .coach-card h3 { margin: 0 0 10px; font-size: 15px; color: #1E3A8A; }
  .coach-card ul { margin: 0; padding-right: 20px; line-height: 1.9; font-size: 14px; color: #1E293B; }
  .grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  .card { background: #fff; padding: 18px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .card h2 { margin: 0 0 12px; font-size: 15px; border-bottom: 1px solid #E2E8F0; padding-bottom: 8px; display: flex; justify-content: space-between; }
  .transcript { line-height: 1.95; font-size: 15.5px; color: #334155; }
  .filler { background: #FEE2E2; color: #B91C1C; font-weight: 700; padding: 1px 6px; border-radius: 5px; border: 1px solid #FCA5A5; }
  .weak { background: #FEF3C7; color: #92400E; font-weight: 600; padding: 1px 6px; border-radius: 5px; border: 1px solid #FDE68A; }
  canvas#wpmCanvas { width: 100%; height: 250px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>AI Speech Coach — Hybrid Persian &amp; English Analytics</h1>
      <p>Created by Raman Tondro &nbsp;|&nbsp; <a href="https://github.com/RMNO21/ai-speech-coach" target="_blank" style="color:#38BDF8;text-decoration:none;">github.com/RMNO21/ai-speech-coach</a></p>
    </div>
    <div class="badge" id="engineBadge">Hybrid Mode Ready</div>
  </div>

  <div class="controls">
    <select id="langSelect" title="Speech Language">
      <option value="fa" selected>Persian (فارسی)</option>
      <option value="en">English</option>
    </select>
    <input type="file" id="audioFile" accept="audio/*">
    <button onclick="uploadAndAnalyze()">Analyze Uploaded Audio</button>
    <button class="rec" id="recBtn" onclick="toggleRecord()">Record Microphone</button>
  </div>

  <div class="live-panel" id="livePanel">
    <div class="live-top">
      <div class="timer" id="recTimer">00:00</div>
      <canvas id="liveWave" width="700" height="64"></canvas>
      <div class="mic-level" id="micLevel">Listening...</div>
    </div>
    <div class="live-nudge" id="liveNudge">Status: Ready — Microphone Active</div>
  </div>

  <div class="preview-panel" id="previewPanel">
    <div style="font-size:13px;font-weight:700;color:#065F46;" id="previewInfo">Recorded audio saved!</div>
    <audio controls id="previewAudio"></audio>
    <button class="save-btn" id="saveBtn" onclick="saveCurrentToHistory()" style="display:none;">Save to History</button>
  </div>

  <div class="progress-wrap" id="progressWrap">
    <div class="status-txt" id="statusTxt">Processing...</div>
    <div class="progress-bar-bg"><div class="progress-bar" id="progressBar"></div></div>
  </div>

  <div id="resultsArea" style="display:none;">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Delivery Score</div><div class="val" id="kScore">-</div><div class="sub" id="kLang">-</div></div>
      <div class="kpi"><div class="lbl">Speaking Rate</div><div class="val" id="kWpm">-</div><div class="sub">Target: 120–160 WPM</div></div>
      <div class="kpi" style="border-top-color:#EF4444;"><div class="lbl">Filler Words</div><div class="val" id="kFillers">-</div><div class="sub" id="kFillerList">-</div></div>
      <div class="kpi" style="border-top-color:#0EA5E9;"><div class="lbl">Pitch (F0)</div><div class="val" id="kPitch">-</div><div class="sub">Vocal Variety</div></div>
      <div class="kpi" style="border-top-color:#10B981;"><div class="lbl">Silence / Pauses</div><div class="val" id="kSilence">-</div><div class="sub" id="kPauses">-</div></div>
    </div>

    <div class="coach-card" id="coachCard">
      <h3 id="coachTitle">تحلیل و توصیه‌های فنی:</h3>
      <ul id="coachTips"></ul>
    </div>

    <div class="grid">
      <div class="card" style="position:relative;">
        <h2><span>Speaking Rate Timeline (WPM)</span><span id="wpmHover" style="font-size:12px;color:#2563EB;font-weight:700;">Hover chart for details</span></h2>
        <canvas id="wpmCanvas" width="600" height="270"></canvas>
      </div>
      <div class="card">
        <h2><span>Annotated Transcript</span><span id="wordCountBadge" style="font-size:12px;color:#64748B;"></span></h2>
        <div class="transcript" dir="auto" id="transcriptBox"></div>
      </div>
    </div>
  </div>

  <div class="history-section">
    <h2><span>Saved Practice History (Persistent)</span><span id="histCount" style="font-size:12px;color:#64748B;">0 saved</span></h2>
    <div id="historyList"><i style="color:#64748B;font-size:13px;">No saved sessions yet.</i></div>
  </div>
</div>

<script>
let mediaRecorder = null, chunks = [], audioCtx = null, animId = null, recInterval = null, recSeconds = 0;
let silenceMs = 0, lastFrameTime = 0, liveSpeechActive = false, currentSessionId = null;

window.addEventListener("DOMContentLoaded", loadHistoryList);

async function loadHistoryList() {
  const res = await fetch("/history");
  const list = await res.json();
  document.getElementById("histCount").textContent = list.length + " saved";
  const box = document.getElementById("historyList");
  if (!list.length) {
    box.innerHTML = '<i style="color:#64748B;font-size:13px;">No saved sessions yet.</i>';
    return;
  }
  box.innerHTML = list.map(item => `
    <div class="hist-item">
      <div class="hist-top">
        <div>
          <strong style="font-size:14px;color:#0F172A;">${item.audio_file}</strong>
          <span style="font-size:12px;color:#64748B;margin-left:8px;">${item.saved_at} • ${item.detected_language.toUpperCase()} • ${item.duration_sec}s</span>
          <div class="hist-meta" style="margin-top:4px;">
            Score: <b>${item.scores.overall}/100</b> &nbsp;|&nbsp;
            Pace: <b>${item.overall_wpm} WPM</b> &nbsp;|&nbsp;
            Fillers: <b>${item.filler_count}</b> &nbsp;|&nbsp;
            Pitch: <b>${item.pitch_mean_hz} ± ${item.pitch_std_hz} Hz</b> &nbsp;|&nbsp;
            Long Pauses: <b>${item.long_pauses.length}</b>
          </div>
        </div>
        <div class="hist-actions">
          <button class="load-btn" onclick="loadSavedReport('${item.id}')">Load Report</button>
          <button class="del-btn" onclick="deleteHistoryItem('${item.id}')">Delete</button>
        </div>
      </div>
      <audio controls preload="none" src="/history/audio/${item.id}.wav"></audio>
    </div>
  `).join("");
}

async function saveCurrentToHistory() {
  if (!currentSessionId) return;
  const btn = document.getElementById("saveBtn");
  btn.disabled = true;
  btn.textContent = "Saving...";
  const res = await fetch("/history/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: currentSessionId }),
  });
  const data = await res.json();
  if (data.ok) {
    btn.textContent = "Saved!";
    await loadHistoryList();
  } else {
    btn.disabled = false;
    btn.textContent = "Save to History";
    alert("Save failed: " + (data.error || "Unknown error"));
  }
}

async function loadSavedReport(id) {
  const res = await fetch("/history");
  const list = await res.json();
  const item = list.find(x => x.id === id);
  if (!item) return;
  document.getElementById("previewPanel").style.display = "flex";
  document.getElementById("previewInfo").textContent = "Loaded from History: " + item.audio_file + " (" + item.saved_at + ")";
  document.getElementById("previewAudio").src = "/history/audio/" + item.id + ".wav";
  document.getElementById("saveBtn").style.display = "none";
  renderResults(item);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function deleteHistoryItem(id) {
  await fetch("/history/" + id, { method: "DELETE" });
  await loadHistoryList();
}

function showProgress(pct, msg) {
  document.getElementById("progressWrap").style.display = "block";
  document.getElementById("progressBar").style.width = pct + "%";
  document.getElementById("statusTxt").textContent = msg;
}

async function analyzeFormData(fd, label) {
  fd.append("language", document.getElementById("langSelect").value);
  showProgress(30, "Step 1/3: Denoising & normalizing audio (" + label + ")...");
  const timer1 = setTimeout(() => showProgress(65, "Step 2/3: Running Hybrid Speech-to-Text (Google / Whisper)..."), 500);
  const timer2 = setTimeout(() => showProgress(88, "Step 3/3: Computing WPM, Pitch (F0), pauses & coaching tips..."), 1400);
  try {
    const res = await fetch("/analyze_upload", { method: "POST", body: fd });
    clearTimeout(timer1); clearTimeout(timer2);
    if (!res.ok) throw new Error("Server error: " + res.status);
    const data = await res.json();
    currentSessionId = data.session_id || null;
    const saveBtn = document.getElementById("saveBtn");
    if (currentSessionId) {
      saveBtn.style.display = "inline-block";
      saveBtn.disabled = false;
      saveBtn.textContent = "Save to History";
    }
    showProgress(100, "Complete! (" + data.engine_used + ") — " + data.duration_sec + "s, " + data.total_words + " words");
    renderResults(data);
  } catch (err) {
    clearTimeout(timer1); clearTimeout(timer2);
    showProgress(100, "Error: " + err.message);
  }
}

async function uploadAndAnalyze() {
  const f = document.getElementById("audioFile").files[0];
  if (!f) { alert("Please choose an audio file first."); return; }
  const url = URL.createObjectURL(f);
  document.getElementById("previewPanel").style.display = "flex";
  document.getElementById("previewInfo").textContent = "Loaded file: " + f.name + " (" + Math.round(f.size/1024) + " KB)";
  document.getElementById("previewAudio").src = url;
  const fd = new FormData();
  fd.append("file", f);
  await analyzeFormData(fd, f.name);
}

async function toggleRecord() {
  const btn = document.getElementById("recBtn");
  if (!mediaRecorder || mediaRecorder.state === "inactive") {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      mediaRecorder = new MediaRecorder(stream);

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const bufLen = analyser.frequencyBinCount;
      const dataArr = new Uint8Array(bufLen);

      document.getElementById("livePanel").style.display = "flex";
      document.getElementById("previewPanel").style.display = "none";
      recSeconds = 0; silenceMs = 0; lastFrameTime = performance.now(); liveSpeechActive = false;
      document.getElementById("recTimer").textContent = "00:00";
      document.getElementById("liveNudge").textContent = "Status: Ready — Awaiting Audio Input";
      document.getElementById("liveNudge").style.direction = "ltr";
      document.getElementById("liveNudge").style.textAlign = "left";
      recInterval = setInterval(() => {
        recSeconds++;
        const m = String(Math.floor(recSeconds / 60)).padStart(2, "0");
        const s = String(recSeconds % 60).padStart(2, "0");
        document.getElementById("recTimer").textContent = m + ":" + s;
      }, 1000);

      const waveCanvas = document.getElementById("liveWave");
      const wctx = waveCanvas.getContext("2d");
      function drawLiveWave() {
        animId = requestAnimationFrame(drawLiveWave);
        const now = performance.now();
        const dt = now - lastFrameTime;
        lastFrameTime = now;

        analyser.getByteTimeDomainData(dataArr);
        wctx.fillStyle = "#1E293B";
        wctx.fillRect(0, 0, waveCanvas.width, waveCanvas.height);
        wctx.lineWidth = 2.5;
        wctx.strokeStyle = "#38BDF8";
        wctx.beginPath();
        let maxDev = 0;
        const slice = waveCanvas.width / bufLen;
        for (let i = 0; i < bufLen; i++) {
          const v = dataArr[i] / 128.0;
          maxDev = Math.max(maxDev, Math.abs(v - 1.0));
          const y = (v * waveCanvas.height) / 2;
          if (i === 0) wctx.moveTo(0, y); else wctx.lineTo(i * slice, y);
        }
        wctx.stroke();

        const lvlEl = document.getElementById("micLevel");
        const nudgeEl = document.getElementById("liveNudge");
        if (maxDev > 0.04) {
          liveSpeechActive = true;
          silenceMs = 0;
          lvlEl.textContent = "Signal: Active";
          lvlEl.style.color = "#34D399";
          nudgeEl.textContent = "Status: Good — Receiving Audio Signal";
          nudgeEl.style.color = "#34D399";
        } else {
          if (liveSpeechActive) silenceMs += dt;
          lvlEl.textContent = "Signal: Quiet";
          lvlEl.style.color = "#94A3B8";
          if (silenceMs >= 1500) {
            nudgeEl.textContent = "Status: Warning — Extended Pause (" + (silenceMs/1000).toFixed(1) + "s)";
            nudgeEl.style.color = "#F87171";
          }
        }
      }
      drawLiveWave();

      mediaRecorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
      mediaRecorder.onstop = async () => {
        cancelAnimationFrame(animId);
        clearInterval(recInterval);
        stream.getTracks().forEach(t => t.stop());
        if (audioCtx) audioCtx.close();
        document.getElementById("livePanel").style.display = "none";

        const blob = new Blob(chunks, { type: "audio/webm" });
        const url = URL.createObjectURL(blob);
        document.getElementById("previewPanel").style.display = "flex";
        document.getElementById("previewInfo").textContent =
          "ضبط ذخیره شد: " + recSeconds + "s (" + Math.round(blob.size / 1024) + " KB)";
        document.getElementById("previewAudio").src = url;

        const fd = new FormData();
        fd.append("file", blob, "mic_recording.webm");
        await analyzeFormData(fd, "mic_recording.webm");
      };

      mediaRecorder.start(250);
      btn.textContent = "Stop & Analyze";
      btn.classList.add("active");
    } catch (err) {
      alert("Microphone access error: " + err.message);
    }
  } else {
    mediaRecorder.stop();
    btn.textContent = "Record Microphone";
    btn.classList.remove("active");
  }
}

function renderResults(d) {
  document.getElementById("resultsArea").style.display = "block";
  document.getElementById("engineBadge").textContent = d.engine_used;
  document.getElementById("kScore").textContent = d.scores.overall + "/100";
  document.getElementById("kLang").textContent = "Language: " + d.detected_language.toUpperCase();
  document.getElementById("kWpm").textContent = d.overall_wpm + " WPM";
  document.getElementById("kFillers").textContent = d.filler_count + " (" + d.filler_rate_per_min + "/m)";
  document.getElementById("kFillerList").textContent = Object.entries(d.filler_counts).map(([k,v]) => `${k}(${v})`).join(", ") || "None";
  document.getElementById("kPitch").textContent = d.pitch_mean_hz + " ± " + d.pitch_std_hz + " Hz";
  document.getElementById("kSilence").textContent = d.silence_ratio_pct + "%";
  document.getElementById("kPauses").textContent = d.long_pauses.length + " long pause(s) >= 1.2s";
  document.getElementById("wordCountBadge").textContent = d.total_words + " words • " + d.duration_sec + "s";

  const isEn = (d.detected_language || "").toLowerCase().startsWith("en");
  const coachCard = document.getElementById("coachCard");
  coachCard.style.direction = isEn ? "ltr" : "rtl";
  coachCard.style.textAlign = isEn ? "left" : "right";
  document.getElementById("coachTitle").textContent = isEn ? "Technical Evaluation & Recommendations:" : "تحلیل و توصیه‌های فنی:";
  document.getElementById("coachTips").style.paddingRight = isEn ? "0" : "20px";
  document.getElementById("coachTips").style.paddingLeft = isEn ? "20px" : "0";
  const tipsHtml = (d.coaching_tips || []).map(t => `<li>${t}</li>`).join("");
  document.getElementById("coachTips").innerHTML = tipsHtml;

  const html = d.words.map(w => {
    if (w.is_filler) return `<span class="filler" title="Filler word">${w.word}</span>`;
    if (w.is_weak) return `<span class="weak" title="Simple/weak word">${w.word}</span>`;
    return w.word;
  }).join(" ");
  document.getElementById("transcriptBox").innerHTML = html || "<i>No speech detected in audio.</i>";
  drawChart(d.wpm_timeline);
}

let lastChartPts = [];

function drawChart(pts, hoverIdx = -1) {
  lastChartPts = pts || [];
  const c = document.getElementById("wpmCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!pts || !pts.length) return;

  const padL = 52, padR = 20, padT = 20, padB = 34;
  const w = c.width - padL - padR;
  const h = c.height - padT - padB;

  const vals = pts.map(p => p.wpm);
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  // Auto-zoom Y-axis tightly around the observed data range
  const minY = Math.max(0, Math.floor((rawMin - 18) / 10) * 10);
  const maxY = Math.max(minY + 40, Math.ceil((rawMax + 18) / 10) * 10);
  const ySpan = maxY - minY;

  const minT = 0;
  const maxT = Math.max(pts[pts.length - 1].t, 1);

  const toX = t => padL + ((t - minT) / (maxT - minT)) * w;
  const toY = v => padT + h * (1 - (v - minY) / ySpan);

  // Horizontal gridlines & Y labels (5 ticks)
  ctx.font = "11px sans-serif";
  const ySteps = 5;
  for (let i = 0; i <= ySteps; i++) {
    const val = Math.round(minY + (ySpan * i) / ySteps);
    const y = toY(val);
    ctx.strokeStyle = "#E2E8F0";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.textAlign = "right";
    ctx.fillText(val + "", padL - 8, y + 4);
  }

  // Vertical gridlines & X time labels (5 ticks)
  const xSteps = 5;
  for (let i = 0; i <= xSteps; i++) {
    const tVal = (maxT * i) / xSteps;
    const x = toX(tVal);
    ctx.strokeStyle = "#F1F5F9";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + h); ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.textAlign = "center";
    ctx.fillText(tVal.toFixed(0) + "s", x, c.height - 10);
  }

  // Ideal band 120-160 (clipped to [minY, maxY])
  const bandTop = Math.max(padT, Math.min(padT + h, toY(160)));
  const bandBot = Math.max(padT, Math.min(padT + h, toY(120)));
  if (bandBot > bandTop) {
    ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
    ctx.fillRect(padL, bandTop, w, bandBot - bandTop);
  }

  // Line
  ctx.strokeStyle = "#2563EB";
  ctx.lineWidth = 2.8;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = toX(p.t), y = toY(p.wpm);
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Points
  pts.forEach((p, idx) => {
    const x = toX(p.t), y = toY(p.wpm);
    const isHov = idx === hoverIdx;
    ctx.fillStyle = isHov ? "#EF4444" : "#1D4ED8";
    ctx.beginPath(); ctx.arc(x, y, isHov ? 6 : 4, 0, Math.PI * 2); ctx.fill();
    if (isHov || pts.length <= 14) {
      ctx.fillStyle = isHov ? "#B91C1C" : "#1E293B";
      ctx.font = isHov ? "bold 11px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(Math.round(p.wpm), x, y - 9);
    }
  });
}

document.getElementById("wpmCanvas").addEventListener("mousemove", e => {
  if (!lastChartPts.length) return;
  const c = e.target;
  const rect = c.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (c.width / rect.width);
  const padL = 52, padR = 20, w = c.width - padL - padR;
  const maxT = Math.max(lastChartPts[lastChartPts.length - 1].t, 1);
  const hoverT = ((mx - padL) / w) * maxT;
  let bestIdx = -1, bestDist = Infinity;
  lastChartPts.forEach((p, i) => {
    const dist = Math.abs(p.t - hoverT);
    if (dist < bestDist) { bestDist = dist; bestIdx = i; }
  });
  if (bestIdx >= 0) {
    const p = lastChartPts[bestIdx];
    document.getElementById("wpmHover").textContent = `Time: ${p.t}s  |  Speed: ${p.wpm} WPM`;
    drawChart(lastChartPts, bestIdx);
  }
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(APP_HTML.encode("utf-8"))
        elif self.path == "/history":
            self._json(load_history())
        elif self.path.startswith("/history/audio/"):
            fname = Path(self.path).name
            audio_p = HISTORY_AUDIO_DIR / fname
            if audio_p.exists() and audio_p.suffix == ".wav":
                data = audio_p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_DELETE(self):
        if self.path.startswith("/history/"):
            rec_id = self.path.split("/history/", 1)[1].strip("/")
            records = load_history()
            new_records = [r for r in records if r.get("id") != rec_id]
            save_history_list(new_records)
            audio_p = HISTORY_AUDIO_DIR / f"{rec_id}.wav"
            audio_p.unlink(missing_ok=True)
            self._json({"ok": True})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/analyze_upload":
            ctype = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            msg = BytesParser(policy=email_default).parsebytes(
                f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
            )
            file_bytes, fname, lang = None, "recorded_audio.webm", "fa"
            for part in msg.iter_parts():
                pname = part.get_param("name", header="content-disposition")
                if pname == "file":
                    fname = part.get_filename() or fname
                    file_bytes = part.get_payload(decode=True)
                elif pname == "language":
                    lang = part.get_payload(decode=True).decode("utf-8", errors="ignore").strip()
            if file_bytes:
                ext = Path(fname).suffix or ".webm"
                wav_p = convert_to_16k_wav(file_bytes, ext)
                res = run_analysis(wav_p, fname, language=lang)
                sid = uuid.uuid4().hex[:12]
                PENDING_SESSIONS[sid] = {"wav": wav_p, "result": res}
                res["session_id"] = sid
                self._json(res)
            else:
                self.send_error(400)
        elif self.path == "/history/save":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            sid = body.get("session_id")
            if sid not in PENDING_SESSIONS:
                self._json({"ok": False, "error": "Session expired"})
                return
            entry = PENDING_SESSIONS.pop(sid)
            wav_p = entry["wav"]
            res = dict(entry["result"])
            res["id"] = sid
            res["saved_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            dest_wav = HISTORY_AUDIO_DIR / f"{sid}.wav"
            if wav_p.exists():
                shutil.move(str(wav_p), str(dest_wav))
            records = load_history()
            records.insert(0, res)
            save_history_list(records)
            self._json({"ok": True, "id": sid})
        else:
            self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("AI Speech Coach App running at http://127.0.0.1:8765")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
    srv.serve_forever()
