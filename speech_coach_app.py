"""
AI Speech Coach — Interactive Local Web Application
---------------------------------------------------
A real, working web application for practicing presentations:
- Upload any recorded presentation (.wav, .mp3, .ogg, .m4a) OR record directly from mic
- Or run on the bundled sample rehearsal audio
- Runs real OpenAI Whisper (faster-whisper) + NumPy acoustic prosody analysis
- Returns WPM timeline, Pitch (F0) contour, Filler word detection, long pauses, and 0-100 Rubric Score.

Run:  .venv/bin/python speech_coach_app.py
Open: http://127.0.0.1:8765
"""

import json
import os
import re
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
from faster_whisper import WhisperModel

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ASSETS_DIR = BASE_DIR / "assets"
FILLER_WORDS = {"um", "uh", "like", "basically", "actually", "literally", "right", "so", "well"}
FILLER_PHRASES = ["you know", "i mean", "kind of", "sort of"]

print("Loading Whisper model (tiny.en)...")
WHISPER_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")
print("Whisper model ready!")


def convert_to_16k_wav(input_bytes: bytes, ext: str = ".wav") -> Path:
    """Convert uploaded audio bytes to 16kHz mono PCM WAV via ffmpeg."""
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp_in.write(input_bytes)
    tmp_in.close()
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp_wav.close()
    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_in.name, "-ac", "1", "-ar", "16000", "-f", "wav", tmp_wav.name],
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


def run_analysis(wav_path: Path, filename: str):
    y, sr = load_wav_mono(wav_path)
    duration = float(len(y) / sr)

    segments, _ = WHISPER_MODEL.transcribe(y, word_timestamps=True)
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                clean = re.sub(r"[^\w']", "", w.word.strip().lower())
                words.append({
                    "word": w.word.strip(),
                    "clean": clean,
                    "start": round(float(w.start), 2),
                    "end": round(float(w.end), 2),
                })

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

    # Fillers
    detected_fillers = []
    for i, w in enumerate(words):
        if w["clean"] in FILLER_WORDS:
            detected_fillers.append({"filler": w["clean"], "time": w["start"]})
        if i + 1 < len(words):
            bg = f"{w['clean']} {words[i+1]['clean']}"
            if bg in FILLER_PHRASES:
                detected_fillers.append({"filler": bg, "time": w["start"]})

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

    pace_score = max(0, 100 - abs(overall_wpm - 140) * 1.1)
    filler_rate = (len(detected_fillers) / duration) * 60 if duration > 0 else 0
    filler_score = max(0, 100 - filler_rate * 7.5)
    variety_score = min(100, max(40, (pitch_std / 28.0) * 100))
    pause_score = max(50, 100 - len(long_pauses) * 12)
    overall_score = round(0.30 * pace_score + 0.30 * filler_score + 0.25 * variety_score + 0.15 * pause_score, 1)

    return {
        "audio_file": filename,
        "duration_sec": round(duration, 2),
        "total_words": total_words,
        "overall_wpm": overall_wpm,
        "filler_count": len(detected_fillers),
        "filler_rate_per_min": round(filler_rate, 1),
        "filler_counts": filler_counts,
        "silence_ratio_pct": silence_ratio,
        "long_pauses": long_pauses,
        "pitch_mean_hz": pitch_mean,
        "pitch_std_hz": pitch_std,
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
<title>AI Speech Coach — Presentation Speech Analytics</title>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: #F1F5F9; color: #0F172A; padding: 24px; }
  .wrap { max-width: 1120px; margin: 0 auto; }
  .topbar { background: #0F172A; color: #fff; padding: 20px 28px; border-radius: 14px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
  .topbar h1 { margin: 0; font-size: 22px; }
  .topbar p { margin: 4px 0 0; color: #94A3B8; font-size: 13px; }
  .controls { background: #fff; padding: 20px 24px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-bottom: 18px; }
  button { background: #2563EB; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; }
  button:hover { background: #1D4ED8; }
  button.sec { background: #0EA5E9; }
  button.rec { background: #EF4444; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  input[type=file] { font-size: 13px; }
  .status { font-size: 13px; color: #475569; font-weight: 600; margin-left: auto; }
  .kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }
  .kpi { background: #fff; padding: 16px; border-radius: 12px; border-top: 4px solid #2563EB; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .kpi .lbl { font-size: 11px; color: #64748B; font-weight: 700; text-transform: uppercase; }
  .kpi .val { font-size: 24px; font-weight: 800; margin: 6px 0 2px; }
  .kpi .sub { font-size: 12px; color: #475569; }
  .grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 18px; }
  .card { background: #fff; padding: 18px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .card h2 { margin: 0 0 12px; font-size: 15px; border-bottom: 1px solid #E2E8F0; padding-bottom: 8px; }
  .transcript { line-height: 1.8; font-size: 14px; color: #334155; }
  .filler { background: #FEE2E2; color: #B91C1C; font-weight: 700; padding: 1px 6px; border-radius: 5px; border: 1px solid #FCA5A5; }
  canvas { width: 100%; height: 250px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>AI Speech Coach — Presentation Speech Analytics</h1>
      <p>Group 5 (Raman Tondro &amp; Ali Padash Nik) | Local OpenAI Whisper + Acoustic Prosody Analyzer</p>
    </div>
    <div style="font-size:12px; background:#1E293B; padding:8px 14px; border-radius:8px; color:#38BDF8; font-weight:700;">100% Offline &amp; Private</div>
  </div>

  <div class="controls">
    <input type="file" id="audioFile" accept="audio/*">
    <button onclick="uploadAndAnalyze()">Analyze Uploaded Audio</button>
    <button class="rec" id="recBtn" onclick="toggleRecord()">Record Microphone</button>
    <button class="sec" onclick="analyzeSample()">Analyze Reference Presentation</button>
    <span class="status" id="status">Ready — upload, record, or select reference presentation</span>
  </div>

  <div id="resultsArea" style="display:none;">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Delivery Score</div><div class="val" id="kScore">-</div><div class="sub">Weighted Rubric</div></div>
      <div class="kpi"><div class="lbl">Speaking Rate</div><div class="val" id="kWpm">-</div><div class="sub">Target: 120–160 WPM</div></div>
      <div class="kpi" style="border-top-color:#EF4444;"><div class="lbl">Filler Words</div><div class="val" id="kFillers">-</div><div class="sub" id="kFillerList">-</div></div>
      <div class="kpi" style="border-top-color:#0EA5E9;"><div class="lbl">Pitch (F0)</div><div class="val" id="kPitch">-</div><div class="sub">Vocal Variety</div></div>
      <div class="kpi" style="border-top-color:#10B981;"><div class="lbl">Silence / Pauses</div><div class="val" id="kSilence">-</div><div class="sub" id="kPauses">-</div></div>
    </div>
    <div class="grid">
      <div class="card">
        <h2>Speaking Rate Timeline (WPM)</h2>
        <canvas id="wpmCanvas" width="580" height="250"></canvas>
      </div>
      <div class="card">
        <h2>Annotated Transcript (Fillers Highlighted)</h2>
        <div class="transcript" id="transcriptBox"></div>
      </div>
    </div>
  </div>
</div>

<script>
const FILLERS = new Set(["um","uh","like","basically","actually","literally","right","so","well"]);
let mediaRecorder = null, chunks = [];

async function analyzeSample() {
  setStatus("Running Whisper + Acoustic analysis on reference presentation...");
  const res = await fetch("/analyze_sample", { method: "POST" });
  renderResults(await res.json());
}

async function uploadAndAnalyze() {
  const f = document.getElementById("audioFile").files[0];
  if (!f) { alert("Please choose an audio file first."); return; }
  setStatus("Uploading & analyzing " + f.name + "...");
  const fd = new FormData();
  fd.append("file", f);
  const res = await fetch("/analyze_upload", { method: "POST", body: fd });
  renderResults(await res.json());
}

async function toggleRecord() {
  const btn = document.getElementById("recBtn");
  if (!mediaRecorder || mediaRecorder.state === "inactive") {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => chunks.push(e.data);
    mediaRecorder.onstop = async () => {
      const blob = new Blob(chunks, { type: "audio/webm" });
      const fd = new FormData();
      fd.append("file", blob, "mic_recording.webm");
      setStatus("Analyzing your live microphone recording...");
      const res = await fetch("/analyze_upload", { method: "POST", body: fd });
      renderResults(await res.json());
    };
    mediaRecorder.start();
    btn.textContent = "Stop & Analyze";
    setStatus("Recording live from microphone...");
  } else {
    mediaRecorder.stop();
    btn.textContent = "Record Microphone";
  }
}

function setStatus(txt) { document.getElementById("status").textContent = txt; }

function renderResults(d) {
  setStatus("Done: " + d.audio_file + " (" + d.duration_sec + "s)");
  document.getElementById("resultsArea").style.display = "block";
  document.getElementById("kScore").textContent = d.scores.overall + "/100";
  document.getElementById("kWpm").textContent = d.overall_wpm + " WPM";
  document.getElementById("kFillers").textContent = d.filler_count + " (" + d.filler_rate_per_min + "/m)";
  document.getElementById("kFillerList").textContent = Object.entries(d.filler_counts).map(([k,v]) => `${k}(${v})`).join(", ") || "None";
  document.getElementById("kPitch").textContent = d.pitch_mean_hz + " ± " + d.pitch_std_hz + " Hz";
  document.getElementById("kSilence").textContent = d.silence_ratio_pct + "%";
  document.getElementById("kPauses").textContent = d.long_pauses.length + " long pause(s) >= 1.2s";

  const html = d.words.map(w => FILLERS.has(w.clean) ? `<span class="filler">${w.word}</span>` : w.word).join(" ");
  document.getElementById("transcriptBox").innerHTML = html;
  drawChart(d.wpm_timeline);
}

function drawChart(pts) {
  const c = document.getElementById("wpmCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!pts.length) return;
  const pad = 38, w = c.width - pad * 2, h = c.height - pad * 2;
  const maxWpm = Math.max(220, ...pts.map(p => p.wpm)) + 20;
  const maxT = pts[pts.length - 1].t;

  // Ideal band 120-160
  const y160 = pad + h * (1 - 160 / maxWpm);
  const y120 = pad + h * (1 - 120 / maxWpm);
  ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
  ctx.fillRect(pad, y160, w, y120 - y160);

  // Line
  ctx.strokeStyle = "#2563EB";
  ctx.lineWidth = 3;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = pad + (p.t / maxT) * w;
    const y = pad + h * (1 - p.wpm / maxWpm);
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#1D4ED8";
  pts.forEach(p => {
    const x = pad + (p.t / maxT) * w;
    const y = pad + h * (1 - p.wpm / maxWpm);
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
  });

  ctx.fillStyle = "#475569"; ctx.font = "11px sans-serif";
  ctx.fillText("160 WPM", 4, y160 + 4);
  ctx.fillText("120 WPM", 4, y120 + 4);
  ctx.fillText("0s", pad, c.height - 10);
  ctx.fillText(maxT + "s", c.width - pad - 18, c.height - 10);
}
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
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/analyze_sample":
            res = run_analysis(ASSETS_DIR / "sample_rehearsal.wav", "sample_rehearsal.wav")
            self._json(res)
        elif self.path == "/analyze_upload":
            ctype = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            msg = BytesParser(policy=email_default).parsebytes(
                f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
            )
            file_bytes, fname = None, "recorded_audio.wav"
            for part in msg.iter_parts():
                if part.get_param("name", header="content-disposition") == "file":
                    fname = part.get_filename() or fname
                    file_bytes = part.get_payload(decode=True)
                    break
            if file_bytes:
                ext = Path(fname).suffix or ".wav"
                wav_p = convert_to_16k_wav(file_bytes, ext)
                res = run_analysis(wav_p, fname)
                wav_p.unlink(missing_ok=True)
                self._json(res)
            else:
                self.send_error(400)
        else:
            self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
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
