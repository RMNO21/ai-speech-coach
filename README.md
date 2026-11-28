# AI Speech Coach — Hybrid Persian & English Presentation Analytics

An open-source, **100% free** AI presentation practice and speech analytics application built by **Raman Tondro**.

- **Hybrid ASR Engine:** Uses **Google Speech-to-Text (`fa-IR` / `en-US`)** when online for ~95% Persian/English accuracy, with automatic fallback to **local multilingual OpenAI Whisper (`small`)** for 100% offline use.
- **Acoustic Signal Processing (`NumPy` + `FFmpeg`):** Denoises microphone input, extracts speaking rate (`WPM`) timelines, pitch (`F0`) vocal variety, filler/weak words, and extended pauses (`>= 1.2s`).

![AI Speech Coach Interface](assets/live_app_shot.png)

## Why We Built This
Commercial tools like **Microsoft Speaker Coach**, **Yoodli**, and **Speakeroo** either require paid plans for regular use, cap free sessions (e.g., 5 lifetime sessions on Yoodli or ~10 min/day on Speakeroo), do not save recordings locally, or lack Persian support.

## Key Features
- **Live Microphone Coaching:** Real-time audio waveform visualizer, recording timer, and formal pause warnings (`Status: Warning — Extended Pause`).
- **Auto-Zoomed Interactive WPM Chart:** Phrase-segmented speaking rate timeline with dynamic Y-axis zoom and mouse-hover inspection.
- **Bilingual Formal Coaching (Persian & English):** Emoji-free, actionable recommendations tailored to the selected language (`fa` / `en`).
- **Persistent Practice History:** Save sessions (`Save to History`) with direct audio playback, full report reloading (`Load Report`), and manual deletion (`Delete`) — persisted locally on disk.
- **Persian & English Filler Detection:** Homophone-normalized Persian filler matching (`خب`, `یعنی`, `در واقع`, `مثلاً`, etc.) + English fillers (`um`, `uh`, `like`, `basically`, `you know`, etc.).

## Easy Windows Installation (1-Click)
1. Download or clone this repository (`Code → Download ZIP` and extract).
2. Double-click **`install_windows.bat`** (automatically sets up Python, FFmpeg, dependencies, and creates a **Desktop shortcut** `AI Speech Coach`).
3. Double-click **`AI Speech Coach`** on your Desktop (or `run_windows.bat`) — your browser opens automatically at `http://127.0.0.1:8765`.

> **Pre-built `.exe`:** A standalone `AISpeechCoach.exe` is also automatically built via GitHub Actions (`.github/workflows/build-windows.yml`).

## Manual Run (Linux / macOS / Windows)
```bash
pip install -r requirements.txt
python speech_coach_app.py
```
Then open `http://127.0.0.1:8765` in your browser.
