# AI Speech Coach — Offline Presentation Practice & Speech Analytics

An open-source, **100% free, offline, and privacy-preserving** AI presentation coach built with **OpenAI Whisper (`faster-whisper`)** and **NumPy acoustic prosody analysis**.

Developed by **Raman Tondro & Ali Padash Nik** (Group 5 — Scientific & Technical Presentation Skills, Fall 1405).

![AI Speech Coach Interface](assets/live_app_shot.png)

## Why We Built This
Commercial tools like **Microsoft Speaker Coach**, **Yoodli**, and **Speakeroo** either require paid plans for regular use, cap free sessions (e.g., 5 lifetime sessions on Yoodli or ~10 min/day on Speakeroo), do not save recordings locally, or lack Persian/multilingual & offline support.

## Key Features
- **Speaking Rate (WPM) Timeline:** Detects nervousness spikes (>170 WPM) against the 120–160 WPM academic target.
- **Filler Word Detection:** Highlights crutch words (*um, uh, like, basically, you know, so*) directly in the transcript.
- **Pitch Variety (F0) & Silence Ratio:** Uses autocorrelation pitch tracking and detects awkward long pauses (>= 1.2s).
- **100% Offline & Private:** Audio never leaves your laptop.
- **Multilingual Ready:** Switch Whisper from `tiny.en` to `small` / `medium` for Persian & 99 languages.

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
