# Sales Call Analyzer (Whisper + GPT)

Local Python tool to transcribe sales calls and generate coaching feedback.

## Features

- Transcribes audio using local Whisper (`base` by default)
- Analyzes transcript with OpenAI GPT
- Scores call quality and key sales dimensions
- Identifies lead cold moment with timestamp
- Saves structured JSON + readable TXT reports
- Supports single file or full folder batch mode

## Requirements

- Python 3.10+
- FFmpeg installed and available in PATH (required by Whisper for many audio formats)
- OpenAI API key

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create environment file:

```bash
copy .env.example .env
```

3. Put your key in `.env`:

```env
OPENAI_API_KEY=your_real_key
```

## Usage

Analyze one call:

```bash
python main.py --input "C:\path\to\call_recording.mp3"
```

Analyze all supported audio files in a folder:

```bash
python main.py --input "C:\path\to\calls_folder" --batch
```

Use a different Whisper model:

```bash
python main.py --input "call.m4a" --whisper-model small
```

Force Hindi transcription (recommended when auto-detect picks English by mistake):

```bash
python main.py --input "call.m4a" --language hi
```

Set custom output directory:

```bash
python main.py --input "call.mp3" --output-dir reports
```

## Web App (Single Page UI)

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

UI flow:
- Upload a call recording
- Click **Analyze Call**
- View full report on the same page (scores, strengths, issues, cold moment, tips, transcript)
- Use sidebar **Transcription Language** to force Hindi/Telugu/etc when auto-detection is inaccurate

## Output

For each file, the tool writes:

- `<name>_analysis.json` (structured machine-readable data)
- `<name>_analysis.txt` (human-readable summary)

## Supported Audio Formats

`.mp3`, `.wav`, `.m4a`, `.ogg`, `.webm`, `.mp4`, `.aac`

## Notes

- First Whisper run downloads model weights.
- For best transcript quality, use clear audio and avoid overlapping speech.
- For Streamlit Community Cloud deployment, keep `packages.txt` in repo with `ffmpeg` so AAC/MP3/M4A decoding works.
