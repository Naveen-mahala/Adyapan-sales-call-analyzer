import argparse
import json
import os
import shutil
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import openai
import whisper
from dotenv import load_dotenv

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".mp4", ".aac"}
WHISPER_SAMPLE_RATE = 16000
AudioInput = Union[str, np.ndarray]


def format_time(seconds: float) -> str:
    total = int(max(0, seconds))
    minutes = total // 60
    secs = total % 60
    return f"{minutes:02d}:{secs:02d}"


def collect_audio_files(input_path: Path, batch: bool) -> List[Path]:
    if input_path.is_file():
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if not batch:
        raise ValueError(
            "Input is a directory. Use --batch to process all audio files in the directory."
        )

    files = sorted(
        [
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )
    if not files:
        raise ValueError(f"No supported audio files found in: {input_path}")
    return files


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    if audio.size == 0:
        return audio.astype(np.float32)
    target_length = int(round(audio.shape[0] * dst_sr / src_sr))
    if target_length <= 0:
        return audio.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=target_length, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, audio.astype(np.float64)).astype(np.float32)


def load_pcm_wav_float32_16k(audio_file: Path) -> np.ndarray:
    with wave.open(str(audio_file), "rb") as wf:
        if wf.getcomptype() != "NONE":
            raise ValueError("WAV must be uncompressed PCM for FFmpeg-free loading.")
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV bit depth (bytes per sample): {sample_width}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    data = resample_linear(data, framerate, WHISPER_SAMPLE_RATE)
    return np.clip(data, -1.0, 1.0).astype(np.float32)


def prepare_audio_input(audio_file: Path) -> AudioInput:
    suffix = audio_file.suffix.lower()
    if suffix == ".wav":
        try:
            return load_pcm_wav_float32_16k(audio_file)
        except Exception as exc:
            if ffmpeg_available():
                return str(audio_file)
            raise RuntimeError(
                "Could not read this WAV without FFmpeg. Either export it as 16-bit PCM WAV, "
                "or install FFmpeg and add it to PATH."
            ) from exc

    if not ffmpeg_available():
        raise FileNotFoundError(
            "FFmpeg is not installed or not on PATH. Whisper needs FFmpeg for formats like MP3/M4A/OGG. "
            "Install FFmpeg (recommended), or convert your file to 16-bit PCM WAV."
        )

    return str(audio_file)


def get_transcript_with_timestamps(
    model: whisper.Whisper,
    audio_file: Path,
    language: str | None = None,
) -> Dict[str, Any]:
    print(f"\nTranscribing: {audio_file.name}")
    audio_input = prepare_audio_input(audio_file)
    kwargs: Dict[str, Any] = {"verbose": False}
    if language:
        kwargs["language"] = language
    result = model.transcribe(audio_input, **kwargs)

    segments = result.get("segments", [])
    timestamped_lines = []
    for segment in segments:
        start = format_time(float(segment.get("start", 0)))
        end = format_time(float(segment.get("end", 0)))
        text = str(segment.get("text", "")).strip()
        if text:
            timestamped_lines.append(f"[{start}-{end}] {text}")

    return {
        "full_text": result.get("text", "").strip(),
        "timestamped_transcript": "\n".join(timestamped_lines),
        "raw_segments": segments,
        "detected_language": result.get("language", "unknown"),
    }


def build_analysis_prompt(transcript_text: str, timestamped_transcript: str) -> str:
    return f"""
You are an expert sales coach for an edtech company called Adyapan School in Hyderabad, India.

Analyze this sales call and return STRICT JSON only with this exact schema:
{{
  "overall_score": 0,
  "ratings": {{
    "objection_handling": 0,
    "urgency_creation": 0,
    "rapport_building": 0,
    "script_adherence": 0,
    "tone_professionalism": 0
  }},
  "what_went_well": ["", "", ""],
  "what_went_wrong": ["", "", ""],
  "lead_cold_moment": {{
    "timestamp": "MM:SS",
    "reason": "",
    "evidence_quote": ""
  }},
  "objections_detected": [
    {{
      "objection": "",
      "how_handled": "",
      "quality_score": 0
    }}
  ],
  "improvement_tips": ["", "", ""],
  "short_summary": ""
}}

Scoring rules:
- all ratings: 0-10 integers
- overall_score: 0-100 integer
- Use concrete evidence from transcript
- Keep language simple and actionable

Business context:
- Plan 1: Rs 3,000 for 30 days
- Plan 2: Rs 3,500 for 45 days with real projects
- Target: students and freshers in Hyderabad
- Key benefits: placement support, stipend opportunities, certificates

TRANSCRIPT (plain):
{transcript_text}

TRANSCRIPT (timestamped):
{timestamped_transcript}
"""


def analyze_with_gpt(
    client: openai.OpenAI,
    model_name: str,
    transcript_text: str,
    timestamped_transcript: str,
) -> Dict[str, Any]:
    prompt = build_analysis_prompt(transcript_text, timestamped_transcript)
    system_strict = "You are a strict JSON response assistant for sales call coaching."
    system_fallback = (
        system_strict
        + " Reply with a single JSON object only. No markdown code fences, no extra text."
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_strict},
        {"role": "user", "content": prompt},
    ]

    def run_completion(use_json_object: bool) -> Any:
        kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.2,
        }
        if use_json_object:
            kwargs["response_format"] = {"type": "json_object"}
        return client.chat.completions.create(**kwargs)

    try:
        response = run_completion(True)
    except openai.APIError as exc:
        status = getattr(exc, "status_code", None)
        err_text = str(exc).lower()
        if status == 400 or "response_format" in err_text or "json_schema" in err_text:
            messages[0] = {"role": "system", "content": system_fallback}
            response = run_completion(False)
        else:
            raise

    content = response.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {
            "overall_score": 0,
            "ratings": {
                "objection_handling": 0,
                "urgency_creation": 0,
                "rapport_building": 0,
                "script_adherence": 0,
                "tone_professionalism": 0,
            },
            "what_went_well": [],
            "what_went_wrong": ["Unable to parse model output as JSON."],
            "lead_cold_moment": {
                "timestamp": "00:00",
                "reason": "Analysis parse failed",
                "evidence_quote": "",
            },
            "objections_detected": [],
            "improvement_tips": ["Retry analysis with a shorter transcript chunking strategy."],
            "short_summary": content[:500],
        }


def save_reports(
    output_dir: Path,
    audio_file: Path,
    transcript: Dict[str, Any],
    analysis: Dict[str, Any],
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_file.stem
    json_path = output_dir / f"{stem}_analysis.json"
    txt_path = output_dir / f"{stem}_analysis.txt"

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "source_audio": str(audio_file),
        "detected_language": transcript.get("detected_language", "unknown"),
        "transcript": transcript.get("full_text", ""),
        "timestamped_transcript": transcript.get("timestamped_transcript", ""),
        "analysis": analysis,
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")

    ratings = analysis.get("ratings", {})
    lead_cold = analysis.get("lead_cold_moment", {})
    well = analysis.get("what_went_well", [])
    wrong = analysis.get("what_went_wrong", [])
    tips = analysis.get("improvement_tips", [])
    objections = analysis.get("objections_detected", [])

    lines = [
        "=" * 60,
        "ADYAPAN SCHOOL - SALES CALL ANALYSIS",
        "=" * 60,
        f"File: {audio_file}",
        f"Generated at (UTC): {payload['generated_at']}",
        "",
        f"Overall Score: {analysis.get('overall_score', 0)}/100",
        "",
        "Dimension Ratings (0-10):",
        f"- Objection Handling: {ratings.get('objection_handling', 0)}",
        f"- Urgency Creation: {ratings.get('urgency_creation', 0)}",
        f"- Rapport Building: {ratings.get('rapport_building', 0)}",
        f"- Script Adherence: {ratings.get('script_adherence', 0)}",
        f"- Tone Professionalism: {ratings.get('tone_professionalism', 0)}",
        "",
        "What Went Well:",
    ]
    lines.extend([f"- {item}" for item in well] or ["- No specific strengths returned."])
    lines.append("")
    lines.append("What Went Wrong:")
    lines.extend([f"- {item}" for item in wrong] or ["- No specific issues returned."])
    lines.append("")
    lines.append("Lead Went Cold Moment:")
    lines.append(f"- Timestamp: {lead_cold.get('timestamp', '00:00')}")
    lines.append(f"- Reason: {lead_cold.get('reason', 'Not identified')}")
    lines.append(f"- Evidence: {lead_cold.get('evidence_quote', '')}")
    lines.append("")
    lines.append("Objections Detected:")
    if objections:
        for item in objections:
            lines.append(
                f"- Objection: {item.get('objection', '')} | Handling: {item.get('how_handled', '')} | Quality: {item.get('quality_score', 0)}/10"
            )
    else:
        lines.append("- None detected.")
    lines.append("")
    lines.append("Improvement Tips:")
    lines.extend([f"- {item}" for item in tips] or ["- No tips returned."])
    lines.append("")
    lines.append("Short Summary:")
    lines.append(str(analysis.get("short_summary", "")))
    lines.append("")
    lines.append("Timestamped Transcript:")
    lines.append(transcript.get("timestamped_transcript", ""))

    txt_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "txt": str(txt_path)}


def analysis_placeholder_for_api_error(exc: openai.APIError) -> Dict[str, Any]:
    detail = str(exc).strip() or exc.__class__.__name__
    return {
        "overall_score": 0,
        "ratings": {
            "objection_handling": 0,
            "urgency_creation": 0,
            "rapport_building": 0,
            "script_adherence": 0,
            "tone_professionalism": 0,
        },
        "what_went_well": [],
        "what_went_wrong": [f"GPT analysis could not run: {detail}"],
        "lead_cold_moment": {
            "timestamp": "00:00",
            "reason": "Not analyzed (OpenAI API error)",
            "evidence_quote": "",
        },
        "objections_detected": [],
        "improvement_tips": [
            "Fix OpenAI billing/quota or API key, then delete this report and re-run for full coaching.",
        ],
        "short_summary": "Transcript was generated locally; coaching scores require a working OpenAI API account with quota.",
    }


def process_single_file(
    client: openai.OpenAI,
    whisper_model: whisper.Whisper,
    audio_file: Path,
    output_dir: Path,
    gpt_model: str,
    transcription_language: str | None = None,
) -> Dict[str, Any]:
    transcript = get_transcript_with_timestamps(
        whisper_model,
        audio_file,
        language=transcription_language,
    )
    print("Running GPT analysis...")
    try:
        analysis = analyze_with_gpt(
            client=client,
            model_name=gpt_model,
            transcript_text=transcript["full_text"],
            timestamped_transcript=transcript["timestamped_transcript"],
        )
    except openai.APIError as exc:
        print(f"OpenAI API error (saving transcript + partial report): {exc}")
        analysis = analysis_placeholder_for_api_error(exc)
    report_paths = save_reports(output_dir, audio_file, transcript, analysis)
    print(f"Saved JSON: {report_paths['json']}")
    print(f"Saved TXT:  {report_paths['txt']}")
    return {"audio_file": str(audio_file), "analysis": analysis, "reports": report_paths}


def create_llm_client() -> openai.OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. Add it to .env (OpenAI key or any OpenAI-compatible provider key)."
        )

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url

    extra_headers: Dict[str, str] = {}
    referer = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
    if referer:
        extra_headers["HTTP-Referer"] = referer
    title = os.getenv("OPENROUTER_APP_NAME", "").strip()
    if title:
        extra_headers["X-Title"] = title
    if extra_headers:
        kwargs["default_headers"] = extra_headers

    return openai.OpenAI(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze sales calls using Whisper + GPT.")
    parser.add_argument(
        "--input",
        required=True,
        help="Audio file path or folder path.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all supported audio files in input folder.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where reports are saved. Default: reports",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model: tiny, base, small, medium, large",
    )
    parser.add_argument(
        "--gpt-model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help="Chat model id on your provider (e.g. gpt-4o-mini, or openai/gpt-4o-mini on OpenRouter). "
        "Default: env OPENAI_MODEL, else gpt-4o-mini.",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Transcription language code (e.g. hi, en, te). Use 'auto' for detection.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    client = create_llm_client()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    audio_files = collect_audio_files(input_path, args.batch)

    print(f"Loading Whisper model: {args.whisper_model}")
    whisper_model = whisper.load_model(args.whisper_model)

    print(f"Found {len(audio_files)} file(s) to process.")
    all_results = []
    for audio_file in audio_files:
        if audio_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print(f"Skipping unsupported file: {audio_file.name}")
            continue
        result = process_single_file(
            client=client,
            whisper_model=whisper_model,
            audio_file=audio_file,
            output_dir=output_dir,
            gpt_model=args.gpt_model,
            transcription_language=None if args.language == "auto" else args.language,
        )
        all_results.append(result)

    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "processed_count": len(all_results),
                "files": all_results,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"\nDone. Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
