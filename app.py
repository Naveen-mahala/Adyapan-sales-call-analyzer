import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
import whisper
from dotenv import load_dotenv

from main import (
    SUPPORTED_EXTENSIONS,
    create_llm_client,
    process_single_file,
)


def _fmt_list(items: List[str], empty_text: str) -> str:
    if not items:
        return empty_text
    return "\n".join([f"- {item}" for item in items])


def render_report(result: Dict[str, Any]) -> None:
    analysis = result.get("analysis", {})
    ratings = analysis.get("ratings", {})
    lead_cold = analysis.get("lead_cold_moment", {})
    objections = analysis.get("objections_detected", [])

    st.subheader("Analysis Report")
    st.metric("Overall Score", f"{analysis.get('overall_score', 0)}/100")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Objection", f"{ratings.get('objection_handling', 0)}/10")
    c2.metric("Urgency", f"{ratings.get('urgency_creation', 0)}/10")
    c3.metric("Rapport", f"{ratings.get('rapport_building', 0)}/10")
    c4.metric("Script", f"{ratings.get('script_adherence', 0)}/10")
    c5.metric("Tone", f"{ratings.get('tone_professionalism', 0)}/10")

    st.markdown("### Short Summary")
    st.write(analysis.get("short_summary", ""))

    left, right = st.columns(2)
    with left:
        st.markdown("### What Went Well")
        st.markdown(_fmt_list(analysis.get("what_went_well", []), "- No specific strengths returned."))
    with right:
        st.markdown("### What Went Wrong")
        st.markdown(_fmt_list(analysis.get("what_went_wrong", []), "- No specific issues returned."))

    st.markdown("### Lead Went Cold")
    st.write(f"Timestamp: {lead_cold.get('timestamp', '00:00')}")
    st.write(f"Reason: {lead_cold.get('reason', 'Not identified')}")
    st.write(f"Evidence: {lead_cold.get('evidence_quote', '')}")

    st.markdown("### Objections Detected")
    if objections:
        for obj in objections:
            st.markdown(
                f"- **Objection:** {obj.get('objection', '')} | "
                f"**Handled:** {obj.get('how_handled', '')} | "
                f"**Quality:** {obj.get('quality_score', 0)}/10"
            )
    else:
        st.write("No objections detected.")

    st.markdown("### Improvement Tips")
    st.markdown(_fmt_list(analysis.get("improvement_tips", []), "- No tips returned."))

    report_paths = result.get("reports", {})
    if report_paths:
        st.caption(f"Saved JSON: {report_paths.get('json', '')}")
        st.caption(f"Saved TXT: {report_paths.get('txt', '')}")

    st.markdown("### Transcript")
    if report_paths.get("json"):
        # Reuse saved file so UI and downloaded report stay aligned.
        payload_path = Path(report_paths["json"])
        if payload_path.exists():
            import json

            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            transcript = payload.get("transcript", "")
            timestamped = payload.get("timestamped_transcript", "")
            st.text_area("Plain Transcript", transcript, height=180)
            st.text_area("Timestamped Transcript", timestamped, height=260)


def main_ui() -> None:
    load_dotenv()
    st.set_page_config(page_title="Adyapan Sales Call Analyzer", page_icon="🎧", layout="wide")
    st.title("Adyapan Sales Call Analyzer")
    st.caption("Upload a call recording and view the full coaching report on this page.")

    st.sidebar.header("Settings")
    whisper_model_name = st.sidebar.selectbox(
        "Whisper Model",
        ["tiny", "base", "small", "medium", "large"],
        index=2,
    )
    language_options = {
        "Auto Detect": "auto",
        "Hindi": "hi",
        "English": "en",
        "Telugu": "te",
        "Tamil": "ta",
        "Kannada": "kn",
        "Malayalam": "ml",
    }
    selected_language_label = st.sidebar.selectbox(
        "Transcription Language",
        list(language_options.keys()),
        index=1,
        help="Set call language explicitly when auto-detection is wrong.",
    )
    selected_language_code = language_options[selected_language_label]
    gpt_model_name = st.sidebar.text_input("LLM Model", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    output_dir = st.sidebar.text_input("Report Folder", value="reports")

    uploaded_file = st.file_uploader(
        "Upload call recording",
        type=[ext.replace(".", "") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=False,
    )

    if not uploaded_file:
        st.info("Upload an audio file to start analysis.")
        return

    st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1].lower()}")

    if st.button("Analyze Call", type="primary"):
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            st.error(f"Unsupported file type: {suffix}")
            return

        with st.spinner("Loading models and analyzing call..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                temp_audio = Path(tmp.name)

            try:
                whisper_model = whisper.load_model(whisper_model_name)
                client = create_llm_client()
                result = process_single_file(
                    client=client,
                    whisper_model=whisper_model,
                    audio_file=temp_audio,
                    output_dir=Path(output_dir),
                    gpt_model=gpt_model_name,
                    transcription_language=None
                    if selected_language_code == "auto"
                    else selected_language_code,
                )
                st.success("Analysis complete.")
                render_report(result)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
            finally:
                temp_audio.unlink(missing_ok=True)


if __name__ == "__main__":
    main_ui()
