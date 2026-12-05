"""Streamlit entry point for the synthetic AI Hospital deployment."""
from __future__ import annotations

from pathlib import Path
import os
import sys
from uuid import uuid4
from typing import Any

# Ensure repo root is on sys.path when invoked via `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from app.services.claim_intelligence.mvp_claims_db import IsolatedSyntheticClaimsDB
from app.services.claim_intelligence.mvp_pipeline import process_uploaded_synthetic_document
from app.services.hospital_finder.mvp_rag_voice_service import (
    new_conversation_state,
    query_hospitals_rag,
    run_conversational_voice_text_turn,
    run_voice_bot_turn,
)
from app.services.hospital_finder.mvp_synthetic_directory import load_synthetic_hospital_catalogue
from app.services.voice.audio import AudioError


def _init_session_state() -> None:
    """Initialize isolated per-session Streamlit state safely without wiping active outputs on reruns."""
    defaults: dict[str, Any] = {
        "voice_conversation_state": new_conversation_state(),
        "voice_chat_history": [],
        "last_voice_result": None,
        "voice_input_generation": 0,
        "hosp_text_query": "Find the nearest hospital in Al Khalidiyah, Abu Dhabi",
        "last_hosp_rag": None,
        "last_claim_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _queue_microphone_turn(widget_key: str) -> None:
    recording = st.session_state[widget_key]
    if recording is not None:
        st.session_state["voice_pending_mic"] = recording.getvalue()


def _queue_typed_turn() -> None:
    message = st.session_state["voice_text_input"].strip()
    if message:
        st.session_state["voice_pending_text"] = message
        st.session_state["voice_text_input"] = ""


def _render_hospital_cards(hospitals: list[dict[str, Any]], heading: str) -> None:
    if not hospitals:
        return
    st.subheader(heading)
    for h in hospitals:
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**{h.get('hospital_name')}** (`{h.get('area')}, {h.get('city')}`)")
                st.caption(
                    f"Address: {h.get('address') or 'N/A'} | Phone: {h.get('phone_number') or 'Unavailable'} | "
                    f"Rating: {h.get('rating_status', 'Unavailable in synthetic fixture')}"
                )
                specs = h.get("all_specialities") or ([h["matching_speciality"]] if h.get("matching_speciality") else [])
                st.write(f"**Specialties ({len(specs)}):** {', '.join(specs[:8])}{' ...' if len(specs) > 8 else ''}")
                cov = h.get("coverage")
                if isinstance(cov, dict):
                    st.write(
                        f"**Insurance Coverage:** {cov.get('provider')} / {cov.get('plan')} — "
                        f"`{cov.get('status')}` (network: {cov.get('network') or 'N/A'})"
                    )
                    if cov.get("conditions"):
                        st.warning("Coverage Conditions / Limitations: " + " | ".join(str(c) for c in cov["conditions"]))
                if h.get("ranking_explanation"):
                    st.caption("Ranking Explanation: " + str(h["ranking_explanation"]))
            with c2:
                dist = h.get("straight_line_distance_km")
                if dist is not None:
                    st.metric("Distance", f"{dist:.2f} km")
                    st.caption(h.get("distance_reference_label") or "Straight-line PostGIS")
                cos = h.get("cosine_similarity")
                if cos is not None:
                    st.metric("pgvector Cosine", f"{cos:.4f}")
                if h.get("emergency_available"):
                    st.success("24/7 Emergency")
                if h.get("map_url"):
                    st.markdown(f"[OpenStreetMap Link]({h['map_url']})")


def _render_claim_result_detail(result: dict[str, Any], db: IsolatedSyntheticClaimsDB, *, key_prefix: str) -> None:
    """Render full structured extraction, required assignment fields, evidence, financial checks, and human review."""
    fields = result.get("required_fields") or {}
    st.subheader("Claim summary")
    st.caption("Live model extraction" if result.get("is_live_gpu_inference") else "OCR and document inspection")
    if result.get("live_llm_error"):
        st.error(f"Live extraction failed. {result['live_llm_error']}")
    status = result.get("review_status", "review_required")
    decision = result.get("human_approval_status")
    display_status = decision if decision in {"human_approved", "human_rejected"} else status
    st.write(f"**Review status** · {display_status.replace('_', ' ').title()}")
    labels = {"document_type": "Document type", "claim_type": "Claim type", "diagnosis": "Diagnosis",
              "procedure": "Procedure", "claim_amount": "Claim amount", "admission_date": "Admission date"}
    entries = []
    for key, label in labels.items():
        value = fields.get(key)
        if key == "claim_amount" and value is not None:
            value = f"{fields.get('claim_amount_currency') or ''} {value}".strip()
        entries.append({"Field": label, "Value": str(value) if value is not None else "Unavailable"})
    st.dataframe(entries, hide_index=True, width="stretch")
    if result.get("human_review_required") or status in {"rejected", "review_required"}:
        st.warning("This result needs review. Compare the extracted fields with the original document.")

    rec_id = result.get("record_id") or result.get("persisted_record_id")
    if rec_id:
        st.markdown("#### Human review")
        with st.form(key=f"review_form_{key_prefix}_{rec_id}"):
            rev_id = st.text_input("Reviewer ID", value="", key=f"rev_id_{key_prefix}_{rec_id}")
            rev_notes = st.text_input(
                "Resolution Notes",
                value="",
                key=f"rev_notes_{key_prefix}_{rec_id}",
            )
            col_a, col_b = st.columns(2)
            approve_btn = col_a.form_submit_button("Record Human Approval", type="primary")
            reject_btn = col_b.form_submit_button("Record Human Rejection")
            if approve_btn or reject_btn:
                decision = "human_approved" if approve_btn else "human_rejected"
                try:
                    updated = db.record_human_review(rec_id, reviewer_id=rev_id, decision=decision, resolution_notes=rev_notes)
                    result["human_approval_status"] = updated["human_approval_status"]
                    st.success(
                        f"Review saved: {decision.removeprefix('human_').title()}."
                    )
                except Exception as exc:
                    st.error(f"Cannot record `{decision}`: {exc}")


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="HospFinder AI", page_icon="🏥", layout="wide")
    _init_session_state()
    st.title("HospFinder AI")
    st.caption("Hospital Finder & Medical Claims Intelligence")
    st.info("All hospitals and claims in this demo are fictional. Upload synthetic documents only. "
            "Claim results are provisional and require human review.")
    tab_a, tab_b, tab_c = st.tabs(["AI Voice Bot", "Hospital Text Search", "Medical Claims Intelligence"])

    with tab_a:
        st.header("AI Voice Bot")
        st.caption("Find hospitals by recording your voice, uploading an audio file, or typing a message.")

        cs_col1, cs_col2 = st.columns([4, 1])
        context_display = cs_col1.empty()
        with cs_col2:
            if st.button("Start New Conversation", key="voice_reset_btn", width="stretch"):
                st.session_state["voice_conversation_state"] = new_conversation_state()
                st.session_state["voice_chat_history"] = []
                st.session_state["last_voice_result"] = None
                st.session_state["voice_input_generation"] += 1
                for key in ("voice_pending_mic", "voice_pending_text", "voice_text_input"):
                    st.session_state.pop(key, None)
                st.rerun()

        generation = st.session_state["voice_input_generation"]
        mic_key = f"voice_mic_input_{generation}"
        col_mic, col_up = st.columns(2)
        with col_mic:
            st.audio_input(
                "Record an English voice query",
                key=mic_key,
                on_change=_queue_microphone_turn,
                args=(mic_key,),
            )
            st.caption("Stop recording to send your message.")
        with col_up:
            uploaded_audio = st.file_uploader(
                "Upload English audio (WAV, MP3, OGG, FLAC, M4A)",
                type=["wav", "mp3", "ogg", "flac", "m4a"],
                key=f"voice_file_upload_{generation}",
            )
            send_upload = st.button("Send Uploaded Audio", disabled=uploaded_audio is None, key="voice_run_upload_btn")

        with st.expander("Optional User Coordinates (Leave blank to measure from area reference point when an area is named)"):
            use_voice_coords = st.checkbox("Supply explicit user GPS coordinates", value=False, key="voice_use_coords")
            c_lat, c_lon = st.columns(2)
            v_lat = c_lat.number_input("Latitude", value=24.4686, format="%.5f", key="voice_lat")
            v_lon = c_lon.number_input("Longitude", value=54.3516, format="%.5f", key="voice_lon")

        gen_tts = st.checkbox("Read the response aloud", value=True, key="voice_gen_tts")

        st.markdown("**Or continue the conversation by typing**")
        vt_col1, vt_col2 = st.columns([4, 1])
        vt_col1.text_input(
            "Conversational Message",
            placeholder="e.g. Find a hospital in Al Khalidiyah, Abu Dhabi",
            key="voice_text_input",
            label_visibility="collapsed",
        )
        vt_col2.button("Send Message", key="voice_run_text_btn", width="stretch", on_click=_queue_typed_turn)

        mic_bytes = st.session_state.pop("voice_pending_mic", None)
        typed_text = st.session_state.pop("voice_pending_text", None)
        input_source = None
        if mic_bytes is not None:
            input_source = "microphone"
        elif send_upload and uploaded_audio is not None:
            input_source = "uploaded_audio"
        elif typed_text is not None:
            input_source = "typed_text"

        completed_turn = False
        if input_source:
            st.session_state["last_voice_result"] = None
            turn_options = {
                "conversation_state": st.session_state["voice_conversation_state"],
                "latitude": float(v_lat) if use_voice_coords else None,
                "longitude": float(v_lon) if use_voice_coords else None,
                "generate_tts": gen_tts,
            }
            with st.spinner("Processing your message and preparing the response..."):
                try:
                    if input_source == "typed_text":
                        result = run_conversational_voice_text_turn(typed_text, **turn_options)
                    elif input_source == "microphone":
                        result = run_voice_bot_turn(mic_bytes, filename="mic_recording.wav", **turn_options)
                    else:
                        result = run_voice_bot_turn(uploaded_audio.getvalue(), filename=uploaded_audio.name, **turn_options)

                    result["input_source"] = input_source
                    st.session_state["voice_conversation_state"] = result["conversation_state"]
                    st.session_state["last_voice_result"] = result
                    st.session_state["voice_chat_history"].append(
                        {
                            "input_source": input_source,
                            "user": (result.get("stt") or {}).get("original_text") or result.get("input_text") or "(unintelligible audio)",
                            "assistant": result.get("grounded_response_text") or "",
                            "intent": result.get("intent"),
                            "status": result.get("status"),
                        }
                    )
                    completed_turn = True
                except AudioError as exc:
                    st.error(f"Audio processing error: {exc}")
                except Exception as exc:
                    st.error(f"Conversation pipeline error: {type(exc).__name__}: {exc}")

        conv_state = st.session_state["voice_conversation_state"]
        active_filters = [
            f"`{key}={conv_state[key]}`"
            for key in ("city", "area", "speciality", "insurance_provider", "insurance_plan")
            if conv_state.get(key)
        ]
        if active_filters:
            context_display.info("**Active Conversation Context:** " + ", ".join(active_filters))
        else:
            context_display.caption("")

        v_res = st.session_state.get("last_voice_result")
        if v_res:
            stt = v_res.get("stt")
            if stt:
                st.subheader("Transcript")
                st.info(f"**Transcribed Text:** {stt.get('original_text') or '(empty / unintelligible)'}")
                st.download_button(
                    label="Download transcript",
                    data=(stt.get("transcript_utf8_content") or "").encode("utf-8"),
                    file_name="transcript.txt",
                    mime="text/plain; charset=utf-8",
                    key="voice_download_tx_btn",
                )

            st.subheader("Assistant")
            if v_res.get("status") == "emergency":
                st.error(v_res.get("grounded_response_text") or "")
            else:
                st.success(v_res.get("grounded_response_text") or "")

            if v_res.get("tts_audio_wav_bytes"):
                st.audio(
                    v_res["tts_audio_wav_bytes"],
                    format="audio/wav",
                    autoplay=completed_turn and input_source in ("microphone", "uploaded_audio"),
                )

            elif v_res.get("tts_error"):
                st.error(f"Offline TTS Synthesis Error: {v_res['tts_error']}")
            elif not gen_tts:
                st.caption("Spoken audio synthesis is unchecked; text response displayed above.")

            rag = v_res.get("rag")
            if rag:
                st.subheader("Suggested hospitals")
                for w in rag.get("warnings") or []:
                    st.warning(w)
                _render_hospital_cards(rag.get("results") or [], "Retrieved Matching Hospitals (Exact Criteria)")
                _render_hospital_cards(rag.get("conditional_results") or [], "Conditionally Eligible Hospitals (Verification Required)")
                _render_hospital_cards(rag.get("nearby_city_alternatives") or [], "Nearby Same-City Alternatives (No Exact Hospital Inside Requested Area)")
                with st.expander("Retrieval details"):
                    st.json(rag.get("retrieval_trace"))

        if st.session_state["voice_chat_history"]:
            with st.expander(f"Session Conversation History ({len(st.session_state['voice_chat_history'])} turn(s))", expanded=False):
                for idx, turn in enumerate(st.session_state["voice_chat_history"], 1):
                    st.markdown(f"**Turn {idx} — User:** {turn['user']}")
                    st.markdown(f"**Turn {idx} — Assistant (`{turn['intent']}`):** {turn['assistant']}")
                    st.divider()

    # =========================================================================
    # SECTION B — HOSPITAL TEXT SEARCH (REAL PG / PGVECTOR / POSTGIS)
    # =========================================================================
    with tab_b:
        st.header("Hospital Text Search")
        st.caption("Find the nearest hospitals using filters for city, area, specialty, insurer, and insurance plan.")
        try:
            cat = load_synthetic_hospital_catalogue()
            query_text = st.text_input(
                "Describe what you’re looking for",
                value=st.session_state.get("hosp_text_query", "Find the nearest hospital in Al Khalidiyah, Abu Dhabi"),
                key="hosp_query_box",
            )
            f1, f2, f3, f4, f5 = st.columns(5)
            sel_city = f1.selectbox("City Filter", ["(Auto from query)"] + cat["cities"], key="hosp_sel_city")
            sel_area = f2.text_input("Area Filter (optional)", value="", key="hosp_sel_area")
            sel_spec = f3.selectbox("Specialty Filter", ["(Auto from query)"] + cat["specialities"], key="hosp_sel_spec")
            sel_ins = f4.selectbox("Insurance Provider", ["(Auto from query)"] + cat["insurance_providers"], key="hosp_sel_ins")
            sel_plan = f5.selectbox("Insurance Plan", ["(Auto from query)"] + cat["insurance_plans"], key="hosp_sel_plan")

            with st.expander("Optional User GPS Coordinates"):
                use_txt_coords = st.checkbox("Supply explicit user GPS coordinates", value=False, key="txt_use_coords")
                tc1, tc2 = st.columns(2)
                t_lat = tc1.number_input("User Latitude", value=24.4686, format="%.5f", key="txt_lat")
                t_lon = tc2.number_input("User Longitude", value=54.3516, format="%.5f", key="txt_lon")

            if st.button("Find hospitals", type="primary", key="hosp_search_btn"):
                with st.spinner("Searching hospitals…"):
                    rag_out = query_hospitals_rag(
                        query=query_text,
                        city=None if sel_city.startswith("(Auto") else sel_city,
                        area=sel_area.strip() or None,
                        speciality=None if sel_spec.startswith("(Auto") else sel_spec,
                        insurance_provider=None if sel_ins.startswith("(Auto") else sel_ins,
                        insurance_plan=None if sel_plan.startswith("(Auto") else sel_plan,
                        latitude=float(t_lat) if use_txt_coords else None,
                        longitude=float(t_lon) if use_txt_coords else None,
                        top_k=8,
                    )
                    st.session_state["last_hosp_rag"] = rag_out

            rag_out = st.session_state.get("last_hosp_rag")
            if rag_out:
                if rag_out.get("status") == "database_unavailable":
                    st.error(rag_out.get("error") or "PostgreSQL database unavailable.")
                else:
                    if rag_out.get("status") == "emergency":
                        st.error(rag_out.get("grounded_response_text"))
                    else:
                        st.info(rag_out.get("grounded_response_text"))
                    for w in rag_out.get("warnings") or []:
                        st.warning(w)
                    if rag_out.get("clarifications"):
                        st.warning(
                            "Clarifications requested: "
                            + "; ".join(c.get("question") or c.get("message") or "" for c in rag_out["clarifications"])
                        )
                    _render_hospital_cards(rag_out.get("results") or [], f"Confirmed Matching Hospitals ({len(rag_out.get('results') or [])})")
                    _render_hospital_cards(rag_out.get("conditional_results") or [], f"Conditional Coverage Hospitals ({len(rag_out.get('conditional_results') or [])})")
                    _render_hospital_cards(rag_out.get("nearby_city_alternatives") or [], f"Nearby Same-City Alternatives ({len(rag_out.get('nearby_city_alternatives') or [])})")
                    with st.expander("Retrieval details"):
                        st.json(rag_out.get("retrieval_trace"))
        except Exception as exc:
            st.error(f"Hospital Text Search error: {type(exc).__name__}: {exc}")

    # =========================================================================
    # SECTION C — MEDICAL CLAIMS INTELLIGENCE
    # =========================================================================
    with tab_c:
        st.header("Medical Claims Intelligence")
        st.caption(
            "Upload a PDF, PNG, or JPEG. The app reads the document, classifies it, and shows fields such as "
            "claim type, diagnosis, procedure, claim amount, and admission date when supported by the evidence."
        )
        upload = st.file_uploader("Synthetic claim document", type=["pdf", "png", "jpg", "jpeg"],
                                  key="claims_file_uploader")
        attested = st.checkbox("This document is synthetic and contains no real patient data.",
                              key="claims_synth_attest")
        gpu_enabled = os.getenv("AI_HOSPITAL_CLAIMS_MODE", "ocr") == "cuda"
        live = st.checkbox("Use live model extraction", value=gpu_enabled, disabled=not gpu_enabled,
                           key="claims_run_live_gpu",
                           help="Live extraction requires a configured NVIDIA GPU and the frozen models.")
        if not gpu_enabled:
            st.caption("This instance uses OCR and document inspection.")
        if st.button("Process document", type="primary", disabled=upload is None or not attested,
                     key="claims_process_upload_btn"):
            st.session_state.pop("last_claim_result", None)
            try:
                with st.spinner("Reading the document and checking the evidence…"):
                    extension = Path(upload.name).suffix.lower()
                    mime_type = {".pdf": "application/pdf", ".png": "image/png",
                                 ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}[extension]
                    result = process_uploaded_synthetic_document(
                        filename=upload.name, mime_type=mime_type, content_bytes=upload.getvalue(),
                        synthetic_attested=attested, run_live_step250_llm=live and gpu_enabled)
                    result["persisted_record_id"] = _claims_db().upsert_pipeline_result(result)["record_id"]
                    st.session_state["last_claim_result"] = result
            except Exception as exc:
                st.error(f"Document processing failed. {exc}")
        if result := st.session_state.get("last_claim_result"):
            _render_claim_result_detail(result, _claims_db(), key_prefix="active")


def _claims_db() -> IsolatedSyntheticClaimsDB:
    if "claim_session_id" not in st.session_state:
        st.session_state["claim_session_id"] = uuid4().hex
    directory = Path(os.getenv("AI_HOSPITAL_STATE_DIR", str(REPO_ROOT / "runtime"))) / "claims"
    return IsolatedSyntheticClaimsDB(directory / f"{st.session_state['claim_session_id']}.sqlite3")


if __name__ == "__main__":
    main()
