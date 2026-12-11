"""
RakshaNeeti web app.   Run:  python -m streamlit run app.py
Uses the logic in main.py (profile extraction, retrieval, LLM ranking, RAG chat).
"""
import hashlib
import html
import os

import pandas as pd
import streamlit as st

import main as core

st.set_page_config(page_title="RakshaNeeti - Health Scheme Finder", page_icon="🛡️", layout="wide")

LANG_LABELS = {
    "English": "english", "हिन्दी (Hindi)": "hindi", "বাংলা (Bengali)": "bengali",
    "தமிழ் (Tamil)": "tamil", "ಕನ್ನಡ (Kannada)": "kannada", "मराठी (Marathi)": "marathi",
}
EXAMPLES = [
    "I am 65 years old and my family is BPL. I need cover for surgery.",
    "I am pregnant and my family income is below 2 lakh a year.",
    "My child is under 5 and needs free treatment and vaccines.",
]
NAV = ["✍️ Describe", "📋 Results", "💬 Ask AI", "📚 Browse"]
esc = html.escape

st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1100px}
.hero{background:linear-gradient(135deg,#0f766e,#4338ca);color:#fff;padding:1.6rem 1.8rem;border-radius:18px;margin-bottom:1rem}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:.3rem 0 0;opacity:.92}
.card{border:1px solid rgba(127,127,127,.28);background:rgba(127,127,127,.07);border-radius:16px;padding:1.1rem 1.3rem;margin-bottom:1rem}
.card h3{margin:.1rem 0 .4rem;font-size:1.2rem}
.rank{display:inline-block;background:#0f766e;color:#fff;border-radius:999px;padding:.1rem .65rem;font-weight:700;margin-right:.5rem}
.tag{display:inline-block;border-radius:999px;padding:.1rem .6rem;font-size:.78rem;margin:0 .3rem .3rem 0;border:1px solid rgba(127,127,127,.4)}
.High{background:#16a34a22;border-color:#16a34a;color:#16a34a}.Medium{background:#d9770622;border-color:#d97706;color:#d97706}
.Low{background:#dc262622;border-color:#dc2626;color:#dc2626}
.row{margin:.35rem 0}.lbl{font-weight:600}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def get_data():
    return core.load_scheme_data()


@st.cache_resource(show_spinner=False)
def get_index(state):
    return core.SchemeIndex(core.schemes_for_state(get_data(), state))


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def transcribe(audio_bytes, language, mime="audio/wav"):
    """Gemini transcribes if a key is set; otherwise SpeechRecognition (Google web API)."""
    err = None
    if core.client is not None and core.PROVIDER == "gemini":
        try:
            from google.genai import types
            cfg = types.GenerateContentConfig(max_output_tokens=2048, temperature=0)
            text = core.gemini_generate([
                types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                f"Transcribe this speech exactly as spoken (likely {language.title()}, English or a mix). "
                "Keep the original script. Output only the transcript. If there is no speech, output NONE."], cfg)
            if text and text.strip().upper() != "NONE":
                return text.strip()
            raise RuntimeError("No speech detected - speak closer to the mic and try again.")
        except RuntimeError:
            raise
        except Exception as e:
            err = f"Gemini transcription failed: {str(e)[:200]}"
    try:
        import io
        import speech_recognition as sr
    except ImportError:
        raise RuntimeError(err or "Voice needs a Gemini API key (sidebar), or: pip install SpeechRecognition")
    rec = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as src:
        audio = rec.record(src)
    return rec.recognize_google(audio, language=core.LANGUAGES[language][1])


# ------------------------------------------------------------------ pipeline
def run_search(story, state, language):
    index = get_index(state)
    profile = core.extract_profile(story)
    cands = index.search(core.profile_query(story, profile), top_k=8)
    ranked = core.rank_and_explain(profile, story, cands, language) if core.client else None
    by_id = cands.set_index("id")
    top = []
    for item in ranked or []:
        try:
            row = by_id.loc[int(item["id"])]
        except (KeyError, ValueError, TypeError):
            continue
        top.append({**row.to_dict(), "id": int(item["id"]),
                    **{k: item.get(k, "") for k in ("fit", "summary", "why", "missing_info", "next_steps")}})
    ai = bool(top)
    if not top:  # basic mode: keyword matches + Google Translate
        for _, row in cands.head(3).iterrows():
            top.append({**row.to_dict(), "fit": "", "missing_info": "", "next_steps": "",
                        "summary": core.translate(row["coverage"], language),
                        "why": core.translate(row["eligibility"], language)})
    others = cands[~cands["id"].isin([t["id"] for t in top])].head(5)
    return dict(profile=profile, top=top, others=others, ai=ai, state=state, language=language,
                error=core.last_error)


def chat_answer(q, res, history):
    index = get_index(res["state"])
    rec = index.df[index.df["id"].isin([t["id"] for t in res["top"]])]
    ctx = pd.concat([rec, index.search(q, 5)]).drop_duplicates("id").head(8)
    ctx = ctx[["scheme_name", "scheme_state", "eligibility", "coverage"]].to_json(orient="records", force_ascii=False)
    system = (
        f"You are RakshaNeeti. Answer in {res['language']}, simply and briefly. Use ONLY this scheme data: {ctx}\n"
        f"User profile: {res['profile']}\nName the scheme(s) you rely on. If the answer isn't in the data, say so "
        "and suggest the official portal or nearest CSC / government hospital. Never guarantee eligibility."
    )
    return core.ask_llm(system, history[-8:], max_tokens=700, cache=False)


# ------------------------------------------------------------------ sidebar
df = get_data()
if df.empty:
    st.error("Could not load scheme_merged_with_regional_1.csv - keep it next to app.py.")
    st.stop()

with st.sidebar:
    st.markdown("### 🛡️ रक्षाNeeti")
    lang_label = st.selectbox("🌐 Language", list(LANG_LABELS))
    language = LANG_LABELS[lang_label]
    states = core.available_states(df)
    state = st.selectbox("📍 Your state", states, index=states.index("Karnataka") if "Karnataka" in states else 0)
    key = secret("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") or st.text_input(
        "🔑 Gemini API key", type="password", help="Free key: aistudio.google.com/apikey")
    if key and st.session_state.get("_k") != key:
        core.configure_client("gemini", key)
        st.session_state["_k"] = key
    if core.client:
        st.success("✨ AI mode on")
    elif key:
        st.error("Key found, but the AI client could not start. Run: pip install google-genai, then restart.")
    else:
        st.info("Basic mode (add a Gemini key for AI)")
    with st.expander("🔧 Diagnostics"):
        tkey = secret("GOOGLE_TRANSLATE_API_KEY") or st.text_input(
            "Google Cloud Translation key (optional)", type="password",
            help="Without it the free Google Translate is used, then Gemini as backup.")
        if tkey:
            os.environ["GOOGLE_TRANSLATE_API_KEY"] = tkey
        if st.button("Test AI & translation"):
            ok, msg = core.test_connection()
            (st.success if ok else st.error)(msg)
            ok, msg = core.test_translation(language if language != "english" else "hindi")
            (st.success if ok else st.error)(msg)
    st.caption("Information only - not a guarantee of eligibility. Confirm at your nearest CSC or government hospital.")

st.markdown("""<div class="hero"><h1>🛡️ रक्षाNeeti</h1>
<p>Tell us your situation in your own words or voice - we find the health schemes that fit you.</p></div>""",
            unsafe_allow_html=True)

if "_goto" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("_goto")
nav = st.radio("section", NAV, horizontal=True, key="nav", label_visibility="collapsed")
res = st.session_state.get("result")

# ------------------------------------------------------------------ Describe
if nav == NAV[0]:
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown("**🎙️ Or speak**")
        audio, mime = None, "audio/wav"
        if hasattr(st, "audio_input"):
            audio = st.audio_input("Record your situation", label_visibility="collapsed")
        else:
            st.info("Upgrade Streamlit for the mic: pip install -U streamlit")
        with st.expander("Or upload an audio file"):
            up = st.file_uploader("Audio file", type=["wav", "mp3", "ogg", "flac", "aac"],
                                  label_visibility="collapsed")
        if audio is None and up is not None:
            audio, mime = up, ("audio/wav" if "wav" in (up.type or "") else up.type or "audio/mpeg")
        if audio is not None:
            data = audio.getvalue()
            h = hashlib.md5(data).hexdigest()
            if st.session_state.get("_audio") != h and st.session_state.get("_audio_failed") != h:
                with st.spinner("Converting your voice to text..."):
                    try:
                        text = transcribe(data, language, mime)
                        st.session_state["story"] = (st.session_state.get("story", "") + " " + text).strip()
                        st.session_state["_audio"] = h
                    except Exception as e:
                        st.session_state["_audio_failed"], st.session_state["_voice_err"] = h, str(e)
            if st.session_state.get("_audio_failed") == h:
                st.error(f"Could not read the recording: {st.session_state.get('_voice_err')}")
                if st.button("🔄 Try again"):
                    st.session_state.pop("_audio_failed")
                    st.rerun()
            elif st.session_state.get("_audio") == h:
                st.success("✅ Added to your description - edit it if needed.")
        st.caption("Allow microphone access in your browser (works on localhost or https). "
                   "Say your age, family income, who needs care and what treatment.")
    with left:
        st.markdown("**✍️ Describe your situation**")
        st.text_area("story", key="story", height=170, label_visibility="collapsed",
                     placeholder="e.g. I am 65, my family is BPL and I need heart surgery...")
        st.caption("Try an example:")
        for ex in EXAMPLES:
            st.button(ex, key=ex, on_click=lambda e=ex: st.session_state.update(story=e))
    if st.button("🔎 Find my schemes", type="primary"):
        story = st.session_state.get("story", "").strip()
        if not story:
            st.warning("Please type or record your situation first.")
        else:
            with st.spinner("Understanding your situation and matching schemes..."):
                st.session_state["result"] = run_search(story, state, language)
                st.session_state["chat"] = []
            st.session_state["_goto"] = NAV[1]
            st.rerun()

# ------------------------------------------------------------------ Results
elif nav == NAV[1]:
    if not res:
        st.info("No results yet - describe your situation first.")
    else:
        st.markdown(f"#### Top schemes for **{esc(res['state'])}** ({esc(res['language'].title())})")
        chips = [str(x) for x in res["profile"].get("groups") or []] + [
            f"{k}: {v}" for k, v in res["profile"].items()
            if v and not isinstance(v, list) and k in ("age", "annual_income", "occupation", "residence")]
        st.markdown("".join(f'<span class="tag">{esc(c)}</span>' for c in chips) or "")
        if not res["ai"]:
            st.warning("AI explanations unavailable: " + (res.get("error") or "no Gemini key set")
                       + " - showing keyword matches. Use Sidebar > Diagnostics to test.")
        report = []
        for n, t in enumerate(res["top"], 1):
            fit = t.get("fit") if t.get("fit") in ("High", "Medium", "Low") else ""
            rows = [("💰 Coverage", core.translate(t["coverage"], res["language"])),
                    ("📝 What you get", t.get("summary")), ("✅ Why it fits", t.get("why")),
                    ("❓ Please check", t.get("missing_info")), ("➡️ Next step", t.get("next_steps"))]
            body = "".join(f'<div class="row"><span class="lbl">{a}:</span> {esc(str(b))}</div>' for a, b in rows if b)
            st.markdown(
                f'<div class="card"><h3><span class="rank">#{n}</span>{esc(t["scheme_name"])}</h3>'
                f'<span class="tag">{"🇮🇳 National" if t["scheme_state"] == "National" else "📍 " + esc(t["scheme_state"])}</span>'
                f'{f"""<span class="tag {fit}">{fit} fit</span>""" if fit else ""}{body}</div>',
                unsafe_allow_html=True)
            report.append(f"#{n} {t['scheme_name']} ({t['scheme_state']})\n" + "\n".join(
                f"  {a}: {b}" for a, b in rows if b))
        if len(res["others"]):
            with st.expander("More possible matches"):
                st.dataframe(res["others"][["scheme_name", "scheme_state", "coverage", "eligibility"]],
                             hide_index=True)
        if core.translate_error:
            st.caption(f"⚠️ Some text could not be translated: {core.translate_error}")
        st.download_button("⬇️ Download my results", "\n\n".join(report), "rakshaneeti_results.txt")

# ------------------------------------------------------------------ Ask AI
elif nav == NAV[2]:
    if not res:
        st.info("Find your schemes first, then ask follow-up questions here.")
    elif core.client is None:
        st.info("The chat needs a Gemini API key (add it in the sidebar).")
    else:
        chat = st.session_state.setdefault("chat", [])
        st.caption("Ask about documents needed, how to apply, hospitals, coverage limits...")
        for m in chat:
            st.chat_message(m["role"]).write(m["content"])
        q = st.chat_input("Ask a question about these schemes")
        if q:
            chat.append({"role": "user", "content": q})
            st.chat_message("user").write(q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    a = chat_answer(q, res, chat) or "Sorry, I couldn't get an answer right now. Please try again."
                st.write(a)
            chat.append({"role": "assistant", "content": a})

# ------------------------------------------------------------------ Browse
else:
    c1, c2 = st.columns([2, 1])
    term = c1.text_input("Search schemes", placeholder="e.g. maternity, senior, BPL")
    only = c2.toggle(f"Only {state} + National", value=True)
    view = core.schemes_for_state(df, state) if only else df
    if term:
        mask = view[["scheme_name", "eligibility", "coverage"]].agg(" ".join, axis=1).str.contains(term, case=False)
        view = view[mask]
    st.caption(f"{len(view)} schemes")
    st.dataframe(view[["scheme_name", "scheme_state", "coverage", "eligibility"]], hide_index=True, height=480)