"""
RakshaNeeti - AI-powered government health-scheme recommender

Pipeline
  1. Voice / typed input (any supported language)
  2. LLM extracts a structured user profile  (smart eligibility extraction)
  3. TF-IDF retrieval shortlists schemes for the user's state + national schemes
  4. LLM ranks the TOP 3 and explains each in plain language, in the user's language
  5. Follow-up Q&A chat - RAG: every question re-retrieves schemes from the dataset

Setup
  pip install -r requirements.txt
  export GEMINI_API_KEY="your-key"        (free key: https://aistudio.google.com/apikey)
  Windows:  set GEMINI_API_KEY=your-key

Optional env vars
  LLM_PROVIDER     gemini (default) | anthropic
  GEMINI_MODEL     default gemini-2.5-flash  (check ai.google.dev/gemini-api/docs/models
                   for the current free-tier model names - they change often)
  ANTHROPIC_MODEL  default claude-sonnet-5-5   (+ ANTHROPIC_API_KEY)
  SCHEME_CSV       path to the dataset (default scheme_merged_with_regional_1.csv)

With no API key the app still works: keyword profile extraction, TF-IDF matching
and Google Translate.
"""

import difflib
import hashlib
import json
import os
import re
import tempfile
import time

import pandas as pd
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

def _load_env():
    """Read KEY=value lines from a .env file next to this script (so the key is set once, permanently)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_env()

CSV_PATH = os.getenv("SCHEME_CSV", "scheme_merged_with_regional_1.csv")
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
CACHE_FILE = ".llm_cache.json"

# language name -> (translator code, speech-recognition locale)
LANGUAGES = {
    "english": ("en", "en-IN"),
    "hindi": ("hi", "hi-IN"),
    "bengali": ("bn", "bn-IN"),
    "tamil": ("ta", "ta-IN"),
    "kannada": ("kn", "kn-IN"),
    "marathi": ("mr", "mr-IN"),
}

# Controlled vocabulary that matches the dataset's Eligibility column.
GROUPS = [
    "BPL", "low-income", "senior citizen", "pregnant woman", "child under 5",
    "disabled", "student", "tribal", "farmer", "unorganized sector worker",
    "urban poor", "rural", "woman", "government employee", "all residents",
]


# ============================================================ LLM layer
def _init_client():
    try:
        if PROVIDER == "gemini":
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                return None
            from google import genai
            return genai.Client(api_key=key)
        if PROVIDER == "anthropic":
            if not os.getenv("ANTHROPIC_API_KEY"):
                return None
            import anthropic
            return anthropic.Anthropic()
        print(f"⚠️ Unknown LLM_PROVIDER '{PROVIDER}'.")
    except ImportError as e:
        print(f"⚠️ LLM package missing ({e}). Run: pip install -r requirements.txt")
    return None


client = _init_client()


def configure_client(provider=None, api_key=None):
    """Lets the web app set the provider / API key at runtime."""
    global client, PROVIDER
    if provider:
        PROVIDER = provider.lower()
    if api_key:
        os.environ["GEMINI_API_KEY" if PROVIDER == "gemini" else "ANTHROPIC_API_KEY"] = api_key
    client = _init_client()
    return client

_cache = {}
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, encoding="utf-8") as f:
            _cache = json.load(f)
    except (OSError, json.JSONDecodeError):
        _cache = {}


def _save_cache():
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_cache, f, ensure_ascii=False)
    except OSError:
        pass


# ---- Gemini with automatic model fallback (model names get retired often)
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash",
                   "gemini-3.1-flash-lite", "gemini-3-flash"]
_SKIP_MODEL = ("404", "NOT_FOUND", "no longer available", "is not supported", "deprecated",
               "429", "RESOURCE_EXHAUSTED")
_active_model = None
last_error = ""


def _discover_models():
    """Ask the API which Flash models this key can actually call."""
    found = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            acts = getattr(m, "supported_actions", None) or []
            bad = ("image", "tts", "live", "audio", "embedding", "exp", "omni", "robot")
            if "flash" in name and "generateContent" in acts and not any(b in name for b in bad):
                found.append(name)
    except Exception:
        pass
    return sorted(found, key=lambda n: ("preview" in n, "lite" in n, n))


def gemini_generate(contents, cfg):
    global _active_model
    order = list(dict.fromkeys(([_active_model] if _active_model else []) + [GEMINI_MODEL] + FALLBACK_MODELS))
    queue, tried, discovered, last = list(order), set(order), False, None
    while queue:
        m = queue.pop(0)
        try:
            text = client.models.generate_content(model=m, contents=contents, config=cfg).text
            _active_model = m
            return text
        except Exception as e:
            last = e
            if not any(t in str(e) for t in _SKIP_MODEL):
                raise  # bad key, bad request, network: another model won't help
            if not queue and not discovered:
                discovered = True
                queue = [x for x in _discover_models() if x not in tried]
                tried.update(queue)
    raise last


def _call_provider(system, messages, max_tokens, json_mode):
    if PROVIDER == "gemini":
        from google.genai import types
        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
        ]
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            # Gemini "thinking" tokens count toward this limit, so leave headroom.
            max_output_tokens=max(max_tokens * 3, 1024),
            temperature=0.2,
            response_mime_type="application/json" if json_mode else None,
        )
        return gemini_generate(contents, cfg)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL, max_tokens=max_tokens, system=system, messages=messages
    )
    return resp.content[0].text


def ask_llm(system, messages, max_tokens=1500, json_mode=False, cache=True):
    """One LLM call with caching and retry/backoff (free tiers return 429s)."""
    if client is None:
        return None
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    key = hashlib.sha256(
        json.dumps([PROVIDER, system, messages], ensure_ascii=False).encode()
    ).hexdigest()
    if cache and key in _cache:
        return _cache[key]

    global last_error
    for attempt in range(4):
        try:
            text = _call_provider(system, messages, max_tokens, json_mode)
            if not text:
                last_error = "The model returned an empty reply."
                return None
            last_error = ""
            if cache:
                _cache[key] = text
                _save_cache()
            return text
        except Exception as e:
            msg = str(e)
            retryable = any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "503", "overloaded"))
            if retryable and attempt < 3:
                wait = 5 * 2 ** attempt
                print(f"⏳ Rate limited, retrying in {wait}s...")
                time.sleep(wait)
                continue
            last_error = msg[:300]
            print(f"⚠️ LLM error: {last_error}")
            return None


def parse_json(text):
    """Pull the first JSON object/array out of an LLM reply."""
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    text = re.sub(r"```json|```", "", text).strip()
    match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    try:
        return json.loads(match.group(1)) if match else None
    except json.JSONDecodeError:
        return None


_tr_cache = {}
translate_backend = ""
translate_error = ""


def _tr_cloud(text, code):
    """Official Google Cloud Translation API (set GOOGLE_TRANSLATE_API_KEY)."""
    key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
    if not key:
        return None
    import urllib.parse
    import urllib.request
    data = urllib.parse.urlencode({"q": text, "target": code, "format": "text", "key": key}).encode()
    req = urllib.request.Request("https://translation.googleapis.com/language/translate/v2", data=data)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())["data"]["translations"][0]["translatedText"]


def translate(text, language, source="auto"):
    """Google Cloud API (if key) -> free Google Translate -> LLM. Returns original text if all fail."""
    global translate_backend, translate_error
    if not isinstance(text, str) or not text.strip():
        return text
    code = LANGUAGES.get(language, (language, ""))[0]
    if code == "en" and text.isascii():
        return text
    if (text, code) in _tr_cache:
        return _tr_cache[(text, code)]
    steps = (
        ("Google Cloud Translation", lambda: _tr_cloud(text, code)),
        ("Google Translate", lambda: GoogleTranslator(source="auto", target=code).translate(text)),
        ("AI translation", lambda: (ask_llm(
            f"Translate the user's text into {language}. Output only the translation.", text, max_tokens=800) or "").strip()),
    )
    errors = []
    for name, fn in steps:
        try:
            out = fn()
            if out and out.strip():
                _tr_cache[(text, code)] = out
                translate_backend, translate_error = name, ""
                return out
        except Exception as e:
            errors.append(f"{name}: {str(e)[:100]}")
    translate_error = "; ".join(errors) or "no translator available"
    return text


def test_connection():
    if client is None:
        return False, "No API key set for the AI model."
    out = ask_llm("Reply with the single word OK.", "ping", max_tokens=30, cache=False)
    if out:
        return True, f"AI connected (model: {_active_model or ANTHROPIC_MODEL})"
    return False, f"AI call failed: {last_error or 'unknown error'}"


def test_translation(language="hindi"):
    out = translate("Free treatment up to 5 lakh rupees per family.", language)
    ok = out != "Free treatment up to 5 lakh rupees per family."
    return ok, (f"Translation works via {translate_backend}: {out}" if ok
                else f"Translation failed: {translate_error}")


def to_english(text):
    """TF-IDF index is English, so translate non-English queries first."""
    if text and re.search(r"[^\x00-\x7F]", text):
        return translate(text, "english")
    return text


# ============================================================ Voice input
def get_voice_input(language="english", duration=7, fs=16000):
    # Imported lazily so typed input works on machines without audio libraries.
    try:
        import sounddevice as sd
        import speech_recognition as sr
        import wavio
    except ImportError:
        print("⚠️ Voice libraries not installed - using typed input.")
        return input("Type your situation: ").strip()

    print(f"🎙️ Speak your situation now (recording {duration}s)...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    print("Recording complete.")

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    wavio.write(tmp.name, recording, fs, sampwidth=2)

    locale = LANGUAGES.get(language, ("en", "en-IN"))[1]
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(tmp.name) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio, language=locale)
        print(f"✅ Recognized: {text}")
    except (sr.UnknownValueError, sr.RequestError) as e:
        print(f"⚠️ Voice recognition failed ({e}).")
        text = input("Type your situation instead: ").strip()
    finally:
        os.remove(tmp.name)
    return text


# ============================================================ Data
def fix_mojibake(s):
    """The CSV has '₹' stored as 'â\\x82¹' (UTF-8 decoded as Latin-1). Repair it."""
    if not isinstance(s, str) or not re.search(r"[âÃ]", s):
        return s
    for enc in ("cp1252", "latin-1"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def split_regional_name(raw):
    """'Arogya Karnataka (ಮುಖ್ಯಮಂತ್ರಿ ...)' -> ('Arogya Karnataka', 'ಮುಖ್ಯಮಂತ್ರಿ ...')."""
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", raw)
    if m and re.search(r"[^\x00-\x7F]", m.group(2)):
        return m.group(1).strip(), m.group(2).strip()
    return raw.strip(), ""


def load_scheme_data(csv_path=CSV_PATH):
    """
    Columns in the file: Scheme Name, State/National, Coverage, Eligibility,
                         State, Eligibility (Regional)

    The last two are NOT used: 'State' holds one of only 5 states regardless of
    which state the scheme belongs to, and 'Eligibility (Regional)' has just 5
    distinct sentences that don't match the row. 'State/National' is the real
    scope, and explanations are translated by the LLM instead.
    """
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    except Exception as e:
        print(f"Error loading file: {e}")
        return pd.DataFrame()

    df.columns = [c.strip() for c in df.columns]
    needed = {"Scheme Name", "State/National", "Coverage", "Eligibility"}
    if not needed.issubset(df.columns):
        print(f"❌ CSV is missing columns: {needed - set(df.columns)}")
        return pd.DataFrame()

    out = pd.DataFrame({
        "raw_name": df["Scheme Name"].map(fix_mojibake),
        "scheme_state": df["State/National"].astype(str).str.strip(),
        "coverage": df["Coverage"].map(fix_mojibake),
        "eligibility": df["Eligibility"].map(fix_mojibake),
    })
    names = out["raw_name"].map(split_regional_name)
    out["scheme_name"] = names.str[0]
    out["regional_name"] = names.str[1]
    out = out.drop_duplicates(["scheme_name", "scheme_state", "coverage", "eligibility"])
    out = out.reset_index(drop=True)
    out["id"] = out.index
    return out


def available_states(df):
    return sorted(s for s in df["scheme_state"].unique() if s.lower() != "national")


def match_state(df, user_state):
    """Case-insensitive match with typo tolerance and '&' / 'and' handling."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower().replace("&", "and")).strip()
    states = {norm(s): s for s in available_states(df)}
    key = norm(user_state)
    if key in states:
        return states[key]
    close = difflib.get_close_matches(key, states.keys(), n=1, cutoff=0.7)
    return states[close[0]] if close else None


def schemes_for_state(df, state):
    """State-specific schemes plus national ones (which apply everywhere)."""
    return df[df["scheme_state"].isin([state, "National"])].reset_index(drop=True)


# ============================================================ Retrieval (RAG)
class SchemeIndex:
    def __init__(self, df_state):
        self.df = df_state.reset_index(drop=True)
        docs = (
            self.df["scheme_name"] + " " + self.df["eligibility"] + " "
            + self.df["coverage"] + " " + self.df["scheme_state"]
        )
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(docs)

    def search(self, query, top_k=8):
        query = to_english(query or "").strip()
        if not query:
            return self.df.head(top_k).assign(score=0.0)
        scores = cosine_similarity(self.vec.transform([query]), self.matrix).ravel()
        top = scores.argsort()[::-1][:top_k]
        return self.df.iloc[top].assign(score=scores[top])


# ============================================================ AI step 1: profile extraction
def extract_profile_basic(text):
    """Keyword fallback when no LLM is available (word-boundary matches only)."""
    t = " " + to_english(text).lower() + " "
    rules = {
        "BPL": r"\bbpl\b|below poverty|poor|ration card",
        "senior citizen": r"senior|elderly|old age|pension|\b(6\d|7\d|8\d)\b years",
        "pregnant woman": r"pregnan|maternity|expecting",
        "child under 5": r"newborn|infant|baby|toddler|child",
        "disabled": r"disab|handicap|divyang|blind|deaf",
        "student": r"student|school|college",
        "tribal": r"tribal|adivasi|\bst\b",
        "farmer": r"farmer|agricultur|kisan",
        "unorganized sector worker": r"labou?r|daily wage|unorganised|unorganized|worker",
        "woman": r"\bwoman\b|\bwomen\b|widow",
    }
    groups = [g for g, pat in rules.items() if re.search(pat, t)]
    return {"groups": groups, "needs": []}


def extract_profile(user_text):
    """Turn free-form speech/text (any language) into structured attributes."""
    system = (
        "You extract a user profile for matching Indian government HEALTH schemes. "
        "The input may be in any language. Reply ONLY with JSON using keys: "
        "age, gender, occupation, annual_income (number in rupees), "
        "category (SC/ST/OBC/General/EWS), disability, marital_status, residence (rural/urban), "
        "groups (list chosen ONLY from: " + ", ".join(GROUPS) + "), "
        "needs (list of short English keywords such as 'surgery','maternity','insurance','free medicines'). "
        "Write all values in English. Use null for anything not mentioned. Do not guess."
    )
    profile = parse_json(ask_llm(system, user_text, max_tokens=500, json_mode=True))
    return profile if isinstance(profile, dict) else extract_profile_basic(user_text)


def profile_query(user_text, profile):
    parts = [to_english(user_text)]
    for k, v in profile.items():
        if isinstance(v, list):
            parts.extend(str(x) for x in v)
        elif v and k in ("occupation", "category", "residence", "disability", "gender"):
            parts.append(str(v))
    # Income hints help match "Below ₹2 lakh annual income" style rows.
    if isinstance(profile.get("annual_income"), (int, float)) and profile["annual_income"] <= 300000:
        parts.append("low-income BPL income lakh")
    return " ".join(parts)


# ============================================================ AI step 2: rank top 3 + explain
def rank_and_explain(profile, user_text, candidates, language):
    schemes = [
        {
            "id": int(r["id"]),
            "name": r["scheme_name"],
            "applies_to": r["scheme_state"],
            "eligibility": r["eligibility"],
            "coverage": r["coverage"],
        }
        for _, r in candidates.iterrows()
    ]
    system = (
        "You are RakshaNeeti, a careful assistant helping Indian citizens find government health schemes. "
        f"Write every explanation field in {language}, in very simple words a first-time reader can follow. "
        "Use ONLY the scheme data provided; never invent benefits or eligibility rules. "
        "Reply ONLY with a JSON array of AT MOST 3 schemes, best first, each: "
        '{"id": int, "fit": "High|Medium|Low", '
        '"summary": "what this scheme gives, in 1 simple sentence", '
        '"why": "1-2 simple sentences on why it suits this person", '
        '"missing_info": "what the user should verify, or empty string", '
        '"next_steps": "one short practical step"}. '
        "Omit schemes the user clearly does not qualify for. Never guarantee eligibility."
    )
    payload = json.dumps(
        {"user_said": user_text, "profile": profile, "schemes": schemes}, ensure_ascii=False
    )
    ranked = parse_json(ask_llm(system, payload, max_tokens=1500, json_mode=True))
    return ranked[:3] if isinstance(ranked, list) else None


# ============================================================ Recommendation
def recommend_schemes(user_text, state, language, df):
    state_df = schemes_for_state(df, state)
    index = SchemeIndex(state_df)

    print("\n🧠 Understanding your situation...")
    profile = extract_profile(user_text)
    shown = {k: v for k, v in profile.items() if v}
    if shown:
        print("👤 Profile:", shown)

    candidates = index.search(profile_query(user_text, profile), top_k=8)
    ranked = rank_and_explain(profile, user_text, candidates, language) if client else None

    print(f"\n🔍 Top schemes for {state}:")
    by_id = candidates.set_index("id")
    shown_ids = []
    if ranked:
        for n, item in enumerate(ranked, 1):
            try:
                row = by_id.loc[int(item["id"])]
            except (KeyError, ValueError, TypeError):
                continue
            shown_ids.append(int(item["id"]))
            print(f"\n#{n} 📌 {row['scheme_name']}  [{item.get('fit', '?')} fit]  ({row['scheme_state']})")
            print(f"   💰 {translate(row['coverage'], language)}")
            if item.get("summary"):
                print(f"   📝 {item['summary']}")
            print(f"   ✅ {item.get('why', '')}")
            if item.get("missing_info"):
                print(f"   ❓ Check: {item['missing_info']}")
            if item.get("next_steps"):
                print(f"   ➡️  Next: {item['next_steps']}")
    else:
        print("(AI explanations unavailable - showing best keyword matches)")
        for n, (_, row) in enumerate(candidates.head(3).iterrows(), 1):
            shown_ids.append(int(row["id"]))
            print(f"\n#{n} 📌 {row['scheme_name']}  ({row['scheme_state']})")
            print(f"   💰 {translate(row['coverage'], language)}")
            print(f"   🌐 {translate(row['eligibility'], language)}")

    return profile, index, shown_ids


# ============================================================ Follow-up chat (RAG)
def follow_up_chat(profile, index, recommended_ids, language):
    if client is None:
        return
    history = []
    print("\n💬 Ask follow-up questions (type 'exit' to quit).")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break

        # Re-retrieve for each question so answers are grounded in the dataset,
        # while always keeping the schemes we already recommended in context.
        hits = index.search(q, top_k=5)
        recommended = index.df[index.df["id"].isin(recommended_ids)]
        context_df = pd.concat([recommended, hits]).drop_duplicates("id").head(8)
        context = context_df[
            ["scheme_name", "scheme_state", "eligibility", "coverage"]
        ].to_json(orient="records", force_ascii=False)

        system = (
            f"You are RakshaNeeti. Answer in {language}, simply and briefly. "
            f"Use ONLY this scheme data: {context}\n"
            f"User profile: {json.dumps(profile, ensure_ascii=False)}\n"
            "Name the scheme(s) you rely on. If the answer isn't in the data, say so and suggest "
            "the official portal or the nearest CSC / government hospital. Never guarantee eligibility."
        )
        history.append({"role": "user", "content": q})
        answer = ask_llm(system, history[-8:], max_tokens=700, cache=False)
        if answer is None:
            history.pop()
            break
        history.append({"role": "assistant", "content": answer})
        print(f"🤖 {answer}\n")


# ============================================================ Main
def main():
    print("🗂️ Loading scheme data...")
    df = load_scheme_data()
    if df.empty:
        return
    print(f"   {len(df)} schemes loaded across {len(available_states(df))} states + National.")
    if client is None:
        print(f"ℹ️ No API key for '{PROVIDER}' - running in basic mode (no AI explanations or chat).")

    state = None
    while state is None:
        raw = input("Enter your state (e.g., Karnataka, Maharashtra): ").strip()
        state = match_state(df, raw)
        if state is None:
            print("❌ State not found. Options:", ", ".join(available_states(df)))

    language = input("Preferred language (english, hindi, bengali, tamil, kannada, marathi): ").strip().lower()
    if language not in LANGUAGES:
        print("ℹ️ Unsupported language - using English.")
        language = "english"

    mode = input("Speak or type your situation? [v/t]: ").strip().lower()
    if mode == "v":
        user_text = get_voice_input(language)
    else:
        user_text = input("Describe your situation (e.g., 'I am 65, my family is BPL'): ").strip()
    if not user_text:
        print("No input received.")
        return

    profile, index, ids = recommend_schemes(user_text, state, language, df)
    follow_up_chat(profile, index, ids, language)


if __name__ == "__main__":
    main()