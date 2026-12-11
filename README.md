# 🛡️ RakshaNeeti – AI Health Scheme Finder

RakshaNeeti helps citizens find government **health schemes** that fit their situation. Describe your situation in your own words, or speak it, in English, Hindi, Bengali, Tamil, Kannada or Marathi, and the app shortlists schemes for your state, ranks the top 3 and explains each one in simple language.

## ✨ Features

| Feature | What it does |
|---|---|
| ✍️ **Free-text input** | Describe your situation in your own words (age, income, who needs care, treatment needed) |
| 🎙️ **Voice input** | Record in the browser; Gemini turns speech into text in your language |
| 🧠 **Smart eligibility extraction** | An LLM turns your text into a structured profile (age, income, BPL, senior citizen, pregnant woman...) |
| 🔎 **State-aware retrieval** | TF-IDF search over your state's schemes plus National schemes |
| 🏆 **Top-3 ranked recommendations** | The LLM ranks the shortlist with a High / Medium / Low fit |
| 📝 **Plain-language explanations** | What you get, why it fits, what to check, next step, in your language |
| 💬 **Scheme Q&A chat (RAG)** | Ask follow-up questions; answers are grounded in the dataset |
| 🌐 **Reliable translation** | Google Cloud Translation (optional key) → free Google Translate → Gemini fallback |
| 📚 **Browse** | Search every scheme in the dataset |

Without an API key the app still runs in **basic mode** (keyword matching + Google Translate).

## 🧩 How it works

```
Voice / text  ->  LLM extracts profile  ->  TF-IDF shortlist (state + National)
              ->  LLM ranks top 3 + explains in your language  ->  RAG follow-up chat
```

## 🚀 Run locally

Requires Python 3.10 – 3.13 (use 3.13 or lower; 3.14 may fail to install some packages).

```bash
git clone https://github.com/YOUR-USERNAME/RakshaNeeti.git
cd RakshaNeeti
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add your Gemini API key (one time)

1. Create a free key at <https://aistudio.google.com/apikey> (new keys start with `AQ.`).
2. Copy `.env.example` to a new file named `.env` and paste your key:
   ```
   GEMINI_API_KEY=your-key-here
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```

`.env` is git-ignored, so your key is never uploaded. Check the connection in the sidebar under **Diagnostics → Test AI & translation**.

### Optional settings

| Variable | Purpose |
|---|---|
| `GEMINI_MODEL` | Preferred model (the app auto-falls back to other available Flash models) |
| `GOOGLE_TRANSLATE_API_KEY` | Use the official Google Cloud Translation API |
| `MAX_AI_CALLS_PER_SESSION` | AI request cap per visitor (default 30) |
| `LLM_PROVIDER=anthropic` | Use Claude instead of Gemini (also `pip install anthropic`, set `ANTHROPIC_API_KEY`) |

### Command-line version

```bash
python main.py
```

(Voice in the CLI also needs `pip install SpeechRecognition sounddevice wavio`.)

## ☁️ Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (including `scheme_merged_with_regional_1.csv`).
2. Go to <https://share.streamlit.io> → **Create app** → pick this repo, branch `main`, file `app.py`.
3. In **Advanced settings** choose Python 3.12 or 3.13 and add the secret:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
4. Deploy. Use a separate key for the deployed app.

## 📂 Project structure

```
RakshaNeeti/
├── app.py                              # Streamlit web app (UI, mic, results, chat)
├── main.py                             # Core logic + CLI (LLM, retrieval, translation)
├── API.py                              # Older FastAPI + Decision Tree prototype (not used by the web app)
├── scheme_merged_with_regional_1.csv   # Scheme dataset
├── requirements.txt
├── .env.example                        # Template for your API key
└── README.md
```

## 🗂️ Dataset notes

`scheme_merged_with_regional_1.csv` has the columns `Scheme Name`, `State/National`, `Coverage`, `Eligibility`, `State` and `Eligibility (Regional)`. On load the app repairs broken `₹` symbols, separates regional names from scheme names, and filters by `State/National`. The `State` and `Eligibility (Regional)` columns are ignored because they don't match each row.

## ⚠️ Disclaimer

RakshaNeeti gives general information only and does **not** guarantee eligibility. Always confirm details with the official scheme portal, your nearest CSC, or a government hospital. Don't enter Aadhaar numbers, phone numbers or other ID details: your text is sent to an AI service.

## 🤝 Contributing

Fork the repo, create a branch, and open a pull request. Improvements to the dataset (verified, official scheme data) are especially welcome.
# Raksha-Neeti
