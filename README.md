# Superbot RAG Agent

A document-first AI assistant built around the repository's Python / LangGraph implementation. This repository also includes a lightweight static browser demo.

## Live demo
[![Deploy to Netlify](https://www.netlify.com/img/deploy/button.svg)](https://app.netlify.com/start/deploy?repository=https://github.com/tharun6370/superbot-rag-agent)

Connect GitHub, then set the Netlify publish directory to `demo` (no build command). Netlify generates the live URL after the first successful deploy.

## Browser demo
- Open `demo/index.html` locally or deploy the `demo/` folder.
- Add your own Google Gemini API key to enable live model responses.
- Upload a TXT, MD, or CSV file to provide document context.
- Without a key, preview mode remains usable.

**Bring your own API key (BYOK):** keys are entered by each visitor, used directly in this browser to call Google Gemini, and not stored by this app. Do not use a shared device or enter production credentials into an untrusted demo. Uploaded text is sent to Gemini with the prompt when live mode is used.

## Run the Python agent locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Set `GOOGLE_API_KEY` in your environment or enter it in the app's sidebar. The Python app uses LangGraph, Gemini, FAISS and Hugging Face embeddings.

## Notes
The static demo is a compact showcase, not a replacement for the full LangGraph / FAISS retrieval pipeline. Never commit API keys or `.env` files.
