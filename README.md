# Superbot RAG Agent

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=flat-square)
![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4?style=flat-square&logo=google&logoColor=white)

A universal **Retrieval-Augmented Generation (RAG) + web search agent** built with **Python**, **LangGraph**, and **Gemini** for grounded, multi-step question answering.

## Overview

* Combines document retrieval (RAG) with live web search in an orchestrated LangGraph workflow.
* Powered by Google's Gemini models for synthesis and reasoning.
* Designed as a reusable Python agent you can clone or install directly from GitHub.

## Tech Stack

* **Language:** Python
* **Agent Framework:** LangGraph
* **Model Provider:** Google Gemini

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/tharun6370/superbot-rag-agent
```

Or clone locally for development:

```bash
git clone https://github.com/tharun6370/superbot-rag-agent.git
cd superbot-rag-agent
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

Make sure your Gemini API key (and any web-search API keys required by the repo) are configured as environment variables in a local `.env` file—never commit secrets to GitHub.

## Recommended Repo Topics

`rag` · `langgraph` · `gemini` · `ai-agents` · `web-search` · `generative-ai` · `python` · `llm`

## Author

**Tharun M** — [GitHub](https://github.com/tharun6370) · [LinkedIn](https://linkedin.com/in/tharun6370) · [Email](mailto:tharun6370@gmail.com)
