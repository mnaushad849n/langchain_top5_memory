<div align="center">

# LangChain Top 5 Memory Chatbot

### Interactive Streamlit app comparing five classic LangChain memory strategies across Gemini and Cohere

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://github.com/mnaushad849n/langchain_top5_memory/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-2E8B57?style=for-the-badge)

</div>

## Overview

A ChatGPT-style Streamlit chatbot for exploring how five classic LangChain memory architectures affect conversation context, latency, and token usage—supporting both **Google Gemini** and **Cohere** models with persistent local JSON chat logs (excluded from Git via `.gitignore`).

## Memory Strategies Compared

| Strategy | LangChain Class | Behavior |
| --- | --- | --- |
| **Buffer** | `ConversationBufferMemory` | Sends all completed turns in the chat. |
| **Window** | `ConversationBufferWindowMemory` | Sends only the latest `k` completed turns. |
| **Summary** | `ConversationSummaryMemory` | Sends a rolling LLM-generated summary of the conversation. |
| **Summary + buffer** | `ConversationSummaryBufferMemory` | Keeps recent turns verbatim and summarizes older ones past the token budget. |
| **Vector** | `VectorStoreRetrieverMemory` | Retrieves past turns most relevant to the current message via embeddings. |

## Quick Start

Python **3.11+** is recommended.

```bash
git clone https://github.com/mnaushad849n/langchain_top5_memory.git
cd langchain_top5_memory

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
```

Run the app:

```bash
python -m streamlit run app.py
```

## Features

- **Persistent multi-chat sidebar:** Select **New chat** to start a separate conversation; titles are generated from the first message and logs are saved atomically as JSON files in `conversations/`.
- **AI & memory controls:** Switch between Gemini and Cohere and pick any of the five memory modes. Vector memory uses Cohere embeddings by default even when Gemini generates responses (configurable in settings).
- **Per-mode memory isolation & rebuild:** Each conversation and settings combination keeps independent runtime memory. Use **Rebuild active memory** to reconstruct it from saved messages.
- **Inspectable context panel:** View the exact context supplied to the latest response alongside token/latency metrics.

## Notes on Legacy Memory Classes

The `langchain_classic` memory classes are included for educational comparison:
- **Summary** modes make additional LLM calls while summarizing history.
- **Summary + buffer** requires provider token-counting support (`get_num_tokens_from_messages`).
- **Vector** memory requires an API key for the selected embedding provider.

## Running Tests

The unit and Streamlit UI test suite (`tests/test_app.py`) uses deterministic fake models and embeddings, so no API keys are required:

```bash
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).

## Contact

- GitHub: [github.com/mnaushad849n](https://github.com/mnaushad849n)
- LinkedIn: [Md Naushad](https://www.linkedin.com/in/md-naushad-a9baa9184)
- Email: [md92927@gmail.com](mailto:md92927@gmail.com)
