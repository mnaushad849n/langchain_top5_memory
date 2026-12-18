# LangChain Top 5 Memory Chatbot

Python 3.11 is recommended. Install with `python -m pip install -r requirements.txt`,
copy `.env.example` to `.env`, and enter your Google and Cohere API keys.

From the `app.py` directory, use the existing parent `.venv` in PowerShell:

```powershell
& '..\.venv\Scripts\python.exe' -m streamlit run app.py
```

If you installed the requirements using a different Python environment, run
`python -m streamlit run app.py` with that environment active.

The app provides a ChatGPT-style conversation list in the sidebar. Select
**New chat** to begin a separate conversation; its title is created from the
first message. Messages are saved as individual JSON files in `conversations/`
and are restored after an app restart.

Open **AI and memory settings** to choose Gemini or Cohere and one of Buffer,
Window, Summary, Summary + buffer, or Vector memory. Vector memory uses Cohere
embeddings even when Gemini generates the response. Each conversation and
settings combination has an independent runtime memory. Use **Rebuild active
memory** to reconstruct it from the saved messages. The optional memory panel
shows the context supplied for the latest response.

The legacy LangChain memory classes are educational examples. Summary modes
can make additional model calls while rebuilding history, Summary + buffer
requires provider token-counting support, and Vector requires a Cohere API key.
