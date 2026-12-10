# MisTrack Workbench

Neuro-Symbolic Python Tutoring Workbench featuring **Core CS1** (10-concept adaptive prerequisite DAG with static AST validation & `ReverseASTGate` zero-code-leak firewall) and **Code Diagnostic Lab** (custom-code AST concept extraction, DAG backtracking, and re-verification), powered by **GroqCloud** (`GROQ_API_KEY`).

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, select your repo, and set **Main file path** to `streamlit_app.py`.
3. Open **App Settings → Secrets** and add your single Groq API key:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```

`streamlit_app.py` runs FastAPI + SQLite in-process automatically—no separate backend server is needed.

## Run Locally (Same Single Secret)

1. Save your key in `.streamlit/secrets.toml` (or set `GROQ_API_KEY` in your environment, or paste it in the sidebar).
2. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run streamlit_app.py
   ```
   *(Or run `python run_mistrack.py` for separate FastAPI `:8000` + Streamlit `:8501` processes.)*
