"""StreamlitUI: Human-Crafted High-Availability Workbench for MisTrack (Core CS1 + Code Diagnostic Lab)."""

from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# When MISTRACK_API_URL is set (local dual-process mode), call FastAPI over HTTP.
# On Streamlit Community Cloud (single process), mount FastAPIGateway in-process automatically.
API_BASE_URL = os.getenv("MISTRACK_API_URL", "").strip()

_HTTP = requests.Session()
_HTTP.trust_env = False

DEFAULT_GROQ_MODEL: str = "qwen/qwen3.8-27b"


@st.cache_resource
def _get_inprocess_client():
    from fastapi.testclient import TestClient
    from backend.gateway import app as fastapi_app
    from backend.seed_db import seed_database

    seed_database()
    return TestClient(fastapi_app)

SHORT_NAMES: dict[str, str] = {
    "N01_VARS_ASSIGN": "Variables",
    "N02_TYPES_EXPRESSIONS": "Data Types",
    "N03_BOOLEAN_CONDITIONALS": "Conditionals",
    "N04_WHILE_LOOPS": "While Loops",
    "N05_FOR_LOOPS_RANGE": "For Loops",
    "N06_LISTS_INDEXING": "Lists",
    "N07_ALIASING_MUTABILITY": "Aliasing",
    "N08_FUNCTIONS_RETURN": "Functions",
    "N09_SCOPE_LEGB": "Scope",
    "N10_RECURSION_BASE": "Recursion",
}

NODE_ORDER: list[str] = list(SHORT_NAMES.keys())

st.set_page_config(
    page_title="MisTrack Workbench",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- SESSION STATE DEFAULTS ----------------
if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if "nav_open" not in st.session_state:
    st.session_state["nav_open"] = True
if "active_pipeline" not in st.session_state:
    st.session_state["active_pipeline"] = "Core CS1"
if "llm_secrets_synced" not in st.session_state:
    st.session_state["llm_secrets_synced"] = False
if "diag_snapshot" not in st.session_state:
    st.session_state["diag_snapshot"] = None
if "diag_problem_input" not in st.session_state:
    st.session_state["diag_problem_input"] = "Generate an 8-character random password by appending one random character per loop iteration."
if "diag_code_input" not in st.session_state:
    st.session_state["diag_code_input"] = (
        "import random\n"
        "chars = 'abc123XYZ'\n"
        "for i in range(8):\n"
        "    password = ''\n"
        "    password = password + random.choice(chars)\n"
        "print(password)\n"
    )
if "diag_verify_result" not in st.session_state:
    st.session_state["diag_verify_result"] = None
if "diag_pre_chat" not in st.session_state:
    st.session_state["diag_pre_chat"] = []


# ---------------- THEME PALETTES ----------------
def get_palette(theme: str) -> dict[str, str]:
    if theme == "light":
        return {
            "bg": "#FFFFFF",
            "surface": "#F8FAFC",
            "surface_alt": "#F1F5F9",
            "border": "#E2E8F0",
            "border_strong": "#CBD5E1",
            "text": "#0F172A",
            "muted": "#475569",
            "placeholder": "#64748B",
            "accent": "#6366F1",
            "accent_hover": "#4F46E5",
            "accent_soft": "rgba(99, 102, 241, 0.10)",
            "emerald": "#10B981",
            "emerald_soft": "rgba(16, 185, 129, 0.12)",
            "amber": "#D97706",
            "amber_soft": "rgba(217, 119, 6, 0.12)",
            "alert_bg": "#FFFBEB",
            "alert_border": "#F59E0B",
            "code_bg": "#F8FAFC",
            "inline_code_bg": "#E2E8F0",
            "user_bubble": "#EEF2FF",
            "bot_bubble": "#F8FAFC",
            "modal_bg": "#FFFFFF",
        }
    return {
        "bg": "#000000",
        "surface": "#0C0C10",
        "surface_alt": "#14141C",
        "border": "#22222C",
        "border_strong": "#323242",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "placeholder": "#64748B",
        "accent": "#6941EE",
        "accent_hover": "#5B32E0",
        "accent_soft": "rgba(105, 65, 238, 0.16)",
        "emerald": "#10B981",
        "emerald_soft": "rgba(16, 185, 129, 0.14)",
        "amber": "#D97706",
        "amber_soft": "rgba(217, 119, 6, 0.16)",
        "alert_bg": "#1F1A0D",
        "alert_border": "#B45309",
        "code_bg": "#08080C",
        "inline_code_bg": "#1C1C26",
        "user_bubble": "#141226",
        "bot_bubble": "#0C0C10",
        "modal_bg": "#0C0C10",
    }


P = get_palette(st.session_state["theme"])


def format_chat_html(text: str) -> str:
    """Safely escape text and render inline backtick symbols and line breaks cleanly."""
    escaped = html.escape(text or "")
    escaped = re.sub(
        r"`([^`]+)`",
        lambda m: (
            f'<code style="background:{P["inline_code_bg"]}; color:{P["text"]}; '
            f'padding:1px 5px; border-radius:4px; font-family:JetBrains Mono,Consolas,monospace; '
            f'font-size:0.84em;">{m.group(1)}</code>'
        ),
        escaped,
    )
    return escaped.replace("\n", "<br/>")


# ---------------- HUMAN-CRAFTED EDITORIAL CSS (FULL DARK + LIGHT OVERRIDES) ----------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Hide default Streamlit chrome & sidebar */
    section[data-testid="stSidebar"],
    button[data-testid="collapsedControl"],
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    #MainMenu, footer, div[data-testid="InputInstructions"] {{
        display: none !important;
    }}

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {P['bg']} !important;
        color: {P['text']} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif !important;
    }}

    /* Prevent white iframe flashes in Dark Mode */
    iframe, div[data-testid="stIFrame"] {{
        background-color: {P['bg']} !important;
        border: none !important;
    }}

    .block-container {{
        padding-top: 0.9rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
        max-width: 100% !important;
    }}

    h1, h2, h3, h4, p, label, span, div, li {{
        color: {P['text']};
    }}

    /* Top App Bar */
    .mt-topbar-title {{
        font-size: 1.08rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: {P['text']};
        padding-top: 5px;
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .mt-brand-mark {{
        width: 8px;
        height: 8px;
        border-radius: 2px;
        background: {P['accent']};
        display: inline-block;
    }}
    .mt-divider {{
        border-bottom: 1px solid {P['border']};
        margin: 8px 0 12px 0;
    }}

    /* Left Navigation Drawer */
    .mt-nav-section-label {{
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {P['muted']};
        margin: 12px 0 6px 2px;
    }}
    .mt-status-line {{
        font-size: 0.78rem;
        color: {P['muted']};
        display: flex;
        align-items: center;
        gap: 7px;
        padding: 4px 2px 8px 2px;
    }}
    .mt-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }}
    .mt-dot.online {{ background: {P['emerald']}; }}
    .mt-dot.fallback {{ background: {P['amber']}; }}

    /* Minimal 4 KPI Grid */
    .mt-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 8px 0 14px 0;
    }}
    .mt-kpi-card {{
        background: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 8px;
        padding: 11px 14px;
    }}
    .mt-kpi-label {{
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {P['muted']};
        margin-bottom: 4px;
    }}
    .mt-kpi-value {{
        font-size: 1.02rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: {P['text']};
    }}

    /* Editorial Surface Cards */
    .mt-card {{
        background: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 8px;
        padding: 13px 15px;
        margin-bottom: 12px;
    }}
    .mt-card-accent {{
        border-left: 3px solid {P['accent']};
    }}
    .mt-card-amber {{
        border-left: 3px solid {P['amber']};
    }}
    .mt-card-emerald {{
        border-left: 3px solid {P['emerald']};
    }}
    .mt-card-eyebrow {{
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: {P['muted']};
        margin-bottom: 4px;
    }}
    .mt-card-title {{
        font-size: 0.97rem;
        font-weight: 600;
        color: {P['text']};
        margin-bottom: 6px;
    }}
    .mt-card-body {{
        font-size: 0.875rem;
        color: {P['muted']};
        line-height: 1.55;
    }}

    /* Compact 3-item Status Strip */
    .mt-strip {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin: 10px 0 12px 0;
    }}
    .mt-strip-item {{
        background: {P['surface']};
        border: 1px solid {P['border']};
        border-radius: 6px;
        padding: 8px 11px;
    }}
    .mt-strip-key {{
        font-size: 0.67rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {P['muted']};
    }}
    .mt-strip-val {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {P['text']};
        margin-top: 2px;
    }}

    /* Socratic Chat Panel */
    .mt-chat-header {{
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        color: {P['text']};
        padding-bottom: 8px;
        margin-bottom: 8px;
        border-bottom: 1px solid {P['border']};
    }}
    .mt-bubble {{
        border: 1px solid {P['border']};
        border-radius: 8px;
        padding: 11px 13px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        line-height: 1.56;
    }}
    .mt-bubble.user {{
        background: {P['user_bubble']};
        border-color: {P['border_strong']};
        margin-left: 24px;
    }}
    .mt-bubble.assistant {{
        background: {P['bot_bubble']};
        margin-right: 14px;
    }}
    .mt-bubble-role {{
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {P['muted']};
        margin-bottom: 4px;
    }}
    .mt-bubble-text {{
        color: {P['text']};
    }}

    /* Concept Chips */
    .mt-chip-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin: 6px 0 4px 0;
    }}
    .mt-chip {{
        font-size: 0.74rem;
        font-weight: 500;
        padding: 3px 9px;
        border-radius: 999px;
        background: {P['surface_alt']};
        border: 1px solid {P['border']};
        color: {P['text']};
    }}
    .mt-chip.target {{
        background: {P['amber_soft']};
        border-color: {P['amber']};
        color: {P['amber']};
    }}
    .mt-chip.understood {{
        background: {P['emerald_soft']};
        border-color: {P['emerald']};
        color: {P['emerald']};
    }}

    /* =========================================================================
       COMPLETE STREAMLIT WIDGET OVERRIDES (FIXES ALL LIGHT & DARK MODE GLITCHES)
       ========================================================================= */

    /* Textareas & Inputs */
    div[data-baseweb="textarea"],
    div[data-baseweb="base-input"],
    div[data-baseweb="input"] {{
        background-color: {P['surface']} !important;
        border: 1px solid {P['border_strong']} !important;
        border-radius: 7px !important;
        box-shadow: none !important;
    }}
    div[data-baseweb="textarea"] > div,
    div[data-baseweb="base-input"] > div,
    div[data-baseweb="input"] > div {{
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}
    textarea {{
        font-family: 'JetBrains Mono', 'Consolas', monospace !important;
        font-size: 0.87rem !important;
        line-height: 1.5 !important;
        background-color: {P['code_bg']} !important;
        color: {P['text']} !important;
        -webkit-text-fill-color: {P['text']} !important;
        caret-color: {P['accent']} !important;
        border: none !important;
    }}
    input[type="text"],
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input {{
        background-color: transparent !important;
        color: {P['text']} !important;
        -webkit-text-fill-color: {P['text']} !important;
        caret-color: {P['accent']} !important;
        border: none !important;
    }}
    input::placeholder,
    textarea::placeholder {{
        color: {P['placeholder']} !important;
        -webkit-text-fill-color: {P['placeholder']} !important;
        opacity: 1 !important;
    }}

    /* Selectbox & Dropdown Chevron (eliminates black chevron box in Light Mode) */
    div[data-baseweb="select"] > div {{
        background-color: {P['surface']} !important;
        color: {P['text']} !important;
        border: 1px solid {P['border_strong']} !important;
        border-radius: 7px !important;
        box-shadow: none !important;
    }}
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="select"] > div > div > div,
    div[data-baseweb="select"] input {{
        background-color: transparent !important;
        color: {P['text']} !important;
    }}
    div[data-baseweb="select"] svg {{
        fill: {P['muted']} !important;
        color: {P['muted']} !important;
    }}
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    div[data-baseweb="menu"],
    ul[role="listbox"] {{
        background-color: {P['surface']} !important;
        color: {P['text']} !important;
        border: 1px solid {P['border_strong']} !important;
        border-radius: 7px !important;
    }}
    li[role="option"] {{
        background-color: {P['surface']} !important;
        color: {P['text']} !important;
    }}
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {{
        background-color: {P['surface_alt']} !important;
        color: {P['text']} !important;
    }}

    /* Radio Buttons (eliminates solid black dots in Light Mode) */
    div[role="radiogroup"] label[data-baseweb="radio"] {{
        background-color: transparent !important;
        padding: 4px 2px !important;
    }}
    div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {{
        background-color: {P['surface']} !important;
        border: 1.5px solid {P['border_strong']} !important;
    }}
    div[role="radiogroup"] label[data-baseweb="radio"][aria-checked="true"] > div:first-child {{
        background-color: {P['accent']} !important;
        border-color: {P['accent']} !important;
    }}
    div[role="radiogroup"] label[data-baseweb="radio"] p {{
        color: {P['text']} !important;
        font-size: 0.87rem !important;
    }}

    /* Alerts (st.warning / st.info / st.error / st.success) */
    div[data-testid="stAlert"],
    div[role="alert"] {{
        background-color: {P['alert_bg']} !important;
        border: 1px solid {P['alert_border']} !important;
        border-radius: 8px !important;
        color: {P['text']} !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[role="alert"] p,
    div[role="alert"] span {{
        color: {P['text']} !important;
    }}

    /* Bordered Containers & Expanders */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: {P['border']} !important;
        border-radius: 8px !important;
        background-color: {P['bg']} !important;
    }}
    details[data-testid="stExpander"],
    div[data-testid="stExpander"] {{
        background-color: {P['surface']} !important;
        border: 1px solid {P['border']} !important;
        border-radius: 8px !important;
    }}
    details[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary {{
        background-color: {P['surface']} !important;
        color: {P['text']} !important;
    }}
    details[data-testid="stExpander"] summary svg {{
        fill: {P['muted']} !important;
        color: {P['muted']} !important;
    }}

    /* Modal Dialog (API Key Setup Popup) */
    div[data-testid="stDialog"] div[role="dialog"],
    div[role="dialog"] {{
        background-color: {P['modal_bg']} !important;
        color: {P['text']} !important;
        border: 1px solid {P['border_strong']} !important;
        border-radius: 12px !important;
    }}
    div[role="dialog"] button[aria-label="Close"] {{
        color: {P['muted']} !important;
    }}

    /* Buttons (High-specificity overrides for Streamlit 1.35+ secondary & primary buttons) */
    .stButton > button,
    .stButton > button[kind="secondary"],
    button[data-testid="baseButton-secondary"],
    button[data-testid="stBaseButton-secondary"],
    div[data-testid="stFormSubmitButton"] > button {{
        background-color: {P['surface']} !important;
        color: {P['text']} !important;
        border: 1px solid {P['border_strong']} !important;
        border-radius: 7px !important;
        font-weight: 500 !important;
        font-size: 0.83rem !important;
        padding: 0.38rem 0.65rem !important;
        min-height: 2.3rem !important;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .stButton > button p,
    .stButton > button span,
    button[data-testid="baseButton-secondary"] p,
    button[data-testid="stBaseButton-secondary"] p {{
        color: {P['text']} !important;
    }}
    .stButton > button:hover,
    button[data-testid="baseButton-secondary"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover {{
        border-color: {P['accent']} !important;
        background-color: {P['surface_alt']} !important;
        color: {P['text']} !important;
    }}

    .stButton > button[kind="primary"],
    button[data-testid="baseButton-primary"],
    button[data-testid="stBaseButton-primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"],
    div[data-testid="stFormSubmitButton"] > button[data-testid="baseButton-primary"] {{
        background-color: {P['accent']} !important;
        color: #FFFFFF !important;
        border: 1px solid {P['accent']} !important;
    }}
    .stButton > button[kind="primary"]:hover,
    button[data-testid="baseButton-primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {{
        background-color: {P['accent_hover']} !important;
        border-color: {P['accent_hover']} !important;
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    button[data-testid="baseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] p,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] p,
    div[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"] p,
    div[data-testid="stFormSubmitButton"] > button[data-testid="baseButton-primary"] p {{
        color: #FFFFFF !important;
    }}
    .stButton > button:disabled,
    div[data-testid="stFormSubmitButton"] > button:disabled {{
        opacity: 0.55 !important;
    }}

    /* Toggle & Slider labels */
    div[data-testid="stToggle"] label p,
    div[data-testid="stSlider"] label p,
    div[data-testid="stSelectbox"] label p,
    div[data-testid="stTextInput"] label p,
    div[data-testid="stTextArea"] label p {{
        color: {P['muted']} !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- PRESETS ----------------
CS1_PRESETS: dict[str, str] = {
    "Select a snippet preset...": "",
    "Variables — Direct Swap Bug (M01)": "a = 10\nb = 20\na = b\nb = a\n",
    "Variables — Clean Swap (Temp)": "a = 10\nb = 20\ntemp = a\na = b\nb = temp\n",
    "Variables — Clean Swap (Tuple)": "a = 10\nb = 20\na, b = b, a\n",
    "Data Types — String + Int Bug (M06)": "age_text = '19'\nnext_age = age_text + 5\n",
    "Conditionals — Boolean or Trap (M09)": "choice = 'no'\nif choice == 'yes' or 'y':\n    status = 'accepted'\n",
    "While Loops — Missing Update (M13)": "n = 5\nwhile n > 0:\n    print(n)\n",
    "For Loops — Accumulator Reset (M15)": "for i in range(1, 6):\n    total = 0\n    total = total + i\n",
    "Lists — In-Place None Assign (M19)": "scores = [10, 20, 30]\nscores = scores.append(40)\n",
    "Aliasing — Shared List Bug (M22)": "original = [1, 2, 3]\nbackup = original\nbackup.append(99)\n",
    "Functions — Print vs Return (M24)": "def double_value(x):\n    print(x * 2)\n\nresult = double_value(7)\n",
    "Scope — UnboundLocalError (M27)": "count = 0\ndef increment():\n    count = count + 1\n    return count\n",
    "Recursion — Missing Base Case (M28)": "def factorial(n):\n    return n * factorial(n - 1)\n",
}

DIAGNOSTIC_PRESETS: dict[str, dict[str, str]] = {
    "Password Loop": {
        "problem": "Generate an 8-character random password by appending one random character per loop iteration.",
        "code": (
            "import random\n"
            "chars = 'abc123XYZ'\n"
            "for i in range(8):\n"
            "    password = ''\n"
            "    password = password + random.choice(chars)\n"
            "print(password)\n"
        ),
    },
    "Cart Aliasing": {
        "problem": "Keep the original shopping cart prices intact while creating a separate discounted cart copy.",
        "code": (
            "cart = [100, 250, 50]\n"
            "discounted = cart\n"
            "discounted.append(20)\n"
            "print(cart)\n"
        ),
    },
    "Login Boolean": {
        "problem": "Grant access only when the user's role is either 'admin' or 'moderator'.",
        "code": (
            "role = 'guest'\n"
            "if role == 'admin' or 'moderator':\n"
            "    access = 'granted'\n"
            "print(access)\n"
        ),
    },
}


# ---------------- API HELPERS (HTTP OR IN-PROCESS FASTAPI FOR STREAMLIT CLOUD) ----------------
def _dispatch(method: str, path: str, payload: dict[str, Any] | None = None, timeout: int = 50):
    if API_BASE_URL:
        url = f"{API_BASE_URL}{path}"
        if method == "GET":
            return _HTTP.get(url, timeout=timeout)
        if method == "POST":
            return _HTTP.post(url, json=payload, timeout=timeout)
        if method == "PATCH":
            return _HTTP.patch(url, json=payload, timeout=timeout)
    client = _get_inprocess_client()
    if method == "GET":
        return client.get(path)
    if method == "POST":
        return client.post(path, json=payload)
    if method == "PATCH":
        return client.patch(path, json=payload)
    raise ValueError(f"Unsupported method: {method}")


def api_get(path: str) -> dict[str, Any] | None:
    try:
        r = _dispatch("GET", path, timeout=8)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Backend request to {path} failed: {exc}")
        return None


def api_post(path: str, payload: dict[str, Any], timeout: int = 55) -> dict[str, Any] | None:
    try:
        r = _dispatch("POST", path, payload=payload, timeout=timeout)
        if r.status_code == 503:
            detail = "No LLM API key configured. Add your API key in the sidebar under LLM API Engine."
            try:
                detail = r.json().get("detail", detail)
            except Exception:
                pass
            st.warning(detail)
            return None
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Request to {path} failed: {exc}")
        return None


def api_patch(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        r = _dispatch("PATCH", path, payload=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Update to {path} failed: {exc}")
        return None


def _sync_streamlit_secrets_once() -> None:
    """Load GROQ_API_KEY from Streamlit Secrets (.streamlit/secrets.toml or Streamlit Cloud Secrets)."""
    if st.session_state.get("llm_secrets_synced"):
        return
    st.session_state["llm_secrets_synced"] = True
    key_val = ""
    try:
        key_val = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        key_val = ""
    if not key_val:
        key_val = os.getenv("GROQ_API_KEY", "").strip()
    if key_val and "your_" not in key_val.lower() and "your-" not in key_val.lower():
        api_post(
            "/api/llm/configure",
            {"api_key": key_val, "model": DEFAULT_GROQ_MODEL, "verify": False},
        )


def sync_engine_settings(llm_model: str, use_fallback: bool, regression_threshold: int | None = None) -> None:
    """Apply LLM model & fallback mode to both active Core CS1 and Code Diagnostic Lab sessions."""
    snap = st.session_state.get("snapshot")
    if snap:
        sid = snap["session"]["session_id"]
        payload: dict[str, Any] = {"llm_model": llm_model, "use_fallback": use_fallback}
        if regression_threshold is not None:
            payload["regression_threshold"] = regression_threshold
        updated = api_patch(f"/api/sessions/{sid}/settings", payload)
        if updated:
            st.session_state["snapshot"] = updated

    dsnap = st.session_state.get("diag_snapshot")
    if dsnap:
        did = dsnap["diagnostic_session_id"]
        updated_d = api_patch(
            f"/api/diagnostic/sessions/{did}/settings",
            {"llm_model": llm_model, "use_fallback": use_fallback},
        )
        if updated_d:
            st.session_state["diag_snapshot"] = updated_d


def ensure_session() -> None:
    _sync_streamlit_secrets_once()
    if "snapshot" not in st.session_state or st.session_state["snapshot"] is None:
        health = api_get("/api/health")
        if not health:
            st.stop()
        st.session_state["health"] = health
        default_model = DEFAULT_GROQ_MODEL

        created = api_post(
            "/api/sessions",
            {
                "username": "CS1 Learner",
                "role": "student",
                "start_node_id": "N01_VARS_ASSIGN",
                "regression_threshold": 3,
                "llm_model": default_model,
                "use_fallback": False,
            },
        )
        if not created:
            st.stop()
        st.session_state["snapshot"] = created
        st.session_state["editor_code"] = created["active_node"]["starter_code"]
        st.session_state["last_analysis"] = None
        st.session_state["reveal_mental_model"] = False


# ---------------- SVG RENDERERS (FULL HTML WRAPPER TO PREVENT WHITE IFRAME BOX) ----------------
def _wrap_svg_iframe(svg_markup: str, bg_color: str) -> str:
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        f"<style>html,body{{margin:0;padding:0;background:{bg_color} !important;overflow:hidden;}}</style>"
        f"</head><body>{svg_markup}</body></html>"
    )


def render_live_curriculum_svg(
    curriculum_progress: list[dict[str, Any]],
    adaptive_events: list[dict[str, Any]],
    palette: dict[str, str],
) -> None:
    """Wide, theme-aware inline SVG showing all 10 concept blocks and live session arrows."""
    n = len(NODE_ORDER)
    box_w = 96
    box_h = 40
    gap = 14
    pad_x = 12
    top_y = 14
    total_w = pad_x * 2 + n * box_w + (n - 1) * gap
    total_h = 110

    status_by_id = {item["node_id"]: item["status"] for item in curriculum_progress}
    coords: dict[str, tuple[float, float]] = {}
    for idx, nid in enumerate(NODE_ORDER):
        x = pad_x + idx * (box_w + gap)
        coords[nid] = (x, top_y)

    forward_edges: list[tuple[str, str]] = []
    regression_edges: list[tuple[str, str]] = []
    for ev in adaptive_events:
        etype = ev.get("event_type")
        frm = ev.get("from_node_id")
        to = ev.get("to_node_id")
        if frm in coords and to in coords and frm != to:
            pair = (frm, to)
            if etype == "ADVANCEMENT" and pair not in forward_edges:
                forward_edges.append(pair)
            elif etype == "REGRESSION" and pair not in regression_edges:
                regression_edges.append(pair)

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" height="{total_h}" '
        f'xmlns="http://www.w3.org/2000/svg" style="display:block; background:{palette["bg"]}; font-family:Inter,system-ui,sans-serif;">',
        "<defs>",
        f'<marker id="arrow-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{palette["emerald"]}"/></marker>',
        f'<marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{palette["amber"]}"/></marker>',
        "</defs>",
    ]

    for frm, to in forward_edges:
        x1, y1 = coords[frm]
        x2, y2 = coords[to]
        mid_y = y1 + box_h / 2
        if x2 > x1:
            if (x2 - (x1 + box_w)) <= gap + 4:
                svg_parts.append(
                    f'<line x1="{x1 + box_w + 1}" y1="{mid_y}" x2="{x2 - 2}" y2="{mid_y}" '
                    f'stroke="{palette["emerald"]}" stroke-width="2" marker-end="url(#arrow-emerald)"/>'
                )
            else:
                cx = (x1 + box_w / 2 + x2 + box_w / 2) / 2
                svg_parts.append(
                    f'<path d="M {x1 + box_w / 2} {y1} Q {cx} 2 {x2 + box_w / 2} {y1 - 1}" '
                    f'fill="none" stroke="{palette["emerald"]}" stroke-width="1.8" marker-end="url(#arrow-emerald)"/>'
                )

    for idx_r, (frm, to) in enumerate(regression_edges):
        x1, y1 = coords[frm]
        x2, y2 = coords[to]
        start_x = x1 + box_w / 2
        end_x = x2 + box_w / 2
        bottom_y = y1 + box_h
        arc_depth = min(total_h - 16, bottom_y + 34 + (idx_r % 2) * 12)
        mid_x = (start_x + end_x) / 2
        svg_parts.append(
            f'<path d="M {start_x} {bottom_y + 2} C {start_x} {arc_depth}, {end_x} {arc_depth}, {end_x} {bottom_y + 4}" '
            f'fill="none" stroke="{palette["amber"]}" stroke-width="2" marker-end="url(#arrow-amber)"/>'
        )
        svg_parts.append(
            f'<text x="{mid_x}" y="{arc_depth + 9}" text-anchor="middle" '
            f'fill="{palette["amber"]}" font-size="9.5" font-weight="600">Step-back</text>'
        )

    for nid in NODE_ORDER:
        x, y = coords[nid]
        status = status_by_id.get(nid, "locked")
        label = SHORT_NAMES[nid]

        fill = palette["surface"]
        stroke = palette["border"]
        stroke_w = "1"
        text_fill = palette["muted"]

        if status == "active":
            fill = palette["accent_soft"]
            stroke = palette["accent"]
            stroke_w = "1.6"
            text_fill = palette["text"]
        elif status == "mastered":
            fill = palette["emerald_soft"]
            stroke = palette["emerald"]
            stroke_w = "1.4"
            text_fill = palette["text"]
        elif status == "regressed":
            fill = palette["amber_soft"]
            stroke = palette["amber"]
            stroke_w = "1.4"
            text_fill = palette["text"]

        svg_parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="7" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"/>'
        )
        svg_parts.append(
            f'<text x="{x + box_w / 2}" y="{y + 24}" text-anchor="middle" '
            f'fill="{text_fill}" font-size="11" font-weight="600">{html.escape(label)}</text>'
        )

    svg_parts.append("</svg>")
    components.html(_wrap_svg_iframe("".join(svg_parts), palette["bg"]), height=112, scrolling=False)


def render_diagnostic_roadmap_svg(
    diag_snapshot: dict[str, Any] | None,
    palette: dict[str, str],
) -> None:
    """Theme-aware inline SVG showing the dynamic Mini-Goals Roadmap & live DAG backtrack arrows."""
    if not diag_snapshot:
        steps = [
            {"title": "1. Submit Code", "status": "active", "sub": "Problem + Python"},
            {"title": "2. AST Scan", "status": "pending", "sub": "Concepts & Bugs"},
            {"title": "3. Concept Check", "status": "pending", "sub": "DAG Backtrack Ready"},
            {"title": "4. Final Feedback", "status": "pending", "sub": "Hints & Re-Verify"},
        ]
        backtracks: list[dict[str, Any]] = []
    else:
        steps = [
            {
                "title": g["title"],
                "status": g["status"],
                "sub": g["status"].replace("_", " ").title(),
            }
            for g in diag_snapshot.get("goals", [])
        ]
        backtracks = diag_snapshot.get("backtrack_history", [])

    n = max(1, len(steps))
    box_w = 225
    box_h = 48
    gap = 34
    pad_x = 16
    top_y = 14
    total_w = pad_x * 2 + n * box_w + (n - 1) * gap
    total_h = 106

    svg_parts = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" height="{total_h}" '
        f'xmlns="http://www.w3.org/2000/svg" style="display:block; background:{palette["bg"]}; font-family:Inter,system-ui,sans-serif;">',
        "<defs>",
        f'<marker id="rm-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{palette["border_strong"]}"/></marker>',
        f'<marker id="rm-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{palette["emerald"]}"/></marker>',
        f'<marker id="rm-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{palette["amber"]}"/></marker>',
        "</defs>",
    ]

    xs: list[float] = []
    for idx, step in enumerate(steps):
        x = pad_x + idx * (box_w + gap)
        xs.append(x)
        st_val = step["status"]
        fill = palette["surface"]
        stroke = palette["border"]
        sub_color = palette["muted"]
        if st_val == "understood":
            fill = palette["emerald_soft"]
            stroke = palette["emerald"]
            sub_color = palette["emerald"]
        elif st_val == "active":
            fill = palette["accent_soft"]
            stroke = palette["accent"]
            sub_color = palette["accent"]
        elif st_val == "backtracking":
            fill = palette["amber_soft"]
            stroke = palette["amber"]
            sub_color = palette["amber"]

        if idx > 0:
            prev_x = xs[idx - 1]
            prev_ok = steps[idx - 1]["status"] == "understood"
            line_col = palette["emerald"] if prev_ok else palette["border_strong"]
            marker = "url(#rm-emerald)" if prev_ok else "url(#rm-arrow)"
            mid_y = top_y + box_h / 2
            svg_parts.append(
                f'<line x1="{prev_x + box_w + 2}" y1="{mid_y}" x2="{x - 4}" y2="{mid_y}" '
                f'stroke="{line_col}" stroke-width="1.8" marker-end="{marker}"/>'
            )

        title_short = step["title"][:28] + ("..." if len(step["title"]) > 28 else "")
        svg_parts.append(
            f'<rect x="{x}" y="{top_y}" width="{box_w}" height="{box_h}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
        )
        svg_parts.append(
            f'<text x="{x + 12}" y="{top_y + 20}" fill="{palette["text"]}" font-size="11.5" font-weight="600">{html.escape(title_short)}</text>'
        )
        svg_parts.append(
            f'<text x="{x + 12}" y="{top_y + 36}" fill="{sub_color}" font-size="10" font-weight="500">{html.escape(step["sub"])}</text>'
        )

    if backtracks and len(xs) >= 3:
        last_bt = backtracks[-1]
        from_x = xs[1] + box_w / 2
        to_x = xs[2] + box_w / 2
        bottom_y = top_y + box_h
        arc_y = total_h - 14
        svg_parts.append(
            f'<path d="M {from_x} {bottom_y + 2} C {from_x} {arc_y}, {to_x} {arc_y}, {to_x} {bottom_y + 4}" '
            f'fill="none" stroke="{palette["amber"]}" stroke-width="2" marker-end="url(#rm-amber)"/>'
        )
        bt_label = f"DAG Backtrack: {last_bt.get('from_short', '')} → {last_bt.get('to_short', '')}"
        svg_parts.append(
            f'<text x="{(from_x + to_x) / 2}" y="{arc_y + 8}" text-anchor="middle" '
            f'fill="{palette["amber"]}" font-size="10" font-weight="600">{html.escape(bt_label)}</text>'
        )

    svg_parts.append("</svg>")
    components.html(_wrap_svg_iframe("".join(svg_parts), palette["bg"]), height=108, scrolling=False)


# ---------------- INITIALIZE SESSION ----------------
ensure_session()
snapshot: dict[str, Any] = st.session_state["snapshot"]
session_data: dict[str, Any] = snapshot["session"]
active_node: dict[str, Any] = snapshot["active_node"]
curriculum_progress: list[dict[str, Any]] = snapshot["curriculum_progress"]
dialogue_logs: list[dict[str, Any]] = snapshot["dialogue_logs"]
chat_messages: list[dict[str, Any]] = snapshot.get("chat_messages", [])
adaptive_events: list[dict[str, Any]] = snapshot["adaptive_events"]
health_info: dict[str, Any] = st.session_state.get("health", {})


# ---------------- TOP APPLICATION BAR (SINGLE CLEAN ROW) ----------------
top_left, top_title, top_right = st.columns([0.055, 0.885, 0.06], gap="small")
with top_left:
    if st.button("☰", key="toggle_nav_btn", help="Toggle navigation drawer", use_container_width=True):
        st.session_state["nav_open"] = not st.session_state["nav_open"]
        st.rerun()

with top_title:
    st.markdown(
        '<div class="mt-topbar-title"><span class="mt-brand-mark"></span>MisTrack Workbench</div>',
        unsafe_allow_html=True,
    )

with top_right:
    theme_glyph = "☀" if st.session_state["theme"] == "dark" else "☾"
    theme_help = "Switch to Light Theme" if st.session_state["theme"] == "dark" else "Switch to Dark Theme"
    if st.button(theme_glyph, key="toggle_theme_btn", help=theme_help, use_container_width=True):
        st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"
        st.rerun()

st.markdown('<div class="mt-divider"></div>', unsafe_allow_html=True)

# ---------------- GEMINI-STYLE COLLAPSIBLE LEFT DRAWER + MAIN WORKSPACE ----------------
if st.session_state["nav_open"]:
    nav_col, main_col = st.columns([0.24, 0.76], gap="large")
else:
    nav_col = None
    main_col = st.container()

if nav_col is not None:
    with nav_col:
        st.markdown('<div class="mt-nav-section-label">Pipelines</div>', unsafe_allow_html=True)
        is_cs1 = st.session_state["active_pipeline"] == "Core CS1"
        if st.button(
            "Core CS1",
            key="nav_cs1",
            type="primary" if is_cs1 else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_pipeline"] = "Core CS1"
            st.rerun()

        if st.button(
            "Code Diagnostic Lab",
            key="nav_diag",
            type="primary" if not is_cs1 else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_pipeline"] = "Code Diagnostic Lab"
            st.rerun()

        st.markdown('<div class="mt-nav-section-label">Session</div>', unsafe_allow_html=True)
        if st.button("Start Fresh Session", key="nav_fresh", use_container_width=True):
            if is_cs1:
                st.session_state["snapshot"] = None
            else:
                st.session_state["diag_snapshot"] = None
                st.session_state["diag_verify_result"] = None
                st.session_state["diag_pre_chat"] = []
            st.rerun()

        if is_cs1:
            node_labels = {
                f"{n['difficulty_order']:02d}. {SHORT_NAMES.get(n['node_id'], n['concept_name'])}": n["node_id"]
                for n in curriculum_progress
            }
            curr_label = next(
                (lbl for lbl, nid in node_labels.items() if nid == active_node["node_id"]),
                list(node_labels.keys())[0],
            )
            chosen_lbl = st.selectbox(
                "Quick Node Switcher",
                list(node_labels.keys()),
                index=list(node_labels.keys()).index(curr_label),
                key="nav_node_select",
            )
            if st.button("Load Node", key="nav_load_node", use_container_width=True):
                target_nid = node_labels[chosen_lbl]
                updated = api_patch(
                    f"/api/sessions/{session_data['session_id']}/settings",
                    {"active_node_id": target_nid, "reset_failed_turns": True},
                )
                if updated:
                    st.session_state["snapshot"] = updated
                    st.session_state["editor_code"] = updated["active_node"]["starter_code"]
                    st.session_state["last_analysis"] = None
                    st.rerun()

        st.markdown('<div class="mt-nav-section-label">Settings</div>', unsafe_allow_html=True)
        llm_ready = bool(health_info.get("llm_configured", False))
        dot_cls = "online" if llm_ready else "fallback"
        status_txt = "Groq API Connected" if llm_ready else "Groq API Key Missing"

        st.markdown(
            f'<div class="mt-status-line"><span class="mt-dot {dot_cls}"></span>{status_txt}</div>',
            unsafe_allow_html=True,
        )

        nav_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="Loaded from Secrets (or paste gsk_...)",
            key="nav_api_key_input",
        )

        k_slider = st.slider(
            "Regression Threshold (k)",
            min_value=1,
            max_value=10,
            value=int(session_data.get("regression_threshold", 3)),
            key="nav_k_slider",
        )
        if st.button("Apply Settings", key="nav_apply_settings", use_container_width=True):
            if nav_api_key.strip():
                with st.spinner("Verifying Groq API key..."):
                    cfg = api_post(
                        "/api/llm/configure",
                        {"api_key": nav_api_key.strip(), "model": DEFAULT_GROQ_MODEL, "verify": True},
                        timeout=25,
                    )
                if cfg and not cfg.get("configured"):
                    st.warning(cfg.get("message", "Groq API key verification failed."))
            h = api_get("/api/health")
            if h:
                st.session_state["health"] = h
            sync_engine_settings(llm_model=DEFAULT_GROQ_MODEL, use_fallback=False, regression_threshold=k_slider)
            st.rerun()

        with st.expander("Taxonomy Reference (28 Rules)", expanded=False):
            tax_resp = api_get("/api/taxonomy")
            if tax_resp:
                for item in tax_resp["taxonomy"]:
                    st.markdown(f"**{item['misconception_id']}** · {item['title']}")
                    st.caption(f"{item['category']}")


# ==============================================================================
# PIPELINE 1: CORE CS1
# ==============================================================================
def render_core_cs1() -> None:
    render_live_curriculum_svg(curriculum_progress, adaptive_events, P)

    active_short = SHORT_NAMES.get(active_node["node_id"], active_node["concept_name"])
    k_val = int(session_data.get("failed_turns", 0))
    k_max = int(session_data.get("regression_threshold", 3))
    mastered_count = sum(1 for n in curriculum_progress if n["status"] == "mastered")
    leaks_escaped = 0

    st.markdown(
        f"""
        <div class="mt-kpi-grid">
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Active Concept</div>
                <div class="mt-kpi-value">{html.escape(active_short)}</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Regression Pressure</div>
                <div class="mt-kpi-value">{k_val} / {k_max} failed turns</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Reverse-AST Firewall</div>
                <div class="mt-kpi-value">{leaks_escaped} Code Leaks</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Curriculum Mastery</div>
                <div class="mt-kpi-value">{mastered_count} / 10 Nodes</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([0.52, 0.48], gap="large")

    with left_col:
        st.markdown(
            f"""
            <div class="mt-card mt-card-accent">
                <div class="mt-card-eyebrow">Current Mission · {html.escape(active_short)}</div>
                <div class="mt-card-title">{html.escape(active_node['concept_name'])}</div>
                <div class="mt-card-body">
                    <strong style="color:{P['text']};">Objective:</strong> {format_chat_html(active_node['learning_objective'])}<br/>
                    <strong style="color:{P['text']};">Task:</strong> {format_chat_html(active_node['starter_prompt'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns([0.78, 0.22], gap="small")
        with p1:
            chosen_preset = st.selectbox(
                "Preset",
                list(CS1_PRESETS.keys()),
                label_visibility="collapsed",
                key="cs1_preset_select",
            )
        with p2:
            if st.button("Load", key="cs1_load_preset", use_container_width=True):
                if CS1_PRESETS[chosen_preset]:
                    st.session_state["editor_code"] = CS1_PRESETS[chosen_preset]
                    st.rerun()

        raw_code = st.text_area(
            "Python Code Editor",
            value=st.session_state.get("editor_code", active_node["starter_code"]),
            height=225,
            key="cs1_code_editor",
            label_visibility="collapsed",
        )
        st.session_state["editor_code"] = raw_code

        student_note = st.text_input(
            "Reasoning note",
            placeholder="Optional note: what do you expect this code to do?",
            label_visibility="collapsed",
            key="cs1_student_note",
        )

        b1, b2 = st.columns([0.68, 0.32], gap="small")
        with b1:
            run_clicked = st.button("Run Diagnosis", type="primary", key="cs1_run_btn", use_container_width=True)
        with b2:
            if st.button("Reset", key="cs1_reset_btn", use_container_width=True):
                st.session_state["editor_code"] = active_node["starter_code"]
                st.rerun()

        if run_clicked:
            with st.spinner("Analyzing AST and verifying mission..."):
                result = api_post(
                    "/api/analyze",
                    {
                        "session_id": session_data["session_id"],
                        "raw_code": raw_code,
                        "student_note": student_note,
                        "pipeline_mode": "CS1",
                    },
                )
            if result:
                st.session_state["last_analysis"] = result
                st.session_state["snapshot"] = result["snapshot"]
                st.session_state["reveal_mental_model"] = False
                trans_type = result["adaptive_transition"]["transition_type"]
                if trans_type == "ADVANCEMENT":
                    st.session_state["editor_code"] = result["snapshot"]["active_node"]["starter_code"]
                st.rerun()

        last_analysis = st.session_state.get("last_analysis")
        if last_analysis:
            ext = last_analysis["extraction"]
            pm = last_analysis["primary_match"]
            mc = last_analysis.get("mission_check", {})
            tr = last_analysis["tutor_response"]
            trans = last_analysis["adaptive_transition"]

            syntax_lbl = "Valid" if ext["syntax_valid"] else "SyntaxError"
            if pm:
                pattern_lbl = pm["misconception_id"]
            elif not mc.get("satisfied", True):
                pattern_lbl = "INCOMPLETE_GOAL"
            else:
                pattern_lbl = "CLEAN_PASS"
            fw_lbl = tr["gate_status"]

            st.markdown(
                f"""
                <div class="mt-strip">
                    <div class="mt-strip-item">
                        <div class="mt-strip-key">AST Syntax</div>
                        <div class="mt-strip-val">{html.escape(syntax_lbl)}</div>
                    </div>
                    <div class="mt-strip-item">
                        <div class="mt-strip-key">Diagnosis</div>
                        <div class="mt-strip-val">{html.escape(pattern_lbl)}</div>
                    </div>
                    <div class="mt-strip-item">
                        <div class="mt-strip-key">Firewall</div>
                        <div class="mt-strip-val">{html.escape(fw_lbl)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if trans["transition_type"] == "REGRESSION":
                frm_s = SHORT_NAMES.get(trans["previous_node_id"], trans["previous_node_id"])
                to_s = SHORT_NAMES.get(trans["active_node_id"], trans["active_node_id"])
                st.markdown(
                    f"""
                    <div class="mt-card mt-card-amber">
                        <div class="mt-card-eyebrow" style="color:{P['amber']};">Adaptive Step-Back</div>
                        <div class="mt-card-body">Stepped back from <strong>{html.escape(frm_s)}</strong> to prerequisite <strong>{html.escape(to_s)}</strong>. Failure counter reset to 0.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif trans["transition_type"] == "ADVANCEMENT":
                frm_s = SHORT_NAMES.get(trans["previous_node_id"], trans["previous_node_id"])
                to_s = SHORT_NAMES.get(trans["active_node_id"], trans["active_node_id"])
                st.markdown(
                    f"""
                    <div class="mt-card mt-card-emerald">
                        <div class="mt-card-eyebrow" style="color:{P['emerald']};">Concept Mastered</div>
                        <div class="mt-card-body">Completed <strong>{html.escape(frm_s)}</strong> and advanced to <strong>{html.escape(to_s)}</strong>.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        latest_misc = next((log for log in dialogue_logs if log.get("detected_misconception_id")), None)
        if latest_misc:
            with st.expander("Mental Model Contrast", expanded=False):
                st.markdown(
                    f"""
                    <div class="mt-card mt-card-amber" style="margin-bottom:8px;">
                        <div class="mt-card-eyebrow" style="color:{P['amber']};">Diagnosed Misconception</div>
                        <div class="mt-card-title">{html.escape(latest_misc.get('misconception_title', ''))}</div>
                        <div class="mt-card-body">{html.escape(latest_misc.get('misconception_description', ''))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                reveal = st.toggle(
                    "Reveal Correct Mental Model",
                    value=st.session_state.get("reveal_mental_model", False),
                    key="cs1_reveal_mm",
                )
                st.session_state["reveal_mental_model"] = reveal
                if reveal:
                    st.markdown(
                        f"""
                        <div class="mt-card mt-card-emerald" style="margin-bottom:0;">
                            <div class="mt-card-eyebrow" style="color:{P['emerald']};">Correct Python Mental Model</div>
                            <div class="mt-card-body">{html.escape(latest_misc.get('correct_mental_model', ''))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with st.expander("Session Events Log", expanded=False):
            if not adaptive_events:
                st.caption("No advancement, step-back, or firewall events recorded yet.")
            else:
                for ev in reversed(adaptive_events[-15:]):
                    st.markdown(f"- **{ev['event_type']}** `{ev['timestamp']}` — {ev['details']}")

    with right_col:
        st.markdown('<div class="mt-chat-header">Tutor Chat</div>', unsafe_allow_html=True)
        chat_box = st.container(height=495, border=True)
        with chat_box:
            if not chat_messages:
                st.caption("LLM ready with active mission context. Ask anything below.")
            else:
                for msg in chat_messages:
                    role = msg.get("role", "assistant")
                    role_lbl = "You" if role == "user" else "MisTrack"
                    cls = "user" if role == "user" else "assistant"
                    st.markdown(
                        f"""
                        <div class="mt-bubble {cls}">
                            <div class="mt-bubble-role">{role_lbl}</div>
                            <div class="mt-bubble-text">{format_chat_html(msg.get('message_text', ''))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with st.form("cs1_chat_form", clear_on_submit=True):
            c_in, c_btn = st.columns([0.74, 0.26], gap="small")
            with c_in:
                user_q = st.text_input(
                    "Follow-up",
                    placeholder="Ask a conceptual question or follow-up...",
                    label_visibility="collapsed",
                    key="cs1_followup_input",
                )
            with c_btn:
                send_clicked = st.form_submit_button("Send", type="primary", use_container_width=True)

            if send_clicked and user_q.strip():
                resp = api_post(
                    "/api/chat",
                    {
                        "session_id": session_data["session_id"],
                        "user_message": user_q.strip(),
                        "pipeline_mode": "CS1",
                    },
                )
                if resp and resp.get("snapshot"):
                    st.session_state["snapshot"] = resp["snapshot"]
                    st.rerun()


# ==============================================================================
# PIPELINE 2: STANDALONE CODE DIAGNOSTIC LAB
# ==============================================================================
def render_diagnostic_lab() -> None:
    diag_snap: dict[str, Any] | None = st.session_state.get("diag_snapshot")

    render_diagnostic_roadmap_svg(diag_snap, P)

    left_col, right_col = st.columns([0.54, 0.46], gap="large")

    with left_col:
        # Clean one-click presets (no wordy boilerplate header card)
        p_cols = st.columns(3, gap="small")
        for idx, (p_label, p_data) in enumerate(DIAGNOSTIC_PRESETS.items()):
            with p_cols[idx]:
                if st.button(p_label, key=f"diag_preset_{idx}", use_container_width=True):
                    st.session_state["diag_problem_input"] = p_data["problem"]
                    st.session_state["diag_code_input"] = p_data["code"]
                    st.session_state["diag_snapshot"] = None
                    st.session_state["diag_verify_result"] = None
                    st.rerun()

        prob_stmt = st.text_input(
            "Problem Statement",
            value=st.session_state.get("diag_problem_input", ""),
            placeholder="Describe what your Python code should do...",
            key="diag_problem_field",
        )
        st.session_state["diag_problem_input"] = prob_stmt

        diag_code = st.text_area(
            "Python Code Block",
            value=st.session_state.get("diag_code_input", ""),
            height=195,
            key="diag_code_field",
        )
        st.session_state["diag_code_input"] = diag_code

        if st.button("Analyze My Code", type="primary", key="diag_analyze_btn", use_container_width=True):
            with st.spinner("Running static AST concept & misconception scan..."):
                started = api_post(
                    "/api/diagnostic/analyze",
                    {
                        "problem_statement": prob_stmt,
                        "raw_code": diag_code,
                        "llm_model": session_data.get("llm_model", DEFAULT_GROQ_MODEL),
                        "use_fallback": False,
                    },
                )
            if started:
                st.session_state["diag_snapshot"] = started
                st.session_state["diag_verify_result"] = None
                st.rerun()

        if diag_snap:
            concepts_data = diag_snap.get("detected_concepts", {})
            dag_nodes = concepts_data.get("dag_nodes", [])
            imports = concepts_data.get("imports", [])
            understood_set = set(diag_snap.get("understood_nodes", []))
            target_nid = diag_snap.get("target_node_id")

            chips_html = []
            for dn in dag_nodes:
                cls = "mt-chip"
                if dn["node_id"] in understood_set:
                    cls += " understood"
                elif dn["node_id"] == target_nid:
                    cls += " target"
                chips_html.append(f'<span class="{cls}">{html.escape(dn["short_name"])}</span>')
            for imp in imports:
                chips_html.append(f'<span class="mt-chip">import {html.escape(imp)}</span>')

            st.markdown(
                f"""
                <div class="mt-card">
                    <div class="mt-card-eyebrow">Detected Concepts & Misconception</div>
                    <div class="mt-card-title">{html.escape(diag_snap.get('misconception_title') or 'Concept Focus')}</div>
                    <div class="mt-card-body">{html.escape(diag_snap.get('misconception_detail') or '')}</div>
                    <div class="mt-chip-row">{"".join(chips_html)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            status = diag_snap.get("status", "diagnosing")

            if status in ("diagnosing", "backtracking"):
                q_obj = diag_snap.get("current_question", {})
                if status == "backtracking" and diag_snap.get("backtrack_history"):
                    last_bt = diag_snap["backtrack_history"][-1]
                    st.markdown(
                        f"""
                        <div class="mt-card mt-card-amber">
                            <div class="mt-card-eyebrow" style="color:{P['amber']};">DAG Backtrack Active</div>
                            <div class="mt-card-body">{html.escape(last_bt.get('reason', ''))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"""
                    <div class="mt-card mt-card-accent">
                        <div class="mt-card-eyebrow">Check Understanding · {html.escape(diag_snap.get('current_check_short_name', ''))}</div>
                        <div class="mt-card-body" style="color:{P['text']}; font-weight:500;">{format_chat_html(q_obj.get('question', ''))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                options = q_obj.get("options", [])
                selected_idx: int | None = None
                if options:
                    choice = st.radio(
                        "Select the best conceptual explanation",
                        options=options,
                        index=None,
                        key=f"diag_radio_{diag_snap['diagnostic_session_id']}_{len(diag_snap.get('logs', []))}",
                    )
                    if choice is not None:
                        selected_idx = options.index(choice)

                free_ans = st.text_input(
                    "Or explain in your own words",
                    placeholder="Type a short conceptual explanation...",
                    key=f"diag_free_{diag_snap['diagnostic_session_id']}_{len(diag_snap.get('logs', []))}",
                )

                if st.button("Submit Answer", type="primary", key="diag_submit_ans_btn", use_container_width=True):
                    if selected_idx is None and not free_ans.strip():
                        st.warning("Select an option or type a brief conceptual explanation first.")
                    else:
                        ans_resp = api_post(
                            f"/api/diagnostic/sessions/{diag_snap['diagnostic_session_id']}/answer",
                            {
                                "user_answer": free_ans.strip(),
                                "selected_option_index": selected_idx,
                            },
                        )
                        if ans_resp and ans_resp.get("snapshot"):
                            st.session_state["diag_snapshot"] = ans_resp["snapshot"]
                            st.rerun()

            elif status in ("completed", "verified"):
                ff = diag_snap.get("final_feedback", {})
                hints_html = "".join(
                    f"<li style='margin-bottom:4px;'>{format_chat_html(h)}</li>"
                    for h in ff.get("targeted_hints", [])
                )
                st.markdown(
                    f"""
                    <div class="mt-card mt-card-emerald">
                        <div class="mt-card-eyebrow" style="color:{P['emerald']};">Final Feedback</div>
                        <div class="mt-card-body" style="color:{P['text']};">
                            <strong>1. Likely Misconception</strong><br/>
                            <span style="color:{P['muted']};">{format_chat_html(ff.get('likely_misconception', ''))}</span><br/><br/>
                            <strong>2. Targeted Hints</strong>
                            <ul style="margin:4px 0 10px 18px; color:{P['muted']};">{hints_html}</ul>
                            <strong>3. Practice Task</strong><br/>
                            <span style="color:{P['muted']};">{format_chat_html(ff.get('practice_task', ''))}</span><br/><br/>
                            <strong>4. Progress Update</strong><br/>
                            <span style="color:{P['muted']};">{format_chat_html(ff.get('progress_update', ''))}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                revised_code = st.text_area(
                    "Revise Your Code & Re-Verify",
                    value=diag_snap.get("submitted_code", ""),
                    height=170,
                    key=f"diag_revise_{diag_snap['diagnostic_session_id']}",
                )
                if st.button("Re-Verify Fix", type="primary", key="diag_reverify_btn", use_container_width=True):
                    v_res = api_post(
                        f"/api/diagnostic/sessions/{diag_snap['diagnostic_session_id']}/verify",
                        {"revised_code": revised_code},
                    )
                    if v_res:
                        st.session_state["diag_verify_result"] = v_res
                        st.session_state["diag_snapshot"] = v_res["snapshot"]
                        st.rerun()

                v_last = st.session_state.get("diag_verify_result")
                if v_last:
                    cls = "mt-card-emerald" if v_last.get("verified") else "mt-card-amber"
                    col = P["emerald"] if v_last.get("verified") else P["amber"]
                    lbl = "Fix Verified" if v_last.get("verified") else "Still Needs Adjustment"
                    st.markdown(
                        f"""
                        <div class="mt-card {cls}">
                            <div class="mt-card-eyebrow" style="color:{col};">{lbl}</div>
                            <div class="mt-card-body">{format_chat_html(v_last.get('message', ''))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with right_col:
        st.markdown('<div class="mt-chat-header">Diagnostic Chat</div>', unsafe_allow_html=True)
        d_chat_box = st.container(height=495, border=True)
        with d_chat_box:
            d_chats = diag_snap.get("chat_messages", []) if diag_snap else st.session_state.get("diag_pre_chat", [])
            if not d_chats:
                st.caption("LLM ready with your workspace context. Ask anything below.")
            else:
                for cm in d_chats:
                    role = cm.get("role", "assistant")
                    cls = "user" if role == "user" else "assistant"
                    lbl = "You" if role == "user" else "MisTrack"
                    st.markdown(
                        f"""
                        <div class="mt-bubble {cls}">
                            <div class="mt-bubble-role">{lbl}</div>
                            <div class="mt-bubble-text">{format_chat_html(cm.get('message_text', ''))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with st.form("diag_chat_form", clear_on_submit=True):
            dc_in, dc_btn = st.columns([0.74, 0.26], gap="small")
            with dc_in:
                d_user_q = st.text_input(
                    "Diagnostic chat",
                    placeholder="Ask anything about Python or your code...",
                    label_visibility="collapsed",
                    key="diag_followup_input",
                )
            with dc_btn:
                d_send = st.form_submit_button(
                    "Send",
                    type="primary",
                    use_container_width=True,
                )

            if d_send and d_user_q.strip():
                chat_payload: dict[str, Any] = {
                    "session_id": session_data["session_id"],
                    "user_message": d_user_q.strip(),
                    "pipeline_mode": "DIAGNOSTIC_LAB",
                    "problem_statement": prob_stmt,
                    "raw_code": diag_code,
                }
                if diag_snap:
                    chat_payload["diagnostic_session_id"] = diag_snap["diagnostic_session_id"]
                resp = api_post("/api/chat", chat_payload)
                if resp:
                    if diag_snap:
                        refreshed = api_get(f"/api/diagnostic/sessions/{diag_snap['diagnostic_session_id']}")
                        if refreshed:
                            st.session_state["diag_snapshot"] = refreshed
                    else:
                        st.session_state["diag_pre_chat"] = resp.get("chat_messages", [])
                    st.rerun()


# ---------------- DISPATCH ACTIVE PIPELINE ----------------
with main_col:
    if st.session_state["active_pipeline"] == "Core CS1":
        render_core_cs1()
    else:
        render_diagnostic_lab()
