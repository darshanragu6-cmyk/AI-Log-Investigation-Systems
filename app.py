import os
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# groq is optional -- the app must still run (minus the LLM button)
# even if this import fails, e.g. if the package wasn't installed correctly.
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

st.set_page_config(
    page_title="AI Log Investigation System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED_COLUMNS = ["ip", "user", "event_type"]

# Groq deprecated llama-3.1-8b-instant / llama-3.3-70b-versatile.
# Current recommended general-purpose model as of this writing:
GROQ_MODEL = "openai/gpt-oss-20b"

# -----------------------------
# Global styling — HUD / ops-console theme
# -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Rajdhani:wght@500;600;700&family=Share+Tech+Mono&display=swap');

    :root {
        --void: #05070d;
        --panel: #0d1424;
        --panel-edge: #1c2740;
        --cyan: #00e5ff;
        --magenta: #ff2f92;
        --amber: #ffa733;
        --violet: #7c4dff;
        --text: #dce8ff;
        --muted: #7d8bab;
    }

    /* ---- base canvas ---- */
    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(0,229,255,0.07), transparent 40%),
            radial-gradient(circle at 85% 15%, rgba(124,77,255,0.08), transparent 45%),
            var(--void);
        color: var(--text);
        font-family: 'Rajdhani', sans-serif;
    }
    .main .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
    h1, h2, h3 { font-family: 'Orbitron', sans-serif; color: var(--text); }
    p, span, div, label { font-family: 'Rajdhani', sans-serif; }
    code, .stCode, .stCodeBlock { font-family: 'Share Tech Mono', monospace !important; }

    /* ---- header console ---- */
    .app-header {
        position: relative;
        display: flex; align-items: center; gap: 1.1rem;
        padding: 1.3rem 1.8rem; margin-bottom: 1.8rem;
        background: linear-gradient(120deg, rgba(13,20,36,0.95), rgba(13,20,36,0.75));
        border: 1px solid var(--panel-edge);
        clip-path: polygon(0 0, 96% 0, 100% 30%, 100% 100%, 4% 100%, 0 70%);
        box-shadow: 0 0 0 1px rgba(0,229,255,0.08), 0 0 30px rgba(0,229,255,0.08);
    }
    .app-header::after {
        content: ""; position: absolute; left: 0; right: 0; bottom: -1px; height: 2px;
        background: linear-gradient(90deg, transparent, var(--cyan), transparent);
        animation: scan 3.2s linear infinite;
    }
    @keyframes scan { 0% { opacity: .2; } 50% { opacity: 1; } 100% { opacity: .2; } }
    .app-header .icon {
        font-size: 2rem; padding: 0.5rem 0.7rem; border: 1px solid var(--cyan);
        color: var(--cyan); text-shadow: 0 0 10px var(--cyan);
        clip-path: polygon(0 0, 100% 0, 100% 78%, 78% 100%, 0 100%);
        background: rgba(0,229,255,0.06);
    }
    .app-header h1 {
        color: #fff; font-size: 1.5rem; margin: 0; font-weight: 800;
        letter-spacing: 0.04em; text-transform: uppercase;
    }
    .app-header p {
        color: var(--muted); margin: 0.3rem 0 0 0; font-size: 0.92rem;
        font-family: 'Share Tech Mono', monospace; letter-spacing: 0.01em;
    }

    /* ---- metric cards ---- */
    div[data-testid="stMetric"] {
        background: linear-gradient(160deg, rgba(28,39,64,0.55), rgba(13,20,36,0.9));
        border: 1px solid var(--panel-edge); border-top: 2px solid var(--cyan);
        clip-path: polygon(0 0, 100% 0, 100% 88%, 90% 100%, 0 100%);
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        font-family: 'Share Tech Mono', monospace; text-transform: uppercase;
        font-size: 0.72rem; letter-spacing: 0.08em; color: var(--muted) !important;
    }
    div[data-testid="stMetricValue"] {
        color: var(--cyan) !important; font-family: 'Orbitron', sans-serif;
        text-shadow: 0 0 12px rgba(0,229,255,0.5);
    }

    /* ---- section titles ---- */
    .section-title {
        font-family: 'Orbitron', sans-serif; font-size: 0.95rem; font-weight: 700;
        color: var(--text); text-transform: uppercase; letter-spacing: 0.06em;
        margin: 1.3rem 0 0.7rem 0; padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--panel-edge);
        display: flex; align-items: center; gap: 0.5rem;
    }
    .section-title::before {
        content: ""; width: 8px; height: 8px; background: var(--cyan);
        box-shadow: 0 0 8px var(--cyan); display: inline-block;
    }

    /* ---- badges ---- */
    .badge {
        display: inline-block; padding: 0.25rem 0.75rem;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        clip-path: polygon(8px 0, 100% 0, 100% 100%, 0 100%, 0 8px);
    }
    .badge-high { background: rgba(255,47,146,0.12); color: var(--magenta); border: 1px solid var(--magenta); text-shadow: 0 0 8px rgba(255,47,146,0.6); }
    .badge-med  { background: rgba(255,167,51,0.12); color: var(--amber); border: 1px solid var(--amber); }
    .badge-low  { background: rgba(0,229,255,0.1); color: var(--cyan); border: 1px solid var(--cyan); }
    .badge-clear{ background: rgba(0,229,255,0.08); color: var(--cyan); border: 1px solid var(--cyan); }

    /* ---- incident / clear cards ---- */
    .incident-card {
        position: relative;
        border: 1px solid rgba(255,47,146,0.35);
        background: linear-gradient(160deg, rgba(255,47,146,0.06), rgba(13,20,36,0.9));
        clip-path: polygon(0 0, 96% 0, 100% 24%, 100% 100%, 4% 100%, 0 76%);
        padding: 1.15rem 1.4rem; margin-top: 0.6rem;
        box-shadow: 0 0 24px rgba(255,47,146,0.08);
    }
    .incident-card .row { display: flex; justify-content: space-between; margin: 0.4rem 0; }
    .incident-card .label {
        color: var(--muted); font-size: 0.75rem; text-transform: uppercase;
        letter-spacing: 0.06em; font-family: 'Share Tech Mono', monospace;
    }
    .incident-card .value { color: var(--text); font-weight: 600; font-size: 0.92rem; }

    .clear-card {
        border: 1px solid rgba(0,229,255,0.3);
        background: linear-gradient(160deg, rgba(0,229,255,0.05), rgba(13,20,36,0.9));
        clip-path: polygon(0 0, 96% 0, 100% 24%, 100% 100%, 4% 100%, 0 76%);
        padding: 1rem 1.4rem; margin-top: 0.6rem; color: var(--cyan); font-weight: 600;
        font-family: 'Share Tech Mono', monospace; letter-spacing: 0.02em;
    }

    .knowledge-box {
        border-left: 3px solid var(--violet);
        background: linear-gradient(90deg, rgba(124,77,255,0.08), transparent);
        padding: 0.85rem 1.1rem; margin-top: 0.5rem; font-size: 0.9rem; color: var(--text);
    }
    .knowledge-box strong { color: var(--violet); }

    /* ---- sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070a12, #0a0f1c);
        border-right: 1px solid var(--panel-edge);
    }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        font-family: 'Orbitron', sans-serif; font-size: 0.85rem; text-transform: uppercase;
        letter-spacing: 0.06em; color: var(--cyan);
    }

    /* ---- tabs ---- */
    button[data-baseweb="tab"] {
        font-family: 'Orbitron', sans-serif; font-size: 0.78rem;
        text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted);
    }
    button[data-baseweb="tab"][aria-selected="true"] { color: var(--cyan) !important; }
    div[data-baseweb="tab-highlight"] { background-color: var(--cyan) !important; box-shadow: 0 0 8px var(--cyan); }
    div[data-baseweb="tab-border"] { background-color: var(--panel-edge) !important; }

    /* ---- dataframes ---- */
    div[data-testid="stDataFrame"] { border: 1px solid var(--panel-edge); }

    /* ---- text inputs (e.g. Groq API key field) ---- */
    section[data-testid="stSidebar"] input[type="password"],
    section[data-testid="stSidebar"] input[type="text"] {
        background: rgba(5,7,13,0.85); border: 1px solid var(--panel-edge);
        color: var(--text); font-family: 'Share Tech Mono', monospace;
    }
    section[data-testid="stSidebar"] input[type="password"]:focus,
    section[data-testid="stSidebar"] input[type="text"]:focus {
        border-color: var(--cyan); box-shadow: 0 0 8px rgba(0,229,255,0.35);
    }

    /* ---- buttons ---- */
    .stButton button {
        font-family: 'Orbitron', sans-serif; font-size: 0.78rem; text-transform: uppercase;
        letter-spacing: 0.05em; background: rgba(124,77,255,0.12); color: var(--violet);
        border: 1px solid var(--violet); clip-path: polygon(6px 0, 100% 0, 100% 100%, 0 100%, 0 6px);
    }
    .stButton button:hover { background: rgba(124,77,255,0.25); color: #fff; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="app-header">
        <div class="icon">◈</div>
        <div>
            <h1>AI Log Investigation System</h1>
            <p>// UPLOAD SSH LOGS — DETECT ANOMALIES — AI-ASSISTED THREAT EXPLANATION</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar: upload + settings
# -----------------------------
with st.sidebar:
    st.header("📁 Upload")
    file = st.file_uploader("SSH Log CSV", type=["csv"], label_visibility="collapsed")
    st.caption("Required columns: `ip`, `user`, `event_type`")

    st.divider()
    st.header("⚙️ Settings")
    suspicious_threshold = st.slider(
        "Suspicious IP threshold (events)", min_value=3, max_value=50, value=10, step=1,
        help="An IP with at least this many events is flagged as suspicious.",
    )

    st.divider()
    if GROQ_AVAILABLE:
        st.success("Groq LLM module available")
    else:
        st.warning("Groq module not installed — LLM explanation disabled")

    st.divider()
    st.header("🔑 Groq API Key")
    groq_key_input = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        label_visibility="collapsed",
        help=(
            "Paste your own Groq API key to use the LLM explanation feature. "
            "Get one free at console.groq.com/keys. Your key is only kept for "
            "this session and is never written to disk or logged."
        ),
        key="groq_api_key_input",
    )
    if groq_key_input:
        st.caption("✅ Using the key entered above for this session.")
    else:
        st.caption("No key entered — will fall back to the app's GROQ_API_KEY secret, if set.")

if not file:
    st.info("👈 Upload a CSV from the sidebar to begin. It needs at least these columns: **ip, user, event_type**")
    st.stop()

try:
    df = pd.read_csv(file)
except Exception as e:
    st.error(f"Could not read this file as CSV: {e}")
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing_cols:
    st.error(
        f"This CSV is missing required column(s): {', '.join(missing_cols)}. "
        f"Found columns: {', '.join(df.columns)}"
    )
    st.stop()

st.toast("Log file loaded successfully!", icon="✅")

# -----------------------------
# Basic information
# -----------------------------
login_logs = df[df["event_type"].astype(str).str.lower() == "login"]

ip_counts = df["ip"].value_counts()
suspicious_ips = ip_counts[ip_counts >= suspicious_threshold]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Logs", len(df))
col2.metric("Unique IPs", df["ip"].nunique())
col3.metric("Unique Users", df["user"].nunique())
col4.metric("Login Events", len(login_logs))

# -----------------------------
# Tabs for the rest of the analysis
# -----------------------------
tab_overview, tab_ml, tab_investigation, tab_raw = st.tabs(
    ["🚨 Suspicious IPs", "🤖 ML Anomaly Detection", "🔍 Investigation", "📄 Raw Logs"]
)

# --- Tab 1: Suspicious IPs ---
with tab_overview:
    st.markdown('<div class="section-title">Suspicious IP Activity</div>', unsafe_allow_html=True)
    if len(suspicious_ips) > 0:
        suspicious_df = (
            suspicious_ips.rename_axis("ip").reset_index(name="event_count")
        )
        st.dataframe(
            suspicious_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.markdown(
            '<div class="clear-card">✅ No highly active IPs detected at the current threshold.</div>',
            unsafe_allow_html=True,
        )

# --- Tab 2: ML Anomaly Detection ---
with tab_ml:
    st.markdown('<div class="section-title">Random Forest Anomaly Detection</div>', unsafe_allow_html=True)

    features = pd.DataFrame()
    features["ip_count"] = df["ip"].map(df["ip"].value_counts())
    features["user_count"] = df["user"].map(df["user"].value_counts())

    # Random Forest is supervised, so we bootstrap a simple label:
    # events from a high-activity IP (>=threshold events) are treated as
    # "suspicious" training examples, everything else as "normal".
    labels = (features["ip_count"] >= suspicious_threshold).astype(int)

    if labels.nunique() < 2:
        st.info(
            "All sessions fall into a single risk category with the current "
            "threshold, so the Random Forest has nothing to distinguish. "
            "Anomaly detection is skipped for this file."
        )
        df["anomaly"] = 0
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(features, labels)
        df["anomaly"] = model.predict(features)

    anomalies = df[df["anomaly"] == 1]

    m1, m2 = st.columns(2)
    m1.metric("Anomalous Events", len(anomalies))
    m2.metric("Anomaly Rate", f"{(len(anomalies) / len(df) * 100):.1f}%" if len(df) else "0%")

    if len(anomalies) > 0:
        with st.expander("View flagged anomalous events", expanded=False):
            st.dataframe(anomalies, use_container_width=True, hide_index=True)

# -----------------------------
# RAG: small security knowledge base
# -----------------------------
KNOWLEDGE_BASE = {
    "bruteforce": "Repeated login attempts from one IP against common "
                   "usernames/passwords indicate automated credential "
                   "brute-forcing, often from a botnet.",
    "scanning": "A high number of connect events with few or no "
                "successful logins usually means automated port "
                "scanning / reconnaissance, not a targeted attack.",
    "root": "Repeated attempts against the 'root' account specifically "
            "suggest attackers targeting default administrative access.",
    "default": "No specific pattern matched strongly; treat as general "
                "suspicious activity pending manual review.",
}


def retrieve_knowledge(top_ip_events: pd.DataFrame) -> str:
    users_seen = top_ip_events["user"].astype(str).str.lower().tolist()
    event_types = top_ip_events["event_type"].astype(str).str.lower().tolist()

    if "root" in users_seen:
        return KNOWLEDGE_BASE["root"]
    if event_types.count("login") == 0:
        return KNOWLEDGE_BASE["scanning"]
    if event_types.count("login") >= 5:
        return KNOWLEDGE_BASE["bruteforce"]
    return KNOWLEDGE_BASE["default"]


# --- Tab 3: Investigation ---
with tab_investigation:
    st.markdown('<div class="section-title">Investigation Result</div>', unsafe_allow_html=True)

    if len(suspicious_ips) > 0:
        top_ip = suspicious_ips.index[0]
        count = suspicious_ips.iloc[0]
        top_ip_events = df[df["ip"] == top_ip]
        knowledge = retrieve_knowledge(top_ip_events)

        st.markdown(
            f"""
            <div class="incident-card">
                <div class="row"><span class="label">◤ Potential Incident</span>
                    <span class="badge badge-high">High Severity</span></div>
                <div class="row"><span class="label">Suspicious IP</span><span class="value">{top_ip}</span></div>
                <div class="row"><span class="label">Activity Count</span><span class="value">{count} events</span></div>
                <div class="row"><span class="label">Likely Cause</span><span class="value">Possible automated scanning or brute-force behavior</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="knowledge-box">📚 <strong>Retrieved knowledge (RAG):</strong><br>{knowledge}</div>',
            unsafe_allow_html=True,
        )

        # -----------------------------
        # LLM: explain the incident (via Groq)
        # -----------------------------
        st.markdown('<div class="section-title">🧠 LLM Explanation (Groq)</div>', unsafe_allow_html=True)

        if not GROQ_AVAILABLE:
            st.info(
                "The `groq` package isn't installed, so the LLM explanation "
                "step is unavailable. Everything else on this page still "
                "works. Add `groq` to requirements.txt to enable it."
            )
        elif st.button("✨ Explain this incident with LLM", type="primary"):
            # Priority: key typed into the sidebar this session > GROQ_API_KEY
            # secret (Streamlit Cloud) / env var (local). Never persisted to disk.
            api_key = st.session_state.get("groq_api_key_input") or os.environ.get("GROQ_API_KEY")

            prompt = f"""You are a security analyst assistant. Explain this
SSH honeypot incident in 3-4 simple sentences and give a risk verdict
(Low/Medium/High).

Suspicious IP: {top_ip}
Number of events from this IP: {count}
Relevant background knowledge: {knowledge}
"""

            if not api_key:
                st.error(
                    "No Groq API key available. Either paste one into the "
                    "**Groq API Key** field in the sidebar, or — on Streamlit "
                    "Cloud — add it under your app's Settings → Secrets as:\n"
                    'GROQ_API_KEY = "gsk_..."\n'
                    "Showing the prompt instead:"
                )
                st.code(prompt)
            else:
                try:
                    with st.spinner("Asking the model..."):
                        client = Groq(api_key=api_key)
                        response = client.chat.completions.create(
                            model=GROQ_MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=300,
                        )
                    st.success(response.choices[0].message.content)
                except Exception as e:
                    st.error(f"LLM call failed: {e}")

    else:
        st.markdown(
            '<div class="clear-card">✅ No major suspicious activity detected.</div>',
            unsafe_allow_html=True,
        )

# --- Tab 4: Raw logs ---
with tab_raw:
    st.markdown('<div class="section-title">All Log Entries</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
