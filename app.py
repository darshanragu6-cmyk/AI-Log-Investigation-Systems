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

st.set_page_config(page_title="AI Log Investigation System", layout="wide")
st.title("🔐 AI Log Investigation System")

REQUIRED_COLUMNS = ["ip", "user", "event_type"]

# Groq deprecated llama-3.1-8b-instant / llama-3.3-70b-versatile.
# Current recommended general-purpose model as of this writing:
GROQ_MODEL = "openai/gpt-oss-20b"

# -----------------------------
# Upload dataset
# -----------------------------
file = st.file_uploader(
    "Upload SSH Log CSV",
    type=["csv"]
)

if file:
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

    st.success("Log file loaded successfully!")

    # -----------------------------
    # Basic information
    # -----------------------------
    st.subheader("📊 Log Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Logs", len(df))
    col2.metric("Unique IPs", df["ip"].nunique())
    col3.metric("Unique Users", df["user"].nunique())

    # -----------------------------
    # Login activity
    # -----------------------------
    login_logs = df[
        df["event_type"].astype(str).str.lower() == "login"
    ]
    st.subheader("🔑 Login Activity")
    st.write("Total login events:", len(login_logs))

    # -----------------------------
    # Find suspicious IPs
    # -----------------------------
    ip_counts = df["ip"].value_counts()
    suspicious_ips = ip_counts[ip_counts >= 10]

    st.subheader("🚨 Suspicious IPs")
    if len(suspicious_ips) > 0:
        suspicious_df = suspicious_ips.reset_index()
        # reset_index() always yields exactly two columns in order --
        # naming them positionally avoids pandas-version differences
        # (older pandas: ["index", "ip"], newer pandas: ["ip", "count"]).
        suspicious_df.columns = ["ip", "event_count"]
        st.dataframe(suspicious_df)
    else:
        st.success("No highly active IPs detected.")

    # -----------------------------
    # ML Anomaly Detection (Random Forest)
    # -----------------------------
    st.subheader("🤖 ML Anomaly Detection")

    features = pd.DataFrame()
    features["ip_count"] = df["ip"].map(df["ip"].value_counts())
    features["user_count"] = df["user"].map(df["user"].value_counts())

    # Random Forest is supervised, so we bootstrap a simple label:
    # events from a high-activity IP (>=10 events) are treated as
    # "suspicious" training examples, everything else as "normal".
    labels = (features["ip_count"] >= 10).astype(int)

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
    st.write("Anomalous events:", len(anomalies))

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

    # -----------------------------
    # Investigation
    # -----------------------------
    st.subheader("🔍 Investigation Result")
    if len(suspicious_ips) > 0:
        top_ip = suspicious_ips.index[0]
        count = suspicious_ips.iloc[0]
        top_ip_events = df[df["ip"] == top_ip]
        knowledge = retrieve_knowledge(top_ip_events)

        st.warning(
            f"""
            **Potential Incident:** Suspicious SSH activity

            **Suspicious IP:** {top_ip}

            **Activity Count:** {count} events

            **Likely Cause:** Possible automated scanning or brute-force behavior

            **Severity:** HIGH
            """
        )

        st.write("**📚 Retrieved knowledge (RAG):**", knowledge)

        # -----------------------------
        # LLM: explain the incident (via Groq)
        # -----------------------------
        st.subheader("🧠 LLM Explanation (Groq)")

        if not GROQ_AVAILABLE:
            st.info(
                "The `groq` package isn't installed, so the LLM explanation "
                "step is unavailable. Everything else on this page still "
                "works. Add `groq` to requirements.txt to enable it."
            )
        elif st.button("Explain this incident with LLM"):
            api_key = os.environ.get("GROQ_API_KEY")

            prompt = f"""You are a security analyst assistant. Explain this
SSH honeypot incident in 3-4 simple sentences and give a risk verdict
(Low/Medium/High).

Suspicious IP: {top_ip}
Number of events from this IP: {count}
Relevant background knowledge: {knowledge}
"""

            if not api_key:
                st.error(
                    "No GROQ_API_KEY set. On Streamlit Cloud, add it under "
                    "your app's Settings -> Secrets as:\n"
                    'GROQ_API_KEY = "gsk_..."\n'
                    "Showing the prompt instead:"
                )
                st.code(prompt)
            else:
                try:
                    client = Groq(api_key=api_key)
                    response = client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=300,
                    )
                    st.write(response.choices[0].message.content)
                except Exception as e:
                    st.error(f"LLM call failed: {e}")

    else:
        st.success("No major suspicious activity detected.")

    # -----------------------------
    # Show logs
    # -----------------------------
    with st.expander("View Logs"):
        st.dataframe(df, use_container_width=True)
else:
    st.info("Upload a CSV with at least these columns: ip, user, event_type")
