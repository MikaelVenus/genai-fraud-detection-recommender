"""
Production Hybrid Fraud Operations & Human-in-the-Loop (HITL) Triage App
Run with: streamlit run fraud_ops_app.py
"""

import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# --- Page & Environment Setup ---
st.set_page_config(
    page_title="Hybrid Fraud Ops — ML + Gemini AI + HITL",
    page_icon="🛡️",
    layout="wide",
)

load_dotenv()

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CONTEXT_CSV_PATH = ARTIFACTS_DIR / "app_context_transactions.csv"
AUDIT_LOG_PATH = ARTIFACTS_DIR / "hitl_audit_log.csv"
SUMMARY_JSON_PATH = ARTIFACTS_DIR / "pipeline_summary.json"

SEMANTIC_COLS = ["trans_date_trans_time", "merchant", "category", "amt", "city", "state", "job"]
ML_NUM_FEATURES = ["amt", "amt_zscore", "mins_since_last_tx", "hour", "is_night_tx", "distance_from_home", "cust_tx_count"]
ML_CAT_FEATURES = ["category", "state"]
ML_FEATURES = ML_NUM_FEATURES + ML_CAT_FEATURES

MODEL_PRICING = {
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "gemini-3.8-flash":      {"input": 0.75, "output": 3.75},
    "gemini-4-hydrogen":     {"input": 1.50, "output": 7.50},
}


# --- Pydantic Schema (Matches Notebook 03) ---
class ProductionFraudDecision(BaseModel):
    ai_verdict: Literal["REJECT_FRAUD", "TRUST_LEGIT"] = Field(
        description="REJECT_FRAUD to block suspected fraud, or TRUST_LEGIT to approve a false positive"
    )
    certainty_score: int = Field(
        ge=0,
        le=100,
        description=(
            "Calibrated confidence 0-100. Use >=85 only when evidence is overwhelming. "
            "Use 40-79 when signals are mixed or borderline so a human analyst reviews the case."
        ),
    )
    baseline_summary: str = Field(
        description="1 sentence summarizing the customer's normal spending amount, hours, and location"
    )
    triggered_signals: list[str] = Field(
        description="Concise list of risk or trust signals observed"
    )
    explanation_logic: list[str] = Field(
        description="3 to 4 ordered investigative steps explaining why to REJECT_FRAUD or TRUST_LEGIT"
    )
    escalation_reason: str = Field(
        description="What a human analyst should verify if certainty_score < threshold, else 'High certainty - auto-resolvable'"
    )
    recommended_tier0_rule: str = Field(
        description="Actionable Python/SQL rule to feed back into Tier 0"
    )


# --- Helper Functions ---
def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_PREMIUM_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Missing API key. Set GEMINI_PREMIUM_API_KEY or GEMINI_API_KEY in your .env file.")
        st.stop()
    return genai.Client(api_key=api_key)


def track_cost_exact(model: str, usage) -> float:
    rates = MODEL_PRICING.get(model, {"input": 1.50, "output": 7.50})
    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
        getattr(usage, "thoughts_token_count", 0) or 0
    )
    return (in_tok / 1_000_000) * rates["input"] + (out_tok / 1_000_000) * rates["output"]


def generate_with_retry(client: genai.Client, model: str, contents: str, config, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if getattr(e, "code", None) not in (429, 500, 503, 504) or attempt == max_retries - 1:
                raise
            time.sleep((2 ** attempt) + random.uniform(0.2, 1.0))


def route_decision(decision: ProductionFraudDecision, certainty_threshold: int) -> str:
    if decision.certainty_score < certainty_threshold:
        return "ESCALATE_HUMAN"
    return "AUTO_REJECT" if decision.ai_verdict == "REJECT_FRAUD" else "AUTO_TRUST"


@st.cache_data(show_spinner=False)
def load_or_build_context_data() -> tuple[pd.DataFrame, dict]:
    """Loads exported artifacts from Notebook 03, or builds a fast ML-scored queue directly from fraudTest.csv."""
    meta = {}
    if SUMMARY_JSON_PATH.exists():
        meta = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))

    if CONTEXT_CSV_PATH.exists():
        df = pd.read_csv(CONTEXT_CSV_PATH)
        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
        return df, meta

    # Fallback: build directly from fraudTest.csv if Notebook 03 has not exported artifacts yet
    candidates = [Path("fraud_dataset/fraudTest.csv"), Path("../fraud_dataset/fraudTest.csv")]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        return pd.DataFrame(), meta

    raw = pd.read_csv(data_path)
    if "Unnamed: 0" in raw.columns:
        raw = raw.drop(columns=["Unnamed: 0"])
    raw["trans_date_trans_time"] = pd.to_datetime(raw["trans_date_trans_time"])
    raw = raw.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)

    cutoff_ts = raw["trans_date_trans_time"].quantile(0.70)
    g_mean = float(raw.loc[raw["trans_date_trans_time"] <= cutoff_ts, "amt"].mean())
    g_std = float(raw.loc[raw["trans_date_trans_time"] <= cutoff_ts, "amt"].std() or 1.0)

    grp = raw.groupby("cc_num", sort=False)
    prior_cnt = grp.cumcount()
    prior_sum = grp["amt"].cumsum() - raw["amt"]
    prior_sq_sum = (raw["amt"] ** 2).groupby(raw["cc_num"], sort=False).cumsum() - (raw["amt"] ** 2)
    prior_mean = np.where(prior_cnt > 0, prior_sum / np.maximum(prior_cnt, 1), g_mean)
    prior_var = np.where(
        prior_cnt > 1,
        np.maximum(0.0, (prior_sq_sum / np.maximum(prior_cnt, 1)) - (prior_mean ** 2)),
        g_std ** 2,
    )
    prior_std = np.where(np.sqrt(prior_var) > 1e-3, np.sqrt(prior_var), g_std)

    raw["cust_tx_count"] = prior_cnt
    raw["amt_zscore"] = (raw["amt"] - prior_mean) / prior_std
    raw["mins_since_last_tx"] = grp["trans_date_trans_time"].diff().dt.total_seconds().div(60).fillna(9999.0)
    raw["hour"] = raw["trans_date_trans_time"].dt.hour
    raw["is_night_tx"] = raw["hour"].between(0, 4).astype(int)
    raw["distance_from_home"] = np.sqrt((raw["lat"] - raw["merch_lat"]) ** 2 + (raw["long"] - raw["merch_long"]) ** 2)

    train_part = raw[raw["trans_date_trans_time"] <= cutoff_ts]
    test_part = raw[raw["trans_date_trans_time"] > cutoff_ts].copy()

    pre = ColumnTransformer([
        ("num", "passthrough", ML_NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ML_CAT_FEATURES),
    ])
    pipe = Pipeline([
        ("prep", pre),
        ("clf", HistGradientBoostingClassifier(max_iter=150, max_depth=6, class_weight={0: 1.0, 1: 30.0}, random_state=42)),
    ])
    pipe.fit(train_part[ML_FEATURES], train_part["is_fraud"].astype(int))

    test_part["ml_fraud_prob"] = pipe.predict_proba(test_part[ML_FEATURES])[:, 1]
    test_part["ml_pred"] = (test_part["ml_fraud_prob"] >= 0.50).astype(int)
    test_part["row_id"] = test_part.index

    flagged_ccs = test_part.loc[test_part["ml_pred"] == 1, "cc_num"].unique()
    ctx = test_part[test_part["cc_num"].isin(flagged_ccs)].copy()
    ctx.to_csv(CONTEXT_CSV_PATH, index=False)

    meta = {
        "tier0_metrics": {
            "total_test_tx": int(len(test_part)),
            "ml_flagged_tx": int(test_part["ml_pred"].sum()),
            "ml_flagged_rate": float(test_part["ml_pred"].mean()),
        },
        "avg_ai_cost_per_tx_usd": 0.005,
    }
    return ctx, meta


def append_audit_log(entry: dict) -> None:
    new_df = pd.DataFrame([entry])
    if AUDIT_LOG_PATH.exists():
        existing = pd.read_csv(AUDIT_LOG_PATH)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(AUDIT_LOG_PATH, index=False)


def load_audit_log() -> pd.DataFrame:
    if AUDIT_LOG_PATH.exists():
        return pd.read_csv(AUDIT_LOG_PATH)
    return pd.DataFrame(
        columns=[
            "timestamp_utc", "row_id", "cc_num", "amt", "category", "ml_fraud_prob",
            "ai_verdict", "certainty_score", "routing_action", "final_decision",
            "decided_by", "analyst_notes", "call_cost_usd", "dataset_is_fraud",
        ]
    )


def build_customer_timeline_chart(window_df: pd.DataFrame) -> go.Figure:
    prior_df = window_df.iloc[:-1]
    target_row = window_df.iloc[-1]
    baseline_med = float(prior_df["amt"].median()) if len(prior_df) > 0 else float(target_row["amt"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=window_df["tx_id"],
            y=window_df["amt"],
            mode="lines+markers",
            name="Customer Sequence",
            line=dict(color="#6c91b8", width=2),
            marker=dict(size=9, color="#4a7fb0"),
            text=window_df["category"] + " | " + window_df["trans_date_trans_time"],
            hovertemplate="%{x}<br>$%{y:,.2f}<br>%{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_row["tx_id"]],
            y=[target_row["amt"]],
            mode="markers+text",
            name="TARGET_FLAGGED_TX (ML Alert)",
            marker=dict(size=18, color="#d9534f", line=dict(color="#7a0000", width=2)),
            text=["!"],
            textfont=dict(color="white", size=12),
            textposition="middle center",
            hovertemplate=f"TARGET {target_row['tx_id']}<br>${target_row['amt']:,.2f}<br>{target_row['category']}<extra></extra>",
        )
    )
    fig.add_hline(
        y=baseline_med,
        line_dash="dash",
        line_color="#2e7d4f",
        annotation_text=f"Prior Median Baseline (${baseline_med:,.2f})",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Customer Chronological Spending Window (Ending at ML-Flagged Transaction)",
        xaxis_title="Chronological Transaction ID",
        yaxis_title="Amount (USD)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# --- Sidebar Controls ---
st.sidebar.title("⚙️ Production Policy")
model_choice = st.sidebar.selectbox(
    "Tier 1 Gemini Analyst Model",
    options=["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.1-flash-lite"],
    index=0,
)
certainty_threshold = st.sidebar.slider(
    "Auto-Decision Certainty Threshold (%)",
    min_value=50,
    max_value=99,
    value=80,
    step=1,
    help="Cases with AI certainty below this threshold automatically escalate to a Human Analyst.",
)
thinking_level = st.sidebar.selectbox("Gemini Thinking Level", options=["low", "medium"], index=0)
reveal_ground_truth = st.sidebar.checkbox("Reveal Dataset Ground Truth (Post-Audit Demo Mode)", value=False)

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Routing Policy**\n"
    f"- Certainty ≥ **{certainty_threshold}%** → Auto-Resolve (`AUTO_REJECT` / `AUTO_TRUST`)\n"
    f"- Certainty < **{certainty_threshold}%** → **Escalate to Human Analyst**"
)

# --- Main Header ---
st.title("🛡️ Hybrid Fraud Operations Console (ML + Gemini AI + HITL)")
st.caption(
    "Tier 0 Supervised ML filters clean volume at $0 -> Tier 1 Gemini analyzes ML-flagged fraud throughput -> "
    "Low-certainty alerts escalate to Human-in-the-Loop review."
)

context_df, pipeline_meta = load_or_build_context_data()
if context_df.empty:
    st.error(
        "No dataset or exported artifacts found. Run `03_production_hybrid_fraud_pipeline.ipynb` first "
        "or place `fraudTest.csv` inside `fraud_dataset/`."
    )
    st.stop()

flagged_df = context_df[context_df["ml_pred"] == 1].sort_values("ml_fraud_prob", ascending=False).copy()

tab_triage, tab_economics = st.tabs(["🔍 Live Fraud Triage & HITL Console", "💰 Cost Economics & Audit Log"])

# =============================================================================
# TAB 1: LIVE FRAUD TRIAGE & HUMAN-IN-THE-LOOP ESCALATION
# =============================================================================
with tab_triage:
    col_f1, col_f2, col_f3 = st.columns([1.2, 1.2, 1.6])
    with col_f1:
        categories = ["All"] + sorted(flagged_df["category"].dropna().unique().tolist())
        selected_cat = st.selectbox("Filter Category", categories)
    with col_f2:
        min_prob = st.slider("Min Tier 0 ML Probability", 0.50, 0.99, 0.50, 0.01)
    with col_f3:
        st.metric("ML-Flagged Throughput Queue", f"{len(flagged_df):,} alerts")

    filtered_queue = flagged_df[flagged_df["ml_fraud_prob"] >= min_prob]
    if selected_cat != "All":
        filtered_queue = filtered_queue[filtered_queue["category"] == selected_cat]

    if filtered_queue.empty:
        st.warning("No ML-flagged alerts match the selected filter.")
        st.stop()

    # Select specific flagged fraud detail
    display_queue = filtered_queue.head(200).copy()
    display_queue["case_label"] = display_queue.apply(
        lambda r: (
            f"Row {int(r['row_id'])} | {pd.to_datetime(r['trans_date_trans_time']).strftime('%Y-%m-%d %H:%M')} | "
            f"${r['amt']:,.2f} | {r['category']} | ML Prob: {r['ml_fraud_prob']:.1%}"
        ),
        axis=1,
    )

    selected_label = st.selectbox(
        "Select Flagged Transaction from Tier 0 ML Throughput:",
        options=display_queue["case_label"].tolist(),
    )
    selected_row = display_queue[display_queue["case_label"] == selected_label].iloc[0]
    row_id = int(selected_row["row_id"])

    # Build strictly causal 10-tx customer context window
    cc_hist = context_df[
        (context_df["cc_num"] == selected_row["cc_num"])
        & (context_df["trans_date_trans_time"] <= selected_row["trans_date_trans_time"])
    ].sort_values("trans_date_trans_time")
    window_df = cc_hist.tail(10).copy().reset_index(drop=True)
    window_df["tx_id"] = [f"T{i}" for i in range(len(window_df))]
    window_df["role"] = ["PRIOR_BASELINE"] * (len(window_df) - 1) + ["TARGET_FLAGGED_TX"]
    window_df["trans_date_trans_time"] = pd.to_datetime(window_df["trans_date_trans_time"]).dt.strftime("%Y-%m-%d %H:%M")
    target_tx_id = window_df["tx_id"].iloc[-1]

    # Show selected transaction details & timeline
    left_col, right_col = st.columns([1.05, 1.35])
    with left_col:
        st.subheader("Transaction & Tier 0 ML Signals")
        m1, m2 = st.columns(2)
        m1.metric("Amount", f"${selected_row['amt']:,.2f}")
        m2.metric("Tier 0 ML Fraud Prob", f"{selected_row['ml_fraud_prob']:.1%}")

        m3, m4 = st.columns(2)
        m3.metric("Spend Z-Score", f"{selected_row['amt_zscore']:.2f}σ")
        m4.metric("Mins Since Prior Tx", f"{selected_row['mins_since_last_tx']:.1f} min")

        st.markdown(
            f"- **Account (`cc_num`):** `{int(selected_row['cc_num'])}`\n"
            f"- **Timestamp:** `{pd.to_datetime(selected_row['trans_date_trans_time']).strftime('%Y-%m-%d %H:%M')}`\n"
            f"- **Merchant:** `{selected_row['merchant']}`\n"
            f"- **Category:** `{selected_row['category']}`\n"
            f"- **Location / Job:** `{selected_row['city']}, {selected_row['state']}` | `{selected_row['job']}`\n"
            f"- **Distance from Home:** `{selected_row['distance_from_home']:.2f}°` | **Night Tx:** `{'Yes' if selected_row['is_night_tx'] == 1 else 'No'}`"
        )
        if reveal_ground_truth:
            gt_text = "FRAUD (is_fraud = 1)" if int(selected_row["is_fraud"]) == 1 else "LEGIT (is_fraud = 0)"
            st.info(f"Dataset Ground Truth (Hidden from Gemini): **{gt_text}**")

    with right_col:
        st.plotly_chart(build_customer_timeline_chart(window_df), use_container_width=True)

    with st.expander("View Chronological Customer Window Sent to Gemini (is_fraud Excluded)", expanded=False):
        st.dataframe(window_df[["tx_id", "role"] + SEMANTIC_COLS], use_container_width=True, hide_index=True)

    st.markdown("---")

    # Run Gemini AI Analyst Button
    if "analysis_cache" not in st.session_state:
        st.session_state.analysis_cache = {}

    cache_key = f"{row_id}_{model_choice}_{thinking_level}"
    if st.button("🤖 Run Gemini AI Analyst on Selected Alert", type="primary", use_container_width=True):
        client = get_gemini_client()
        window_csv = window_df[["tx_id", "role"] + SEMANTIC_COLS].to_csv(index=False)
        system_prompt = (
            "You are a senior banking fraud operations analyst. A Tier 0 ML model flagged TARGET_FLAGGED_TX "
            "for potential fraud. Compare TARGET_FLAGGED_TX against the cardholder's prior baseline rows, "
            "decide REJECT_FRAUD or TRUST_LEGIT, explain your logic step by step, and assign an honest "
            "calibrated certainty_score (0-100). If signals are mixed or borderline, set certainty_score below 80 "
            "so a human analyst reviews the case. Output strict JSON only."
        )
        user_prompt = (
            f"Tier 0 ML Alert Context for {target_tx_id}:\n"
            f"- ML Fraud Probability: {selected_row['ml_fraud_prob']:.2%}\n"
            f"- Spend Z-Score vs Prior History: {selected_row['amt_zscore']:.2f}\n"
            f"- Minutes Since Last Tx: {selected_row['mins_since_last_tx']:.1f}\n"
            f"- Distance From Home (deg): {selected_row['distance_from_home']:.2f}\n\n"
            f"Chronological Customer Window (ending with {target_tx_id}):\n"
            f"{window_csv}"
        )

        with st.spinner(f"Running {model_choice} forensic analysis..."):
            cfg_kwargs = {
                "system_instruction": system_prompt,
                "response_mime_type": "application/json",
                "response_schema": ProductionFraudDecision,
                "temperature": 0.0,
            }
            if model_choice == "gemini-4-hydrogen":
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=thinking_level,
                    include_thoughts=True,
                )

            resp = generate_with_retry(
                client=client,
                model=model_choice,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            decision: ProductionFraudDecision = resp.parsed
            cost_usd = track_cost_exact(model_choice, resp.usage_metadata)
            thoughts = "\n".join(
                p.text for p in resp.candidates[0].content.parts if getattr(p, "thought", False) and p.text
            )
            st.session_state.analysis_cache[cache_key] = {
                "decision": decision,
                "cost_usd": cost_usd,
                "thoughts": thoughts,
            }

    # Render AI Analyst Result + Auto-Decision or Human-in-the-Loop Escalation
    if cache_key in st.session_state.analysis_cache:
        result = st.session_state.analysis_cache[cache_key]
        decision: ProductionFraudDecision = result["decision"]
        cost_usd: float = result["cost_usd"]
        routing_action = route_decision(decision, certainty_threshold)

        st.subheader("Gemini AI Forensic Decision & Explanation Logic")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("AI Recommendation", decision.ai_verdict)
        k2.metric("AI Certainty", f"{decision.certainty_score}%", delta=f"Threshold: {certainty_threshold}%")
        k3.metric("Routing Engine", routing_action)
        k4.metric("API Call Cost", f"${cost_usd:.5f}")

        st.progress(decision.certainty_score / 100.0)

        col_exp1, col_exp2 = st.columns([1.3, 1.0])
        with col_exp1:
            st.markdown("**Customer Baseline Summary:**")
            st.write(decision.baseline_summary)

            st.markdown("**Step-by-Step Explanation Logic:**")
            for idx, step in enumerate(decision.explanation_logic, 1):
                st.markdown(f"{idx}. {step}")

        with col_exp2:
            st.markdown("**Triggered Signals:**")
            for sig in decision.triggered_signals:
                st.markdown(f"- `{sig}`")

            st.markdown("**Recommended Tier 0 Feedback Rule:**")
            st.code(decision.recommended_tier0_rule, language="sql")

        if result["thoughts"]:
            with st.expander("View Gemini Internal Thinking Trace", expanded=False):
                st.write(result["thoughts"])

        st.markdown("---")

        # === HUMAN-IN-THE-LOOP (HITL) ESCALATION VS AUTO-DECISION ===
        if routing_action == "ESCALATE_HUMAN":
            st.warning(
                f"🚨 **ESCALATED TO HUMAN ANALYST** — AI certainty ({decision.certainty_score}%) is below the "
                f"auto-decision threshold ({certainty_threshold}%).\n\n"
                f"**Verification Required:** {decision.escalation_reason}"
            )
            analyst_notes = st.text_input(
                "Human Analyst Verification Notes (optional):",
                key=f"notes_{cache_key}",
                placeholder="e.g., Called cardholder / verified merchant / confirmed stolen card pattern...",
            )
            btn_reject, btn_accept = st.columns(2)
            with btn_reject:
                if st.button("⛔ Human Decision: REJECT (Confirm Fraud)", type="primary", use_container_width=True, key=f"rej_{cache_key}"):
                    append_audit_log({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "row_id": row_id,
                        "cc_num": int(selected_row["cc_num"]),
                        "amt": float(selected_row["amt"]),
                        "category": str(selected_row["category"]),
                        "ml_fraud_prob": round(float(selected_row["ml_fraud_prob"]), 4),
                        "ai_verdict": decision.ai_verdict,
                        "certainty_score": decision.certainty_score,
                        "routing_action": routing_action,
                        "final_decision": "HUMAN_REJECT_FRAUD",
                        "decided_by": "HUMAN_ANALYST",
                        "analyst_notes": analyst_notes,
                        "call_cost_usd": round(cost_usd, 6),
                        "dataset_is_fraud": int(selected_row["is_fraud"]),
                    })
                    st.error("Logged final decision: **HUMAN_REJECT_FRAUD** (Transaction Blocked & Added to Audit Log).")

            with btn_accept:
                if st.button("✅ Human Decision: ACCEPT (Trust Customer)", use_container_width=True, key=f"acc_{cache_key}"):
                    append_audit_log({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "row_id": row_id,
                        "cc_num": int(selected_row["cc_num"]),
                        "amt": float(selected_row["amt"]),
                        "category": str(selected_row["category"]),
                        "ml_fraud_prob": round(float(selected_row["ml_fraud_prob"]), 4),
                        "ai_verdict": decision.ai_verdict,
                        "certainty_score": decision.certainty_score,
                        "routing_action": routing_action,
                        "final_decision": "HUMAN_ACCEPT_LEGIT",
                        "decided_by": "HUMAN_ANALYST",
                        "analyst_notes": analyst_notes,
                        "call_cost_usd": round(cost_usd, 6),
                        "dataset_is_fraud": int(selected_row["is_fraud"]),
                    })
                    st.success("Logged final decision: **HUMAN_ACCEPT_LEGIT** (Transaction Approved & Added to Audit Log).")
        else:
            if routing_action == "AUTO_REJECT":
                st.error(
                    f"🤖 **AUTO-RESOLVED: REJECT FRAUD** — AI certainty ({decision.certainty_score}%) meets "
                    f"the ≥{certainty_threshold}% policy threshold. Transaction blocked automatically without human delay."
                )
            else:
                st.success(
                    f"🤖 **AUTO-RESOLVED: TRUST LEGITIMATE** — AI certainty ({decision.certainty_score}%) meets "
                    f"the ≥{certainty_threshold}% policy threshold. Tier 0 ML false positive overridden automatically."
                )

            c_auto, c_override = st.columns(2)
            with c_auto:
                if st.button("💾 Confirm & Log Auto-Decision", use_container_width=True, key=f"log_auto_{cache_key}"):
                    append_audit_log({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "row_id": row_id,
                        "cc_num": int(selected_row["cc_num"]),
                        "amt": float(selected_row["amt"]),
                        "category": str(selected_row["category"]),
                        "ml_fraud_prob": round(float(selected_row["ml_fraud_prob"]), 4),
                        "ai_verdict": decision.ai_verdict,
                        "certainty_score": decision.certainty_score,
                        "routing_action": routing_action,
                        "final_decision": routing_action,
                        "decided_by": f"AI_AUTO ({model_choice})",
                        "analyst_notes": "Auto-resolved by certainty threshold",
                        "call_cost_usd": round(cost_usd, 6),
                        "dataset_is_fraud": int(selected_row["is_fraud"]),
                    })
                    st.toast("Auto-decision logged to hitl_audit_log.csv")
            with c_override:
                override_choice = "HUMAN_ACCEPT_LEGIT" if routing_action == "AUTO_REJECT" else "HUMAN_REJECT_FRAUD"
                if st.button(f"↩️ Manual Override -> {override_choice}", use_container_width=True, key=f"ovr_{cache_key}"):
                    append_audit_log({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "row_id": row_id,
                        "cc_num": int(selected_row["cc_num"]),
                        "amt": float(selected_row["amt"]),
                        "category": str(selected_row["category"]),
                        "ml_fraud_prob": round(float(selected_row["ml_fraud_prob"]), 4),
                        "ai_verdict": decision.ai_verdict,
                        "certainty_score": decision.certainty_score,
                        "routing_action": routing_action,
                        "final_decision": override_choice,
                        "decided_by": "HUMAN_OVERRIDE",
                        "analyst_notes": f"Manual override of {routing_action}",
                        "call_cost_usd": round(cost_usd, 6),
                        "dataset_is_fraud": int(selected_row["is_fraud"]),
                    })
                    st.warning(f"Logged manual override: **{override_choice}**.")


# =============================================================================
# TAB 2: COST ECONOMICS & HUMAN-IN-THE-LOOP AUDIT LOG
# =============================================================================
with tab_economics:
    st.subheader("Hybrid Production Cost Savings & Throughput Economics")
    t0 = pipeline_meta.get("tier0_metrics", {})
    total_tx = t0.get("total_test_tx", max(len(context_df), 1))
    flagged_tx = t0.get("ml_flagged_tx", len(flagged_df))
    flagged_rate = t0.get("ml_flagged_rate", flagged_tx / max(total_tx, 1))
    avg_ai_cost = pipeline_meta.get("avg_ai_cost_per_tx_usd", 0.005)

    cost_100k_all_ai = 100_000 * avg_ai_cost
    cost_100k_hybrid = 100_000 * flagged_rate * avg_ai_cost
    savings_pct = (1.0 - flagged_rate) * 100.0

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("ML Filtered Clean Traffic", f"{savings_pct:.2f}%", delta="$0 API Spend")
    e2.metric("100% GenAI Cost / 100K Tx", f"${cost_100k_all_ai:,.2f}")
    e3.metric("Hybrid Cost / 100K Tx", f"${cost_100k_hybrid:,.2f}", delta=f"-{savings_pct:.1f}% Cost")
    e4.metric("Avg Gemini Cost / Alert", f"${avg_ai_cost:.5f}")

    cost_fig = go.Figure(
        data=[
            go.Bar(
                x=["100% GenAI (Every Transaction)", "Hybrid Production (Tier 0 ML -> Tier 1 Gemini)"],
                y=[cost_100k_all_ai, cost_100k_hybrid],
                marker_color=["#c94c4c", "#2e7d4f"],
                text=[f"${cost_100k_all_ai:,.2f}", f"${cost_100k_hybrid:,.2f}"],
                textposition="outside",
            )
        ]
    )
    cost_fig.update_layout(
        title="Projected API Cost per 100,000 Transactions",
        yaxis_title="USD",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(cost_fig, use_container_width=True)

    st.subheader("Human-in-the-Loop (HITL) Decision Audit Log")
    audit_df = load_audit_log()
    if audit_df.empty:
        st.info("No decisions logged yet. Analyze a flagged alert in the Triage tab and log or resolve it.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("Total Logged Decisions", len(audit_df))
        a2.metric("Escalated to Human", int((audit_df["routing_action"] == "ESCALATE_HUMAN").sum()))
        a3.metric("Cumulative AI Spend (USD)", f"${audit_df['call_cost_usd'].sum():.5f}")

        st.dataframe(audit_df.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download HITL Audit Log (CSV)",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="hitl_audit_log.csv",
            mime="text/csv",
        )
