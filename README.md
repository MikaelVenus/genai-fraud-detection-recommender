# 🛡️ GenAI Fraud Detection & Recommender — Hybrid ML + Gemini + HITL Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%7C%20HistGradientBoosting-orange?logo=scikit-learn&logoColor=white)](https://xgboost.readthedocs.io/)
[![Gemini](https://img.shields.io/badge/GenAI-Gemini%204%20Hydrogen-gainsboro?logo=google-gemini&logoColor=blue)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Console-Streamlit%20HITL-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A deployment-ready, cost-optimized **3-Tier Fraud Detection & Rule Recommendation Architecture** combining local supervised machine learning, Generative AI forensic reasoning, and Human-in-the-Loop (HITL) escalation. By filtering **~98.5% of clean transactions locally at $0 cost**, this pipeline cuts GenAI API spend by **98%+** while preserving auditable human oversight for low-certainty anomalies.

---

## 📌 Architecture & System Flow

![System Architecture Diagram](Fraud_Diagram.png)

### Core Workflow
1. **Tier 0 (Local Supervised ML — $0 / tx):** 100% of incoming transactions are scored locally on CPU using a supervised gradient-boosted model (`XGBClassifier` with `HistGradientBoostingClassifier` fallback). Clean traffic (~98.5%) is approved instantly at $0 API cost and sub-millisecond latency.
2. **Tier 1 (Gemini AI Analyst — `gemini-4-hydrogen`):** Only ML-flagged fraud throughput (~1.5%–2.0%) is routed to Gemini. The model inspects a 10-transaction chronological customer window (**with ground-truth `is_fraud` strictly excluded**) alongside Tier 0 risk drivers to return a structured `ProductionFraudDecision` JSON (`REJECT_FRAUD` or `TRUST_LEGIT`, calibrated `certainty_score`, step-by-step `explanation_logic`, and a `recommended_tier0_rule`).
3. **Branching via Calibrated Certainty Score:**
   * **Certainty ≥ 80% (Auto-Decision Engine):** Automatically resolves as `AUTO_REJECT` (block transaction) or `AUTO_TRUST` (override ML false positive) with zero human delay.
   * **Certainty < 80% (Tier 2 — Human-in-the-Loop):** Escalates to the Streamlit Fraud Operations Console for human review. Analysts click **REJECT** or **ACCEPT**, record verification notes, and persist the outcome to `artifacts/hitl_audit_log.csv`.

---

## ⚡ Why This Architecture Matters (Business Case)

| Metric / Dimension | 100% GenAI Only | Tier 0 ML Only | **Hybrid Production (ML + Gemini + HITL)** |
| :--- | :--- | :--- | :--- |
| **API Cost per 100K Tx** | **~$500–$987** | **$0.00** | **~$7.50–$19.75** *(~98%+ Cost Saved)* |
| **Clean Traffic Latency** | 1.5s–3.0s (Infeasible) | <1 ms | **<1 ms for ~98.5% of volume** |
| **Operational Precision** | High, but cost-prohibitive | Moderate (False Positives) | **High** (AI rescues ML false positives) |
| **Human Queue Burden** | Unmanageable | ~1,500–2,000 alerts / 100K | **~500–750 alerts / 100K** (Certainty < 80% only) |
| **Explanation & Audit** | Unstructured text | None | **Structured logic + HITL audit log + SQL/Python rule feedback** |

### Observed Hybrid Evaluation Snapshot (16 ML-Flagged Throughput Alerts)
Evaluated blindly on 8 confirmed-fraud alerts and 8 Tier 0 ML false positives using `gemini-4-hydrogen` (`thinking_level="low"`, 80% certainty cutoff):
* **Fraud Recall (AI Verdict):** **100% (8/8)** — zero real frauds misclassified as `TRUST_LEGIT`.
* **Auto-Resolved Rate:** **62.5% (10/16)** at **80.0% accuracy** (including **100% accuracy (3/3)** on `AUTO_TRUST` false-positive overrides).
* **HITL Escalation Rate:** **37.5% (6/16)** — accurately routed borderline cases (where raw AI accuracy dropped to 66.7%) to human ops.
* **Observed API Cost:** **$0.1579 total** (**$0.00987 / flagged alert**).

---

## ⚙️ Feature Engineering: Zero-Leakage Causal Baselines

To prevent future-data leakage at inference time, customer baselines are engineered **strictly causally** using vectorized expanding prior-only history:
* **`amt_zscore`:** Current amount normalized strictly against the cardholder's *prior transactions only* ($Z = \frac{X_t - \mu_{<t}}{\sigma_{<t}}$).
* **`mins_since_last_tx`:** Elapsed minutes since the cardholder's previous transaction (captures rapid velocity bursts).
* **`cust_tx_count`:** Cumulative historical transaction count observed for that cardholder.
* **`distance_from_home`:** Approximate coordinate distance between cardholder home (`lat`, `long`) and merchant (`merch_lat`, `merch_long`).
* **`hour` & `is_night_tx`:** Time-of-day and overnight (`00:00`–`04:59`) risk flags.

---

## 📂 Repository Structure

```text
genai-fraud-detection-recommender/
├── 01_data_exploration.ipynb                     # EDA, class imbalance, & spending pattern analysis
├── 02_tiered_fraud_pipeline.ipynb                # Isolation Forest vs. Flash-Lite vs. Hydrogen benchmark & '!' forensic trace
├── 03_production_hybrid_fraud_pipeline_json.ipynb # Production Tier 0 ML training, Gemini HITL routing, & cost economics
├── fraud_ops_app.py                              # Standalone Streamlit Human-in-the-Loop (HITL) Triage Console
├── Fraud_Diagram.png                             # 3-Tier Hybrid Pipeline Architecture Diagram
├── Fraud_Diagram1.png                            # Fraud Operations HITL Console Visual Overview
├── fraud_dataset/
│   ├── fraudTrain.csv                            # Kaggle training split (local, gitignored)
│   └── fraudTest.csv                             # Kaggle test split (local, gitignored)
├── artifacts/
│   ├── tier0_ml_model.joblib                     # Serialized Tier 0 supervised ML pipeline
│   ├── app_context_transactions.csv              # Exported ML-flagged queue & customer context windows
│   ├── pipeline_summary.json                     # Stored Tier 0 metrics & API cost metadata
│   └── hitl_audit_log.csv                        # Persistent Human-in-the-Loop decision audit log
├── .env                                          # Local API keys (gitignored)
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/MikaelVenus/genai-fraud-detection-recommender.git](https://github.com/MikaelVenus/genai-fraud-detection-recommender.git)
cd genai-fraud-detection-recommender

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Install required packages
pip install pandas numpy scikit-learn xgboost joblib matplotlib plotly streamlit google-genai pydantic python-dotenv jupyter
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional key override used by notebooks and app if present:
# GEMINI_PREMIUM_API_KEY=your_gemini_api_key_here
```

### 3. Prepare the Dataset
Download the Kaggle [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and place the CSV files in `fraud_dataset/`:
```text
fraud_dataset/
├── fraudTrain.csv
└── fraudTest.csv
```
*(If only `fraudTest.csv` is present, Notebook 03 automatically applies a chronological 70/30 train/test split.)*

### 4. Run the Notebooks in Order
1. **`01_data_exploration.ipynb`** — Inspect dataset distributions, fraud rates (~0.39%), and behavioral anomalies.
2. **`02_tiered_fraud_pipeline.ipynb`** — Compare Tier 0 Isolation Forest ($0), Tier 1 `gemini-3.1-flash-lite` (single-row), and Tier 2 `gemini-4-hydrogen` (10-tx batch window) with side-by-side fraud vs. normal forensic trace visualizations.
3. **`03_production_hybrid_fraud_pipeline_json.ipynb`** — Train the causal supervised ML model, run the Gemini + HITL throughput evaluation, and export production artifacts into `artifacts/`:
   * `artifacts/tier0_ml_model.joblib`
   * `artifacts/app_context_transactions.csv`
   * `artifacts/pipeline_summary.json`

### 5. Launch the Production Streamlit HITL Console
```bash
streamlit run fraud_ops_app.py
```

---

## 🖥️ Live Fraud Triage & Human-in-the-Loop Console

`fraud_ops_app.py` provides a two-tab operational console for fraud teams:
1. **Live Fraud Triage & HITL Console:**
   * Filter Tier 0 ML alerts by category and ML probability threshold.
   * Inspect engineered risk metrics (`amt_zscore`, `mins_since_last_tx`, `distance_from_home`) and an interactive Plotly customer spending timeline.
   * Trigger live `gemini-4-hydrogen` (or `gemini-3.8-flash` / `gemini-3.1-flash-lite`) forensic analysis with configurable certainty threshold and thinking depth.
   * **Certainty ≥ Threshold:** Displays `AUTO_REJECT` or `AUTO_TRUST` with one-click audit logging or manual override.
   * **Certainty < Threshold:** Displays an **ESCALATED TO HUMAN ANALYST** alert requiring the analyst to click **⛔ Confirm Fraud (REJECT)** or **✅ Trust Customer (ACCEPT)** with verification notes.
2. **Cost Economics & Audit Log:**
   * Visualizes 100% GenAI vs. Hybrid API spend per 100,000 transactions.
   * Displays cumulative spend, human escalation counts, and downloadable `hitl_audit_log.csv` records.

---

## 📊 HITL Audit Log Schema (`artifacts/hitl_audit_log.csv`)

| `timestamp_utc` | `row_id` | `amt` | `ml_fraud_prob` | `ai_verdict` | `certainty_score` | `routing_action` | `final_decision` | `decided_by` | `call_cost_usd` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2026-12-10T10:15:01Z` | `104764` | `1141.38` | `0.9484` | `REJECT_FRAUD` | `92` | `AUTO_REJECT` | `AUTO_REJECT` | `AI_AUTO (gemini-4-hydrogen)` | `$0.008631` |
| `2026-12-10T10:17:42Z` | `406104` | `718.27` | `0.9881` | `REJECT_FRAUD` | `78` | `ESCALATE_HUMAN` | `HUMAN_REJECT_FRAUD` | `HUMAN_ANALYST` | `$0.012042` |
| `2026-12-10T10:19:18Z` | `512799` | `9.65` | `0.9289` | `TRUST_LEGIT` | `88` | `AUTO_TRUST