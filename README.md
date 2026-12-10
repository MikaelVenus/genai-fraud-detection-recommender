# 🛡️ Production Hybrid Fraud Detection & Human-in-the-Loop (HITL) Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%7C%20HistGradientBoosting-orange?logo=scikit-learn&logoColor=white)](https://xgboost.readthedocs.io/)
[![Gemini](https://img.shields.io/badge/GenAI-Gemini%204%20Hydrogen-gainsboro?logo=google-gemini&logoColor=blue)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Console-Streamlit%20HITL-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A deployment-ready, cost-optimized **3-Tier Fraud Detection Architecture** that combines local supervised machine learning, Generative AI forensic analysis, and human-in-the-loop (HITL) escalation. By filtering **98.5% of clean transactions locally at $0 cost**, this pipeline achieves **98.2%+ API cost savings** while retaining auditable human verification for low-certainty anomalies.

---

## 📌 Architecture & System Flow

![System Architecture Diagram](Fraud_Diagram.png)

### Core Workflow:
1. **Tier 0 (Local Supervised ML - $0 / tx):** 100% of incoming transactions are scored locally on CPU/GPU using an optimized supervised gradient-boosted model (`XGBoost` or `HistGradientBoosting`). Filters and instantly approves **~98.5%** of legitimate transactions at $0 API cost and sub-millisecond latency.
2. **Tier 1 (Gemini AI Analyst - gemini-4-hydrogen):** Only the ML-flagged fraud throughput (~1.5% - 2.0%) is escalated to Gemini. Gemini receives a 10-transaction chronological context window (**strictly omitting ground-truth labels**) to analyze spending anomalies, baseline deviations, and velocity spikes.
3. **Branching via Calibrated Certainty Score:**
   * **Certainty $\ge$ 80% (Auto-Decision Engine):** Automatically resolves as `AUTO_REJECT` (Block transaction) or `AUTO_TRUST` (Approve ML false positive). No human delay.
   * **Certainty < 80% (Tier 2 - Human-in-the-Loop):** Escales to the Fraud Operations Streamlit Console for human review. Analysts verify, log manual override or confirmation, and write back feedback rules to Tier 0.

---

## ⚡ Why This Architecture Matters (Business Case)

| Metric / Dimension | 100% GenAI Only | Tier 0 ML Only | **Hybrid Production (ML + Gemini + HITL)** |
| :--- | :--- | :--- | :--- |
| **API Cost per 100K Tx** | **~$500.00** | **$0.00** | **~$7.50 to $10.00** *(98.2%+ Cost Saved)* |
| **Clean Traffic Latency** | 1.5s - 3.0s (Infeasible) | <1 ms | **<1 ms for 98.5% of volume** |
| **Operational Precision** | High, but cost-prohibitive | Moderate (High False Positives) | **Maximum** (AI overrides false positives) |
| **Human Queue Burden** | Unmanageable | ~1,500 - 2,000 alerts | **~300 - 500 alerts** (Certainty < 80% only) |
| **Explanation & Audit** | Raw text | None | **Structured logic + audit log + rule feedback** |

---

## ⚙️ Feature Engineering: Zero-Leakage Causal Baselines

To ensure production readiness, customer baselines are engineered **strictly causally** (using only cumulative/expanding prior history). It prevents future-data leakage at inference time:
* **`amt_zscore`:** Current amount normalized against the customer's *prior transactions only* ($Z = \frac{X_t - \mu_{<t}}{\sigma_{<t}}$).
* **`mins_since_last_tx`:** Elapsed minutes since the cardholder's previous transaction (flags rapid velocity bursts).
* **`cust_tx_count`:** Cumulative historical transaction volume seen for that customer.
* **`distance_from_home`:** Haversine/Euclidean degrees between customer's home coordinates and merchant.
* **`hour` & `is_night_tx`:** Identifies high-risk overnight transactions (00:00 - 04:59).

---

## 📂 Repository Structure

```text
├── 03_production_hybrid_fraud_pipeline.ipynb  # 3-Tier training, evaluation & cost economics
├── fraud_ops_app.py                            # Streamlit Human-in-the-Loop (HITL) Triage App
├── requirements.txt                            # Dependency definitions
├── .env.example                                # Environment template
├── artifacts/
│   ├── tier0_ml_model.joblib                   # Serialized ML pipeline artifact
│   ├── app_context_transactions.csv            # Fraud throughput queue & context window data
│   ├── pipeline_summary.json                   # Model and API cost metadata
│   └── hitl_audit_log.csv                      # Persistent Human-in-the-Loop audit log
└── README.md                                   # Documentation & system diagram