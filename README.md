# 🛡️ Employee Attrition Prediction & Risk Scoring System

An end-to-end machine learning pipeline, explainable risk-scoring engine, and interactive **Streamlit Decision-Support Dashboard** built to identify employee turnover risk and simulate retention interventions ($N = 1,470$ workforce records, Palo Alto Networks HR analytics case study).

![Attrition Drivers](figures/fig1_eda_attrition_drivers.png)

**Author:** Payel Chhatait | **Track:** Machine Learning Internship (Unified Mentor)

---

## 📌 Project Overview
Organizations lose critical institutional knowledge when high-performing employees resign unexpectedly. This system transforms descriptive HR records into proactive retention intelligence by:
1. **Engineering domain-informed workforce features** (`IncomeToExperienceRatio`, `PromotionDelayRatio`, `PromotionStagnantFlag`, `EngagementCompositeScore`, and `WorkloadStressFlag`).
2. **Addressing class imbalance ($16.12\%$ positive attrition)** via stratified splitting, leakage-free `scikit-learn` preprocessing pipelines, and inverse class-frequency weighting.
3. **Benchmarking linear and tree-based classifiers** across Accuracy, Precision, Recall, F1-Score, and 5-Fold Stratified ROC-AUC.
4. **Generating calibrated risk probabilities ($0\text{--}1$)** mapped into **Low ($<30\%$)**, **Medium ($30\text{--}60\%$)**, and **High ($>60\%$)** risk tiers with individualized human-readable reason codes.
5. **Providing an interactive Streamlit web application** featuring department/role filtering, custom risk threshold sliders, individual driver breakdowns, and a real-time **What-If Retention Simulator**.

---

## 📊 Model Benchmark & Validation Results

Evaluated on a stratified 20% hold-out test set ($n = 294$) and 5-fold stratified cross-validation ($n_{\text{train}} = 1,176$):

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | **0.7687** | **0.3765** | **0.6809** | **0.4848** | **0.8087** | **0.8304 ± 0.0280** |
| Random Forest (Balanced) | 0.8299 | 0.4286 | 0.1915 | 0.2647 | 0.7713 | 0.8042 ± 0.0399 |
| Gradient Boosting | 0.8435 | 0.5263 | 0.2128 | 0.3030 | 0.7804 | 0.8204 ± 0.0227 |

![ROC Curve Comparison](figures/fig2_roc_comparison.png)

> **Why Balanced Logistic Regression was selected for Risk Scoring:** In retention analytics, missing an at-risk employee (False Negative) is substantially costlier than initiating a check-in with a retained employee (False Positive). Balanced Logistic Regression captures **68.1%** of true exits (`ROC-AUC = 0.8087`) while providing exact, auditable log-odds attribution per employee.

![Top Drivers](figures/fig3_top_drivers.png)

---

## 🗂️ Repository Structure

```text
palo_alto_attrition_system/
├── app.py                      # Interactive Streamlit web dashboard & What-If simulator
├── features.py                 # Feature engineering, risk tiering & reason-code generator
├── train_pipeline.py           # Reproducible training, cross-validation & artifact export
├── requirements.txt            # Python dependencies
├── RESEARCH_PAPER.md           # Full technical paper (EDA, methodology, results, recommendations)
├── EXECUTIVE_SUMMARY.md        # Stakeholder executive brief
├── data/
│   └── Palo Alto Networks.csv  # Input workforce dataset (1,470 rows, 31 columns)
├── artifacts/                  # Serialized models (.joblib), metrics & scored employee table
└── figures/                    # High-resolution EDA and model evaluation plots
```

---

## 🚀 Quickstart (Run Locally)

```bash
# 1. Clone or enter the project directory
cd palo_alto_attrition_system

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the ML training & scoring pipeline
python3 train_pipeline.py

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```
