# Predictive Workforce Intelligence: A Machine Learning Framework for Employee Attrition Risk Scoring and Explainable Retention Strategy at Palo Alto Networks

**Author:** Payel Chhatait | **Track:** Machine Learning Internship (Unified Mentor)

## Abstract
Employee turnover imposes substantial operational, institutional-knowledge, and replacement-cost burdens on enterprise organizations. Using workforce records ($N = 1,470$ employees across 31 baseline attributes) modeled for Palo Alto Networks, this study develops an end-to-end machine learning classification and risk-scoring pipeline to transition HR operations from reactive counter-offers to proactive retention management. Because baseline attrition exhibits marked class imbalance ($16.12\%$ positive attrition; $237$ exits vs. $1,233$ retained), we evaluate class-weighted Logistic Regression, balanced Random Forest, and Gradient Boosting classifiers across stratified 80/20 train-test splits and 5-fold stratified cross-validation, augmented by four domain-engineered behavioral and compensation features. Class-weighted Logistic Regression achieves the highest discriminatory power ($\text{ROC-AUC} = 0.8087$, 5-fold CV $\text{ROC-AUC} = 0.8304 \pm 0.0280$) and minority-class recall ($0.6809$), outperforming tree ensembles in capturing linear log-odds risk gradients across overtime status, business travel frequency, compensation, and job role. Calibrated probability outputs stratify the workforce into Low ($<30\%$, $n=767$), Medium ($30\text{--}60\%$, $n=378$), and High ($>60\%$, $n=325$) risk tiers, paired with individual reason codes and an interactive Streamlit decision-support simulator.

---

## 1. Introduction & Problem Context
Enterprise cybersecurity and technology firms rely heavily on specialized technical and commercial talent. Unanticipated resignations among high-performing engineers, researchers, and sales personnel disrupt product roadmaps and client relationships. Traditional HR exit interviews diagnose turnover only after departure, when counter-offers rarely succeed.

This project addresses three operational gaps:
1. **Predictive Identification:** Estimating individualized attrition probabilities prior to resignation notices.
2. **Quantitative Risk Stratification:** Categorizing employees into actionable Low ($<30\%$), Medium ($30\text{--}60\%$), and High ($>60\%$) intervention tiers.
3. **Explainable Decision Support:** Surfacing global and individual-level risk drivers so HR business partners can design targeted, non-generic retention interventions.

---

## 2. Dataset Architecture & Exploratory Data Analysis (EDA)
The dataset comprises $1,470$ employee records with $30$ predictor variables and $1$ binary target (`Attrition`: $0 = \text{Retained}$, $1 = \text{Exited}$), with zero missing values across all fields.

### 2.1 Key Empirical Findings
* **Class Imbalance:** Overall organizational attrition stands at **$16.12\%$** ($237$ departures vs. $1,233$ retained employees). Evaluating models solely on raw accuracy would be misleading because a naive majority-class baseline achieves $83.88\%$ accuracy while detecting zero actual departures.
* **Overtime & Workload Stress:** Employees working overtime (`OverTime = Yes`, $n = 416$) exhibit an attrition rate of **$30.53\%$**, nearly triple the **$10.44\%$** rate among non-overtime staff ($n = 1,054$). When overtime coincides with poor work-life balance ($\le 2$) or low job satisfaction ($\le 2$), attrition climbs further to **$34.17\%$** ($n = 240$).
* **Departmental & Role Disparities:** Attrition is highest in **Sales** ($20.63\%$, $92/446$) and **Human Resources** ($19.05\%$, $12/63$), compared to **Research & Development** ($13.84\%$, $133/961$). At the granular role level, **Sales Representatives** experience the sharpest turnover (**$39.76\%$**, $33/83$), followed by **Laboratory Technicians** (**$23.94\%$**, $62/259$) and **Human Resources** specialists (**$23.08\%$**, $12/52$), whereas **Research Directors** ($2.50\%$) and **Managers** ($4.90\%$) show high retention.
* **Compensation & Equity:** Departing employees earn a mean monthly income of **$4,787.09** (median **$3,202.00**) compared to **$6,832.74** (median **$5,204.00**) among retained personnel. Employees without equity grants (`StockOptionLevel = 0`, $n = 631$) leave at **$24.41\%$**, versus **$9.40\%$** for Level 1 and **$7.59\%$** for Level 2 holders.
* **Tenure & Career Stage:** Exiting employees average **$8.24$** total working years (mean age $33.61$) compared to **$11.86$** years (mean age $37.56$) for retained staff, indicating elevated early-career mobility.

---

## 3. Data Science Methodology

### 3.1 Feature Engineering
Four domain-specific composite indicators were constructed to capture structural compensation gaps, career stagnation, and burnout:
1. **Income-to-Experience Ratio:**
   $$\text{IncomeToExperienceRatio} = \frac{\text{MonthlyIncome}}{\text{TotalWorkingYears} + 1}$$
   Normalizes compensation against career tenure ($+1$ prevents zero-division for entry-level hires).
2. **Promotion Delay Indicators:**
   * `PromotionDelayRatio` $= \frac{\text{YearsSinceLastPromotion}}{\text{YearsAtCompany} + 1}$
   * `PromotionStagnantFlag` $= \mathbb{I}(\text{YearsAtCompany} \ge 3 \land \text{YearsSinceLastPromotion} \ge 3)$
3. **Engagement Composite Score:**
   $$\text{EngagementCompositeScore} = \frac{\text{JobSat} + \text{EnvSat} + \text{RelSat} + \text{JobInv} + \text{WorkLifeBalance}}{5}$$
   Synthesizes five Likert-scale ($1\text{--}4$) workplace sentiment metrics into a continuous engagement index (mean $2.767$ retained vs. $2.542$ exited).
4. **Workload Stress Flag:**
   $$\text{WorkloadStressFlag} = \mathbb{I}(\text{OverTime} = \text{Yes} \land (\text{WorkLifeBalance} \le 2 \lor \text{JobSatisfaction} \le 2))$$

### 3.2 Preprocessing & Leakage Prevention
Data were partitioned via a stratified 80/20 split ($n_{\text{train}} = 1,176$, $n_{\text{test}} = 294$) preserving the $16.12\%$ target prevalence. All transformations—`StandardScaler` for numerical features and `OneHotEncoder(drop="first")` for categorical features—were encapsulated inside a `scikit-learn` `Pipeline` fitted strictly on training folds to prevent data leakage. Class imbalance was addressed via inverse class-frequency weighting (`class_weight="balanced"`).

---

## 4. Model Evaluation & Comparative Results

| Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | **0.7687** | **0.3765** | **0.6809** | **0.4848** | **0.8087** | **0.8304 ± 0.0280** |
| Random Forest (Balanced) | 0.8299 | 0.4286 | 0.1915 | 0.2647 | 0.7713 | 0.8042 ± 0.0399 |
| Gradient Boosting | 0.8435 | 0.5263 | 0.2128 | 0.3030 | 0.7804 | 0.8204 ± 0.0227 |

### Model Selection Rationale
In HR attrition prevention, the cost of a **False Negative** (failing to flag an at-risk high performer who subsequently resigns) substantially exceeds the cost of a **False Positive** (conducting a low-cost retention check-in with a satisfied employee). Balanced Logistic Regression captures **$68.09\%$** of true departures on the held-out test set ($\text{F1} = 0.4848$, $\text{ROC-AUC} = 0.8087$), whereas uncalibrated tree ensembles default toward conservative majority-class predictions ($\text{Recall} \approx 0.19\text{--}0.21$). Furthermore, standardized log-odds coefficients provide direct, transparent individual-level attribution required for HR governance.

---

## 5. Explainability & Risk Scoring Framework
Applying the calibrated Logistic Regression classifier across the workforce ($N = 1,470$) yields:
* **Low Risk ($<30\%$):** $767$ employees ($52.2\%$) — routine engagement cadence.
* **Medium Risk ($30\text{--}60\%$):** $378$ employees ($25.7\%$) — manager check-ins and workload review.
* **High Risk ($>60\%$):** $325$ employees ($22.1\%$) — immediate HR business partner intervention.

Top standardized log-odds drivers increasing exit risk include frequent business travel ($+1.69$), overtime ($+1.65$), Laboratory Technician ($+1.51$) and Sales Representative ($+1.21$) roles, single marital status ($+0.84$), job-hopping history (`NumCompaniesWorked`, $+0.51$), and promotion stagnation ($+0.48$). Protective factors reducing attrition include senior leadership roles (`Research Director`, $-1.01$) and higher `MonthlyIncome` ($-0.53$). Complementarily, Gradient Boosting highlights non-linear threshold effects led by `EngagementCompositeScore` ($11.7\%$ relative importance), `MonthlyIncome` ($9.9\%$), `TotalWorkingYears` ($9.3\%$), and `Age` ($9.3\%$).

---

## 6. Strategic Recommendations
1. **Overtime & Burnout Mitigation:** Audit workload distribution for employees flagged under `WorkloadStressFlag = 1` ($34.17\%$ historical attrition). Cap consecutive overtime cycles and mandate manager capacity reviews in Sales and R&D lab teams.
2. **Targeted Compensation & Equity Restructuring:** Address compensation compression among early-career technical and commercial roles (`Sales Representative`, `Laboratory Technician`) earning below $3,500/month, and expand entry-level `StockOptionLevel = 1` grants (associated with a $15.0$ percentage-point drop in attrition compared to zero stock options).
3. **Structured Career Progression Milestones:** Intervene at the 3-year tenure mark (`PromotionStagnantFlag = 1`) with transparent competency rubrics, lateral skill rotations, or formal title progression.
4. **Operationalize Quarterly Risk Reviews:** Deploy the accompanying Streamlit Risk Intelligence Dashboard during quarterly workforce planning to simulate retention levers prior to compensation cycle approvals.
