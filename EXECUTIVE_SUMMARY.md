# Executive Summary: Predictive Employee Attrition & Risk Scoring System
**Prepared by:** Payel Chhatait (Machine Learning Intern, Unified Mentor)  
**Prepared for:** Executive Leadership, HR Strategy & Public-Sector / Enterprise Workforce Stakeholders  
**Organization Context:** Palo Alto Networks Workforce Analytics ($N = 1,470$ Employee Records)

---

## 1. Strategic Imperative
Voluntary employee turnover erodes institutional knowledge, delays critical engineering and commercial deliverables, and inflates recruitment and onboarding expenditures. Across the analyzed workforce of $1,470$ employees, baseline attrition stands at **$16.12\%$** ($237$ departures). Relying on reactive counter-offers after resignation notices are tendered fails to address systemic root causes. This initiative introduces an explainable machine learning risk-scoring system that identifies at-risk personnel early and quantifies the retention impact of targeted policy interventions.

---

## 2. Key Workforce Risk Findings
* **Overtime & Burnout Multiply Exit Risk Nearly 3x:** Employees working overtime depart at **$30.53\%$** versus **$10.44\%$** for non-overtime staff. When overtime combines with low work-life balance or low job satisfaction, attrition escalates to **$34.17\%$**.
* **Acute Vulnerability in Frontline Commercial & Technical Roles:** Sales ($20.63\%$) and Human Resources ($19.05\%$) outpace R&D ($13.84\%$) in overall turnover. Within specific roles, **Sales Representatives ($39.76\%$)** and **Laboratory Technicians ($23.94\%$)** represent the highest-risk segments.
* **Compensation & Equity Retention Anchors:** Departing employees earn **$30\%$ less** on average ($4,787/month vs. $6,833/month retained). Granting baseline equity (`StockOptionLevel = 1`) corresponds to a **$9.40\%$** attrition rate compared to **$24.41\%$** for employees with zero stock options.
* **Promotion Stagnation:** Employees remaining 3 or more years in the organization without promotion exhibit significantly elevated exit propensity.

---

## 3. Predictive System Performance & Risk Segmentation
Three supervised classifiers were benchmarked using stratified validation and engineered behavioral/compensation indices:
* **Selected Production Model:** Class-Weighted Logistic Regression achieved **$0.8087$ Test ROC-AUC** ($0.8304$ 5-fold cross-validated ROC-AUC) and **$68.09\%$ Recall**, successfully flagging over two-thirds of true departures while maintaining transparent, auditable driver weights.
* **Current Workforce Risk Distribution:**
  * **High Risk ($>60\%$ probability):** **$325$ employees ($22.1\%$)** — prioritized for immediate retention outreach.
  * **Medium Risk ($30\text{--}60\%$ probability):** **$378$ employees ($25.7\%$)** — placed on proactive manager watchlists.
  * **Low Risk ($<30\%$ probability):** **$767$ employees ($52.2\%$)** — stable baseline retention.

---

## 4. Recommended Policy & Operational Actions
1. **Institute Overtime Guardrails & Capacity Audits:** Establish automated HR alerts when employees log sustained overtime alongside low satisfaction/work-life scores, prioritizing workload rebalancing in Sales and lab operations.
2. **Deploy Targeted Compensation & Equity Adjustments:** Reallocate retention budgets toward high-performing Sales Representatives and Laboratory Technicians in the bottom compensation quartile, utilizing modest stock option grants to anchor multi-year retention.
3. **Mandate 36-Month Career Path Reviews:** Require structured career-progression or role-rotation discussions for any employee reaching three years without promotion.
4. **Adopt Interactive Scenario Planning:** Utilize the deployed Streamlit Workforce Intelligence Application to test compensation, travel, and workload adjustments before finalizing annual HR budgets.
