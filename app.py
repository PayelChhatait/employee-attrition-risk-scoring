import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from features import engineer_features, assign_risk_category, generate_reason_codes
from train_pipeline import run_training

st.set_page_config(
    page_title="Palo Alto Networks | Employee Attrition Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Auto-train if artifacts do not exist yet
if not os.path.exists("artifacts/primary_model.joblib") or not os.path.exists("artifacts/scored_employees.csv"):
    with st.spinner("Initializing ML models and scoring workforce..."):
        run_training()


@st.cache_resource
def load_models():
    primary = joblib.load("artifacts/primary_model.joblib")
    gb = joblib.load("artifacts/gb_model.joblib")
    return primary, gb


@st.cache_data
def load_data():
    df = pd.read_csv("artifacts/scored_employees.csv")
    metrics = pd.read_csv("artifacts/model_metrics.csv")
    lr_drivers = pd.read_csv("artifacts/lr_feature_drivers.csv")
    gb_imp = pd.read_csv("artifacts/gb_feature_importance.csv")
    return df, metrics, lr_drivers, gb_imp


primary_model, gb_model = load_models()
df_base, metrics_df, lr_drivers_df, gb_imp_df = load_data()

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("🎛️ Workforce Filters & Thresholds")

departments = ["All"] + sorted(df_base["Department"].unique().tolist())
selected_dept = st.sidebar.selectbox("Department", departments)

if selected_dept != "All":
    roles_avail = sorted(df_base[df_base["Department"] == selected_dept]["JobRole"].unique().tolist())
else:
    roles_avail = sorted(df_base["JobRole"].unique().tolist())
selected_roles = st.sidebar.multiselect("Job Role(s)", roles_avail, default=roles_avail)

st.sidebar.markdown("---")
st.sidebar.subheader("Risk Tier Thresholds")
low_thresh = st.sidebar.slider("Low / Medium Cutoff (%)", min_value=10, max_value=45, value=30, step=5) / 100.0
high_thresh = st.sidebar.slider("Medium / High Cutoff (%)", min_value=45, max_value=85, value=60, step=5) / 100.0

df = df_base.copy()
df["RiskCategory"] = df["AttritionProbability"].apply(lambda p: assign_risk_category(p, low_thresh, high_thresh))

if selected_dept != "All":
    df = df[df["Department"] == selected_dept]
if selected_roles:
    df = df[df["JobRole"].isin(selected_roles)]

st.sidebar.markdown("---")
emp_ids = df["EmployeeID"].tolist() if len(df) > 0 else df_base["EmployeeID"].tolist()
selected_emp_id = st.sidebar.selectbox("Select Employee ID (Profile & Simulator)", emp_ids)

# ---------------- MAIN HEADER ----------------
st.title("🛡️ Employee Attrition Prediction & Risk Scoring System")
st.caption("Predictive HR Decision Intelligence | Palo Alto Networks Workforce Analytics")

if len(df) == 0:
    st.warning("No employees match the current filter criteria. Adjust sidebar filters.")
    st.stop()

# KPI Summary Row
total_emp = len(df)
high_risk_cnt = (df["RiskCategory"] == "High Risk").sum()
med_risk_cnt = (df["RiskCategory"] == "Medium Risk").sum()
avg_prob = df["AttritionProbability"].mean() * 100
actual_attr_rate = df["Attrition"].mean() * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Workforce", f"{total_emp:,}")
k2.metric("High-Risk Employees", f"{high_risk_cnt:,}", f"{(high_risk_cnt/total_emp)*100:.1f}% of segment", delta_color="inverse")
k3.metric("Medium-Risk Watchlist", f"{med_risk_cnt:,}", f"{(med_risk_cnt/total_emp)*100:.1f}% of segment", delta_color="off")
k4.metric("Mean Predicted Attrition Risk", f"{avg_prob:.1f}%", f"Historical Baseline: {actual_attr_rate:.1f}%")

st.markdown("---")

# ---------------- DASHBOARD TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Attrition Risk Dashboard",
    "👤 Employee Risk Profile",
    "🏢 Department & Role View",
    "🧠 Explainability & What-If Simulator"
])

# TAB 1: Attrition Risk Dashboard
with tab1:
    c1, c2 = st.columns([1.1, 1.3])
    with c1:
        st.subheader("Risk Tier Distribution")
        tier_counts = df["RiskCategory"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0).reset_index()
        tier_counts.columns = ["RiskCategory", "Count"]
        fig_pie = px.pie(
            tier_counts,
            names="RiskCategory",
            values="Count",
            hole=0.45,
            color="RiskCategory",
            color_discrete_map={"Low Risk": "#2E86AB", "Medium Risk": "#F6AE2D", "High Risk": "#D9534F"},
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Attrition Probability Distribution")
        fig_hist = px.histogram(
            df,
            x="AttritionProbability",
            color="RiskCategory",
            nbins=25,
            color_discrete_map={"Low Risk": "#2E86AB", "Medium Risk": "#F6AE2D", "High Risk": "#D9534F"},
            labels={"AttritionProbability": "Predicted Attrition Probability"},
        )
        fig_hist.add_vline(x=low_thresh, line_dash="dash", line_color="gray")
        fig_hist.add_vline(x=high_thresh, line_dash="dash", line_color="red")
        st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Top High-Risk Watchlist (Actionable Intervention Queue)")
    watchlist = (
        df[df["RiskCategory"] == "High Risk"]
        .sort_values("AttritionProbability", ascending=False)[
            ["EmployeeID", "Department", "JobRole", "MonthlyIncome", "OverTime", "EngagementCompositeScore", "AttritionProbability", "ReasonCodes"]
        ]
    )
    st.dataframe(watchlist, use_container_width=True, height=320)

# TAB 2: Employee Risk Profile
with tab2:
    emp_row = df_base[df_base["EmployeeID"] == selected_emp_id].iloc[0]
    emp_prob = emp_row["AttritionProbability"]
    emp_tier = assign_risk_category(emp_prob, low_thresh, high_thresh)

    st.subheader(f"Individual Risk Assessment: {selected_emp_id}")
    p1, p2, p3 = st.columns([1.2, 1.2, 1.6])

    with p1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=emp_prob * 100,
            number={"suffix": "%"},
            title={"text": f"Tier: {emp_tier}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#D9534F" if emp_tier == "High Risk" else ("#F6AE2D" if emp_tier == "Medium Risk" else "#2E86AB")},
                "steps": [
                    {"range": [0, low_thresh * 100], "color": "#E8F4F8"},
                    {"range": [low_thresh * 100, high_thresh * 100], "color": "#FEF5E7"},
                    {"range": [high_thresh * 100, 100], "color": "#FDEDEC"},
                ],
            },
        ))
        fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with p2:
        st.markdown("**Employee Snapshot**")
        st.write(f"- **Department:** {emp_row['Department']}")
        st.write(f"- **Job Role:** {emp_row['JobRole']} (Level {emp_row['JobLevel']})")
        st.write(f"- **Monthly Income:** ${emp_row['MonthlyIncome']:,}")
        st.write(f"- **Overtime / Travel:** {emp_row['OverTime']} / {emp_row['BusinessTravel']}")
        st.write(f"- **Tenure (Company / Role):** {emp_row['YearsAtCompany']} yrs / {emp_row['YearsInCurrentRole']} yrs")
        st.write(f"- **Engagement Composite:** {emp_row['EngagementCompositeScore']:.2f} / 4.00")

    with p3:
        st.markdown("**Key Contributing Reason Codes**")
        for r in emp_row["ReasonCodes"].split(" | "):
            st.info(f"• {r}")

        # Individual standardized feature contributions from Logistic Regression
        X_emp = pd.DataFrame([emp_row.drop(["Attrition", "EmployeeID", "AttritionProbability", "RiskCategory", "ReasonCodes"])])
        X_emp_trans = primary_model.named_steps["preprocessor"].transform(X_emp)[0]
        coefs = primary_model.named_steps["classifier"].coef_[0]
        feat_names = lr_drivers_df["Feature"].tolist()
        # Reconstruct exact order
        cat_cols = X_emp.select_dtypes(include=["object"]).columns.tolist()
        num_cols = X_emp.select_dtypes(exclude=["object"]).columns.tolist()
        ohe_names = primary_model.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(cat_cols).tolist()
        ordered_names = num_cols + ohe_names

        contrib_df = pd.DataFrame({
            "Feature": ordered_names,
            "Contribution": X_emp_trans * coefs
        })
        contrib_df["AbsContrib"] = contrib_df["Contribution"].abs()
        top_contrib = contrib_df.sort_values("AbsContrib", ascending=False).head(8).sort_values("Contribution")

        fig_ind = px.bar(
            top_contrib,
            x="Contribution",
            y="Feature",
            orientation="h",
            title="Top Individual Log-Odds Risk Drivers",
            color=top_contrib["Contribution"] > 0,
            color_discrete_map={True: "#D9534F", False: "#2E86AB"},
        )
        fig_ind.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_ind, use_container_width=True)

# TAB 3: Department & Role View
with tab3:
    st.subheader("Aggregated Attrition Risk by Department & Job Role")
    dept_summary = (
        df.groupby("Department")
        .agg(
            Headcount=("EmployeeID", "count"),
            Avg_Predicted_Risk=("AttritionProbability", lambda x: round(x.mean() * 100, 1)),
            Historical_Attrition_Rate=("Attrition", lambda x: round(x.mean() * 100, 1)),
            High_Risk_Count=("RiskCategory", lambda x: (x == "High Risk").sum()),
            Avg_Monthly_Income=("MonthlyIncome", lambda x: round(x.mean(), 0)),
        )
        .reset_index()
    )
    st.dataframe(dept_summary, use_container_width=True)

    role_summary = (
        df.groupby(["Department", "JobRole"])
        .agg(
            Headcount=("EmployeeID", "count"),
            Avg_Predicted_Risk=("AttritionProbability", lambda x: round(x.mean() * 100, 1)),
            High_Risk_Count=("RiskCategory", lambda x: (x == "High Risk").sum()),
        )
        .reset_index()
        .sort_values("Avg_Predicted_Risk", ascending=False)
    )
    fig_role = px.bar(
        role_summary,
        x="Avg_Predicted_Risk",
        y="JobRole",
        color="Department",
        orientation="h",
        title="Mean Predicted Attrition Risk (%) by Job Role",
        labels={"Avg_Predicted_Risk": "Mean Predicted Risk (%)"},
    )
    st.plotly_chart(fig_role, use_container_width=True)

# TAB 4: Explainability & What-If Simulator
with tab4:
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.subheader("Global Drivers (Logistic Regression Log-Odds)")
        top_lr = lr_drivers_df.head(10).sort_values("Log_Odds_Coef")
        fig_lr = px.bar(
            top_lr,
            x="Log_Odds_Coef",
            y="Feature",
            orientation="h",
            color=top_lr["Log_Odds_Coef"] > 0,
            color_discrete_map={True: "#D9534F", False: "#2E86AB"},
        )
        fig_lr.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_lr, use_container_width=True)

    with col_exp2:
        st.subheader("Non-Linear Importance (Gradient Boosting)")
        top_gb = gb_imp_df.head(10).sort_values("Importance")
        fig_gb = px.bar(
            top_gb,
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#2E86AB"],
        )
        fig_gb.update_layout(height=360)
        st.plotly_chart(fig_gb, use_container_width=True)

    st.markdown("---")
    st.subheader(f"🎛️ What-If Retention Intervention Simulator (Base: {selected_emp_id})")
    st.write("Adjust compensation, overtime, travel, or satisfaction levers below to test retention interventions in real time:")

    base_emp = df_base[df_base["EmployeeID"] == selected_emp_id].iloc[0].copy()

    s1, s2, s3, s4 = st.columns(4)
    sim_income = s1.slider("Monthly Income ($)", 1000, 20000, int(base_emp["MonthlyIncome"]), step=250)
    sim_overtime = s2.selectbox("Overtime Status", ["No", "Yes"], index=0 if base_emp["OverTime"] == "No" else 1)
    sim_travel = s3.selectbox(
        "Business Travel",
        ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
        index=["Non-Travel", "Travel_Rarely", "Travel_Frequently"].index(base_emp["BusinessTravel"]),
    )
    sim_stock = s4.selectbox("Stock Option Level", [0, 1, 2, 3], index=int(base_emp["StockOptionLevel"]))

    s5, s6, s7, s8 = st.columns(4)
    sim_jobsat = s5.slider("Job Satisfaction (1-4)", 1, 4, int(base_emp["JobSatisfaction"]))
    sim_wlb = s6.slider("Work-Life Balance (1-4)", 1, 4, int(base_emp["WorkLifeBalance"]))
    sim_envsat = s7.slider("Environment Satisfaction (1-4)", 1, 4, int(base_emp["EnvironmentSatisfaction"]))
    sim_promo = s8.slider("Years Since Last Promotion", 0, 15, int(base_emp["YearsSinceLastPromotion"]))

    # Construct simulated record and recompute engineered features
    sim_raw = pd.DataFrame([base_emp.drop(["Attrition", "AttritionProbability", "RiskCategory", "ReasonCodes",
                                           "IncomeToExperienceRatio", "PromotionDelayRatio", "PromotionStagnantFlag",
                                           "EngagementCompositeScore", "WorkloadStressFlag"])])
    sim_raw["MonthlyIncome"] = sim_income
    sim_raw["OverTime"] = sim_overtime
    sim_raw["BusinessTravel"] = sim_travel
    sim_raw["StockOptionLevel"] = sim_stock
    sim_raw["JobSatisfaction"] = sim_jobsat
    sim_raw["WorkLifeBalance"] = sim_wlb
    sim_raw["EnvironmentSatisfaction"] = sim_envsat
    sim_raw["YearsSinceLastPromotion"] = sim_promo

    sim_feat = engineer_features(sim_raw).drop(columns=["EmployeeID"])
    new_prob = float(primary_model.predict_proba(sim_feat)[0, 1])
    orig_prob = float(base_emp["AttritionProbability"])
    delta_pp = (new_prob - orig_prob) * 100

    r1, r2, r3 = st.columns(3)
    r1.metric("Original Attrition Risk", f"{orig_prob*100:.1f}%", assign_risk_category(orig_prob, low_thresh, high_thresh))
    r2.metric("Simulated Attrition Risk", f"{new_prob*100:.1f}%", f"{delta_pp:+.1f} percentage points", delta_color="inverse")
    r3.metric("New Risk Tier", assign_risk_category(new_prob, low_thresh, high_thresh))
