import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve
)
from features import engineer_features, assign_risk_category, generate_reason_codes


def run_training(data_path: str = "data/Palo Alto Networks.csv") -> None:
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    df_raw = pd.read_csv(data_path)
    df = engineer_features(df_raw)

    X = df.drop(columns=["Attrition", "EmployeeID"])
    y = df["Attrition"]

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    }

    metrics_rows = []
    pipelines = {}
    roc_data = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "f1", "recall"])

        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1_Score": round(f1_score(y_test, y_pred), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
            "CV_ROC_AUC_Mean": round(cv_res["test_roc_auc"].mean(), 4),
            "CV_ROC_AUC_Std": round(cv_res["test_roc_auc"].std(), 4),
        })

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv("artifacts/model_metrics.csv", index=False)

    joblib.dump(pipelines["Logistic Regression"], "artifacts/primary_model.joblib")
    joblib.dump(pipelines["Gradient Boosting"], "artifacts/gb_model.joblib")

    ohe_names = (
        pipelines["Logistic Regression"]
        .named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(cat_cols)
        .tolist()
    )
    feature_names = num_cols + ohe_names

    lr_coefs = pd.DataFrame({
        "Feature": feature_names,
        "Log_Odds_Coef": pipelines["Logistic Regression"].named_steps["classifier"].coef_[0],
        "Abs_Coef": np.abs(pipelines["Logistic Regression"].named_steps["classifier"].coef_[0]),
    }).sort_values("Abs_Coef", ascending=False)
    lr_coefs.to_csv("artifacts/lr_feature_drivers.csv", index=False)

    gb_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": pipelines["Gradient Boosting"].named_steps["classifier"].feature_importances_,
    }).sort_values("Importance", ascending=False)
    gb_imp.to_csv("artifacts/gb_feature_importance.csv", index=False)

    probs_all = pipelines["Logistic Regression"].predict_proba(X)[:, 1]
    df["AttritionProbability"] = np.round(probs_all, 4)
    df["RiskCategory"] = [assign_risk_category(p) for p in probs_all]
    df["ReasonCodes"] = df.apply(generate_reason_codes, axis=1)
    df.to_csv("artifacts/scored_employees.csv", index=False)

    print("Training complete. Metrics summary:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    run_training()
