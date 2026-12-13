# %% Imports
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from scipy import sparse
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report, make_scorer)
RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 160)





# %% 1.1
df = pd.read_csv("Telco-Customer-Churn.csv")
display(df.head())
print("shape:", df.shape, "\n")
df.info()
print("\ndtypes:\n", df.dtypes)





# %% 1.2
raw_total = df["TotalCharges"].copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
invalid = df[df["TotalCharges"].isna()]
print("Invalid values:", len(invalid), "| raw value:", raw_total[invalid.index].map(repr).unique().tolist())
display(invalid[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])
print("tenure of invalid rows:", invalid["tenure"].unique(), "| all rows with tenure==0:", (df["tenure"] == 0).sum())
print("Churn of invalid rows:", invalid["Churn"].value_counts().to_dict())
valid = df.dropna(subset=["TotalCharges"])
print("corr(tenure, TotalCharges) = %.3f | median TotalCharges/(tenure*MonthlyCharges) = %.3f"
      % (valid["tenure"].corr(valid["TotalCharges"]), (valid["TotalCharges"] / (valid["tenure"] * valid["MonthlyCharges"])).median()))





# %% 1.3
numeric_eda = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_eda = [c for c in df.columns if c not in numeric_eda + ["customerID", "Churn"]]
print("Numerical  :", numeric_eda)
print("Categorical:", categorical_eda)
churn_flag = (df["Churn"] == "Yes").astype(int)      # kept outside df so it cannot leak into X
print("\nSeniorCitizen churn rate %:", (churn_flag.groupby(df["SeniorCitizen"]).mean() * 100).round(1).to_dict())





# %% 1.4
print("Missing values:", df.isna().sum()[lambda s: s > 0].to_dict())
feat = df.drop(columns="customerID")
print("Duplicate records (excluding customerID):", feat.duplicated().sum(), "| tenure of rows involved:", df.loc[feat.duplicated(keep=False), "tenure"].unique())
counts = df["Churn"].value_counts()
display(pd.DataFrame({"count": counts, "percent": (counts / len(df) * 100).round(2)}))





# %% 1.5
def churn_rate(col):
    return (churn_flag.groupby(df[col]).mean() * 100).sort_values(ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
for ax, col in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
    r = churn_rate(col)
    sns.barplot(x=r.index, y=r.values, ax=ax, palette="viridis")
    for i, v in enumerate(r.values): ax.text(i, v + .8, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set(title=f"Churn rate by {col}", xlabel="", ylabel="churn rate (%)", ylim=(0, 55)); ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, col in zip(axes, ["tenure", "MonthlyCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", stat="density", common_norm=False, element="step",
                 palette={"No": "#4C72B0", "Yes": "#C44E52"}, bins=30, ax=ax)
    ax.set_title(f"Distribution of {col} by Churn")
plt.tight_layout(); plt.show()
print(df.groupby("Churn")[["tenure", "MonthlyCharges"]].agg(["mean", "median"]).round(1))

corr = df[numeric_eda].corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Correlation heatmap (numerical features)"); plt.show()





# %% 1.6
for c in categorical_eda: print(f"{c:18s}", sorted(df[c].unique()))
internet_services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
no_int = df["InternetService"].eq("No")
print("\nInternetService == 'No':", no_int.sum(), "| each add-on's 'No internet service' level identical to it:",
      all((df[c] == "No internet service").equals(no_int) for c in internet_services))
no_ph = df["PhoneService"].eq("No")
print("PhoneService == 'No':", no_ph.sum(), "| MultipleLines 'No phone service' identical to it:", (df["MultipleLines"] == "No phone service").equals(no_ph))
print()
for c in ["TechSupport", "OnlineSecurity", "SeniorCitizen", "Partner", "Dependents", "PaperlessBilling"]:
    print(f"Churn % by {c}:", churn_rate(c).round(1).to_dict())
tb = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
print("Churn % by tenure band:", (churn_flag.groupby(tb).mean() * 100).round(1).to_dict())





# %% 2.1
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
def iqr_limits(s, k=1.5):
    q1, q3 = s.quantile(.25), s.quantile(.75); iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
for ax, c in zip(axes, num_cols):
    sns.boxplot(x=df[c], ax=ax, color="#8fb4d9"); ax.set_title(c)
plt.tight_layout(); plt.show()

rows = []
for c in num_cols:
    s = df[c].dropna(); lo, hi = iqr_limits(s)
    rows.append({"feature": c, "lower fence": lo, "upper fence": hi, "min": s.min(), "max": s.max(), "# outliers": int(((s < lo) | (s > hi)).sum())})
display(pd.DataFrame(rows).set_index("feature").round(2))





# %% 2.2
_X = df.drop(columns=["customerID", "Churn"]); _y = churn_flag
_tr, _te = train_test_split(_X.index, test_size=0.2, random_state=RANDOM_STATE, stratify=_y)   # same split as Task 3
rows = []
for c in num_cols:
    lo, hi = iqr_limits(_X.loc[_tr, c].dropna())                 # limits from TRAIN only
    tr, te = _X.loc[_tr, c], _X.loc[_te, c]
    rows.append({"feature": c, "lower (train)": lo, "upper (train)": hi,
                 "outliers in train": int(((tr < lo) | (tr > hi)).sum()), "outliers in test": int(((te < lo) | (te > hi)).sum())})
display(pd.DataFrame(rows).set_index("feature").round(2))





# %% 3.1,3.2
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
display(pd.DataFrame({"rows": [len(y), len(y_train), len(y_test)], "churners": [y.sum(), y_train.sum(), y_test.sum()],
                      "churn %": [y.mean() * 100, y_train.mean() * 100, y_test.mean() * 100]}, index=["full", "train", "test"]).round(2))





# %% 4.1
X_train, X_test = X_train.copy(), X_test.copy()
for d in (X_train, X_test):
    d["SeniorCitizen"] = d["SeniorCitizen"].map({0: "No", 1: "Yes"})
numeric_features = X_train.select_dtypes(include="number").columns.tolist()
categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()
print("Numerical  :", numeric_features); print("Categorical:", categorical_features)





# %% 4.2
num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
total_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0)), ("scaler", StandardScaler())])
cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])

def make_model(clf):
    pre = ColumnTransformer([("num", num_pipe, ["tenure", "MonthlyCharges"]),
                             ("total", total_pipe, ["TotalCharges"]),
                             ("cat", cat_pipe, categorical_features)])
    return Pipeline([("preprocess", pre), ("classifier", clf)])      # fitted on training data only, inside every fit/CV fold





# %% 4.3
miss = X_train["TotalCharges"].isna()
print("Missing TotalCharges - train: %d, test: %d" % (miss.sum(), X_test["TotalCharges"].isna().sum()))
print("tenure of missing rows:", X_train.loc[miss, "tenure"].unique(), "| their churn labels:", y_train[miss].unique())
print("Train median of TotalCharges: %.1f | MonthlyCharges of the missing rows: %s" % (X_train["TotalCharges"].median(), X_train.loc[miss, "MonthlyCharges"].round(1).tolist()))





# %% 5.1,5.2
models = {
    "Dummy (most_frequent)":          make_model(DummyClassifier(strategy="most_frequent")),
    "Logistic Regression (default)":  make_model(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    "Logistic Regression (balanced)": make_model(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
}
def evaluate(model, X_, y_):
    pred, proba = model.predict(X_), model.predict_proba(X_)[:, 1]
    return {"Accuracy": accuracy_score(y_, pred), "Precision": precision_score(y_, pred, zero_division=0),
            "Recall": recall_score(y_, pred), "F1": f1_score(y_, pred, zero_division=0), "ROC-AUC": roc_auc_score(y_, proba)}
for m in models.values(): m.fit(X_train, y_train)
train_perf = pd.DataFrame({n: evaluate(m, X_train, y_train) for n, m in models.items()}).T
print("TRAINING performance (diagnostic only)"); display(train_perf.round(3))





# %% 6.A
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
           "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
cv_raw = {n: cross_validate(m, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1) for n, m in models.items()}
cv_mean = pd.DataFrame({n: {names[k]: r[f"test_{k}"].mean() for k in scoring} for n, r in cv_raw.items()}).T
cv_std  = pd.DataFrame({n: {names[k]: r[f"test_{k}"].std()  for k in scoring} for n, r in cv_raw.items()}).T
display(cv_mean.round(3).astype(str) + " ± " + cv_std.round(3).astype(str))
print("Best candidate by mean CV F1:", cv_mean["F1"].idxmax())





# %% 6.B
param_grid = {"classifier__C": [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 100], "classifier__class_weight": [None, "balanced"]}
grid = GridSearchCV(make_model(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)), param_grid,
                    scoring=scoring, refit="f1", cv=skf, n_jobs=-1)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_, "| best CV F1: %.4f" % grid.best_score_)
bi = grid.best_index_
tuned_mean = pd.Series({names[k]: grid.cv_results_[f"mean_test_{k}"][bi] for k in scoring})
tuned_std  = pd.Series({names[k]: grid.cv_results_[f"std_test_{k}"][bi] for k in scoring})
cv_mean.loc["Logistic Regression (tuned)"] = tuned_mean; cv_std.loc["Logistic Regression (tuned)"] = tuned_std
display(pd.DataFrame({"default LR": cv_mean.loc["Logistic Regression (default)"], "tuned LR": tuned_mean,
                      "difference": tuned_mean - cv_mean.loc["Logistic Regression (default)"]}).round(4))





# %% 7.1
final_models = {"Logistic Regression (default)": models["Logistic Regression (default)"],
                "Logistic Regression (balanced)": models["Logistic Regression (balanced)"],
                "Logistic Regression (tuned)": grid.best_estimator_}
test_perf = pd.DataFrame({n: evaluate(m, X_test, y_test) for n, m in final_models.items()}).T
display(test_perf.round(4))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, (n, m) in zip(axes, final_models.items()):
    ConfusionMatrixDisplay.from_estimator(m, X_test, y_test, display_labels=["No churn", "Churn"], cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(n.replace("Logistic Regression ", "LR "), fontsize=11); ax.grid(False)
plt.tight_layout(); plt.show()
for n, m in final_models.items():
    print("=" * 60, "\n" + n, "\n" + "=" * 60)
    print(classification_report(y_test, m.predict(X_test), target_names=["No churn", "Churn"], digits=3))





# %% 7.2
train_all = pd.DataFrame({n: evaluate(m, X_train, y_train) for n, m in final_models.items()}).T
rows = []
for n in final_models:
    for label, src in [("Train", train_all), ("CV (mean)", cv_mean), ("Test", test_perf)]:
        rows.append({"Model": n.replace("Logistic Regression ", "LR "), "Dataset": label, **src.loc[n, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].to_dict()})
display(pd.DataFrame(rows).set_index(["Model", "Dataset"]).round(3))





# %% 8.1
display(test_perf[["Accuracy", "Recall"]].round(3))
print("Accuracy of always predicting 'No churn': %.3f" % (1 - y_test.mean()))




# %% 8.3
final_name = "Logistic Regression (tuned)"      # chosen from TRAINING cross-validation results only (see discussion below)
print("Chosen model:", final_name)
print("Params: C =", final_models[final_name]["classifier"].get_params()["C"], "| class_weight =", final_models[final_name]["classifier"].get_params()["class_weight"])
compare = pd.concat({"CV F1": cv_mean["F1"], "CV Recall": cv_mean["Recall"], "CV ROC-AUC": cv_mean["ROC-AUC"],
                     "Test F1": test_perf["F1"], "Test Recall": test_perf["Recall"], "Test ROC-AUC": test_perf["ROC-AUC"], "Test Accuracy": test_perf["Accuracy"]}, axis=1)
display(compare.round(3))





# %% 8.4
final_pipe = final_models["Logistic Regression (tuned)"]
feat_names = [n.split("__", 1)[1] for n in final_pipe["preprocess"].get_feature_names_out()]
raw = pd.Series(final_pipe["classifier"].coef_[0], index=feat_names)
# With full one-hot encoding only differences between the levels of a feature are identified, so each categorical coefficient is
# reported relative to the average level of its own feature (numeric features unchanged).
onehot = final_pipe["preprocess"].named_transformers_["cat"]["onehot"]
parent = {f"{c}_{v}": c for c, vals in zip(categorical_features, onehot.categories_) for v in vals}
is_cat = raw.index.isin(parent.keys())
centred = raw.where(~is_cat, raw - raw.groupby(raw.index.map(lambda n: parent.get(n, n))).transform("mean"))
# Identical dummy columns ('No internet service' x7, 'No phone service' x2) are merged by summing their coefficients.
Xt = final_pipe["preprocess"].transform(X_train); Xt = Xt.toarray() if sparse.issparse(Xt) else np.asarray(Xt)
groups = pd.Series(range(len(feat_names))).groupby([hash(Xt[:, j].tobytes()) for j in range(Xt.shape[1])]).apply(list)
rows = []
for idx in groups:
    nm = [feat_names[j] for j in idx]
    if len(nm) == 1: label = nm[0]
    elif any("internet" in n.lower() for n in nm): label = "No internet service (x%d identical columns)" % len(nm)
    else: label = "No phone service (x%d identical columns)" % len(nm)
    rows.append((label, centred.iloc[idx].sum()))
coef_df = pd.DataFrame(rows, columns=["feature", "coefficient"]).set_index("feature").sort_values("coefficient", ascending=False)
coef_df["odds ratio"] = np.exp(coef_df["coefficient"])
print("Top 10 POSITIVE features (increase churn risk)"); display(coef_df.head(10).round(3))
print("Top 10 NEGATIVE features (decrease churn risk)"); display(coef_df.tail(10).iloc[::-1].round(3))