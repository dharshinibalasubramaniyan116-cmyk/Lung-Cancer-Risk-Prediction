"""Re-creates lungcancer.pkl exactly as in the notebook pipeline."""
import pandas as pd, joblib, sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE = Path(__file__).parent
df = pd.read_csv(BASE / "data" / "dataset_11000_with_missing_duplicates.csv")
int_like = [c for c in df.columns if c != "gender"]
df[int_like] = df[int_like].astype("Int64")
cat_missing = [c for c in df.columns if c not in ["age", "lung_cancer"]]
df["age"] = df["age"].fillna(int(df["age"].median()))
for c in cat_missing:
    df[c] = df[c].fillna(df[c].mode()[0])
ints = ["age"] + [c for c in cat_missing if c != "gender"]
df[ints] = df[ints].astype(int)
df = df.drop_duplicates()
q1, q3 = df["age"].quantile(.25), df["age"].quantile(.75); iqr = q3 - q1
df_clean = df[~((df["age"] < q1 - 1.5*iqr) | (df["age"] > q3 + 1.5*iqr))].reset_index(drop=True)
cat_cols = df_clean.select_dtypes(include=["object", "string", "category"]).columns
encoder = OrdinalEncoder()
df_clean[cat_cols] = encoder.fit_transform(df_clean[cat_cols]).astype(int)
corr = df_clean.corr(numeric_only=True)["lung_cancer"].drop("lung_cancer")
drop = [corr[corr > 0].idxmin(), corr[corr < 0].idxmax()]
red = df_clean.drop(columns=drop)
X, y = red.drop(columns=["lung_cancer"]), red["lung_cancer"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
scaler = StandardScaler(); Xtr_s = scaler.fit_transform(Xtr); Xte_s = scaler.transform(Xte)
cands = {
 "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
 "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
 "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
 "SVC": (SVC(kernel="rbf", C=1.0, gamma="scale"), True)}
res = {}
for n, (m, s) in cands.items():
    m.fit(Xtr_s if s else Xtr, ytr); p = m.predict(Xte_s if s else Xte)
    res[n] = dict(accuracy=accuracy_score(yte,p), precision=precision_score(yte,p), recall=recall_score(yte,p), f1=f1_score(yte,p))
best = max(res, key=lambda k: res[k]["f1"])
model, needs = cands[best]
pkg = {"model": model, "scaler": scaler if needs else None, "encoder": encoder,
       "categorical_columns": cat_cols.tolist(), "feature_columns": X.columns.tolist()}
joblib.dump(pkg, BASE / "model" / "lungcancer.pkl")
(BASE / "model" / "metrics.json").write_text(__import__("json").dumps(
    {"best": best, "results": res, "removed_features": drop, "rows": int(len(df_clean)),
     "train_rows": int(len(Xtr)), "test_rows": int(len(Xte))}, indent=2))
print("best", best, "features", X.columns.tolist(), "removed", drop, "shape", X.shape)
print({k: round(v["f1"],5) for k,v in res.items()})
if hasattr(model, "coef_"):
    print(dict(zip(X.columns, model.coef_[0].round(3))), model.intercept_)
print(encoder.categories_, cat_cols.tolist())
