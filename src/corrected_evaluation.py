"""Corrected evaluation for the ISTM 6217 IoT energy-routing project.
Fix: split the data FIRST, then apply SMOTE and scaling to the training data only
(inside each cross-validation fold), so no synthetic samples reach the test data.
Also reports a baseline and checks how the label is defined.
Run from the repo root: python src/corrected_evaluation.py
"""
from pathlib import Path
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "iot_energy_management_dataset.csv")
df["Area_m2"] = df["Area_m2"].apply(lambda x: float(x.split("x")[0]) ** 2)
df["Optimization_Technique_Encoded"] = (df["Optimization_Technique"] == "ICSHSO-Based").astype(int)
base = ["Nodes","Area_m2","Initial_Energy_J","Transmission_Rate_pps","Network_Lifetime_Improvement_%","Energy_Consumption_Reduction_%","PDR_%","End_to_End_Delay_ms","Residual_Energy_Utilization_%","Reduction_in_Redundant_Transmissions_%","Optimization_Technique_Encoded"]
for c in base[:-1]:
    lo, hi = df[c].quantile(.01), df[c].quantile(.99); df[c] = df[c].clip(lo, hi)
def fe(d):
    d = d.copy()
    d["Energy_Efficiency_Score"] = d["Network_Lifetime_Improvement_%"]*.5 + d["Energy_Consumption_Reduction_%"]*.5
    d["Network_Quality_Index"] = d["PDR_%"]/(1+d["End_to_End_Delay_ms"]/100)
    d["Node_Density"] = d["Nodes"]/d["Area_m2"]
    d["Redundancy_Efficiency"] = d["Residual_Energy_Utilization_%"]/(d["Reduction_in_Redundant_Transmissions_%"]+1)
    return d
df = fe(df)
feats = base + ["Energy_Efficiency_Score","Network_Quality_Index","Node_Density","Redundancy_Efficiency"]
X, y = df[feats].values, df["Optimization_Effective"].values
print("class counts", np.bincount(y))
models = {
 "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
 "Neural Network (MLP)": lambda: MLPClassifier(hidden_layer_sizes=(256,128,64,32), alpha=1e-3, max_iter=1500, early_stopping=True, random_state=42),
 "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
}
def report(name, yt, prob):
    pr = (prob>=.5).astype(int)
    tn,fp,fn,tp = confusion_matrix(yt,pr).ravel()
    print(f"  {name:22s} acc {accuracy_score(yt,pr):.3f} prec {precision_score(yt,pr,zero_division=0):.3f} rec {recall_score(yt,pr):.3f} f1 {f1_score(yt,pr):.3f} auc {roc_auc_score(yt,prob):.3f} ap {average_precision_score(yt,prob):.3f}  TP{tp} FN{fn} FP{fp} TN{tn}")

print("\n(A) ORIGINAL (leaky): SMOTE on all 500, then split")
Xs, ys = SMOTE(random_state=42, k_neighbors=5).fit_resample(X, y)
sc = StandardScaler(); Xs = sc.fit_transform(Xs)
Xtr, Xt, ytr, yt = train_test_split(Xs, ys, test_size=.30, random_state=42, stratify=ys)
Xv, Xte, yv, yte = train_test_split(Xt, yt, test_size=.5, random_state=42, stratify=yt)
print("  test size", len(yte), "positives", int(yte.sum()))
for n,m in models.items(): mm=m().fit(Xtr,ytr); report(n, yte, mm.predict_proba(Xte)[:,1])

print("\n(B) CORRECT: split first (70/15/15), SMOTE + scaler on train only")
Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=.30, random_state=42, stratify=y)
Xv, Xte, yv, yte = train_test_split(Xt, yt, test_size=.5, random_state=42, stratify=yt)
print("  test size", len(yte), "positives", int(yte.sum()))
sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
Xtr_r, ytr_r = SMOTE(random_state=42, k_neighbors=5).fit_resample(Xtr_s, ytr)
for n,m in models.items(): mm=m().fit(Xtr_r,ytr_r); report(n, yte, mm.predict_proba(Xte_s)[:,1])

print("\n(C) CORRECT, more reliable: repeated stratified 5-fold CV (5x5), SMOTE inside each training fold")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
for n,m in models.items():
    pipe = Pipeline([("sc",StandardScaler()),("sm",SMOTE(random_state=42)),("m",m())])
    r = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy","precision","recall","f1","roc_auc","average_precision"])
    print(f"  {n:22s} " + " ".join(f"{k[5:]} {r[k].mean():.3f}±{r[k].std():.3f}" for k in ["test_accuracy","test_precision","test_recall","test_f1","test_roc_auc","test_average_precision"]))
print("  baseline 'always Not Effective' accuracy:", round(1-y.mean(),3))

print("\n(D) How is the target defined? shallow tree on raw columns")
t = DecisionTreeClassifier(max_depth=4, random_state=0).fit(df[base], y)
print("  train acc", round(t.score(df[base], y),3)); print(export_text(t, feature_names=base))

print("\n(E) The label is a fixed rule: ICSHSO-Based AND PDR > 85 AND lifetime gain > 20 AND energy reduction > 15")
rule = (df["Optimization_Technique_Encoded"]==1)&(df["PDR_%"]>85)&(df["Network_Lifetime_Improvement_%"]>20)&(df["Energy_Consumption_Reduction_%"]>15)
print("  rule matches label on", f"{(rule.astype(int)==y).mean():.1%}", "of rows")

print("\n(F) Using only settings known BEFORE running the network (nodes, area, energy, rate, technique)")
pre = ["Nodes","Area_m2","Initial_Energy_J","Transmission_Rate_pps","Optimization_Technique_Encoded"]
for n,m in {"Logistic Regression":LogisticRegression(max_iter=1000),"Random Forest":RandomForestClassifier(n_estimators=200,random_state=42)}.items():
    r = cross_validate(Pipeline([("sc",StandardScaler()),("sm",SMOTE(random_state=42)),("m",m)]), df[pre].values, y, cv=cv, scoring=["roc_auc","f1"])
    print(f"  {n:22s} roc_auc {r['test_roc_auc'].mean():.3f}  f1 {r['test_f1'].mean():.3f}")
