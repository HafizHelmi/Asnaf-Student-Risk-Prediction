"""Step 2 of deployment: train the final model once and persist it to risk_model.pkl.
Run on your own computer:  python train_model.py
It repeats the split and preparation of Notebooks 3 and 4, so the model is the same as in the report."""
import pickle
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from prep import PREDICTORS, Prepare

SEED = 2026
BEST_C = 0.1          # the value of C chosen by GridSearchCV in Notebook 4 (change it if your Notebook 4 gives another value)

def build_bundle():
    """Train the final model and return it with what the app needs."""
    df = pd.read_csv("asnaf_students_synthetic.csv", keep_default_na=False, na_values=[""])
    X, y = df[PREDICTORS].copy(), df["at_risk"].astype(int)
    strata = df["education_level"] + "_" + y.astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=strata, random_state=SEED)

    prep = Prepare().fit(X_train)                                   # learned from the training set only
    Xtr = prep.transform(X_train)
    Xbal, ybal = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(Xtr, y_train)   # balance for training only
    model = LogisticRegression(C=BEST_C, max_iter=2000, random_state=SEED).fit(Xbal, ybal)

    # For use, only the preparation step and the model are needed (SMOTE is never used when predicting).
    pipeline = Pipeline([("prep", prep), ("model", model)])
    bundle = {"pipeline": pipeline,
              "reference": Xtr.mean(),          # the average training student, used to explain each prediction
              "threshold": 0.5}
    return bundle, X_test, y_test


if __name__ == "__main__":
    bundle, X_test, y_test = build_bundle()
    p = bundle["pipeline"].predict_proba(X_test)[:, 1]
    print(f"Check on the 200 test students: AUC = {roc_auc_score(y_test, p):.3f} (the report gives about 0.95)")
    with open("risk_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    X_test.head(20).to_csv("sample_students.csv", index=False)  # a small class list to try the upload tab
    print("Saved risk_model.pkl and sample_students.csv")
