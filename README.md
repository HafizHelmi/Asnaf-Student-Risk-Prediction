# Asnaf Student Educational Risk Checker

A Streamlit prototype that predicts whether an asnaf student (primary, secondary or university) is at risk of poor
academic performance, using Logistic Regression. It is part of the Data Science Project "Development of an Asnaf Student
Educational Risk Prediction System Using Machine Learning" (UMPSA).

**The model is trained on synthetic data. Its results are for demonstration only and are not valid for real students.**

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app: one-student form and class-list (CSV) upload |
| `prep.py` | Column lists and the preparation step (fill-in, encoding, scaling) |
| `train_model.py` | Trains the final model once and saves it as `risk_model.pkl` |
| `risk_model.pkl` | The saved model (created by `train_model.py`) |
| `requirements.txt` | Libraries that Streamlit Community Cloud installs |
| `asnaf_students_synthetic.csv` | The synthetic dataset (1,000 students) |
| `sample_students.csv` | 20 test students to try the upload tab |

## Run on your computer

```
pip install streamlit pandas numpy scikit-learn imbalanced-learn
python train_model.py
streamlit run app.py
```

## Deploy

Code → Git → GitHub → Streamlit Community Cloud. Every `git push` makes Streamlit Cloud rebuild the app.
