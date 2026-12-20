"""Asnaf Student Educational Risk Checker: Streamlit prototype (Section 3.11).
Run locally with:  streamlit run app.py
"""
import pickle

import pandas as pd
import streamlit as st

import prep  # noqa: F401  (needed so pickle can find the Prepare class)
from prep import BINARY, NOMINAL, ORDINAL, PREDICTORS

st.set_page_config(page_title="Asnaf Student Risk Checker", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    """Load the saved model. If the file is missing or was saved with other library versions,
    train the same model again from the dataset (takes about a second)."""
    try:
        with open("risk_model.pkl", "rb") as f:
            bundle = pickle.load(f)
        bundle["pipeline"].predict_proba(pd.read_csv("sample_students.csv", keep_default_na=False, na_values=[""]))
        return bundle
    except Exception:
        from train_model import build_bundle
        return build_bundle()[0]


bundle = load_model()
pipeline, reference, threshold = bundle["pipeline"], bundle["reference"], bundle["threshold"]
coef = pd.Series(pipeline.named_steps["model"].coef_[0], index=reference.index)

# Words used to explain a prediction: (phrase when the student is below average, phrase when above average)
PHRASES = {
    "household_size": ("Small household", "Large household"),
    "dependents": ("Few dependents", "Many dependents"),
    "income": ("Low household income", "High household income"),
    "coursework_mark": ("Low coursework mark", "High coursework mark"),
    "attendance_rate": ("Low attendance", "High attendance"),
    "submission_rate": ("Low assignment submission", "High assignment submission"),
    "support_home": ("Low support at home", "Strong support at home"),
    "internet_quality": ("Poor internet quality", "Good internet quality"),
    "stress": ("Low perceived stress", "High perceived stress"),
    "motivation": ("Low academic motivation", "High academic motivation"),
    "teacher_support": ("Low support from teachers or lecturers", "Strong support from teachers or lecturers"),
    "residence": ("Living in an urban area", "Living in a rural area"),
    "zakat_assistance": ("Not receiving zakat assistance", "Receiving zakat assistance"),
    "part_time_work": ("No part-time work", "Working part-time"),
    "device_access": ("No access to a device", "Access to a device"),
    "parents_education": ("Low parents' education", "High parents' education"),
    "parents_employment": ("Parents not working", "Both parents working"),
    "cocurricular": ("Low co-curricular participation", "High co-curricular participation"),
    "other_funding_Scholarship": ("No scholarship", "Has a scholarship"),
}
# Gender, education level and loans are left out of the explanation: they are not things support can change,
# and the report shows the model cannot estimate the loan effect reliably.


def predict(students: pd.DataFrame) -> pd.Series:
    return pd.Series(pipeline.predict_proba(students[PREDICTORS])[:, 1], index=students.index)


def risk_factors(student: pd.DataFrame, n: int = 4) -> list[str]:
    """Features that push this student's risk above that of an average training student."""
    z = pipeline.named_steps["prep"].transform(student[PREDICTORS]).iloc[0]
    diff = z - reference
    contrib = (coef * diff)[list(PHRASES)].sort_values(ascending=False)
    return [PHRASES[f][int(diff[f] > 0)] for f, v in contrib.items() if v > 0.05][:n]


st.title("Asnaf Student Educational Risk Checker")
st.caption("Prototype for testing only. The model was trained on synthetic data, so its results are not valid for real students.")

tab_one, tab_list = st.tabs(["Check one student", "Check a class list (CSV file)"])

with tab_one:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Socio-economic")
        education_level = st.selectbox("Education level", NOMINAL["education_level"], index=1)
        gender = st.selectbox("Gender", ["Female", "Male"])
        residence = st.selectbox("Place of residence", ["Urban", "Rural"])
        income = st.number_input("Monthly household income (RM)", 0, 10000, 1500, step=50)
        household_size = st.number_input("Household size", 1, 15, 6)
        dependents = st.number_input("Number of dependents", 0, 12, 3)
        parents_education = st.selectbox("Parents' education", ORDINAL["parents_education"], index=1)
        parents_employment = st.selectbox("Parents' employment", ORDINAL["parents_employment"], index=1)
        zakat_assistance = st.selectbox("Educational zakat assistance", ["Received", "Not received"])
        other_funding = st.selectbox("Other funding", NOMINAL["other_funding"])
    with c2:
        st.subheader("Educational")
        coursework_mark = st.number_input("Coursework mark (%)", 0, 100, 65)
        attendance_rate = st.number_input("Attendance rate (%)", 0, 100, 90)
        submission_rate = st.number_input("Assignment submission rate (%)", 0, 100, 90)
        teacher_support = st.slider("Support from teachers or lecturers (1 = very low, 5 = very high)", 1, 5, 3)
        support_home = st.slider("Support at home (1 = very low, 5 = very high)", 1, 5, 3)
        motivation = st.slider("Academic motivation (1 = very low, 5 = very high)", 1, 5, 3)
        cocurricular = st.selectbox("Co-curricular participation", ORDINAL["cocurricular"], index=1)
    with c3:
        st.subheader("Digital and personal")
        device_access = st.selectbox("Access to a device for study", ["Yes", "No"])
        internet_quality = st.slider("Internet quality (1 = very poor, 5 = very good)", 1, 5, 3)
        stress = st.slider("Perceived stress (1 = very low, 5 = very high)", 1, 5, 3)
        part_time_work = st.selectbox("Part-time work", ["No", "Yes"])

    if st.button("Predict risk", type="primary"):
        student = pd.DataFrame([{
            "household_size": household_size, "dependents": dependents, "income": income,
            "coursework_mark": coursework_mark, "attendance_rate": attendance_rate, "submission_rate": submission_rate,
            "support_home": support_home, "internet_quality": internet_quality, "stress": stress,
            "motivation": motivation, "teacher_support": teacher_support, "gender": gender, "residence": residence,
            "zakat_assistance": zakat_assistance, "part_time_work": part_time_work, "device_access": device_access,
            "parents_education": parents_education, "parents_employment": parents_employment,
            "cocurricular": cocurricular, "education_level": education_level, "other_funding": other_funding}])
        p = float(predict(student).iloc[0])
        st.divider()
        r1, r2 = st.columns([1, 2])
        r1.metric("Predicted probability of being at risk", f"{p:.0%}")
        r1.progress(p)
        with r2:
            if p >= threshold:
                st.error("AT RISK: refer this student for support")
            else:
                st.success("Not at risk at this threshold")
            factors = risk_factors(student)
            if factors:
                st.markdown("**Main factors raising the risk**")
                st.markdown("\n".join(f"- {f}" for f in factors))
        st.caption("The result supports, and does not replace, the judgment of teachers and officers.")

with tab_list:
    st.write("Upload a CSV file with one row per student and the same 21 columns as the training data "
             "(for example `sample_students.csv`). Other columns, such as a student ID, are kept.")
    file = st.file_uploader("Class list (CSV)", type="csv")
    if file is not None:
        data = pd.read_csv(file, keep_default_na=False, na_values=[""])
        missing = [c for c in PREDICTORS if c not in data.columns]
        if missing:
            st.error("These columns are missing: " + ", ".join(missing))
        else:
            data["risk_probability"] = predict(data).round(3)
            data["prediction"] = (data["risk_probability"] >= threshold).map({True: "At risk", False: "Not at risk"})
            data = data.sort_values("risk_probability", ascending=False)
            st.write(f"{(data['prediction'] == 'At risk').sum()} of {len(data)} students are predicted to be at risk.")
            st.dataframe(data, use_container_width=True, hide_index=True)
            st.download_button("Download the results (CSV)", data.to_csv(index=False), "risk_results.csv", "text/csv")
