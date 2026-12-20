"""Column lists and the preparation step (Section 3.8), shared by train_model.py and app.py."""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

NUMERIC = ["household_size", "dependents", "income", "coursework_mark", "attendance_rate", "submission_rate",
           "support_home", "internet_quality", "stress", "motivation", "teacher_support"]
BINARY = {"gender": "Male", "residence": "Rural", "zakat_assistance": "Received", "part_time_work": "Yes", "device_access": "Yes"}
ORDINAL = {"parents_education": ["None", "Primary", "Secondary", "Tertiary"],
           "parents_employment": ["None", "One", "Both"], "cocurricular": ["None", "Low", "High"]}
NOMINAL = {"education_level": ["Primary", "Secondary", "University"], "other_funding": ["None", "Loan", "Scholarship"]}
PREDICTORS = NUMERIC + list(BINARY) + list(ORDINAL) + list(NOMINAL)
SCALE_COLS = NUMERIC + list(ORDINAL)


class Prepare(BaseEstimator, TransformerMixin):
    """Fill in missing values (median / mode), encode the categories and scale, all learned from the training set."""

    def fit(self, Xd, y=None):
        self.fill = {c: Xd[c].median() for c in NUMERIC}
        self.fill.update({c: Xd[c].mode().iloc[0] for c in ORDINAL})
        self.scaler = StandardScaler().fit(self._encode(Xd.fillna(self.fill))[SCALE_COLS])
        return self

    @staticmethod
    def _encode(Xd):
        out = Xd[NUMERIC].copy()
        for c, one in BINARY.items():
            out[c] = (Xd[c] == one).astype(int)
        for c, order in ORDINAL.items():
            out[c] = Xd[c].map({v: i for i, v in enumerate(order)}).astype(int)
        for c, cats in NOMINAL.items():
            for v in cats[1:]:
                out[f"{c}_{v}"] = (Xd[c] == v).astype(int)
        return out

    def transform(self, Xd):
        out = self._encode(Xd.fillna(self.fill))
        out[SCALE_COLS] = self.scaler.transform(out[SCALE_COLS])
        return out
