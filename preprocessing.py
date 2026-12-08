from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["age", "avg_glucose_level"]
BMI_COL = ["bmi"]
CAT_COLS = ["gender", "ever_married", "work_type",
            "Residence_type", "smoking_status"]
BIN_COLS = ["hypertension", "heart_disease"]


def build_prep():
    bmi_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("bmi", bmi_pipe, BMI_COL),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("bin", "passthrough", BIN_COLS),
    ])


# sampler


def get_samplers(random_state=42):
    """Trả về 5 cách xử lý mất cân bằng. 'none' và 'class_weight' không dùng sampler."""
    return {
        "none": None,
        "class_weight": None,   # B đặt class_weight="balanced" trong mô hình
        "smote": SMOTE(random_state=random_state),
        "adasyn": ADASYN(random_state=random_state),
        "undersample": RandomUnderSampler(random_state=random_state),
    }
