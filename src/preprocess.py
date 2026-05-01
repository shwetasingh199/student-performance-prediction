from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from src.config import NUMERIC_FEATURES

def build_preprocessor():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES)
        ]
    )
    return preprocessor