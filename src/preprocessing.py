import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer
)

SEED = 100

# --------------------------------------------------
# 1. ORDINAL FEATURES
# --------------------------------------------------

quality_order = ["Po", "Fa", "TA", "Gd", "Ex"]
exposure_order = ["No", "Mn", "Av", "Gd"]
finish_order = ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

ORDINAL_CATEGORIES = {
    "ExterQual": quality_order,
    "ExterCond": quality_order,
    "BsmtQual": quality_order,
    "BsmtCond": quality_order,
    "HeatingQC": quality_order,
    "KitchenQual": quality_order,
    "FireplaceQu": quality_order,
    "GarageQual": quality_order,
    "GarageCond": quality_order,
    "BsmtExposure": exposure_order,
    "BsmtFinType1": finish_order,
    "BsmtFinType2": finish_order
}

ORDINAL_COLS = list(ORDINAL_CATEGORIES.keys())


# --------------------------------------------------
# 2. LOG TRANSFORMATION
# --------------------------------------------------

LOG_COLS = [
    "LotFrontage", "LotArea", "MasVnrArea",
    "BsmtFinSF1", "BsmtFinSF2", "TotalBsmtSF",
    "1stFlrSF", "GrLivArea", "LowQualFinSF",
    "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
    "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal"
]


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def create_features(df):
    df = df.copy()

    df["TotalSF"] = (
        df["TotalBsmtSF"].fillna(0)
        + df["1stFlrSF"]
        + df["2ndFlrSF"]
    )

    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

    df["TotalBath"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"].fillna(0)
        + 0.5 * df["BsmtHalfBath"].fillna(0)
    )

    return df


# --------------------------------------------------
# 4. CUSTOM IMPUTER
# --------------------------------------------------

class HouseImputer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.neighborhood_medians_ = (
            X.groupby("Neighborhood")["LotFrontage"].median()
        )
        self.global_median_ = X["LotFrontage"].median()

        return self

    def transform(self, X):
        X = X.copy()

        X["LotFrontage"] = X["LotFrontage"].fillna(
            X["Neighborhood"].map(self.neighborhood_medians_)
        )

        X["LotFrontage"] = X["LotFrontage"].fillna(
            self.global_median_
        )

        zero_cols = [
            "MasVnrArea", "GarageYrBlt", "GarageArea",
            "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
            "BsmtUnfSF", "TotalBsmtSF",
            "BsmtFullBath", "BsmtHalfBath"
        ]

        X[zero_cols] = X[zero_cols].fillna(0)

        semantic_cols = [
            "Alley", "MasVnrType", "GarageType",
            "GarageFinish", "PoolQC", "Fence",
            "MiscFeature", "BsmtQual", "BsmtCond",
            "BsmtExposure", "BsmtFinType1",
            "BsmtFinType2", "FireplaceQu",
            "GarageQual", "GarageCond"
        ]

        X[semantic_cols] = X[semantic_cols].fillna("None")

        return X


# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessing_pipeline(X):

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    ordinal_cols = [
        col for col in categorical_cols
        if col in ORDINAL_COLS
    ]

    nominal_cols = [
        col for col in categorical_cols
        if col not in ordinal_cols
    ]

    log_numeric_cols = [
        col for col in LOG_COLS
        if col in numeric_cols
    ]

    other_numeric_cols = [
        col for col in numeric_cols
        if col not in log_numeric_cols
    ]

    numeric_log_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(
            np.log1p,
            feature_names_out="one-to-one"
        )),
        ("scaler", StandardScaler())
    ])

    numeric_other_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    ordinal_pipeline = Pipeline(steps=[
        ("encoder", OrdinalEncoder(
            categories=[
                ["None"] + ORDINAL_CATEGORIES[col]
                for col in ordinal_cols
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
        ("scaler", StandardScaler())
    ])

    nominal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num_log", numeric_log_pipeline, log_numeric_cols),
        ("num_other", numeric_other_pipeline, other_numeric_cols),
        ("ordinal", ordinal_pipeline, ordinal_cols),
        ("nominal", nominal_pipeline, nominal_cols)
    ])

    return Pipeline(steps=[
        ("house_imputer", HouseImputer()),
        ("preprocessor", preprocessor)
    ])