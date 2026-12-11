import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "latitude": [52.52, 48.85],
        "longitude": [13.40, 2.35],
        "accommodates": [2, 4],
        "bathrooms": [1.0, 1.0],
        "bedrooms": [1.0, 2.0],
        "beds": [1, 2],
        "minimum_nights": [2, 3],
        "neighbourhood_cleansed": ["Mitte", "Louvre"],
        "property_type": ["Apartment", "Apartment"],
        "room_type": ["Entire home/apt", "Private room"],
        "price": [100.0, 150.0],
    })


@pytest.fixture
def trained_pipeline(sample_data):
    numeric_columns = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
    categorical_columns = ["neighbourhood_cleansed", "property_type", "room_type"]

    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    preprocessor = ColumnTransformer([("numbers", numeric_pipeline, numeric_columns), ("category", categorical_pipeline, categorical_columns)])

    pipeline = Pipeline([("prepare", preprocessor), ("model", RandomForestRegressor(n_estimators=10, random_state=42))])

    X = sample_data.drop(columns=["price"])
    y = sample_data["price"]
    pipeline.fit(X, y)

    return pipeline