import pandas as pd

def test_prepare_data(sample_data):
    data = sample_data.copy()
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)

    df = data.drop_duplicates()
    
    feature_columns = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
    ]

    X = df[feature_columns]
    y = df["price"]

    assert len(df) == 2
    assert X.shape == (2, 10)
    assert len(y) == 2
    assert y.tolist() == [100.0, 150.0]
    assert "price" not in X.columns