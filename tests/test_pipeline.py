import pickle
import numpy as np

def test_pipeline_predictions(trained_pipeline, sample_data):
    X = sample_data.drop(columns=["price"])

    transformed = trained_pipeline.named_steps["prepare"].transform(X)
    predictions = trained_pipeline.predict(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] == 12
    assert predictions.shape == (len(X),)

def test_pipeline_save_load(trained_pipeline, sample_data, tmp_path):
    X = sample_data.drop(columns=["price"])
    predictions_before = trained_pipeline.predict(X)

    model_path = tmp_path / "pipeline.pkl"
    with open(model_path, "wb") as file:
        pickle.dump(trained_pipeline, file)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(predictions_before, predictions_after)