import io
import pandas as pd
from src.train import read_s3_csv


def test_read_s3_csv(monkeypatch):
    csv_data = (
        "latitude,longitude,accommodates,price\n"
        "52.52,13.40,2,100\n"
        "48.85,2.35,4,150\n"
    )

    class FakeS3:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(csv_data.encode("utf-8"))}

    def fake_client(*args, **kwargs):
        return FakeS3()

    monkeypatch.setattr("src.train.boto3.client", fake_client)

    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("KEY_ID", "test")
    monkeypatch.setenv("ACCESS_KEY", "test")
    monkeypatch.setenv("S3_REGION", "ru-1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    result = read_s3_csv()

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (2, 4)
    assert result["price"].tolist() == [100, 150]