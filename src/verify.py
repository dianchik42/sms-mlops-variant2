"""Compare HTTP output with frozen pipelines on the entire held-out test set."""
import argparse
import json
import time

import httpx
import joblib
import numpy as np
import pandas as pd

from src.prepare import ROOT, write_json


def check(url, tag):
    pipeline = joblib.load(ROOT / f"models/{tag}/pipeline.joblib")
    metadata = json.loads((ROOT / f"models/{tag}/metadata.json").read_text())
    data = pd.read_csv(ROOT / "data/sms.csv", index_col="id", keep_default_na=False)
    ids = json.loads((ROOT / "data/split.json").read_text())["test"]
    texts = data.loc[ids, "text"].str.strip().tolist()
    predictions, probabilities, durations = [], [], []
    with httpx.Client(base_url=url, timeout=30) as client:
        response = client.get("/health")
        response.raise_for_status()
        health = response.json()
        assert health["model_version"] == metadata["version"]
        for start in range(0, len(texts), 100):
            before = time.perf_counter()
            response = client.post("/predict", json={"texts": texts[start:start+100]})
            durations.append((time.perf_counter()-before)*1000)
            response.raise_for_status()
            result = response.json()
            assert result["model_version"] == metadata["version"]
            predictions.extend(result["predictions"])
            probabilities.extend(result["spam_probability"])
        assert predictions == pipeline.predict(texts).tolist()
        spam_column = list(pipeline.classes_).index("spam")
        np.testing.assert_allclose(probabilities, pipeline.predict_proba(texts)[:, spam_column], rtol=1e-10, atol=1e-12)
        invalid = [{}, {"texts": []}, {"texts": "hello"}, {"texts": [42]}, {"texts": [None]},
                   {"texts": ["  "]}, {"texts": ["a"*5001]}, {"texts": ["a"]*101}, {"texts": ["ok"], "extra": True}]
        codes = [client.post("/predict", json=body).status_code for body in invalid]
        codes.append(client.post("/predict", content="{invalid", headers={"Content-Type": "application/json"}).status_code)
        assert codes == [422]*10
        sample_request = json.loads((ROOT / "sample_request.json").read_text())
        sample = client.post("/predict", json=sample_request)
        sample.raise_for_status()
    return {"tag": tag, "health": health, "test_rows": len(texts), "predictions_equal": True,
            "probabilities_equal": True, "invalid_status_codes": codes,
            "batch_latency_ms_median": float(np.median(durations)), "sample_request": sample_request, "sample_response": sample.json()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tag", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()
    result = check(args.url, args.tag)
    write_json(ROOT / "results/api_check.json", result)
    print(json.dumps(result, indent=2))
