"""Export both Registry versions, or restore the saved MLflow snapshot."""
import argparse
import json
import sqlite3
import zipfile

import joblib
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.prepare import ROOT, sha256, write_json
from src.train import NAME, tracking


def snapshot():
    # Normalize only known artifact locations in our stopped local SQLite store.
    with sqlite3.connect(ROOT / "mlflow-data/tracking.db") as db:
        for table, column in (("experiments", "artifact_location"), ("runs", "artifact_uri"),
                              ("logged_models", "artifact_location"), ("model_versions", "storage_location")):
            for (value,) in db.execute(f"SELECT DISTINCT {column} FROM {table}").fetchall():
                if value and "/mlflow-data/artifacts" in value.replace("\\", "/"):
                    relative = "mlflow-data/artifacts" + value.replace("\\", "/").split("/mlflow-data/artifacts", 1)[1]
                    db.execute(f"UPDATE {table} SET {column}=? WHERE {column}=?", (relative, value))
        db.execute("UPDATE experiments SET artifact_location='mlflow-data/default' WHERE experiment_id=0")
    with zipfile.ZipFile(ROOT / "results/mlflow-snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "mlflow-data").rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true", help="Restore MLflow without training; requires absent mlflow-data")
    args = parser.parse_args()
    if args.restore:
        if (ROOT / "mlflow-data").exists():
            raise SystemExit("mlflow-data already exists; restore into a clean checkout")
        with zipfile.ZipFile(ROOT / "results/mlflow-snapshot.zip") as archive:
            for member in archive.namelist():
                if not (ROOT / member).resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError("Invalid snapshot path")
            archive.extractall(ROOT)
    tracking()
    registry = json.loads((ROOT / "results/registry.json").read_text())
    for tag, item in zip(("v1", "v2"), registry["versions"]):
        pipeline = mlflow.sklearn.load_model(f"models:/{NAME}/{item['version']}")
        directory = ROOT / "models" / tag
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, directory / "pipeline.joblib")
        write_json(directory / "metadata.json", {**item, "image_tag": f"sms-filter:{tag}", "sha256": sha256(directory / "pipeline.joblib")})
    alias = MlflowClient().get_model_version_by_alias(NAME, "champion")
    assert str(alias.version) == registry["versions"][-1]["version"]
    model = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
    texts = pd.read_csv(ROOT / "data/sms.csv", keep_default_na=False).text.tolist()
    assert model.predict(texts).tolist() == joblib.load(ROOT / "models/v2/pipeline.joblib").predict(texts).tolist()
    write_json(ROOT / "results/export_check.json", {"champion_version": str(alias.version), "rows": len(texts), "equal": True})
    write_json(ROOT / "sample_request.json", {"texts": ["See you tomorrow at the station.", "Congratulations! Claim your FREE cash prize now!"]})
    snapshot()
    print("Export and champion equality check passed; MLflow snapshot saved")


if __name__ == "__main__":
    main()
