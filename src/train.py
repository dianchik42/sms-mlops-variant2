"""Six independently fitted pipelines; validation selection; one test evaluation."""
import json
import os
import time

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.prepare import ROOT, SEED, sha256, write_json

NAME = "sms-filter-variant2"


def tracking():
    os.chdir(ROOT)
    (ROOT / "mlflow-data/artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow-data/tracking.db")


def scores(labels, predictions):
    return {"f1_spam": f1_score(labels, predictions, pos_label="spam"),
            "precision_spam": precision_score(labels, predictions, pos_label="spam", zero_division=0),
            "recall_spam": recall_score(labels, predictions, pos_label="spam"),
            "accuracy": accuracy_score(labels, predictions)}


def main():
    tracking()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert sha256(ROOT / "data" / name) == digest, f"Changed dataset file: {name}"
    df = pd.read_csv(ROOT / "data/sms.csv", index_col="id", keep_default_na=False)
    split = json.loads((ROOT / "data/split.json").read_text())
    sets = [set(split[name]) for name in ("train", "validation", "test")]
    assert set.union(*sets) == set(df.index)
    assert sum(map(len, sets)) == len(set.union(*sets))
    train, validation, test = [df.loc[split[name]] for name in ("train", "validation", "test")]
    experiment_name = "variant2-sms-experiments"
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location="mlflow-data/artifacts")
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()
    configurations = [("MultinomialNB", 0.1, 1), ("MultinomialNB", 0.1, 2), ("MultinomialNB", 1.0, 2),
                      ("LogisticRegression", 1.0, 1), ("LogisticRegression", 4.0, 2), ("LogisticRegression", 16.0, 2)]
    results = []
    for number, (algorithm, value, ngram_max) in enumerate(configurations, 1):
        classifier = MultinomialNB(alpha=value) if algorithm == "MultinomialNB" else LogisticRegression(C=value, solver="liblinear", max_iter=2000, random_state=SEED)
        pipeline = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, ngram_max), sublinear_tf=True)), ("classifier", classifier)])
        params = {**pipeline.get_params()["classifier"].get_params(), "algorithm": algorithm,
                  "ngram_max": ngram_max, "sublinear_tf": True, "seed": SEED}
        with mlflow.start_run(run_name=f"experiment-{number:02d}") as run:
            # Avoid automatic username, workstation and repository metadata.
            for tag in client.get_run(run.info.run_id).data.tags:
                if tag.startswith("mlflow.") and tag != "mlflow.runName":
                    client.delete_tag(run.info.run_id, tag)
            mlflow.set_tags({"variant": "2", "dataset": "UCI SMS Spam Collection", "split": "70/15/15", "selection": "validation F1(spam)"})
            mlflow.log_params(params)
            start = time.perf_counter()
            pipeline.fit(train.text.tolist(), train.label)
            fit_seconds = time.perf_counter() - start
            predictions = pipeline.predict(validation.text.tolist())
            metrics = scores(validation.label, predictions)
            mlflow.log_metrics({**{f"validation_{k}": v for k, v in metrics.items()}, "fit_seconds": fit_seconds})
            mlflow.log_artifacts(str(ROOT / "data"), artifact_path="dataset")
            mlflow.log_dict({"labels": ["ham", "spam"], "matrix": confusion_matrix(validation.label, predictions, labels=["ham", "spam"]).tolist()}, "validation_confusion.json")
            example = train.text.head(2).tolist()
            model_info = mlflow.sklearn.log_model(pipeline, name="text_pipeline", input_example=example,
                signature=infer_signature(example, pipeline.predict(example)), pip_requirements=["scikit-learn==1.7.2", "numpy==2.3.3", "scipy==1.16.2", "joblib==1.5.2"])
            results.append({"number": number, "run_id": run.info.run_id, "model_uri": model_info.model_uri,
                            "params": params, **metrics, "fit_seconds": fit_seconds})
    ranked = sorted(results, key=lambda r: (-r["f1_spam"], -r["precision_spam"], r["number"]))
    versions = []
    for role, result in (("baseline", ranked[1]), ("champion", ranked[0])):
        version = mlflow.register_model(result["model_uri"], NAME)
        client.set_model_version_tag(NAME, version.version, "role", role)
        versions.append({"version": str(version.version), "role": role, "run_id": result["run_id"], "experiment": result["number"]})
    client.set_registered_model_alias(NAME, "champion", versions[-1]["version"])
    champion = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
    predictions = champion.predict(test.text.tolist())
    final = {**scores(test.label, predictions), "rows": len(test), "labels": ["ham", "spam"],
             "confusion_matrix": confusion_matrix(test.label, predictions, labels=["ham", "spam"]).tolist()}
    for key, value in scores(test.label, predictions).items():
        client.log_metric(ranked[0]["run_id"], f"test_{key}", value)
    selection = {"rule": "maximum validation F1(spam), then precision, then experiment number", "winner": ranked[0]["number"],
                 "reason": "TF-IDF is fitted only on train; test is used after selection; exported pipelines include preprocessing."}
    client.log_dict(ranked[0]["run_id"], selection, "selection.json")
    client.log_dict(ranked[0]["run_id"], final, "test_metrics.json")
    write_json(ROOT / "results/experiments.json", results)
    pd.json_normalize(results).to_csv(ROOT / "results/experiments.csv", index=False)
    write_json(ROOT / "results/selection.json", selection)
    write_json(ROOT / "results/test_metrics.json", final)
    write_json(ROOT / "results/registry.json", {"name": NAME, "alias": "champion", "versions": versions})
    print(json.dumps({"selection": selection, "test": final}, indent=2))


if __name__ == "__main__":
    main()
