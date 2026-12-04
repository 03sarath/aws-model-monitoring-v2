"""AWS Lambda function that checks SageMaker captured traffic for data drift using PSI."""

from __future__ import annotations

import io
import json
import logging
import os
from typing import Any

import boto3
import numpy as np
import pandas as pd

logger = logging.getLogger()
logger.setLevel(logging.INFO)

NUMERIC_FEATURES: tuple[str, ...] = (
    "Account Length", "VMail Message", "Day Mins", "Day Calls",
    "Eve Mins", "Eve Calls", "Night Mins", "Night Calls",
    "Intl Mins", "Intl Calls", "CustServ Calls",
)


def calculate_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins from reference data."""
    ref_vals = ref.dropna().to_numpy(dtype=float)
    cur_vals = cur.dropna().to_numpy(dtype=float)
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    edges = np.unique(np.quantile(ref_vals, np.linspace(0.0, 1.0, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref_vals, edges)[0] / len(ref_vals), 1e-4, None)
    cur_pct = np.clip(np.histogram(cur_vals, edges)[0] / len(cur_vals), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    """Return a DataFrame of feature, psi, and drift flag."""
    rows = [{"feature": c, "psi": round(calculate_psi(ref_df[c], cur_df[c]), 4)} for c in NUMERIC_FEATURES]
    df = pd.DataFrame(rows)
    df["drift"] = df["psi"] > threshold
    return df


def load_latest_captures(s3: Any, bucket: str, prefix: str, cols: list[str], max_files: int = 5) -> pd.DataFrame:
    """Load the newest JSONL capture files from S3 into a feature DataFrame."""
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    files = sorted(
        [o for o in resp.get("Contents", []) if o["Key"].endswith(".jsonl")],
        key=lambda o: o["LastModified"],
        reverse=True,
    )[:max_files]

    rows: list[list[float]] = []
    for obj in files:
        body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read().decode("utf-8")
        for line in body.splitlines():
            if not line.strip():
                continue
            csv_row = json.loads(line)["captureData"]["endpointInput"]["data"].strip()
            vals = [float(x) for x in csv_row.split(",")]
            if len(vals) == len(cols):
                rows.append(vals)
    return pd.DataFrame(rows, columns=cols)


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Scheduled entry point invoked by EventBridge."""
    bucket = os.environ["BUCKET"]
    ref_key = os.environ["REFERENCE_KEY"]
    capture_prefix = os.environ["CAPTURE_PREFIX"]
    endpoint_name = os.environ["ENDPOINT_NAME"]
    threshold = float(os.environ.get("PSI_THRESHOLD", "0.2"))

    s3 = boto3.client("s3")
    cw = boto3.client("cloudwatch")

    ref_body = s3.get_object(Bucket=bucket, Key=ref_key)["Body"].read()
    ref_df = pd.read_csv(io.BytesIO(ref_body)).drop(columns=["Churn"], errors="ignore")
    cur_df = load_latest_captures(s3, bucket, capture_prefix, list(ref_df.columns))

    if cur_df.empty:
        logger.warning("No captured rows found under s3://%s/%s", bucket, capture_prefix)
        return {"statusCode": 200, "rows_analyzed": 0, "drifted_count": 0, "drifted_features": []}

    drift_df = check_drift(ref_df, cur_df, threshold=threshold)
    drifted = drift_df.loc[drift_df["drift"], "feature"].tolist()

    cw.put_metric_data(
        Namespace="DataDrift",
        MetricData=[{
            "MetricName": "DriftedFeatures",
            "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
            "Value": float(len(drifted)),
            "Unit": "Count",
        }],
    )
    logger.info("Analyzed %d rows: %d drifted (%s)", len(cur_df), len(drifted), drifted)

    return {
        "statusCode": 200,
        "endpoint_name": endpoint_name,
        "rows_analyzed": len(cur_df),
        "drifted_count": len(drifted),
        "drifted_features": drifted,
        "psi_scores": dict(zip(drift_df["feature"], drift_df["psi"])),
    }
