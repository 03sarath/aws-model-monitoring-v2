"""AWS Lambda handler that checks SageMaker captured traffic for data drift using PSI."""

from __future__ import annotations

import base64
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
    "Account Length",
    "VMail Message",
    "Day Mins",
    "Day Calls",
    "Eve Mins",
    "Eve Calls",
    "Night Mins",
    "Night Calls",
    "Intl Mins",
    "Intl Calls",
    "CustServ Calls",
)

CLOUDWATCH_NAMESPACE = "DataDrift"
METRIC_NAME = "DriftedFeatures"
DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_MAX_CAPTURE_FILES = 5
DEFAULT_N_BINS = 10
PSI_EPSILON = 1e-4


def calculate_psi(
    ref_series: pd.Series,
    cur_series: pd.Series,
    n_bins: int = DEFAULT_N_BINS,
    eps: float = PSI_EPSILON,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current series."""
    ref_clean = ref_series.dropna().to_numpy(dtype=float)
    cur_clean = cur_series.dropna().to_numpy(dtype=float)
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    # Extend outer edges to +/- inf so shifted values fall into the outer bins.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

    ref_pct = np.clip(ref_counts / len(ref_clean), eps, None)
    cur_pct = np.clip(cur_counts / len(cur_clean), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    features: tuple[str, ...] = NUMERIC_FEATURES,
    threshold: float = DEFAULT_PSI_THRESHOLD,
) -> pd.DataFrame:
    """Compute PSI for each numeric feature and flag features above threshold."""
    results = []
    for col in features:
        psi_value = calculate_psi(ref_df[col], cur_df[col])
        results.append(
            {
                "feature": col,
                "psi": round(psi_value, 4),
                "drift": bool(psi_value > threshold),
            }
        )
    return pd.DataFrame(results)


def parse_capture_jsonl(body: str, feature_columns: list[str]) -> list[list[float]]:
    """Parse SageMaker Data Capture JSONL text into numeric feature rows."""
    rows: list[list[float]] = []
    expected_cols = len(feature_columns)

    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        endpoint_input = record.get("captureData", {}).get("endpointInput", {})
        raw_data = endpoint_input.get("data", "")
        encoding = endpoint_input.get("encoding", "CSV").upper()

        if encoding == "BASE64":
            raw_data = base64.b64decode(raw_data).decode("utf-8")

        for csv_line in raw_data.splitlines():
            csv_line = csv_line.strip()
            if not csv_line:
                continue
            values = [float(val) for val in csv_line.split(",")]
            if len(values) == expected_cols:
                rows.append(values)

    return rows


def load_reference_from_s3(s3_client: Any, bucket: str, key: str) -> pd.DataFrame:
    """Load the training reference CSV from S3 and drop the Churn label column."""
    obj = s3_client.get_object(Bucket=bucket, Key=key)
    ref_df = pd.read_csv(io.BytesIO(obj["Body"].read()))
    if "Churn" in ref_df.columns:
        ref_df = ref_df.drop(columns=["Churn"])
    return ref_df


def load_latest_captures_from_s3(
    s3_client: Any,
    bucket: str,
    prefix: str,
    feature_columns: list[str],
    max_files: int = DEFAULT_MAX_CAPTURE_FILES,
) -> pd.DataFrame:
    """Read the most recent JSONL capture files from S3 into a feature DataFrame."""
    paginator = s3_client.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            if item["Key"].endswith(".jsonl"):
                objects.append(item)

    if not objects:
        return pd.DataFrame(columns=feature_columns)

    # Sort newest first and inspect the latest N files.
    objects.sort(key=lambda item: item["LastModified"], reverse=True)
    latest_keys = [item["Key"] for item in objects[:max_files]]

    all_rows: list[list[float]] = []
    for key in latest_keys:
        body = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        all_rows.extend(parse_capture_jsonl(body, feature_columns))

    return pd.DataFrame(all_rows, columns=feature_columns)


def publish_drift_metric(
    cw_client: Any,
    endpoint_name: str,
    drifted_count: int,
) -> None:
    """Push the DriftedFeatures count metric to CloudWatch."""
    cw_client.put_metric_data(
        Namespace=CLOUDWATCH_NAMESPACE,
        MetricData=[
            {
                "MetricName": METRIC_NAME,
                "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
                "Value": float(drifted_count),
                "Unit": "Count",
            }
        ],
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Entry point invoked by EventBridge on a schedule."""
    bucket = os.environ["BUCKET"]
    reference_key = os.environ["REFERENCE_KEY"]
    capture_prefix = os.environ["CAPTURE_PREFIX"]
    endpoint_name = os.environ["ENDPOINT_NAME"]
    psi_threshold = float(os.environ.get("PSI_THRESHOLD", DEFAULT_PSI_THRESHOLD))
    max_files = int(os.environ.get("MAX_CAPTURE_FILES", DEFAULT_MAX_CAPTURE_FILES))

    s3_client = boto3.client("s3")
    cw_client = boto3.client("cloudwatch")

    ref_df = load_reference_from_s3(s3_client, bucket, reference_key)
    feature_columns = list(ref_df.columns)
    cur_df = load_latest_captures_from_s3(
        s3_client,
        bucket,
        capture_prefix,
        feature_columns,
        max_files=max_files,
    )

    if cur_df.empty:
        logger.warning("No captured inference rows found under s3://%s/%s", bucket, capture_prefix)
        return {
            "statusCode": 200,
            "endpoint_name": endpoint_name,
            "rows_analyzed": 0,
            "drifted_count": 0,
            "drifted_features": [],
            "psi_scores": {},
        }

    drift_df = check_drift(ref_df, cur_df, threshold=psi_threshold)
    drifted_features = drift_df.loc[drift_df["drift"], "feature"].tolist()
    drifted_count = len(drifted_features)

    publish_drift_metric(cw_client, endpoint_name, drifted_count)
    logger.info(
        "Analyzed %d rows for %s: %d drifted features (%s)",
        len(cur_df),
        endpoint_name,
        drifted_count,
        drifted_features,
    )

    psi_scores = dict(zip(drift_df["feature"], drift_df["psi"]))
    return {
        "statusCode": 200,
        "endpoint_name": endpoint_name,
        "rows_analyzed": len(cur_df),
        "drifted_count": drifted_count,
        "drifted_features": drifted_features,
        "psi_scores": psi_scores,
    }
