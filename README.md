# AWS SageMaker Model Monitoring — Complete Instructor & Code Guide

A 30-minute hands-on MLOps lab for deploying a real-time ML model on Amazon SageMaker, capturing live traffic, detecting **data drift** using **Population Stability Index (PSI)**, and automating monitoring with **EventBridge, AWS Lambda, and CloudWatch**.

> **Why no SageMaker Model Monitor schedules?**  
> Amazon SageMaker Model Monitor schedules (`CreateDataQualityJobDefinition`) are in maintenance mode and closed to new AWS accounts. However, `suggest_baseline()` still works because it runs as a standard SageMaker Processing job. This lab replaces Model Monitor schedules with a lightweight, transparent **PSI + EventBridge + Lambda** pipeline that works on **any** AWS account—and is much easier for students to understand.

---

## 1. Real-World Use Case & Why This Matters

- **The Model:** A pre-trained **XGBoost telecom customer churn model** (`model/xgb-churn-prediction-model.tar.gz`). Given 69 customer behavior features (account length, daytime/evening/night call minutes, customer service calls, plan type, state, etc.), it predicts whether a customer is likely to leave (**churn**).
- **The Problem (Silent Model Decay):** In production, real-world customer behavior changes over time—for example, a billing outage causes a spike in `CustServ Calls` (Customer Service Calls), or a new promotional plan increases `Day Mins` and `Eve Mins`. The endpoint still returns HTTP `200 OK`, so standard infrastructure monitoring sees nothing wrong, even while prediction accuracy silently collapses.
- **How This Solution Helps:**
  1. **Captures** 100% of live inference inputs & outputs in Amazon S3 automatically.
  2. **Baselines** what "normal" training data looks like.
  3. **Measures Data Drift** using **PSI** (Population Stability Index) comparing live captured traffic against the training (reference) data.
  4. **Automates & Alerts** every 5 minutes using EventBridge + Lambda + CloudWatch Alarms, and visualizes exactly *which* features drifted inside Jupyter.

---

## 2. Architecture

![AWS SageMaker Model Monitoring — PSI Drift Detection Architecture](docs/architecture.jpg)

### How the 5 Stages Fit Together

1. **Stage 1 — Jupyter Notebook (SageMaker):**
   - Deploys the XGBoost model to a SageMaker real-time endpoint.
   - Uploads the training dataset (`training-dataset-with-header.csv`) to S3 as the **baseline/reference data**.
   - Runs `suggest_baseline()` (a SageMaker Processing job) to compute baseline statistics and constraints.
   - Sends both **clean** traffic and **artificially drifted** traffic to the endpoint.
2. **Stage 2 — Amazon SageMaker Endpoint (`DataCaptureConfig` = 100%):**
   - Serves real-time predictions and automatically logs every request/response payload as `.jsonl` files into Amazon S3.
3. **Stage 3 — Amazon S3 Bucket:**
   - Central storage with two key folders:
     - `baselining/data/` — holds the **reference CSV** (`training-dataset-with-header.csv`).
     - `datacapture/` — holds the **live captured JSONL files** written by the endpoint.
4. **Stage 4 — Amazon EventBridge + AWS Lambda:**
   - **EventBridge** acts as a cron scheduler (`rate(5 minutes)`) that triggers the **Lambda function** (`drift_lambda.py`).
   - **AWS Lambda** (using the AWS-managed **AWSSDKPandas** layer for `pandas`/`numpy`) reads the reference CSV and latest capture files from S3, computes **PSI** across the 11 numeric features, and counts how many exceed `0.2`.
5. **Stage 5 — Amazon CloudWatch (+ Feedback to Notebook):**
   - Lambda pushes the custom metric `DataDrift / DriftedFeatures` to **CloudWatch**.
   - A **CloudWatch Alarm** fires if `DriftedFeatures > 3` (with optional **SNS** email/Slack alerts).
   - Back in Jupyter, Part D Step 5 queries CloudWatch and plots a **summary table**, a **per-feature PSI bar chart**, and a **CloudWatch timeline**.

---

## 3. Datasets Used in This Lab

| Role in Lab | File | Details |
| :--- | :--- | :--- |
| **Baseline & Reference Data** | `test_data/training-dataset-with-header.csv` | 2,333 training rows with headers (70 columns: `Churn` label + 69 features). Used in Part B for `suggest_baseline()`, and in Part C/Lambda (with `Churn` dropped) as the reference distribution. |
| **Clean Test Traffic** | `test_data/test-dataset-input-cols.csv` | 333 real test rows (69 feature columns, no `Churn` label; note row 0 is a mangled header row). Part A sends 180 rows (`test_sample.csv`) → **0 drifted features**. |
| **Simulated Drifted Traffic** | `test_data/test_drifted.csv` (generated in Part C) | Copy of `test-dataset-input-cols.csv` (minus row 0) with 3 features shifted: `Day Mins` ×1.4, `Eve Mins` ×1.3, `CustServ Calls` +3 → **3 drifted features flagged**. |

### Key Features We Shift to Demonstrate Drift
- **`Day Mins`**: Total daytime call minutes used by the customer (multiplied by `1.4`).
- **`Eve Mins`**: Total evening call minutes used by the customer (multiplied by `1.3`).
- **`CustServ Calls`**: Number of **Customer Service Calls** the customer placed to support (increased by `+3`).

---

## 4. Prerequisites & Cost Warning

### AWS Service Quotas (Service Quotas → Amazon SageMaker)
- `ml.m4.xlarge for endpoint usage` >= 1 (Part A endpoint; or change `instance_type` to `ml.m5.xlarge` / `ml.t2.medium`)
- `ml.t3.xlarge for processing job usage` >= 2 (Part B `suggest_baseline()`)

### IAM Permissions
Your SageMaker Notebook execution role needs:
- **SageMaker & S3:** `AmazonSageMakerFullAccess` (and access to the default S3 bucket)
- **CloudWatch:** `cloudwatch:PutMetricData`, `cloudwatch:PutMetricAlarm`, `cloudwatch:DeleteAlarms`, `cloudwatch:GetMetricStatistics`
- **IAM (for Lambda role):** `iam:CreateRole`, `iam:AttachRolePolicy`, `iam:PutRolePolicy`, `iam:DetachRolePolicy`, `iam:DeleteRolePolicy`, `iam:DeleteRole`, `iam:PassRole`
- **Lambda & EventBridge:** `lambda:CreateFunction`, `lambda:AddPermission`, `lambda:DeleteFunction`, `lambda:GetLayerVersion`, `events:PutRule`, `events:PutTargets`, `events:RemoveTargets`, `events:DeleteRule`, `events:DisableRule`

> **Cost Warning:** A running SageMaker endpoint (`ml.m4.xlarge`) incurs hourly charges even when idle. Always run the **Delete resources** cells at the end of `SageMaker-ModelMonitoring.ipynb` as soon as the session finishes.

---

## 5. Cell-by-Cell & Variable-by-Variable Code Guide (`SageMaker-ModelMonitoring.ipynb`)

Run the notebook **top-to-bottom in order**. Below is a plain-English explanation of every code cell and every variable so you can walk students through it live.

---

### Setup Cell — Initialize AWS Session, Role & S3 Paths
**What it does:** Connects to your AWS account, grabs your region and IAM execution role, and defines the S3 bucket and folder where captured endpoint payloads will be saved.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `sm_session` | `sagemaker.Session()` object | Manages communication with SageMaker and AWS services. |
| `region` | AWS Region string (e.g. `us-east-1`) | Ensures all resources (endpoint, Lambda, EventBridge, CloudWatch) are created in the same region. |
| `role` | SageMaker execution IAM Role ARN | Grants SageMaker permission to read/write S3 and run jobs. |
| `bucket` | Default SageMaker S3 bucket name | Central bucket storing the model, baseline CSV, and captured JSONL data. |
| `prefix` | `"sagemaker/DEMO-ModelMonitor"` | Top-level folder prefix inside S3 to keep demo files organized. |
| `data_capture_prefix` | `"sagemaker/DEMO-ModelMonitor/datacapture"` | Subfolder inside S3 where endpoint payloads are captured. |
| `s3_capture_upload_path` | Full `s3://...` URI for data capture | Passed directly into `DataCaptureConfig`. |

---

### PART A: Deploy Endpoint & Capture Real-Time Traffic

#### Cell A1 — Upload Pre-Trained Model to S3
**What it does:** Uploads `model/xgb-churn-prediction-model.tar.gz` from the notebook to S3 so SageMaker can deploy it.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `model_file` | Binary file handle to the local `.tar.gz` model | Source stream uploaded to S3. |
| `s3_key` | S3 object path for the model archive | Destination key inside `bucket`. |

#### Cell A2 — Create SageMaker `Model` Object
**What it does:** Points SageMaker to the XGBoost container image and our uploaded model file in S3.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `model_name` | Timestamped model name string | Unique name for reference/logging. |
| `model_url` | HTTPS S3 URL of the uploaded `.tar.gz` | Tells SageMaker where to load model weights from. |
| `image_uri` | Official AWS XGBoost `0.90-1` Docker image URI | The serving runtime that executes predictions. |
| `model` | SageMaker `Model` object | Ready to be deployed as a live endpoint. |

#### Cell A3 — Deploy Endpoint with `DataCaptureConfig`
**What it does:** Launches an `ml.m4.xlarge` real-time endpoint and enables 100% data capture to S3. *(Takes ~4–5 minutes.)*

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `endpoint_name` | Timestamped endpoint name | Uniquely identifies this live endpoint in SageMaker, S3, Lambda, and CloudWatch. |
| `data_capture_config` | `DataCaptureConfig(enable_capture=True, sampling_percentage=100, ...)` | Tells SageMaker to log 100% of inference requests & responses to `s3_capture_upload_path`. |
| `predictor` | Deployed SageMaker `Predictor` handle | Used to invoke the endpoint (and delete it at the end). |

#### Cell A4 — Invoke Endpoint with Clean Sample Traffic
**What it does:** Takes the first 180 rows of `test_data/test-dataset-input-cols.csv` (`test_sample.csv`) and sends one request per second to the endpoint (~3 minutes).

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `predictor` | `Predictor` configured with `CSVSerializer()` | Sends raw CSV strings with `Content-Type: text/csv`. |
| `payload` | Single CSV row string (69 comma-separated values) | Input features for one customer prediction. |
| `response` | Model's churn probability prediction | Returned by the XGBoost endpoint. |

#### Cells A5–A7 — List and Inspect Captured JSONL Data in S3
**What it does:** Lists the `.jsonl` capture files SageMaker wrote to S3 and pretty-prints one JSON record so students can see the exact structure (`captureData.endpointInput.data` and `captureData.endpointOutput.data`).

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `s3_client` | Boto3 S3 client | Lists and downloads capture files from S3. |
| `current_endpoint_capture_prefix` | `datacapture/<endpoint_name>` | Scopes S3 lookups to only this endpoint's captured files. |
| `capture_files` | List of S3 keys for `.jsonl` files | Shows how SageMaker partitions captures by `yyyy/mm/dd/hh`. |
| `get_obj_body(obj_key)` | Helper function reading an S3 file as UTF-8 text | Lets us inspect raw JSONL lines. |
| `capture_file` | Text content of the newest `.jsonl` file | Used to print a sample captured inference record. |

---

### PART B: Baseline Statistics & Constraints

#### Cells B1–B2 — Upload Training Dataset to S3
**What it does:** Defines S3 paths for baselining and uploads `test_data/training-dataset-with-header.csv` to S3.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `baseline_prefix` | `sagemaker/DEMO-ModelMonitor/baselining` | Base S3 folder for baseline data and outputs. |
| `baseline_data_prefix` / `baseline_data_uri` | Folder/URI for `training-dataset-with-header.csv` | Input location for `suggest_baseline()` and later for Lambda's `REFERENCE_KEY`. |
| `baseline_results_prefix` / `baseline_results_uri` | Folder/URI for generated `statistics.json` & `constraints.json` | Output location of the Processing job. |

#### Cell B3 — Run `suggest_baseline()` Processing Job
**What it does:** Runs a SageMaker Processing job (`2 × ml.t3.xlarge`) that profiles every column of the training CSV to compute min, max, mean, standard deviation, and data-type constraints. *(Takes ~4–5 minutes; still works on new AWS accounts.)*

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `my_default_monitor` | `DefaultModelMonitor` configured with `2 × ml.t3.xlarge` | Launches the SageMaker baseline Processing job. |

#### Cells B4–B5 — View Baseline Statistics & Constraints
**What it does:** Loads the generated JSON reports into pandas DataFrames using `pd.json_normalize`.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `job` | `my_default_monitor.latest_baselining_job` | Handle to the completed baseline job. |
| `schema_df` | DataFrame of feature statistics (mean, std, min, max, completeness) | Shows students the statistical profile of the training data. |
| `constraints_df` | DataFrame of suggested feature constraints | Shows expected data types and completeness rules. |

---

### PART C: Drift Detection with PSI

#### Cell C1 — Load Reference Dataset
**What it does:** Loads `test_data/training-dataset-with-header.csv` locally and drops `Churn`.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `ref_df` | DataFrame of 2,333 rows × 69 features | Our **reference distribution** representing normal training data. |
| `feature_columns` | List of the 69 feature names in exact order | Used as column headers when parsing headerless CSV payloads captured from the endpoint. |

#### Cell C2 — Load Captured Endpoint Data from S3
**What it does:** Lists all `.jsonl` capture files for our endpoint, extracts `captureData.endpointInput.data` from each JSON line, and builds a DataFrame.

| Variable / Function | What it holds / does | Why we need it |
| :--- | :--- | :--- |
| `get_capture_keys()` | Returns sorted `.jsonl` keys under `current_endpoint_capture_prefix` | Reusable helper called before and after sending drifted traffic. |
| `load_captures(keys)` | Reads S3 JSONL files and parses each CSV row into floats | Converts raw SageMaker capture logs into a clean pandas DataFrame. |
| `clean_keys` | S3 keys from Part A's clean traffic | Saved so we can later isolate only the *new* drifted capture files. |
| `clean_df` | DataFrame of clean captured inference rows | Input to our clean-traffic sanity check. |

#### Cell C3 — Define the PSI Drift Function
**What it does:** Implements **Population Stability Index (PSI)** in pure `numpy` + `pandas` (no `scipy` or `Evidently`), so the exact same logic runs inside AWS Lambda.

| Variable / Function | What it holds / does | Why we need it |
| :--- | :--- | :--- |
| `NUMERIC_FEATURES` | The 11 continuous columns (`Account Length`, `VMail Message`, `Day Mins`, `Day Calls`, `Eve Mins`, `Eve Calls`, `Night Mins`, `Night Calls`, `Intl Mins`, `Intl Calls`, `CustServ Calls`) | PSI measures distribution shift on continuous numeric features (the other 58 columns are one-hot `0/1` indicators). |
| `calculate_psi(ref, cur, bins=10)` | Splits `ref` into 10 quantile bins (`edges`), extends outer edges to `-inf`/`+inf`, compares bin percentages (`ref_pct` vs `cur_pct`), and sums `(cur_pct - ref_pct) * ln(cur_pct / ref_pct)` | Standard industry drift metric: `< 0.1` no drift, `0.1–0.2` moderate shift, `> 0.2` significant drift. |
| `check_drift(ref_df, cur_df, threshold=0.2)` | Runs `calculate_psi` on all 11 features and adds a boolean `drift` column | Produces a clean report DataFrame (`feature`, `psi`, `drift`). |

#### Cell C4 — Check Clean Traffic (Sanity Check)
**What it does:** Runs `check_drift(ref_df, clean_df)` on Part A's clean traffic.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `clean_drift` | Drift report DataFrame for clean traffic | Proves there are **0 drifted features** when production traffic matches training data. |

#### Cells C5–C6 — Simulate Drifted Traffic & Detect It
**What it does:** Loads `test-dataset-input-cols.csv`, drops its mangled first row (`.iloc[1:]`), shifts 3 features (`Day Mins` ×1.4, `CustServ Calls` +3, `Eve Mins` ×1.3), sends all 333 rows to the endpoint (~1.5–2 min including the 60s S3 capture flush wait), loads the new capture files, and re-runs `check_drift()`.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `drifted_input` | Shifted 333-row DataFrame | Simulates real-world feature drift on 3 columns. |
| `all_keys` / `new_keys` | Newly flushed `.jsonl` capture keys in S3 | Isolates the drifted traffic from the earlier clean traffic. |
| `drifted_df` | DataFrame parsed from the new drifted capture files | Live captured data with drift. |
| `drift_report` | Drift report DataFrame (`feature`, `psi`, `drift`) | Flags **3 drifted features**: `Day Mins` (~1.07), `Eve Mins` (~1.14), `CustServ Calls` (~7.43). |
| `drifted_count` | Integer count of flagged features (`3`) | Metric value published to CloudWatch. |

#### Cell C7 — Publish `DriftedFeatures` to CloudWatch
**What it does:** Pushes `drifted_count` as a custom metric under namespace `DataDrift`.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `cw_client` | Boto3 CloudWatch client | Publishes metrics, creates alarms, and queries datapoints for plotting. |

---

### PART D: Automate with EventBridge + Lambda + CloudWatch

#### Cell D1 — Create IAM Role for Lambda
**What it does:** Creates a least-privilege IAM role that Lambda assumes when running on schedule, and waits 10 seconds for IAM propagation.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `iam_client` | Boto3 IAM client | Creates and later deletes the Lambda execution role. |
| `ts` | Timestamp string (`YYYYMMDD-HHMMSS`) | Appended to role, Lambda, rule, and alarm names to avoid naming collisions. |
| `lambda_role_name` / `lambda_role_arn` | Name & ARN of the Lambda IAM role | Passed into `lambda_client.create_function`. |
| `lambda_policy_name` | Name of the inline policy | Grants `s3:GetObject`, `s3:ListBucket` on `bucket`, and `cloudwatch:PutMetricData`. |
| `trust_policy` | JSON trust policy for `lambda.amazonaws.com` | Allows AWS Lambda to assume this role. |

#### Cell D2 — Deploy Lambda Function (Inline Code + AWS SDK for Pandas Layer)
**What it does:** Defines `drift_lambda.py` inline as `lambda_code`, looks up the latest AWS-managed **AWSSDKPandas-Python312** layer ARN in your region (account `336392948345`), zips the code in memory with `zf.writestr`, and creates the Lambda function.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `lambda_code` | Inline Python source of `drift_lambda.py` | Self-contained inside the notebook—no external file path errors. |
| `lambda_client` | Boto3 Lambda client | Looks up layers, deploys the function, and adds EventBridge invoke permission. |
| `layer_base` / `pandas_layer_arn` | Regional ARN for `AWSSDKPandas-Python312` | Gives Lambda pre-built `pandas` and `numpy` without manual packaging. |
| `buf` | In-memory `io.BytesIO()` zip archive | Contains `drift_lambda.py` uploaded directly to Lambda. |
| `lambda_function_name` / `lambda_arn` | Name & ARN of the deployed Lambda | Used as the target for EventBridge. |
| `Environment.Variables` | `BUCKET`, `REFERENCE_KEY`, `CAPTURE_PREFIX`, `ENDPOINT_NAME`, `PSI_THRESHOLD` | Configures the Lambda cleanly with no hardcoded values. |

#### Cell D3 — Schedule Lambda with EventBridge (`rate(5 minutes)`)
**What it does:** Creates an EventBridge rule that invokes the Lambda every 5 minutes and grants EventBridge invoke permission.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `events_client` | Boto3 EventBridge client | Creates, disables, and deletes the schedule rule. |
| `rule_name` / `rule_arn` | EventBridge schedule rule (`rate(5 minutes)`) | Triggers continuous drift checks automatically. |
| `target_id` | `"drift-lambda-target"` | Identifier linking the rule to `lambda_arn` (needed when cleaning up). |

#### Cell D4 — Create CloudWatch Alarm (`DriftedFeatures > 3`)
**What it does:** Creates an alarm that enters `ALARM` state whenever more than 3 features drift. *(Includes a commented-out `AlarmActions` line to connect an SNS topic for email/Slack alerts.)*

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `alarm_name` | Name of the CloudWatch Alarm | Monitors `DataDrift / DriftedFeatures` every 5 minutes (`Period=300`). |

#### Cell D5 — Visualize Drifted Features (Summary Table + 2-Panel Chart)
**What it does:** Installs `matplotlib` if missing, prints the exact drifted feature names, displays a **baseline mean vs. current mean** table (`summary_df`), queries CloudWatch for the last 60 minutes of `DriftedFeatures`, and renders a two-panel chart:
- **Left chart:** Horizontal bar chart of **PSI score per feature** (red = drifted above `0.2`, blue = normal).
- **Right chart:** **CloudWatch `DriftedFeatures` over time** with a red dashed alarm line at `3`.

| Variable | What it holds | Why we need it |
| :--- | :--- | :--- |
| `summary_df` | DataFrame (`feature`, `baseline_mean`, `current_mean`, `psi`, `drift`) sorted by PSI | Shows students *which* features drifted and *how much* their averages shifted. |
| `drifted_names` | List of flagged feature names | Printed cleanly above the table. |
| `points` | Time-sorted CloudWatch datapoints from `get_metric_statistics` | Drives the right-hand timeline plot. |
| `ax1`, `ax2` | Side-by-side Matplotlib axes | Left = per-feature PSI bars; Right = CloudWatch drift count timeline. |

---

### Delete Resources (Cleanup in Dependency Order)

#### Cells E1–E3 — Tear Down Everything Created in the Lab
**What it does:** Deletes resources in the exact order AWS requires so nothing fails or lingers:
1. `events_client.remove_targets(...)` → `events_client.delete_rule(...)` (EventBridge)
2. `cw_client.delete_alarms(...)` (CloudWatch Alarm)
3. `lambda_client.delete_function(...)` (Lambda)
4. `iam_client.detach_role_policy(...)` → `delete_role_policy(...)` → `delete_role(...)` (IAM Role)
5. `predictor.delete_model()` and `predictor.delete_endpoint()` (SageMaker Model & Endpoint — **stops hourly billing**)
