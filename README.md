# AWS SageMaker Model Monitoring (Capture, Baseline & PSI Drift Detection)

A 30-minute hands-on MLOps lab for monitoring a live Amazon SageMaker endpoint **without** SageMaker Model Monitor schedules.

> **Why no Model Monitor schedules?** Amazon SageMaker Model Monitor schedules (`CreateDataQualityJobDefinition`) are in maintenance mode and closed to new AWS accounts. `DefaultModelMonitor.suggest_baseline()` still works because it runs as a standard SageMaker Processing job. This repo replaces Model Monitor schedules with a lightweight **Population Stability Index (PSI)** drift check and an **EventBridge + AWS Lambda** schedule that works on any AWS account.

## Architecture

![AWS SageMaker Model Monitoring - PSI Drift Detection Architecture](docs/architecture.jpg)

## What this repo does

1. **Part A - Deploy & Capture:** Uploads a pre-trained XGBoost churn model (`model/xgb-churn-prediction-model.tar.gz`), deploys a real-time SageMaker endpoint with `DataCaptureConfig` enabled, sends sample traffic, and inspects the captured JSONL files in S3.
2. **Part B - Baseline:** Runs `DefaultModelMonitor.suggest_baseline()` on `test_data/training-dataset-with-header.csv` to generate and inspect baseline statistics and constraints.
3. **Part C - Drift Detection (PSI):** Computes PSI in pure `numpy`/`pandas` across the 11 continuous features, verifies clean traffic shows no drift, injects artificial drift (`Day Mins` x1.4, `CustServ Calls` +3, `Eve Mins` x1.3), confirms those 3 columns are flagged (`PSI > 0.2`), and publishes `DataDrift/DriftedFeatures` to CloudWatch.
4. **Part D - Schedule with EventBridge + Lambda:** Deploys the inline Lambda function using the AWS-managed **AWS SDK for pandas** Lambda layer, schedules it every 5 minutes via EventBridge, creates a CloudWatch Alarm (`DriftedFeatures > 3`), and plots the drift report and CloudWatch timeline.
5. **Cleanup:** Deletes the EventBridge rule, CloudWatch Alarm, Lambda function, IAM role, SageMaker model, and SageMaker endpoint in dependency order.

## Prerequisites

### 1. AWS Service Quotas
Check **Service Quotas -> Amazon SageMaker** in your target region and ensure you have:
- `ml.m4.xlarge for endpoint usage` >= 1 (for Part A endpoint deployment; or change `instance_type` to an instance type you have quota for, such as `ml.m5.xlarge` or `ml.t2.medium`)
- `ml.t3.xlarge for processing job usage` >= 2 (for Part B `suggest_baseline()`)

### 2. IAM Permissions
Run the notebook in SageMaker Studio or a SageMaker Notebook Instance whose execution role has permissions for:
- **SageMaker & S3:** `AmazonSageMakerFullAccess` (and access to the default S3 bucket)
- **Part C (CloudWatch metrics):** `cloudwatch:PutMetricData`
- **Part D (Scheduling & alerting):**
  - `iam:CreateRole`, `iam:AttachRolePolicy`, `iam:PutRolePolicy`, `iam:DetachRolePolicy`, `iam:DeleteRolePolicy`, `iam:DeleteRole`, `iam:PassRole`
  - `lambda:CreateFunction`, `lambda:AddPermission`, `lambda:DeleteFunction`, `lambda:GetLayerVersion`
  - `events:PutRule`, `events:PutTargets`, `events:RemoveTargets`, `events:DeleteRule`, `events:DisableRule`
  - `cloudwatch:PutMetricAlarm`, `cloudwatch:DeleteAlarms`, `cloudwatch:GetMetricStatistics`

## How to run

Open `SageMaker-ModelMonitoring.ipynb` and run the cells **top-to-bottom in order**:

1. **Setup** - Initializes the SageMaker session, region, role, and S3 bucket/prefixes.
2. **Part A** - Uploads the model, deploys the endpoint with data capture, sends clean traffic, and inspects captured JSONL data.
3. **Part B** - Uploads the training CSV, runs `suggest_baseline()`, and displays baseline statistics and constraints.
4. **Part C** - Loads reference + captured data, runs PSI on clean traffic (expect 0 drifted features), sends drifted traffic, re-runs PSI (expect 3 drifted features: `Day Mins`, `Eve Mins`, `CustServ Calls`), and pushes `DriftedFeatures` to CloudWatch.
5. **Part D** - Creates the Lambda IAM role, deploys the inline Lambda function, schedules it every 5 minutes with EventBridge, creates the CloudWatch Alarm, and visualizes drifted features.
6. **Delete resources** - Tears down all AWS resources created during the lab.

## Cost warning

> **Important:** A running SageMaker real-time endpoint (`ml.m4.xlarge`) incurs hourly charges for as long as it is active, even when idle. Always run the **Delete resources** cells at the end of `SageMaker-ModelMonitoring.ipynb` (and verify in the AWS Console that the endpoint and EventBridge rule are deleted) as soon as you finish the lab.
