<#
.SYNOPSIS
    Optional GCP Cloud Run + Cloud Scheduler deployment for CogInfera v2.
    Reads GCP_ACCOUNT and GCP_PROJECT_ID from environment / parameters.

.EXAMPLE
    .\gcp\deploy_cloud_run.ps1 -ProjectId "my-gcp-project" -GeminiApiKey "AIza..."
    .\gcp\deploy_cloud_run.ps1 -DeployEvalJobOnly
#>

param(
    [string]$Account = $env:GCP_ACCOUNT,
    [string]$ProjectId = $env:GCP_PROJECT_ID,
    [string]$Region = $(if ($env:GCP_REGION) { $env:GCP_REGION } else { "us-central1" }),
    [string]$ServiceName = "coginfera-api",
    [string]$EvalJobName = "coginfera-scheduled-eval",
    [string]$BucketName = $env:GCP_GCS_BUCKET,
    [string]$GeminiModel = "gemini-4-hydrogen",
    [string]$GeminiApiKey = $env:GEMINI_API_KEY,
    [switch]$DeployEvalJobOnly
)

$ErrorActionPreference = "Stop"

if (-not $ProjectId) {
    throw "ProjectId is required. Pass -ProjectId or set GCP_PROJECT_ID in your environment/.env."
}
if (-not $BucketName) {
    $BucketName = "coginfera-$ProjectId"
}

Write-Host "==> Configuring gcloud project..." -ForegroundColor Cyan
if ($Account) {
    gcloud config set account $Account
}
gcloud config set project $ProjectId

Write-Host "==> Enabling required GCP APIs..." -ForegroundColor Cyan
gcloud services enable `
    run.googleapis.com `
    cloudbuild.googleapis.com `
    artifactregistry.googleapis.com `
    storage.googleapis.com `
    secretmanager.googleapis.com `
    cloudscheduler.googleapis.com `
    aiplatform.googleapis.com

Write-Host "==> Ensuring GCS bucket gs://$BucketName exists..." -ForegroundColor Cyan
$bucketExists = gcloud storage buckets list "gs://$BucketName" --format="value(name)" 2>$null
if (-not $bucketExists) {
    gcloud storage buckets create "gs://$BucketName" --location=$Region --uniform-bucket-level-access
}

if ($GeminiApiKey) {
    Write-Host "==> Storing GEMINI_API_KEY in Secret Manager (coginfera-gemini-api-key)..." -ForegroundColor Cyan
    $secretExists = gcloud secrets describe coginfera-gemini-api-key --format="value(name)" 2>$null
    if (-not $secretExists) {
        gcloud secrets create coginfera-gemini-api-key --replication-policy="automatic"
    }
    $GeminiApiKey | gcloud secrets versions add coginfera-gemini-api-key --data-file=-
}

$ImageUri = "gcr.io/$ProjectId/${ServiceName}:latest"
Write-Host "==> Building container image $ImageUri via Cloud Build..." -ForegroundColor Cyan
gcloud builds submit --tag $ImageUri .

if (-not $DeployEvalJobOnly) {
    Write-Host "==> Deploying $ServiceName to Cloud Run..." -ForegroundColor Cyan
    $envVars = "LLM_PROVIDER=gemini,GEMINI_MODEL=$GeminiModel,GCP_ENABLED=true,GCP_PROJECT_ID=$ProjectId,GCP_REGION=$Region,GCP_GCS_BUCKET=$BucketName"
    $deployArgs = @(
        "run", "deploy", $ServiceName,
        "--image", $ImageUri,
        "--region", $Region,
        "--platform", "managed",
        "--allow-unauthenticated",
        "--memory", "2Gi",
        "--cpu", "2",
        "--set-env-vars", $envVars
    )
    if ($GeminiApiKey) {
        $deployArgs += @("--set-secrets", "GEMINI_API_KEY=coginfera-gemini-api-key:latest")
    }
    & gcloud @deployArgs
}

Write-Host "==> Deploying scheduled retrieval evaluation Cloud Run Job ($EvalJobName)..." -ForegroundColor Cyan
gcloud run jobs deploy $EvalJobName `
    --image $ImageUri `
    --region $Region `
    --memory "2Gi" `
    --cpu "2" `
    --command "python" `
    --args "-m,evals.retrieval_ablation,--dataset,smoke,--lightweight,--log-mlflow,--min-recall-at-10,0.70" `
    --set-env-vars "GCP_ENABLED=true,GCP_PROJECT_ID=$ProjectId,GCP_REGION=$Region,GCP_GCS_BUCKET=$BucketName"

Write-Host "==> Done! To schedule weekly runs via Cloud Scheduler, run:" -ForegroundColor Green
Write-Host "gcloud scheduler jobs create http coginfera-weekly-eval --location=$Region --schedule='0 3 * * 1' --uri='https://$Region-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$ProjectId/jobs/${EvalJobName}:run' --http-method=POST --oauth-service-account-email=<YOUR_SA>@$ProjectId.iam.gserviceaccount.com"
