# Deploy MindVault to Google Cloud Run

This runs MindVault on Cloud Run with Gemini on Vertex AI, keeps vault data in Cloud Storage, and puts Google sign-in in front of it so only the Google accounts you allow can open it.

Replace `my-project` and `us-central1` with your own values.

## 1. Enable the APIs

```bash
gcloud config set project my-project
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  aiplatform.googleapis.com iap.googleapis.com storage.googleapis.com
```

## 2. A service account for the app

The app calls Vertex AI with this account's credentials, so no API key is stored anywhere.

```bash
gcloud iam service-accounts create mindvault
gcloud projects add-iam-policy-binding my-project \
  --member serviceAccount:mindvault@my-project.iam.gserviceaccount.com --role roles/aiplatform.user
```

## 3. A bucket for vault data

Cloud Run's own disk is wiped when an instance stops. Mounting a bucket keeps uploaded files, indexes and memory.

```bash
gcloud storage buckets create gs://my-project-mindvault --location us-central1
gcloud storage buckets add-iam-policy-binding gs://my-project-mindvault \
  --member serviceAccount:mindvault@my-project.iam.gserviceaccount.com --role roles/storage.objectAdmin
gcloud storage cp -r data/vaults gs://my-project-mindvault/   # optional: start with the sample vaults
```

## 4. Build and deploy

```bash
gcloud run deploy mindvault --source . --region us-central1 \
  --service-account mindvault@my-project.iam.gserviceaccount.com \
  --memory 2Gi --cpu 2 --max-instances 1 --no-allow-unauthenticated \
  --set-env-vars LLM_PROVIDER=gemini,GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_CLOUD_PROJECT=my-project,GOOGLE_CLOUD_LOCATION=us-central1,EMBEDDING_PROVIDER=gemini,DATA_DIR=/mnt/data,REQUIRE_AUTH=false \
  --add-volume name=data,type=cloud-storage,bucket=my-project-mindvault \
  --add-volume-mount volume=data,mount-path=/mnt/data
```

`REQUIRE_AUTH=false` turns off the app's own token check, which is only safe because `--no-allow-unauthenticated` and the sign-in in step 5 keep strangers out. Keep both.

`--max-instances 1` keeps one writer for the JSON memory files. For many users, move memory to Firestore and the index to a vector database first.

## 5. Google sign-in with Identity-Aware Proxy

IAP shows Google's sign-in page and only lets through the accounts or groups you grant.

```bash
gcloud run services update mindvault --region us-central1 --iap

# IAP calls the service with its own service agent, so it needs permission to invoke it
PROJECT_NUMBER=$(gcloud projects describe my-project --format 'value(projectNumber)')
gcloud run services add-iam-policy-binding mindvault --region us-central1 \
  --member serviceAccount:service-$PROJECT_NUMBER@gcp-sa-iap.iam.gserviceaccount.com --role roles/run.invoker

# Let a person in
gcloud iap web add-iam-policy-binding --resource-type cloud-run --service mindvault --region us-central1 \
  --member user:you@example.com --role roles/iap.httpsResourceAccessor
```

`gcloud run services describe mindvault --region us-central1` should then show `Iap Enabled: true`. For Google accounts outside your organization, or a project with no organization, finish the one-time OAuth consent setup in the console first.

Grant `roles/iap.httpsResourceAccessor` to each person or Google Group that should have access. IAP passes the signed-in email in the `X-Goog-Authenticated-User-Email` header, which is the hook for per-user vaults.

If you can't use IAP, remove `REQUIRE_AUTH=false` and set `API_TOKEN` (from Secret Manager, 32+ random characters) instead and send it as a bearer token.

## 6. Check it

```bash
gcloud run services describe mindvault --region us-central1 --format 'value(status.url)'
```

Open the URL, sign in with an allowed Google account, and ask one of the sample questions. Run `python -m app.evals` locally with the same `.env` settings before each deploy, or as a Cloud Build step, so a change that makes answers worse never ships.
