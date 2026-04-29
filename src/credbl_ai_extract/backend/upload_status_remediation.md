# Upload Status Drift Remediation

Use this runbook when an upload row is `pending` or `failed`, but vectors for the same object already exist in Qdrant.

## 1) Identify suspect upload rows

```sql
SELECT id, org_id, content_sha256, s3_key, ingestion_status, ingestion_error_code, created_at
FROM uploads
WHERE org_id = :org_id
  AND ingestion_status IN ('pending', 'failed')
ORDER BY created_at DESC;
```

## 2) Reprocess specific uploads safely

Use targeted `--upload-id` runs (avoid broad reindex):

```bash
python -m credbl_ai_extract.backend.reindex_qdrant_cli \
  --upload-id <upload_uuid_1> \
  --upload-id <upload_uuid_2>
```

The reindex tool deletes existing vectors for each selected upload (`org_id + object_id`), then re-ingests from S3 using the same worker pipeline.

## 3) Validate status + retrieval

```sql
SELECT id, ingestion_status, ingestion_error_code, ingestion_error
FROM uploads
WHERE id IN (:upload_uuid_1, :upload_uuid_2);
```

Expected result after success:
- `ingestion_status = 'completed'`
- `ingestion_error IS NULL`
- `ingestion_error_code IS NULL`

## 4) If a row still fails

- If `ingestion_error_code = 'rate_limited'`, retry later; this is transient overload.
- If parsing errors persist, inspect source PDF and S3 metadata (`org-id`, `upload-id`, `content-sha256`).
