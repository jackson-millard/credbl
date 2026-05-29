import { useAuth } from "@clerk/react";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import UploadConfirmModal, {
  type InferredUploadMetadata,
  type UploadConfirmItem,
  type UploadConfirmPayload,
} from "../components/UploadConfirmModal";
import UploadDropzone from "../components/UploadDropzone";
import { apiHeaders, apiUrl, readApiJson } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";
import { FALLBACK_DOCUMENT_TYPES } from "../data/documentTypes";
import { sha256Hex } from "../lib/sha256";
import {
  MAX_UPLOAD_FILES,
  filterSupportedFiles,
  mergeFilesByHash,
} from "../lib/uploadFiles";
import { formatWhen, statusLabel } from "../lib/uploadFormat";

type DocumentTypeItem = { key: string; label: string };

type UploadRow = {
  id: string;
  org_id: string;
  content_sha256: string;
  document_type: string;
  s3_key: string;
  file_name: string;
  uploaded_by_user_id?: string | null;
  ingestion_status: string;
  ingestion_error?: string | null;
  ingestion_error_code?: string | null;
  created_at: string;
};

function formatDuplicateError(names: string[]): string {
  const list = names.map((n) => `\`${n}\``).join(", ");
  return `The following files have already been uploaded: ${list}. Remove them from your selection and click Analyze again.`;
}

export default function UploadPage() {
  const { getToken, orgId } = useAuth();
  const [types, setTypes] = useState<DocumentTypeItem[]>(FALLBACK_DOCUMENT_TYPES);
  const [files, setFiles] = useState<File[]>([]);
  const [analyzing, setAnalyzing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [analyzed, setAnalyzed] = useState<UploadConfirmItem[]>([]);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<UploadRow[]>([]);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [uploadsOpen, setUploadsOpen] = useState(true);
  const [merging, setMerging] = useState(false);

  const loadUploads = useCallback(async () => {
    setHistoryError(null);
    try {
      const headers = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl("/api/uploads"), { headers });
      if (res.status === 403) {
        setHistoryError(
          "Select an organization in the sidebar (JWT must include org scope).",
        );
        return;
      }
      if (res.status === 401) {
        setHistoryError("Sign in again; your session token may have expired.");
        return;
      }
      if (!res.ok) {
        const data = await readApiJson<unknown>(res);
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Failed to load uploads"),
        );
      }
      const data = await readApiJson<UploadRow[]>(res);
      setHistory(Array.isArray(data) ? data : []);
    } catch (e) {
      setHistoryError(e instanceof Error ? e.message : String(e));
    }
  }, [getToken, orgId]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const headers = await apiHeaders(getToken, orgId);
        const res = await fetch(apiUrl("/api/document-types"), { headers });
        if (!res.ok) return;
        const data = await readApiJson<DocumentTypeItem[]>(res);
        if (!cancelled && Array.isArray(data) && data.length > 0) {
          setTypes(data);
        }
      } catch {
        /* keep FALLBACK_DOCUMENT_TYPES */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [getToken, orgId]);

  useEffect(() => {
    void loadUploads();
  }, [loadUploads]);

  useEffect(() => {
    const hasPending = history.some((r) => r.ingestion_status === "pending");
    if (!hasPending) return;
    const t = window.setInterval(() => {
      void loadUploads();
    }, 8000);
    return () => window.clearInterval(t);
  }, [history, loadUploads]);

  async function addFiles(incoming: File[]) {
    if (incoming.length === 0) return;
    setMerging(true);
    setError(null);
    try {
      const { supported, rejected } = filterSupportedFiles(incoming);
      if (rejected.length > 0) {
        setError(
          `Unsupported file type: ${rejected.join(", ")}. Use .pdf, .doc, .docx, or .csv.`,
        );
      }
      if (supported.length === 0) return;

      const { merged, skippedDuplicates } = await mergeFilesByHash(files, supported);
      let next = merged;
      if (next.length > MAX_UPLOAD_FILES) {
        next = next.slice(0, MAX_UPLOAD_FILES);
        setError(`Maximum ${MAX_UPLOAD_FILES} files per batch. Extra files were not added.`);
      } else if (skippedDuplicates.length > 0) {
        setError(
          `Skipped duplicate file(s) already in your selection: ${skippedDuplicates.join(", ")}.`,
        );
      }
      setFiles(next);
    } catch {
      setError("Could not read one or more files.");
    } finally {
      setMerging(false);
    }
  }

  function removeFileAt(index: number) {
    setFiles((prev) => prev.filter((_, i) => i !== index));
  }

  async function onAnalyze(e: FormEvent) {
    e.preventDefault();
    if (files.length === 0) {
      setError("Choose at least one supported file (.pdf, .doc, .docx, .csv).");
      setResult(null);
      return;
    }
    setAnalyzing(true);
    setError(null);
    setResult(null);
    setConfirmOpen(false);
    setAnalyzed([]);

    try {
      const headers = await apiHeaders(getToken, orgId);
      const results = await Promise.all(
        files.map(async (file) => {
          const body = new FormData();
          body.append("file", file);
          const res = await fetch(apiUrl("/api/upload/analyze"), {
            method: "POST",
            headers,
            body,
          });
          const data: unknown = await readApiJson<unknown>(res);
          return { file, res, data };
        }),
      );

      const blocking = results.filter((r) => r.res.status === 409);
      const failed = results.filter((r) => !r.res.ok && r.res.status !== 409);
      const ok = results.filter((r) => r.res.ok);

      if (blocking.length > 0) {
        setError(formatDuplicateError(blocking.map((b) => b.file.name)));
        return;
      }

      if (failed.length > 0) {
        const first = failed[0];
        const msg = messageFromFastApiBody(
          first.data,
          first.res.statusText || "Analysis failed",
        );
        setError(`${first.file.name}: ${msg}`);
        return;
      }

      const items: UploadConfirmItem[] = ok.map((r) => ({
        file: r.file,
        inferred: r.data as InferredUploadMetadata,
      }));
      setAnalyzed(items);
      setConfirmOpen(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAnalyzing(false);
    }
  }

  async function onConfirmUpload(payloads: UploadConfirmPayload[]) {
    if (payloads.length === 0) return;
    setUploading(true);
    setError(null);
    setResult(null);
    setUploadProgress(null);

    const total = payloads.length;
    let uploaded = 0;

    try {
      const headers = await apiHeaders(getToken, orgId);

      for (let i = 0; i < payloads.length; i++) {
        const { file, values } = payloads[i];
        setUploadProgress(`Uploading ${i + 1} of ${total}…`);

        let digest: string;
        try {
          digest = await sha256Hex(file);
        } catch {
          setError(`Could not read ${file.name}.`);
          setConfirmOpen(false);
          return;
        }

        const body = new FormData();
        body.append("file", file);
        body.append("document_type", values.documentType);
        body.append("property_address", values.propertyAddress);
        if (values.propertyName) body.append("property_name", values.propertyName);
        if (values.owner) body.append("owner", values.owner);
        if (values.city) body.append("city", values.city);
        if (values.state) body.append("state", values.state);
        if (values.zip) body.append("zip", values.zip);
        if (values.market) body.append("market", values.market);
        if (values.submarket) body.append("submarket", values.submarket);
        body.append("dry_run", "false");
        body.append("content_sha256", digest);

        const res = await fetch(apiUrl("/api/upload"), {
          method: "POST",
          headers,
          body,
        });
        const data: unknown = await readApiJson<unknown>(res);

        if (res.status === 409) {
          const d = data as { detail?: string };
          const msg =
            typeof d.detail === "string"
              ? d.detail
              : "This file was already uploaded.";
          setError(`${file.name}: ${msg}`);
          setResult(null);
          setConfirmOpen(false);
          await loadUploads();
          return;
        }

        if (!res.ok) {
          throw new Error(
            `${file.name}: ${messageFromFastApiBody(data, res.statusText || "Upload failed")}`,
          );
        }

        uploaded += 1;
      }

      setResult(
        uploaded === 1
          ? "1 file uploaded successfully."
          : `${uploaded} files uploaded successfully.`,
      );
      setConfirmOpen(false);
      setAnalyzed([]);
      setFiles([]);
      await loadUploads();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  }

  function handleCancelConfirm() {
    if (uploading) return;
    setConfirmOpen(false);
  }

  async function removeUpload(id: string) {
    try {
      const headers = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl(`/api/uploads/${id}`), {
        method: "DELETE",
        headers,
      });
      if (res.status === 404) {
        await loadUploads();
        return;
      }
      if (!res.ok) {
        const data = await readApiJson<unknown>(res);
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Remove failed"),
        );
      }
      await loadUploads();
    } catch (e) {
      setHistoryError(e instanceof Error ? e.message : String(e));
    }
  }

  const busy = analyzing || uploading || merging;

  return (
    <div className="page upload-page">
      <h1>Upload Documents</h1>

      <form onSubmit={onAnalyze}>
        <UploadDropzone
          files={files}
          onFilesChange={(incoming) => void addFiles(incoming)}
          onRemoveFile={removeFileAt}
          disabled={busy}
          maxFiles={MAX_UPLOAD_FILES}
        />

        <button type="submit" disabled={busy || files.length === 0}>
          {analyzing ? "Analyzing…" : "Analyze"}
        </button>
      </form>

      {error ? <p className="error">{error}</p> : null}
      {result ? <p className="upload-success">{result}</p> : null}

      <UploadConfirmModal
        open={confirmOpen}
        items={analyzed}
        types={types}
        loading={uploading}
        uploadProgress={uploadProgress}
        onCancel={handleCancelConfirm}
        onConfirm={(payloads) => void onConfirmUpload(payloads)}
      />

      <section className="upload-history" aria-labelledby="upload-history-heading">
        <div className="upload-history-header">
          <button
            type="button"
            id="upload-history-heading"
            className="upload-history-toggle"
            aria-expanded={uploadsOpen}
            aria-controls="upload-history-panel"
            onClick={() => setUploadsOpen((v) => !v)}
          >
            <span className="upload-history-toggle-label">Your uploads</span>
            <span className="upload-history-chevron" aria-hidden>
              {uploadsOpen ? "\u25BC" : "\u25B6"}
            </span>
          </button>
        </div>
        <div
          id="upload-history-panel"
          className="upload-history-panel"
          hidden={!uploadsOpen}
        >
          <p className="upload-history-note">
            The same file (SHA-256) cannot be uploaded again after ingestion completes.
            Failed uploads can be retried. Removing a row only deletes the record, not the
            object in S3.
          </p>
          {historyError ? <p className="error">{historyError}</p> : null}
          {history.length === 0 && !historyError ? (
            <p className="muted">No uploads recorded yet.</p>
          ) : null}
          {history.length > 0 ? (
            <ul className="upload-history-list">
              {history.map((row) => (
                <li key={row.id}>
                  <div className="upload-history-row">
                    <div>
                      <strong>{row.file_name}</strong>
                      <span className="muted"> · {row.document_type}</span>
                      <span className="muted"> · {statusLabel(row.ingestion_status)}</span>
                      <div className="upload-meta">{formatWhen(row.created_at)}</div>
                      {row.ingestion_status === "failed" &&
                      (row.ingestion_error || row.ingestion_error_code) ? (
                        <div className="upload-meta error" role="alert">
                          {row.ingestion_error_code
                            ? `${row.ingestion_error_code}: `
                            : ""}
                          {row.ingestion_error ?? ""}
                        </div>
                      ) : null}
                    </div>
                    <button
                      type="button"
                      className="link-button"
                      onClick={() => void removeUpload(row.id)}
                    >
                      Remove
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      </section>
    </div>
  );
}
