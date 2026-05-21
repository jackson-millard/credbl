import { useAuth } from "@clerk/react";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import UploadConfirmModal, {
  type InferredUploadMetadata,
  type UploadConfirmValues,
} from "../components/UploadConfirmModal";
import { apiHeaders, apiUrl, readApiJson } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";
import { FALLBACK_DOCUMENT_TYPES } from "../data/documentTypes";
import { sha256Hex } from "../lib/sha256";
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

export default function UploadPage() {
  const { getToken, orgId } = useAuth();
  const [types, setTypes] = useState<DocumentTypeItem[]>(FALLBACK_DOCUMENT_TYPES);
  const [file, setFile] = useState<File | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [inferred, setInferred] = useState<InferredUploadMetadata | null>(null);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<UploadRow[]>([]);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [uploadsOpen, setUploadsOpen] = useState(true);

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

  async function onAnalyze(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Choose a supported file (.pdf, .doc, .docx, .csv).");
      setResult(null);
      return;
    }
    setAnalyzing(true);
    setError(null);
    setResult(null);
    setConfirmOpen(false);
    setInferred(null);

    const body = new FormData();
    body.append("file", file);

    try {
      const headers = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl("/api/upload/analyze"), {
        method: "POST",
        headers,
        body,
      });
      const data: unknown = await readApiJson<unknown>(res);

      if (res.status === 409) {
        const d = data as { detail?: string };
        setError(
          typeof d.detail === "string"
            ? d.detail
            : "This file was already uploaded.",
        );
        setResult(null);
        return;
      }

      if (!res.ok) {
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Analysis failed"),
        );
      }

      setInferred(data as InferredUploadMetadata);
      setConfirmOpen(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAnalyzing(false);
    }
  }

  async function onConfirmUpload(values: UploadConfirmValues) {
    if (!file) {
      setError("Choose a supported file (.pdf, .doc, .docx, .csv).");
      return;
    }
    setUploading(true);
    setError(null);
    setResult(null);

    let digest: string;
    try {
      digest = await sha256Hex(file);
    } catch {
      setError("Could not read the file.");
      setUploading(false);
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

    try {
      const headers = await apiHeaders(getToken, orgId);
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
        setError(msg);
        setResult(null);
        setConfirmOpen(false);
        await loadUploads();
        return;
      }

      if (!res.ok) {
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Upload failed"),
        );
      }

      setResult(JSON.stringify(data, null, 2));
      setConfirmOpen(false);
      setInferred(null);
      await loadUploads();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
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

  const busy = analyzing || uploading;

  return (
    <div className="page upload-page">
      <h1>Upload Document</h1>

      <form onSubmit={onAnalyze}>
        <label>
          Document file
          <input
            type="file"
            name="file"
            accept=".pdf,.doc,.docx,.csv,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/csv"
            required
            disabled={busy}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </label>

        <button type="submit" disabled={busy || !file}>
          {analyzing ? "Analyzing…" : "Analyze"}
        </button>
      </form>

      {error ? <p className="error">{error}</p> : null}
      {result ? <pre className="result">{result}</pre> : null}

      <UploadConfirmModal
        open={confirmOpen}
        inferred={inferred}
        types={types}
        loading={uploading}
        onCancel={handleCancelConfirm}
        onConfirm={(values) => void onConfirmUpload(values)}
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
