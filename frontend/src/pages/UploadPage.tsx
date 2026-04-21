import { useAuth } from "@clerk/react";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { apiHeaders, apiUrl } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";
import { FALLBACK_DOCUMENT_TYPES } from "../data/documentTypes";
import { sha256Hex } from "../lib/sha256";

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

function statusLabel(status: string): string {
  if (status === "completed") return "Ready";
  if (status === "pending") return "Processing";
  if (status === "failed") return "Failed";
  return status;
}

function formatWhen(iso: string): string {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export default function UploadPage() {
  const { getToken, orgId } = useAuth();
  const [types, setTypes] = useState<DocumentTypeItem[]>(FALLBACK_DOCUMENT_TYPES);
  const [documentType, setDocumentType] = useState(
    FALLBACK_DOCUMENT_TYPES[0]?.key ?? "",
  );
  const [file, setFile] = useState<File | null>(null);
  const [propertyAddress, setPropertyAddress] = useState("");
  const [propertyName, setPropertyName] = useState("");
  const [owner, setOwner] = useState("");
  const [city, setCity] = useState("");
  const [market, setMarket] = useState("");
  const [submarket, setSubmarket] = useState("");
  const [state, setState] = useState("");
  const [zip, setZip] = useState("");
  const [loading, setLoading] = useState(false);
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
        const data = await res.json().catch(() => ({}));
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Failed to load uploads"),
        );
      }
      const data = (await res.json()) as UploadRow[];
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
        const data = (await res.json()) as DocumentTypeItem[];
        if (!cancelled && Array.isArray(data) && data.length > 0) {
          setTypes(data);
          setDocumentType((prev) =>
            data.some((t) => t.key === prev) ? prev : data[0].key,
          );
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

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Choose a PDF file.");
      setResult(null);
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);

    let digest: string;
    try {
      digest = await sha256Hex(file);
    } catch {
      setError("Could not read the file.");
      setLoading(false);
      return;
    }

    const body = new FormData();
    body.append("file", file);
    body.append("document_type", documentType);
    body.append("property_address", propertyAddress.trim());
    if (propertyName.trim()) body.append("property_name", propertyName.trim());
    if (owner.trim()) body.append("owner", owner.trim());
    if (city.trim()) body.append("city", city.trim());
    if (state.trim()) body.append("state", state.trim());
    if (zip.trim()) body.append("zip", zip.trim());
    if (market.trim()) body.append("market", market.trim());
    if (submarket.trim()) body.append("submarket", submarket.trim());
    body.append("dry_run", "false");
    body.append("content_sha256", digest);

    try {
      const headers = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl("/api/upload"), {
        method: "POST",
        headers,
        body,
      });
      const data: unknown = await res.json().catch(() => ({}));

      if (res.status === 409) {
        const d = data as { detail?: string; s3_key?: string };
        const msg =
          typeof d.detail === "string"
            ? d.detail
            : "This file was already uploaded.";
        setError(msg);
        setResult(null);
        await loadUploads();
        return;
      }

      if (!res.ok) {
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Upload failed"),
        );
      }

      setResult(JSON.stringify(data, null, 2));
      await loadUploads();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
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
        const data = await res.json().catch(() => ({}));
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Remove failed"),
        );
      }
      await loadUploads();
    } catch (e) {
      setHistoryError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div className="page upload-page">
      <h1>Upload Document</h1>

      <form onSubmit={onSubmit}>
        <label>
          Document type
          <select
            name="document_type"
            required
            value={documentType}
            onChange={(e) => setDocumentType(e.target.value)}
          >
            {types.map((t) => (
              <option key={t.key} value={t.key}>
                {t.label}
              </option>
            ))}
          </select>
        </label>

        <label>
          Property address
          <input
            type="text"
            name="property_address"
            required
            value={propertyAddress}
            onChange={(e) => setPropertyAddress(e.target.value)}
            placeholder=""
          />
        </label>

        <label>
          Property name (optional)
          <input
            type="text"
            name="property_name"
            value={propertyName}
            onChange={(e) => setPropertyName(e.target.value)}
          />
        </label>

        <label>
          Owner (optional)
          <input
            type="text"
            name="owner"
            value={owner}
            onChange={(e) => setOwner(e.target.value)}
          />
        </label>

        <label>
          City
          <input
            type="text"
            name="city"
            required
            value={city}
            onChange={(e) => setCity(e.target.value)}
          />
        </label>

        <label>
          State 
          <input
            type="text"
            name="state"
            required
            value={state}
            onChange={(e) => setState(e.target.value)}
          />
        </label>

        <label>
          Zip Code 
          <input
            type="text"
            name="zip"
            required
            value={zip}
            onChange={(e) => setZip(e.target.value)}
          />
        </label>

        <label>
          Market (optional)
          <input
            type="text"
            name="market"
            value={market}
            onChange={(e) => setMarket(e.target.value)}
          />
        </label>

        <label>
          Submarket (optional)
          <input
            type="text"
            name="submarket"
            value={submarket}
            onChange={(e) => setSubmarket(e.target.value)}
          />
        </label>

        <label>
          PDF file
          <input
            type="file"
            name="file"
            accept="application/pdf,.pdf"
            required
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </label>

        <button type="submit" disabled={loading}>
          {loading ? "Uploading…" : "Extract"}
        </button>
      </form>

      {error ? <p className="error">{error}</p> : null}
      {result ? <pre className="result">{result}</pre> : null}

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
            The same PDF (SHA-256) cannot be uploaded again after ingestion completes.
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
