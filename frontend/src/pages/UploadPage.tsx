import { useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { apiUrl } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";
import { FALLBACK_DOCUMENT_TYPES } from "../data/documentTypes";

type DocumentTypeItem = { key: string; label: string };

export default function UploadPage() {
  const [types, setTypes] = useState<DocumentTypeItem[]>(FALLBACK_DOCUMENT_TYPES);
  const [documentType, setDocumentType] = useState(
    FALLBACK_DOCUMENT_TYPES[0]?.key ?? "",
  );
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(apiUrl("/api/document-types"));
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
  }, []);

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
    const body = new FormData();
    body.append("file", file);
    body.append("document_type", documentType);
    body.append("dry_run", "false");
    try {
      const res = await fetch(apiUrl("/api/upload"), {
        method: "POST",
        body,
      });
      const data: unknown = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Upload failed"),
        );
      }
      setResult(JSON.stringify(data, null, 2));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page upload-page">
      <p>
        <Link to="/ask">Ask questions using indexed documents (Qdrant + Gemini)</Link>
      </p>

      <h1>Upload document &amp; extract JSON</h1>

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
    </div>
  );
}
