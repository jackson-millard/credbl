import { useEffect, useState, type FormEvent } from "react";

type DocumentTypeItem = { key: string; label: string };

export type UploadConfirmValues = {
  documentType: string;
  propertyAddress: string;
  propertyName: string;
  owner: string;
  city: string;
  state: string;
  zip: string;
  market: string;
  submarket: string;
};

export type UploadDuplicateHint = {
  upload_id: string | null;
  ingestion_status: string | null;
  blocking: boolean;
  detail: string | null;
};

export type InferredUploadMetadata = {
  document_type: string;
  property_address: string | null;
  property_name: string | null;
  owner: string | null;
  city: string | null;
  state: string | null;
  zip: string | null;
  market: string | null;
  submarket: string | null;
  content_sha256?: string | null;
  duplicate?: UploadDuplicateHint | null;
};

type Props = {
  open: boolean;
  inferred: InferredUploadMetadata | null;
  types: DocumentTypeItem[];
  loading: boolean;
  onCancel: () => void;
  onConfirm: (values: UploadConfirmValues) => void;
};

function valuesFromInferred(inferred: InferredUploadMetadata | null): UploadConfirmValues {
  return {
    documentType: inferred?.document_type ?? "",
    propertyAddress: inferred?.property_address ?? "",
    propertyName: inferred?.property_name ?? "",
    owner: inferred?.owner ?? "",
    city: inferred?.city ?? "",
    state: inferred?.state ?? "",
    zip: inferred?.zip ?? "",
    market: inferred?.market ?? "",
    submarket: inferred?.submarket ?? "",
  };
}

export default function UploadConfirmModal({
  open,
  inferred,
  types,
  loading,
  onCancel,
  onConfirm,
}: Props) {
  const [documentType, setDocumentType] = useState("");
  const [propertyAddress, setPropertyAddress] = useState("");
  const [propertyName, setPropertyName] = useState("");
  const [owner, setOwner] = useState("");
  const [city, setCity] = useState("");
  const [state, setState] = useState("");
  const [zip, setZip] = useState("");
  const [market, setMarket] = useState("");
  const [submarket, setSubmarket] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !inferred) return;
    const v = valuesFromInferred(inferred);
    const docType =
      v.documentType && types.some((t) => t.key === v.documentType)
        ? v.documentType
        : (types[0]?.key ?? "");
    setDocumentType(docType);
    setPropertyAddress(v.propertyAddress);
    setPropertyName(v.propertyName);
    setOwner(v.owner);
    setCity(v.city);
    setState(v.state);
    setZip(v.zip);
    setMarket(v.market);
    setSubmarket(v.submarket);
    setValidationError(null);
  }, [open, inferred, types]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !loading) onCancel();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, loading, onCancel]);

  if (!open) return null;

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!documentType.trim()) {
      setValidationError("Document type is required.");
      return;
    }
    if (!propertyAddress.trim()) {
      setValidationError("Property address is required.");
      return;
    }
    if (!city.trim()) {
      setValidationError("City is required.");
      return;
    }
    if (!state.trim()) {
      setValidationError("State is required.");
      return;
    }
    if (!zip.trim()) {
      setValidationError("Zip code is required.");
      return;
    }
    setValidationError(null);
    onConfirm({
      documentType: documentType.trim(),
      propertyAddress: propertyAddress.trim(),
      propertyName: propertyName.trim(),
      owner: owner.trim(),
      city: city.trim(),
      state: state.trim(),
      zip: zip.trim(),
      market: market.trim(),
      submarket: submarket.trim(),
    });
  }

  return (
    <div
      className="upload-modal-backdrop"
      role="presentation"
      onClick={() => {
        if (!loading) onCancel();
      }}
    >
      <div
        className="upload-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-confirm-title"
        onClick={(e) => e.stopPropagation()}
      >
        <h2 id="upload-confirm-title">Confirm upload details</h2>
        <p className="upload-modal-lead muted">
          We inferred these values from your document. Review and edit if needed, then
          confirm to upload.
        </p>

        {inferred?.duplicate?.detail && !inferred.duplicate.blocking ? (
          <p className="muted upload-modal-duplicate">{inferred.duplicate.detail}</p>
        ) : null}

        <form onSubmit={handleSubmit}>
          <label>
            Document type
            <select
              name="document_type"
              required
              value={documentType}
              onChange={(e) => setDocumentType(e.target.value)}
              disabled={loading}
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
              disabled={loading}
            />
          </label>

          <label>
            Property name (optional)
            <input
              type="text"
              name="property_name"
              value={propertyName}
              onChange={(e) => setPropertyName(e.target.value)}
              disabled={loading}
            />
          </label>

          <label>
            Owner (optional)
            <input
              type="text"
              name="owner"
              value={owner}
              onChange={(e) => setOwner(e.target.value)}
              disabled={loading}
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
              disabled={loading}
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
              disabled={loading}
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
              disabled={loading}
            />
          </label>

          <label>
            Market (optional)
            <input
              type="text"
              name="market"
              value={market}
              onChange={(e) => setMarket(e.target.value)}
              disabled={loading}
            />
          </label>

          <label>
            Submarket (optional)
            <input
              type="text"
              name="submarket"
              value={submarket}
              onChange={(e) => setSubmarket(e.target.value)}
              disabled={loading}
            />
          </label>

          {validationError ? <p className="error">{validationError}</p> : null}

          <div className="upload-modal-actions">
            <button
              type="button"
              className="upload-modal-secondary"
              onClick={onCancel}
              disabled={loading}
            >
              Cancel
            </button>
            <button type="submit" className="upload-modal-primary" disabled={loading}>
              {loading ? "Uploading…" : "Confirm upload"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
