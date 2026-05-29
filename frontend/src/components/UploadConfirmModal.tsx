import { useEffect, useRef, useState, type FormEvent } from "react";
import UploadMetadataFields, {
  trimUploadConfirmValues,
  validateUploadConfirmValues,
} from "./UploadMetadataFields";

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

export type UploadConfirmItem = {
  file: File;
  inferred: InferredUploadMetadata;
};

export type UploadConfirmPayload = {
  file: File;
  values: UploadConfirmValues;
};

type Props = {
  open: boolean;
  items: UploadConfirmItem[];
  types: DocumentTypeItem[];
  loading: boolean;
  uploadProgress?: string | null;
  onCancel: () => void;
  onConfirm: (payloads: UploadConfirmPayload[]) => void;
};

export function valuesFromInferred(
  inferred: InferredUploadMetadata | null,
): UploadConfirmValues {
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

function resolveDocumentType(
  inferredType: string,
  types: DocumentTypeItem[],
): string {
  if (inferredType && types.some((t) => t.key === inferredType)) {
    return inferredType;
  }
  return types[0]?.key ?? "";
}

function initialValuesForItem(
  item: UploadConfirmItem,
  types: DocumentTypeItem[],
): UploadConfirmValues {
  const v = valuesFromInferred(item.inferred);
  return {
    ...v,
    documentType: resolveDocumentType(v.documentType, types),
  };
}

export default function UploadConfirmModal({
  open,
  items,
  types,
  loading,
  uploadProgress,
  onCancel,
  onConfirm,
}: Props) {
  const [valuesByKey, setValuesByKey] = useState<Record<string, UploadConfirmValues>>({});
  const [validationError, setValidationError] = useState<string | null>(null);
  const sectionRefs = useRef<Record<string, HTMLElement | null>>({});

  const itemKeys = items.map(
    (item) => `${item.file.name}-${item.file.size}-${item.file.lastModified}`,
  );

  useEffect(() => {
    if (!open || items.length === 0) return;
    const next: Record<string, UploadConfirmValues> = {};
    for (const item of items) {
      const key = `${item.file.name}-${item.file.size}-${item.file.lastModified}`;
      next[key] = initialValuesForItem(item, types);
    }
    setValuesByKey(next);
    setValidationError(null);
  }, [open, items, types]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !loading) onCancel();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, loading, onCancel]);

  if (!open || items.length === 0) return null;

  const count = items.length;

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    for (let i = 0; i < items.length; i++) {
      const key = itemKeys[i];
      const values = valuesByKey[key];
      if (!values) continue;
      const err = validateUploadConfirmValues(values);
      if (err) {
        setValidationError(`${items[i].file.name}: ${err}`);
        sectionRefs.current[key]?.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
    }
    setValidationError(null);
    const payloads: UploadConfirmPayload[] = items.map((item, i) => ({
      file: item.file,
      values: trimUploadConfirmValues(valuesByKey[itemKeys[i]]),
    }));
    onConfirm(payloads);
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
        className={`upload-modal${count > 1 ? " upload-modal--multi" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-confirm-title"
        onClick={(e) => e.stopPropagation()}
      >
        <h2 id="upload-confirm-title">Confirm upload details</h2>
        <p className="upload-modal-lead muted">
          {count === 1
            ? "We inferred these values from your document. Review and edit if needed, then confirm to upload."
            : `We inferred these values from your ${count} documents. Review and edit each file, then confirm to upload.`}
        </p>

        <form onSubmit={handleSubmit}>
          {items.map((item, i) => {
            const key = itemKeys[i];
            const values = valuesByKey[key];
            if (!values) return null;
            return (
              <section
                key={key}
                ref={(el) => {
                  sectionRefs.current[key] = el;
                }}
                className="upload-confirm-section"
                aria-labelledby={`upload-section-${i}`}
              >
                <h3 id={`upload-section-${i}`} className="upload-confirm-section-title">
                  {item.file.name}
                </h3>

                {item.inferred.duplicate?.detail && !item.inferred.duplicate.blocking ? (
                  <p className="muted upload-modal-duplicate">{item.inferred.duplicate.detail}</p>
                ) : null}

                <UploadMetadataFields
                  idPrefix={`upload-${i}`}
                  values={values}
                  types={types}
                  disabled={loading}
                  onChange={(v) =>
                    setValuesByKey((prev) => ({ ...prev, [key]: v }))
                  }
                />
              </section>
            );
          })}

          {validationError ? <p className="error">{validationError}</p> : null}
          {uploadProgress ? <p className="muted upload-modal-progress">{uploadProgress}</p> : null}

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
              {loading
                ? "Uploading…"
                : count === 1
                  ? "Confirm upload"
                  : `Confirm upload (${count} files)`}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
