import { useRef, useState, type DragEvent } from "react";
import { UPLOAD_ACCEPT } from "../lib/uploadFiles";

type Props = {
  files: File[];
  onFilesChange: (files: File[]) => void;
  onRemoveFile: (index: number) => void;
  disabled?: boolean;
  maxFiles?: number;
};

export default function UploadDropzone({
  files,
  onFilesChange,
  onRemoveFile,
  disabled = false,
  maxFiles = 20,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  function openPicker() {
    if (disabled) return;
    inputRef.current?.click();
  }

  function handleDragOver(e: DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setDragOver(true);
  }

  function handleDragLeave(e: DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
  }

  function handleDrop(e: DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    if (disabled) return;
    const dropped = Array.from(e.dataTransfer.files);
    if (dropped.length > 0) {
      onFilesChange(dropped);
    }
  }

  return (
    <div className="upload-dropzone-wrap">
      <button
        type="button"
        className={`upload-dropzone${dragOver ? " upload-dropzone--active" : ""}`}
        disabled={disabled}
        onClick={openPicker}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        aria-label="Drag and drop files here or choose files"
      >
        <span className="upload-dropzone-text">Drag and drop files here</span>
        <span className="upload-dropzone-or muted">or</span>
      </button>

      <input
        ref={inputRef}
        type="file"
        className="upload-dropzone-input"
        accept={UPLOAD_ACCEPT}
        multiple
        disabled={disabled}
        tabIndex={-1}
        aria-hidden
        onChange={(e) => {
          const picked = Array.from(e.target.files ?? []);
          if (picked.length > 0) onFilesChange(picked);
          e.target.value = "";
        }}
      />

      <label className="upload-choose-label">
        Choose files
        <button
          type="button"
          className="upload-choose-button"
          disabled={disabled}
          onClick={openPicker}
        >
          Browse…
        </button>
      </label>

      {files.length > 0 ? (
        <ul className="upload-file-list" aria-label="Selected files">
          {files.map((f, i) => (
            <li key={`${f.name}-${f.size}-${f.lastModified}`} className="upload-file-row">
              <span className="upload-file-name">{f.name}</span>
              <button
                type="button"
                className="link-button"
                disabled={disabled}
                onClick={() => onRemoveFile(i)}
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      ) : null}

      {files.length >= maxFiles ? (
        <p className="muted upload-file-cap">Maximum {maxFiles} files per batch.</p>
      ) : null}
    </div>
  );
}
