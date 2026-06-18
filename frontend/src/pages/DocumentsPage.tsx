import { useAuth } from "@clerk/react";
import {
  type ColumnDef,
  type ColumnFiltersState,
  type SortingState,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { useCallback, useEffect, useMemo, useState } from "react";
import PropertyMap from "../components/PropertyMap";
import { usePropertyGeocodes } from "../hooks/usePropertyGeocodes";
import { apiHeaders, apiUrl, readApiJson } from "../lib/api";
import { messageFromFastApiBody } from "../lib/fastapiError";
import { formatWhen, statusLabel } from "../lib/uploadFormat";

type UploadRow = {
  id: string;
  org_id: string;
  content_sha256: string;
  document_type: string;
  s3_key: string;
  file_name: string;
  property_address?: string | null;
  property_name?: string | null;
  property_id?: string | null;
  uploaded_by_user_id?: string | null;
  ingestion_status: string;
  ingestion_error?: string | null;
  ingestion_error_code?: string | null;
  created_at: string;
};

type DownloadResponse = {
  url: string;
  file_name: string;
  expires_in: number;
};

const STATUS_OPTIONS: { value: string; label: string }[] = [
  { value: "completed", label: statusLabel("completed") },
  { value: "pending", label: statusLabel("pending") },
  { value: "failed", label: statusLabel("failed") },
];

function sortIndicator(state: false | "asc" | "desc"): string {
  if (state === "asc") return "\u25B2";
  if (state === "desc") return "\u25BC";
  return "\u2195";
}

export default function DocumentsPage() {
  const { getToken, orgId } = useAuth();
  const [uploads, setUploads] = useState<UploadRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [sorting, setSorting] = useState<SortingState>([
    { id: "created_at", desc: true },
  ]);
  const [columnFilters, setColumnFilters] = useState<ColumnFiltersState>([]);
  const [selectedMapPropertyId, setSelectedMapPropertyId] = useState<string | null>(null);

  const loadUploads = useCallback(async () => {
    setError(null);
    try {
      const headers = await apiHeaders(getToken, orgId);
      const res = await fetch(apiUrl("/api/uploads"), { headers });
      if (res.status === 403) {
        setError(
          "Select an organization in the sidebar (JWT must include org scope).",
        );
        return;
      }
      if (res.status === 401) {
        setError("Sign in again; your session token may have expired.");
        return;
      }
      if (!res.ok) {
        const data = await readApiJson<unknown>(res);
        throw new Error(
          messageFromFastApiBody(data, res.statusText || "Failed to load documents"),
        );
      }
      const data = await readApiJson<UploadRow[]>(res);
      setUploads(Array.isArray(data) ? data : []);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [getToken, orgId]);

  useEffect(() => {
    void loadUploads();
  }, [loadUploads]);

  useEffect(() => {
    const hasPending = uploads.some((r) => r.ingestion_status === "pending");
    if (!hasPending) return;
    const t = window.setInterval(() => {
      void loadUploads();
    }, 8000);
    return () => window.clearInterval(t);
  }, [uploads, loadUploads]);

  const downloadUpload = useCallback(
    async (row: UploadRow) => {
      setDownloadingId(row.id);
      setError(null);
      try {
        const headers = await apiHeaders(getToken, orgId);
        const res = await fetch(apiUrl(`/api/uploads/${row.id}/download`), {
          headers,
        });
        const data = await readApiJson<DownloadResponse & Record<string, unknown>>(
          res,
        );
        if (!res.ok) {
          throw new Error(
            messageFromFastApiBody(data, res.statusText || "Download failed"),
          );
        }
        const url = data.url;
        if (!url) {
          throw new Error("Download URL missing from response.");
        }
        const a = document.createElement("a");
        a.href = url;
        a.download = data.file_name || row.file_name;
        a.rel = "noopener";
        document.body.appendChild(a);
        a.click();
        a.remove();
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setDownloadingId(null);
      }
    },
    [getToken, orgId],
  );

  const removeUpload = useCallback(
    async (id: string) => {
      setRemovingId(id);
      setError(null);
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
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setRemovingId(null);
      }
    },
    [getToken, orgId, loadUploads],
  );

  const propertyChoicesForMap = useMemo(() => {
    const byPropertyId = new Map<string, { id: string; address: string; label: string }>();
    for (const row of uploads) {
      const propertyId = row.property_id?.trim() ?? "";
      const address = row.property_address?.trim() ?? "";
      if (!propertyId || !address || byPropertyId.has(propertyId)) continue;
      byPropertyId.set(propertyId, { id: propertyId, address, label: address });
    }
    return Array.from(byPropertyId.values());
  }, [uploads]);

  const {
    markers: geocodedMarkers,
    loading: geocodingLoading,
    error: geocodingError,
    failedCount: geocodeFailedCount,
    addressCount: geocodeAddressCount,
  } = usePropertyGeocodes(propertyChoicesForMap);

  const tableData = useMemo(() => {
    if (!selectedMapPropertyId) return uploads;
    return uploads.filter((row) => (row.property_id?.trim() ?? "") === selectedMapPropertyId);
  }, [uploads, selectedMapPropertyId]);

  const documentTypeOptions = useMemo(() => {
    const set = new Set<string>();
    for (const row of uploads) {
      const v = row.document_type?.trim();
      if (v) set.add(v);
    }
    return Array.from(set).sort();
  }, [uploads]);

  const columns = useMemo<ColumnDef<UploadRow>[]>(
    () => [
      {
        id: "property_address",
        accessorFn: (row) =>
          `${row.property_name ?? ""} ${row.property_address ?? ""}`.trim(),
        header: "Property address",
        filterFn: "includesString",
        cell: ({ row }) => {
          const r = row.original;
          const addr = r.property_address?.trim();
          const name = r.property_name?.trim();
          if (!addr && !name) {
            return <span className="muted">—</span>;
          }
          return (
            <div>
              {addr ? <strong>{addr}</strong> : <strong>{name}</strong>}
              {addr && name ? <div className="upload-meta">{name}</div> : null}
            </div>
          );
        },
      },
      {
        accessorKey: "file_name",
        header: "File name",
        filterFn: "includesString",
        cell: ({ row }) => {
          const r = row.original;
          const showError =
            r.ingestion_status === "failed" &&
            (r.ingestion_error || r.ingestion_error_code);
          return (
            <div>
              <strong>{r.file_name}</strong>
              {showError ? (
                <div className="upload-meta error" role="alert">
                  {r.ingestion_error_code ? `${r.ingestion_error_code}: ` : ""}
                  {r.ingestion_error ?? ""}
                </div>
              ) : null}
            </div>
          );
        },
      },
      {
        accessorKey: "document_type",
        header: "Document type",
        filterFn: (row, columnId, filterValue) => {
          if (!filterValue) return true;
          return row.getValue(columnId) === filterValue;
        },
      },
      {
        accessorKey: "ingestion_status",
        header: "Status",
        filterFn: (row, columnId, filterValue) => {
          if (!filterValue) return true;
          return row.getValue(columnId) === filterValue;
        },
        cell: ({ getValue }) => statusLabel(String(getValue() ?? "")),
      },
      {
        accessorKey: "created_at",
        header: "Uploaded",
        enableColumnFilter: false,
        cell: ({ getValue }) => formatWhen(String(getValue() ?? "")),
      },
      {
        id: "uploaded_by_user_id",
        accessorFn: (row) => row.uploaded_by_user_id?.trim() || "",
        header: "Uploaded by",
        filterFn: "includesString",
        cell: ({ getValue }) => {
          const v = String(getValue() ?? "");
          if (!v) return <span className="muted">Unknown user</span>;
          return v;
        },
      },
      {
        id: "actions",
        header: "Actions",
        enableSorting: false,
        enableColumnFilter: false,
        cell: ({ row }) => {
          const r = row.original;
          const isDownloading = downloadingId === r.id;
          const isRemoving = removingId === r.id;
          return (
            <div className="documents-actions-cell">
              <button
                type="button"
                className="link-button"
                disabled={isDownloading || isRemoving}
                onClick={() => void downloadUpload(r)}
              >
                {isDownloading ? "Preparing\u2026" : "Download"}
              </button>
              <button
                type="button"
                className="link-button"
                disabled={isRemoving || isDownloading}
                onClick={() => void removeUpload(r.id)}
              >
                {isRemoving ? "Removing\u2026" : "Remove"}
              </button>
            </div>
          );
        },
      },
    ],
    [downloadingId, removingId, downloadUpload, removeUpload],
  );

  const table = useReactTable({
    data: tableData,
    columns,
    state: { sorting, columnFilters },
    onSortingChange: setSorting,
    onColumnFiltersChange: setColumnFilters,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
  });

  const visibleRows = table.getRowModel().rows;
  const headerGroups = table.getHeaderGroups();
  const filtersActive = columnFilters.length > 0 || selectedMapPropertyId !== null;
  const colCount = columns.length;

  return (
    <div className="page documents-page">
      <h1>Documents</h1>

      {propertyChoicesForMap.length > 0 ? (
        <PropertyMap
          markers={geocodedMarkers}
          loading={geocodingLoading}
          failedCount={geocodeFailedCount}
          addressCount={geocodeAddressCount}
          error={geocodingError}
          selectedPropertyIds={selectedMapPropertyId ? [selectedMapPropertyId] : []}
          filterActionLabel="Show documents for this property"
          onSelectProperty={(propertyId) => setSelectedMapPropertyId(propertyId)}
          onClearSelection={() => setSelectedMapPropertyId(null)}
        />
      ) : null}

      {error ? <p className="error">{error}</p> : null}
      {loading && uploads.length === 0 ? (
        <p className="muted">Loading documents&hellip;</p>
      ) : null}
      {!loading && uploads.length === 0 && !error ? (
        <p className="muted">No documents uploaded yet.</p>
      ) : null}

      {uploads.length > 0 ? (
        <>
          <div className="documents-table-wrap">
            <table className="documents-table">
              <thead>
                {headerGroups.map((headerGroup) => (
                  <tr key={headerGroup.id}>
                    {headerGroup.headers.map((header) => {
                      const canSort = header.column.getCanSort();
                      const sortState = header.column.getIsSorted();
                      return (
                        <th key={header.id} scope="col">
                          {canSort ? (
                            <button
                              type="button"
                              className="documents-th-button"
                              onClick={header.column.getToggleSortingHandler()}
                              aria-label={
                                sortState === "asc"
                                  ? "Sorted ascending, click to sort descending"
                                  : sortState === "desc"
                                    ? "Sorted descending, click to clear"
                                    : "Click to sort ascending"
                              }
                            >
                              <span>
                                {flexRender(
                                  header.column.columnDef.header,
                                  header.getContext(),
                                )}
                              </span>
                              <span className="documents-sort-indicator" aria-hidden>
                                {sortIndicator(sortState)}
                              </span>
                            </button>
                          ) : (
                            <span>
                              {flexRender(
                                header.column.columnDef.header,
                                header.getContext(),
                              )}
                            </span>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                ))}
                <tr className="documents-filter-row">
                  {headerGroups[0]?.headers.map((header) => {
                    const id = header.column.id;
                    if (!header.column.getCanFilter()) {
                      return <th key={`f-${header.id}`} />;
                    }
                    const value = (header.column.getFilterValue() as string) ?? "";
                    if (id === "document_type") {
                      return (
                        <th key={`f-${header.id}`}>
                          <select
                            className="documents-filter-select"
                            value={value}
                            onChange={(e) =>
                              header.column.setFilterValue(e.target.value || undefined)
                            }
                            aria-label="Filter document type"
                          >
                            <option value="">All</option>
                            {documentTypeOptions.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </th>
                      );
                    }
                    if (id === "ingestion_status") {
                      return (
                        <th key={`f-${header.id}`}>
                          <select
                            className="documents-filter-select"
                            value={value}
                            onChange={(e) =>
                              header.column.setFilterValue(e.target.value || undefined)
                            }
                            aria-label="Filter status"
                          >
                            <option value="">All</option>
                            {STATUS_OPTIONS.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        </th>
                      );
                    }
                    const placeholder =
                      id === "property_address"
                        ? "Search property address"
                        : id === "file_name"
                          ? "Search file name"
                          : id === "uploaded_by_user_id"
                            ? "Search user id"
                            : "Search";
                    return (
                      <th key={`f-${header.id}`}>
                        <input
                          type="search"
                          className="documents-filter-input"
                          value={value}
                          onChange={(e) =>
                            header.column.setFilterValue(e.target.value || undefined)
                          }
                          placeholder={placeholder}
                          aria-label={placeholder}
                        />
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {visibleRows.length === 0 ? (
                  <tr className="documents-empty-row">
                    <td colSpan={colCount}>
                      No documents match the current filters.
                    </td>
                  </tr>
                ) : (
                  visibleRows.map((row) => (
                    <tr key={row.id}>
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id}>
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
          {filtersActive ? (
            <button
              type="button"
              className="link-button documents-clear-filters"
              onClick={() => {
                setColumnFilters([]);
                setSelectedMapPropertyId(null);
              }}
            >
              Clear filters
            </button>
          ) : null}
        </>
      ) : null}
    </div>
  );
}
