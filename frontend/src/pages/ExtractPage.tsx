import { useAuth } from "@clerk/react";
import {
  type ColumnDef,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PropertyMap from "../components/PropertyMap";
import { usePropertyGeocodes } from "../hooks/usePropertyGeocodes";
import { apiHeaders, apiUrl, readApiJson } from "../lib/api";
import { downloadBlob, slugForFilename } from "../lib/download";
import { messageFromFastApiBody } from "../lib/fastapiError";

type PropertyOption = {
  property_id?: string | null;
  property_address: string;
};

type TableSummaryRow = {
  chunk_id: string;
  property_id?: string | null;
  property_address: string;
  city?: string | null;
  zip?: string | null;
  file_name: string;
  section_title?: string | null;
};

type TablesListResponse = {
  items: TableSummaryRow[];
  total: number;
  page: number;
  page_size: number;
};

type TableDetailResponse = TableSummaryRow & {
  table_html: string;
};

function displayCell(value: string | null | undefined): string {
  const trimmed = (value ?? "").trim();
  return trimmed || "—";
}

function tablesQueryParams(
  page: number,
  pageSize: number,
  propertyIds: string[],
): string {
  const params = new URLSearchParams();
  params.set("page", String(page));
  params.set("page_size", String(pageSize));
  for (const id of propertyIds) {
    params.append("property_ids", id);
  }
  return params.toString();
}

export default function ExtractPage() {
  const { getToken, orgId } = useAuth();
  const [properties, setProperties] = useState<PropertyOption[]>([]);
  const [selectedPropertyIds, setSelectedPropertyIds] = useState<string[]>([]);
  const [isPropertyDropdownOpen, setIsPropertyDropdownOpen] = useState(false);
  const propertyDropdownRef = useRef<HTMLDivElement>(null);

  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState<10 | 25>(10);
  const [total, setTotal] = useState(0);
  const [rows, setRows] = useState<TableSummaryRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TableDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const propertyChoices = useMemo(
    () =>
      properties
        .map((p) => {
          const id = p.property_id?.trim() || "";
          const address = p.property_address.trim();
          return { id, address, label: address ? `${address} (${id})` : id };
        })
        .filter((p) => p.id.length > 0),
    [properties],
  );

  const propertyChoicesForMap = useMemo(
    () =>
      properties
        .map((p) => {
          const id = p.property_id?.trim() || "";
          const address = p.property_address.trim();
          return { id, address, label: address ? `${address} (${id})` : id };
        })
        .filter((p) => p.address.length > 0),
    [properties],
  );

  const {
    markers: geocodedMarkers,
    loading: geocodingLoading,
    error: geocodingError,
    failedCount: geocodeFailedCount,
    addressCount: geocodeAddressCount,
  } = usePropertyGeocodes(propertyChoicesForMap);

  const selectedSummaryLabel = useMemo(() => {
    if (selectedPropertyIds.length === 0) return "All properties";
    if (selectedPropertyIds.length === 1) {
      const selected = propertyChoices.find((p) => p.id === selectedPropertyIds[0]);
      return selected?.label ?? selectedPropertyIds[0];
    }
    return `${selectedPropertyIds.length} selected`;
  }, [propertyChoices, selectedPropertyIds]);

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  const loadTables = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const auth = await apiHeaders(getToken, orgId);
      const qs = tablesQueryParams(page, pageSize, selectedPropertyIds);
      const res = await fetch(apiUrl(`/api/tables?${qs}`), { headers: { ...auth } });
      const data = await readApiJson<TablesListResponse & { detail?: unknown }>(res);
      if (!res.ok) {
        throw new Error(messageFromFastApiBody(data, res.statusText || "Failed to load tables"));
      }
      setRows(Array.isArray(data.items) ? data.items : []);
      setTotal(typeof data.total === "number" ? data.total : 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setRows([]);
      setTotal(0);
    } finally {
      setLoading(false);
    }
  }, [getToken, orgId, page, pageSize, selectedPropertyIds]);

  useEffect(() => {
    void loadTables();
  }, [loadTables]);

  useEffect(() => {
    let cancelled = false;
    const loadProperties = async () => {
      try {
        const auth = await apiHeaders(getToken, orgId);
        const res = await fetch(apiUrl("/api/properties"), { headers: { ...auth } });
        if (!res.ok || cancelled) return;
        const data = (await readApiJson<unknown>(res)) as unknown;
        if (!Array.isArray(data) || cancelled) return;
        const options = data.filter((d): d is PropertyOption => {
          if (!d || typeof d !== "object") return false;
          const o = d as Record<string, unknown>;
          return typeof o.property_address === "string" && o.property_address.trim().length > 0;
        });
        setProperties(options);
      } catch {
        if (!cancelled) setProperties([]);
      }
    };
    void loadProperties();
    return () => {
      cancelled = true;
    };
  }, [getToken, orgId]);

  useEffect(() => {
    if (!isPropertyDropdownOpen) return;
    const onDocClick = (event: MouseEvent) => {
      if (!propertyDropdownRef.current?.contains(event.target as Node)) {
        setIsPropertyDropdownOpen(false);
      }
    };
    const onEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setIsPropertyDropdownOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onEscape);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onEscape);
    };
  }, [isPropertyDropdownOpen]);

  const loadDetail = useCallback(
    async (chunkId: string) => {
      setDetailLoading(true);
      setDetailError(null);
      try {
        const auth = await apiHeaders(getToken, orgId);
        const res = await fetch(apiUrl(`/api/tables/${encodeURIComponent(chunkId)}`), {
          headers: { ...auth },
        });
        const data = await readApiJson<TableDetailResponse & { detail?: unknown }>(res);
        if (!res.ok) {
          throw new Error(messageFromFastApiBody(data, res.statusText || "Failed to load table"));
        }
        setDetail(data);
      } catch (e) {
        setDetail(null);
        setDetailError(e instanceof Error ? e.message : String(e));
      } finally {
        setDetailLoading(false);
      }
    },
    [getToken, orgId],
  );

  const onRowClick = useCallback(
    (chunkId: string) => {
      if (selectedChunkId === chunkId) {
        setSelectedChunkId(null);
        setDetail(null);
        setDetailError(null);
        return;
      }
      setSelectedChunkId(chunkId);
      setDetail(null);
      void loadDetail(chunkId);
    },
    [selectedChunkId, loadDetail],
  );

  const columns = useMemo<ColumnDef<TableSummaryRow>[]>(
    () => [
      {
        id: "property_address",
        header: "Property address",
        accessorKey: "property_address",
        cell: ({ getValue }) => displayCell(getValue() as string),
      },
      {
        id: "city",
        header: "City",
        accessorKey: "city",
        cell: ({ getValue }) => displayCell(getValue() as string | null),
      },
      {
        id: "zip",
        header: "Zip code",
        accessorKey: "zip",
        cell: ({ getValue }) => displayCell(getValue() as string | null),
      },
      {
        id: "file_name",
        header: "File name",
        accessorKey: "file_name",
        cell: ({ getValue }) => displayCell(getValue() as string),
      },
      {
        id: "section_title",
        header: "Section title",
        accessorKey: "section_title",
        cell: ({ getValue }) => displayCell(getValue() as string | null),
      },
    ],
    [],
  );

  const table = useReactTable({
    data: rows,
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  const [exporting, setExporting] = useState(false);

  const exportDetailExcel = useCallback(async () => {
    if (!detail) return;
    setExporting(true);
    setDetailError(null);
    try {
      const auth = await apiHeaders(getToken, orgId);
      const res = await fetch(
        apiUrl(`/api/tables/${encodeURIComponent(detail.chunk_id)}/export`),
        { headers: { ...auth } },
      );
      if (!res.ok) {
        const data = await readApiJson<{ detail?: unknown }>(res);
        throw new Error(messageFromFastApiBody(data, res.statusText || "Export failed"));
      }
      const blob = await res.blob();
      const disposition = res.headers.get("Content-Disposition") ?? "";
      const match = disposition.match(/filename="([^"]+)"/i);
      const label = detail.section_title || detail.chunk_id;
      const fallback = `${slugForFilename(label)}-${detail.chunk_id}.xlsx`;
      downloadBlob(match?.[1] ?? fallback, blob);
    } catch (e) {
      setDetailError(e instanceof Error ? e.message : String(e));
    } finally {
      setExporting(false);
    }
  }, [detail, getToken, orgId]);

  return (
    <div className="page extract-page">
      <h1>Extract Tables</h1>
      <p className="extract-page-desc muted">
        Browse table chunks from your indexed documents. Click a row to view the table and export Excel.
      </p>

      {propertyChoicesForMap.length > 0 ? (
        <PropertyMap
          markers={geocodedMarkers}
          loading={geocodingLoading}
          failedCount={geocodeFailedCount}
          addressCount={geocodeAddressCount}
          error={geocodingError}
          selectedPropertyIds={selectedPropertyIds}
          onSelectProperty={(id) => {
            setSelectedPropertyIds([id]);
            setPage(1);
            setSelectedChunkId(null);
            setDetail(null);
          }}
          onClearSelection={() => {
            setSelectedPropertyIds([]);
            setPage(1);
          }}
        />
      ) : null}

      {properties.length > 0 ? (
        <div className="extract-toolbar">
          <label htmlFor="extractPropertyScopeButton">Property scope (optional)</label>
          <div className="ask-property-scope" ref={propertyDropdownRef}>
            <button
              id="extractPropertyScopeButton"
              type="button"
              className="ask-property-scope-toggle"
              aria-haspopup="listbox"
              aria-expanded={isPropertyDropdownOpen}
              onClick={() => setIsPropertyDropdownOpen((prev) => !prev)}
              disabled={loading}
            >
              {selectedSummaryLabel}
            </button>
            {isPropertyDropdownOpen ? (
              <div
                className="ask-property-scope-dropdown"
                role="listbox"
                aria-multiselectable="true"
              >
                <button
                  type="button"
                  className="ask-property-scope-clear"
                  onClick={() => {
                    setSelectedPropertyIds([]);
                    setPage(1);
                  }}
                  disabled={selectedPropertyIds.length === 0}
                >
                  Clear selection
                </button>
                {propertyChoices.map((choice) => (
                  <label key={choice.id} className="ask-property-scope-option">
                    <input
                      type="checkbox"
                      checked={selectedPropertyIds.includes(choice.id)}
                      onChange={() => {
                        setSelectedPropertyIds((prev) =>
                          prev.includes(choice.id)
                            ? prev.filter((id) => id !== choice.id)
                            : [...prev, choice.id],
                        );
                        setPage(1);
                      }}
                      disabled={loading}
                    />
                    <span className="ask-property-scope-option-text">
                      {choice.address ? (
                        <span className="ask-property-scope-option-address">{choice.address}</span>
                      ) : null}
                      <span className="ask-property-scope-option-id">{choice.id}</span>
                    </span>
                  </label>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}

      <div className="extract-pagination-bar">
        <label className="extract-page-size">
          Rows per page
          <select
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value) === 25 ? 25 : 10);
              setPage(1);
            }}
            disabled={loading}
          >
            <option value={10}>10</option>
            <option value={25}>25</option>
          </select>
        </label>
        <div className="extract-pagination">
          <button
            type="button"
            className="ask-clear-chat"
            disabled={loading || page <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            Previous
          </button>
          <span className="extract-pagination-status" aria-live="polite">
            Page {total === 0 ? 0 : page} of {total === 0 ? 0 : totalPages}
            {total > 0 ? ` · ${total} table${total === 1 ? "" : "s"}` : ""}
          </span>
          <button
            type="button"
            className="ask-clear-chat"
            disabled={loading || page >= totalPages || total === 0}
            onClick={() => setPage((p) => p + 1)}
          >
            Next
          </button>
        </div>
      </div>

      {error ? <p className="error">{error}</p> : null}
      {loading && rows.length === 0 ? <p className="muted">Loading tables&hellip;</p> : null}
      {!loading && rows.length === 0 && !error ? (
        <p className="muted">No table chunks found for this scope.</p>
      ) : null}

      {rows.length > 0 ? (
        <div className="extract-index-table-wrap documents-table-wrap">
          <table className="documents-table extract-index-table">
            <thead>
              {table.getHeaderGroups().map((headerGroup) => (
                <tr key={headerGroup.id}>
                  {headerGroup.headers.map((header) => (
                    <th key={header.id} scope="col">
                      {flexRender(header.column.columnDef.header, header.getContext())}
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody>
              {table.getRowModel().rows.map((row) => {
                const chunkId = row.original.chunk_id;
                const selected = selectedChunkId === chunkId;
                return (
                  <tr
                    key={row.id}
                    className={selected ? "extract-row-selected" : "extract-row-clickable"}
                    onClick={() => onRowClick(chunkId)}
                    onKeyDown={(ev) => {
                      if (ev.key === "Enter" || ev.key === " ") {
                        ev.preventDefault();
                        onRowClick(chunkId);
                      }
                    }}
                    tabIndex={0}
                    role="button"
                    aria-expanded={selected}
                  >
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id}>
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}

      {selectedChunkId ? (
        <section className="extract-detail-panel" aria-live="polite">
          {detailLoading ? <p className="muted">Loading table data&hellip;</p> : null}
          {detailError ? <p className="error">{detailError}</p> : null}
          {detail && !detailLoading ? (
            <>
              <div className="extract-detail-header">
                <h2>{displayCell(detail.section_title)}</h2>
                <button
                  type="button"
                  className="ask-clear-chat"
                  onClick={() => void exportDetailExcel()}
                  disabled={exporting}
                >
                  {exporting ? "Exporting\u2026" : "Export Excel"}
                </button>
              </div>
              <div
                className="extract-detail-html chunk-markdown"
                dangerouslySetInnerHTML={{ __html: detail.table_html }}
              />
            </>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
