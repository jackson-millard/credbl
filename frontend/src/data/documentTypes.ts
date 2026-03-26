/**
 * Fallback when GET /api/document-types is unavailable.
 * Keep keys in sync with credible_ai_extract.backend.document_types.
 */
export const FALLBACK_DOCUMENT_TYPES: { key: string; label: string }[] = [
  { key: "offering_memorandum", label: "Offering Memorandum" },
];
