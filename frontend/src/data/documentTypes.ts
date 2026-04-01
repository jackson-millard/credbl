/**
 * Fallback when GET /api/document-types is unavailable.
 * Keep keys in sync with credible_ai_extract.backend.document_types.
 */
export const FALLBACK_DOCUMENT_TYPES: { key: string; label: string }[] = [
  { key: "offering_memorandum", label: "Offering Memorandum" },
  { key: "broker_opinion_of_value", label: "Broker Opinion of Value" },
  { key: "appraisal", label: "Appraisal" },
  { key: "lease_comp", label: "Lease Comp" },
  { key: "sale_comp", label: "Sale Comp" },
  { key: "flyer", label: "Flyer" },
  { key: "other", label: "Other" },
];
