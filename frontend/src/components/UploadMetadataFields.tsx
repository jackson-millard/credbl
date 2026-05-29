import type { UploadConfirmValues } from "./UploadConfirmModal";

type DocumentTypeItem = { key: string; label: string };

type Props = {
  idPrefix: string;
  values: UploadConfirmValues;
  types: DocumentTypeItem[];
  disabled?: boolean;
  onChange: (values: UploadConfirmValues) => void;
};

export function validateUploadConfirmValues(
  values: UploadConfirmValues,
): string | null {
  if (!values.documentType.trim()) return "Document type is required.";
  if (!values.propertyAddress.trim()) return "Property address is required.";
  if (!values.city.trim()) return "City is required.";
  if (!values.state.trim()) return "State is required.";
  if (!values.zip.trim()) return "Zip code is required.";
  return null;
}

export function trimUploadConfirmValues(values: UploadConfirmValues): UploadConfirmValues {
  return {
    documentType: values.documentType.trim(),
    propertyAddress: values.propertyAddress.trim(),
    propertyName: values.propertyName.trim(),
    owner: values.owner.trim(),
    city: values.city.trim(),
    state: values.state.trim(),
    zip: values.zip.trim(),
    market: values.market.trim(),
    submarket: values.submarket.trim(),
  };
}

export default function UploadMetadataFields({
  idPrefix,
  values,
  types,
  disabled = false,
  onChange,
}: Props) {
  function patch(partial: Partial<UploadConfirmValues>) {
    onChange({ ...values, ...partial });
  }

  return (
    <>
      <label htmlFor={`${idPrefix}-document_type`}>
        Document type
        <select
          id={`${idPrefix}-document_type`}
          name="document_type"
          required
          value={values.documentType}
          onChange={(e) => patch({ documentType: e.target.value })}
          disabled={disabled}
        >
          {types.map((t) => (
            <option key={t.key} value={t.key}>
              {t.label}
            </option>
          ))}
        </select>
      </label>

      <label htmlFor={`${idPrefix}-property_address`}>
        Property address
        <input
          id={`${idPrefix}-property_address`}
          type="text"
          name="property_address"
          required
          value={values.propertyAddress}
          onChange={(e) => patch({ propertyAddress: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-property_name`}>
        Property name (optional)
        <input
          id={`${idPrefix}-property_name`}
          type="text"
          name="property_name"
          value={values.propertyName}
          onChange={(e) => patch({ propertyName: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-owner`}>
        Owner (optional)
        <input
          id={`${idPrefix}-owner`}
          type="text"
          name="owner"
          value={values.owner}
          onChange={(e) => patch({ owner: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-city`}>
        City
        <input
          id={`${idPrefix}-city`}
          type="text"
          name="city"
          required
          value={values.city}
          onChange={(e) => patch({ city: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-state`}>
        State
        <input
          id={`${idPrefix}-state`}
          type="text"
          name="state"
          required
          value={values.state}
          onChange={(e) => patch({ state: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-zip`}>
        Zip Code
        <input
          id={`${idPrefix}-zip`}
          type="text"
          name="zip"
          required
          value={values.zip}
          onChange={(e) => patch({ zip: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-market`}>
        Market (optional)
        <input
          id={`${idPrefix}-market`}
          type="text"
          name="market"
          value={values.market}
          onChange={(e) => patch({ market: e.target.value })}
          disabled={disabled}
        />
      </label>

      <label htmlFor={`${idPrefix}-submarket`}>
        Submarket (optional)
        <input
          id={`${idPrefix}-submarket`}
          type="text"
          name="submarket"
          value={values.submarket}
          onChange={(e) => patch({ submarket: e.target.value })}
          disabled={disabled}
        />
      </label>
    </>
  );
}
