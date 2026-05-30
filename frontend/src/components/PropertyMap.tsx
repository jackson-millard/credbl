import L from "leaflet";
import iconRetina from "leaflet/dist/images/marker-icon-2x.png";
import icon from "leaflet/dist/images/marker-icon.png";
import iconShadow from "leaflet/dist/images/marker-shadow.png";
import { useEffect } from "react";
import { MapContainer, Marker, Popup, TileLayer, Tooltip, useMap } from "react-leaflet";
import type { PropertyMapMarker } from "../hooks/usePropertyGeocodes";

// Vite bundler: restore default marker assets
delete (L.Icon.Default.prototype as { _getIconUrl?: unknown })._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: iconRetina,
  iconUrl: icon,
  iconShadowUrl: iconShadow,
});

const selectedIcon = L.divIcon({
  className: "property-map-marker property-map-marker-selected",
  html: '<span aria-hidden="true"></span>',
  iconSize: [28, 28],
  iconAnchor: [14, 28],
  popupAnchor: [0, -28],
});

const defaultIcon = L.divIcon({
  className: "property-map-marker",
  html: '<span aria-hidden="true"></span>',
  iconSize: [24, 24],
  iconAnchor: [12, 24],
  popupAnchor: [0, -24],
});

const US_CENTER: L.LatLngExpression = [39.8283, -98.5795];
const DEFAULT_ZOOM = 4;

type PropertyMapProps = {
  markers: PropertyMapMarker[];
  selectedPropertyIds: string[];
  loading?: boolean;
  failedCount?: number;
  addressCount?: number;
  error?: string | null;
  onSelectProperty: (propertyId: string) => void;
  onClearSelection: () => void;
  /** Popup button when a marker is not yet selected. */
  filterActionLabel?: string;
};

function FitBounds({ markers }: { markers: PropertyMapMarker[] }) {
  const map = useMap();

  useEffect(() => {
    if (markers.length === 0) return;
    if (markers.length === 1) {
      map.setView([markers[0].lat, markers[0].lng], 14);
      return;
    }
    const bounds = L.latLngBounds(markers.map((m) => [m.lat, m.lng] as [number, number]));
    map.fitBounds(bounds, { padding: [40, 40], maxZoom: 14 });
  }, [map, markers]);

  return null;
}

export default function PropertyMap({
  markers,
  selectedPropertyIds,
  loading = false,
  failedCount = 0,
  addressCount = 0,
  error = null,
  onSelectProperty,
  onClearSelection,
  filterActionLabel = "Show tables for this property",
}: PropertyMapProps) {
  const singleSelected =
    selectedPropertyIds.length === 1 ? selectedPropertyIds[0] : null;

  const initialCenter: L.LatLngExpression =
    markers.length > 0 ? [markers[0].lat, markers[0].lng] : US_CENTER;
  const initialZoom = markers.length > 0 ? 10 : DEFAULT_ZOOM;

  return (
    <section className="extract-property-map-section" aria-label="Property locations">
      <div className="extract-property-map-wrap">
        {loading ? (
          <p className="extract-property-map-loading muted" aria-live="polite">
            Locating properties on map&hellip;
          </p>
        ) : null}
        <MapContainer
          center={initialCenter}
          zoom={initialZoom}
          className="extract-property-map"
          scrollWheelZoom
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          <FitBounds markers={markers} />
          {markers.map((m) => {
            const selected = singleSelected === m.id;
            return (
              <Marker
                key={`${m.id || m.address}:${m.lat}:${m.lng}`}
                position={[m.lat, m.lng]}
                icon={selected ? selectedIcon : defaultIcon}
                eventHandlers={{
                  click: () => {
                    if (!m.filterable) return;
                    if (selected) {
                      onClearSelection();
                    } else {
                      onSelectProperty(m.id);
                    }
                  },
                }}
              >
                <Tooltip direction="top" offset={[0, -22]} className="property-map-tooltip">
                  {m.address}
                </Tooltip>
                <Popup>
                  <div className="property-map-popup">
                    <strong>{m.address}</strong>
                    {!m.filterable ? (
                      <p className="muted property-map-popup-note">
                        No property ID — cannot filter tables.
                      </p>
                    ) : selected ? (
                      <button
                        type="button"
                        className="ask-clear-chat property-map-popup-action"
                        onClick={onClearSelection}
                      >
                        Clear filter
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="ask-clear-chat property-map-popup-action"
                        onClick={() => onSelectProperty(m.id)}
                      >
                        {filterActionLabel}
                      </button>
                    )}
                  </div>
                </Popup>
              </Marker>
            );
          })}
        </MapContainer>
      </div>
      {error ? <p className="error extract-property-map-status">{error}</p> : null}
      {!loading && failedCount > 0 && addressCount > 0 ? (
        <p className="muted extract-property-map-status">
          Could not locate {failedCount} of {addressCount}{" "}
          {addressCount === 1 ? "address" : "addresses"}.
        </p>
      ) : null}
      {!loading && markers.length === 0 && addressCount > 0 && !error ? (
        <p className="muted extract-property-map-status">
          No properties could be placed on the map.
        </p>
      ) : null}
    </section>
  );
}
