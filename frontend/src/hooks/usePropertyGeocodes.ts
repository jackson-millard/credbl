import { useEffect, useMemo, useState } from "react";
import { geocodeAddress } from "../lib/geocode";

export type PropertyChoice = {
  id: string;
  address: string;
  label: string;
};

export type PropertyMapMarker = {
  id: string;
  address: string;
  label: string;
  lat: number;
  lng: number;
  filterable: boolean;
};

type GeocodeState = {
  markers: PropertyMapMarker[];
  loading: boolean;
  error: string | null;
  failedCount: number;
  addressCount: number;
};

export function usePropertyGeocodes(choices: PropertyChoice[]): GeocodeState {
  const withAddress = useMemo(
    () => choices.filter((c) => c.address.trim().length > 0),
    [choices],
  );

  const geocodeKey = useMemo(
    () => withAddress.map((c) => `${c.id}\t${c.address}`).join("\n"),
    [withAddress],
  );

  const [markers, setMarkers] = useState<PropertyMapMarker[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [failedCount, setFailedCount] = useState(0);
  const [addressCount, setAddressCount] = useState(0);

  useEffect(() => {
    if (!geocodeKey) return;

    let cancelled = false;

    void (async () => {
      setLoading(true);
      setError(null);
      setAddressCount(withAddress.length);
      setFailedCount(0);
      setMarkers([]);

      const next: PropertyMapMarker[] = [];
      let failed = 0;
      let rateLimitMessage: string | null = null;

      for (const choice of withAddress) {
        if (cancelled) return;
        try {
          const coords = await geocodeAddress(choice.address);
          if (cancelled) return;
          if (!coords) {
            failed += 1;
            continue;
          }
          next.push({
            id: choice.id,
            address: choice.address,
            label: choice.label,
            lat: coords.lat,
            lng: coords.lng,
            filterable: choice.id.length > 0,
          });
          setMarkers([...next]);
        } catch (e) {
          if (cancelled) return;
          failed += 1;
          const msg = e instanceof Error ? e.message : String(e);
          if (msg.includes("rate limit")) {
            rateLimitMessage = msg;
          }
        }
      }

      if (cancelled) return;
      setMarkers(next);
      setFailedCount(failed);
      setError(rateLimitMessage);
      setLoading(false);
    })();

    return () => {
      cancelled = true;
    };
  }, [geocodeKey, withAddress]);

  const hasAddresses = withAddress.length > 0;

  return {
    markers: hasAddresses ? markers : [],
    loading: hasAddresses ? loading : false,
    error: hasAddresses ? error : null,
    failedCount: hasAddresses ? failedCount : 0,
    addressCount: hasAddresses ? addressCount : 0,
  };
}
