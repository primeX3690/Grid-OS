import { useEffect, useState } from "react";
import { getJSON } from "./api";

export type Loadable<T> = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; data: T };

/** Fetch once per url; an error is shown in the card instead of breaking the page. */
export function useFetch<T>(url: string | null): Loadable<T> {
  const [s, setS] = useState<Loadable<T>>({ state: "loading" });
  useEffect(() => {
    if (url == null) return;
    const ac = new AbortController();
    setS({ state: "loading" });
    getJSON<T>(url, ac.signal).then((data) => setS({ state: "ready", data }), (e: unknown) => { if (!ac.signal.aborted) setS({ state: "error", message: String(e) }); });
    return () => ac.abort();
  }, [url]);
  return s;
}
