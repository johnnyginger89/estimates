import { useCallback, useEffect, useRef, useState } from "react";

export interface ApiState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  /** epoch ms of the last successful load */
  updatedAt: number | null;
  reload: () => Promise<void>;
  setData: (d: T) => void;
}

/**
 * Fetch with optional polling. Keeps the last good data on error, aborts
 * in-flight requests on unmount / dependency change.
 */
export function useApi<T>(
  fetcher: (signal: AbortSignal) => Promise<T>,
  deps: readonly unknown[],
  pollMs: number | null = null,
): ApiState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const ctrl = useRef<AbortController | null>(null);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const fetchRef = useCallback(fetcher, deps);

  const reload = useCallback(async () => {
    ctrl.current?.abort();
    const c = new AbortController();
    ctrl.current = c;
    setLoading(true);
    try {
      const d = await fetchRef(c.signal);
      if (c.signal.aborted) return;
      setData(d);
      setError(null);
      setUpdatedAt(Date.now());
    } catch (e) {
      if (c.signal.aborted) return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (!c.signal.aborted) setLoading(false);
    }
  }, [fetchRef]);

  useEffect(() => {
    setData(null);
    void reload();
    let id: ReturnType<typeof setInterval> | null = null;
    if (pollMs) id = setInterval(() => void reload(), pollMs);
    return () => {
      if (id) clearInterval(id);
      ctrl.current?.abort();
    };
  }, [reload, pollMs]);

  return { data, error, loading, updatedAt, reload, setData };
}
