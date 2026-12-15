/**
 * React binding for the LiveStore (WebSocket + polling fallback).
 */
import { createContext, useContext, useEffect, useMemo, useSyncExternalStore, type ReactNode } from "react";
import { api, wsUrl } from "../api/client";
import { LiveStore, type LiveState } from "../api/liveStore";

const LiveContext = createContext<LiveStore | null>(null);

export function createBrowserLiveStore(): LiveStore {
  return new LiveStore({
    url: wsUrl(),
    createSocket: (url) => new WebSocket(url),
    fetchTables: () => api.tables(),
    fetchSystem: () => api.system(),
    fetchHealth: () => api.health(),
    fetchAlerts: () => api.alerts(200),
    fetchSettings: () => api.settings(),
  });
}

export function LiveProvider({ children, store }: { children: ReactNode; store?: LiveStore }) {
  const s = useMemo(() => store ?? createBrowserLiveStore(), [store]);
  useEffect(() => {
    s.start();
    return () => s.stop();
  }, [s]);
  return <LiveContext.Provider value={s}>{children}</LiveContext.Provider>;
}

export function useLiveStore(): LiveStore {
  const s = useContext(LiveContext);
  if (!s) throw new Error("useLiveStore must be used inside <LiveProvider>");
  return s;
}

/** Subscribe to the full live state (re-renders on every emitted change). */
export function useLive(): LiveState {
  const s = useLiveStore();
  return useSyncExternalStore(s.subscribe, s.getState, s.getState);
}

/** Subscribe to a slice; the selector must return a referentially stable value for unchanged input. */
export function useLiveSelector<T>(select: (s: LiveState) => T): T {
  const s = useLiveStore();
  return useSyncExternalStore(
    s.subscribe,
    () => select(s.getState()),
    () => select(s.getState()),
  );
}
