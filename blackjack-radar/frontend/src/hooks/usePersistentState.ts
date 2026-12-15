import { useCallback, useEffect, useRef, useState } from "react";

type Listener = (value: unknown, from: symbol) => void;

/** Live instances per storage key, so every hook using the same key sees the same value without a reload. */
const channels = new Map<string, Set<Listener>>();

function readStored<T>(key: string, initial: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw !== null) {
      const parsed = JSON.parse(raw) as unknown;
      if (typeof initial === "object" && initial !== null && !Array.isArray(initial)) {
        return { ...(initial as object), ...(parsed as object) } as T;
      }
      return parsed as T;
    }
  } catch {
    /* ignore */
  }
  return initial;
}

/**
 * useState persisted to localStorage (JSON) and shared by every mounted hook
 * with the same key (e.g. the desktop-notification bridge in the app shell and
 * the Alerts page). Falls back silently when storage is unavailable.
 */
export function usePersistentState<T>(key: string, initial: T): [T, (v: T | ((p: T) => T)) => void] {
  const [value, setValueRaw] = useState<T>(() => readStored(key, initial));
  const id = useRef(Symbol(key)).current;
  // set when the current value came from another instance (do not echo it back)
  const remote = useRef(false);

  useEffect(() => {
    let set = channels.get(key);
    if (!set) {
      set = new Set();
      channels.set(key, set);
    }
    const listener: Listener = (v, from) => {
      if (from === id) return;
      remote.current = true;
      setValueRaw(v as T);
    };
    set.add(listener);
    return () => {
      set.delete(listener);
      if (set.size === 0) channels.delete(key);
    };
  }, [key, id]);

  useEffect(() => {
    if (remote.current) {
      remote.current = false;
      return;
    }
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* ignore */
    }
    for (const l of channels.get(key) ?? []) l(value, id);
  }, [key, value, id]);

  const setValue = useCallback((v: T | ((p: T) => T)) => {
    remote.current = false;
    setValueRaw(v as T | ((p: T) => T));
  }, []);
  return [value, setValue];
}
