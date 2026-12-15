/**
 * Browser desktop notifications (Notification API) for live alerts.
 * Permission is only requested from an explicit user action.
 */
import { useCallback, useEffect, useState } from "react";
import type { Alert } from "../api/types";
import { useLiveStore } from "./live";
import { usePersistentState } from "./usePersistentState";

export type NotifyPermission = NotificationPermission | "unsupported";

function currentPermission(): NotifyPermission {
  return typeof window !== "undefined" && "Notification" in window ? Notification.permission : "unsupported";
}

export interface DesktopNotificationPrefs {
  enabled: boolean;
  /** only notify for these severities */
  severities: Alert["severity"][];
}

const DEFAULT_PREFS: DesktopNotificationPrefs = { enabled: true, severities: ["opportunity", "warning"] };

export function useDesktopNotificationPrefs() {
  return usePersistentState<DesktopNotificationPrefs>("bjr.notify.prefs", DEFAULT_PREFS);
}

export function useNotificationPermission(): [NotifyPermission, () => Promise<void>] {
  const [perm, setPerm] = useState<NotifyPermission>(currentPermission);
  const request = useCallback(async () => {
    if (!("Notification" in window)) return;
    const p = await Notification.requestPermission();
    setPerm(p);
  }, []);
  return [perm, request];
}

/** Mount once (in the app shell): shows a desktop notification for each new, de-duplicated alert. */
export function useDesktopAlertBridge(): void {
  const store = useLiveStore();
  const [prefs] = useDesktopNotificationPrefs();
  useEffect(() => {
    return store.onNewAlerts((alerts) => {
      if (!prefs.enabled || currentPermission() !== "granted") return;
      for (const a of alerts) {
        if (!prefs.severities.includes(a.severity)) continue;
        try {
          const title = `${a.is_simulated ? "[SIMULATED] " : ""}${a.table_name ?? "Blackjack Radar"}`;
          const n = new Notification(title, { body: a.message, tag: a.id, silent: a.severity === "info" });
          n.onclick = () => {
            window.focus();
            if (a.table_id) window.location.assign(`/table/${encodeURIComponent(a.table_id)}`);
          };
        } catch {
          /* some platforms only allow notifications from a service worker */
        }
      }
    });
  }, [store, prefs]);
}
