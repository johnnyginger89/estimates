/**
 * Live data store: WebSocket `/ws` with automatic reconnect (exponential backoff
 * with jitter), a watchdog for silent connections, and a REST polling fallback
 * (`/api/tables`, `/api/system`) whenever the socket is not open.
 *
 * The store is framework-agnostic (tested without React) and exposes an
 * immutable `LiveState` snapshot for `useSyncExternalStore`.
 */
import type { Alert, Health, SystemStats, TableRow, WsMessage } from "./types";

export type WsStatus = "connecting" | "open" | "reconnecting" | "closed";
export type Transport = "websocket" | "polling" | "none";

export interface LiveState {
  tables: Record<string, TableRow>;
  /** client-side epoch ms at which each table row was last received */
  receivedAt: Record<string, number>;
  system: SystemStats | null;
  /** client epoch ms of the last system sample */
  systemAt: number | null;
  health: Health | null;
  alerts: Alert[];
  wsStatus: WsStatus;
  transport: Transport;
  /** client epoch ms of the last WebSocket message or successful poll */
  lastMessageAt: number | null;
  reconnectAttempt: number;
  /** client epoch ms of the next reconnect attempt (when reconnecting) */
  nextRetryAt: number | null;
  /** last REST/WS error, cleared on success */
  error: string | null;
  /** true once tables were received at least once (WS snapshot or poll) */
  loaded: boolean;
  /** true while the most recent REST poll of /api/tables failed (cleared by a successful poll or an open socket) */
  pollFailed: boolean;
  /** backend `stale_after_s` (GET /api/settings); null until known */
  staleAfterS: number | null;
}

export const MAX_ALERTS = 500;

export function initialLiveState(): LiveState {
  return {
    tables: {},
    receivedAt: {},
    system: null,
    systemAt: null,
    health: null,
    alerts: [],
    wsStatus: "connecting",
    transport: "none",
    lastMessageAt: null,
    reconnectAttempt: 0,
    nextRetryAt: null,
    error: null,
    loaded: false,
    pollFailed: false,
    staleAfterS: null,
  };
}

/** Reconnect delay for the given attempt (0-based): 0.5 s doubling to 30 s, +/-20% jitter. */
export function backoffDelay(attempt: number, random: () => number = Math.random): number {
  const base = Math.min(30_000, 500 * 2 ** Math.max(0, attempt));
  const jitter = 0.8 + 0.4 * random();
  return Math.round(base * jitter);
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isTableRow(v: unknown): v is TableRow {
  return isObject(v) && typeof v.table_id === "string" && isObject(v.count) && isObject(v.rules);
}

/** Validate and narrow an untrusted WebSocket payload; returns null for unknown / malformed messages. */
export function parseWsMessage(raw: unknown): WsMessage | null {
  let data: unknown = raw;
  if (typeof raw === "string") {
    try {
      data = JSON.parse(raw);
    } catch {
      return null;
    }
  }
  if (!isObject(data) || typeof data.type !== "string") return null;
  switch (data.type) {
    case "snapshot":
      return Array.isArray(data.tables) && data.tables.every(isTableRow)
        ? { type: "snapshot", tables: data.tables }
        : null;
    case "table_update":
      return isTableRow(data.table) ? { type: "table_update", table: data.table } : null;
    case "alert":
      return isObject(data.alert) && typeof data.alert.id === "string" && typeof data.alert.message === "string"
        ? { type: "alert", alert: data.alert as unknown as Alert }
        : null;
    case "system":
      return isObject(data.system) ? { type: "system", system: data.system as unknown as SystemStats } : null;
    default:
      return null;
  }
}

/** Merge alerts (newest first), de-duplicated by id, capped at MAX_ALERTS. Returns the new list and the alerts that were new. */
export function mergeAlerts(existing: Alert[], incoming: Alert[]): { alerts: Alert[]; added: Alert[] } {
  const seen = new Set(existing.map((a) => a.id));
  const added: Alert[] = [];
  for (const a of incoming) {
    if (!seen.has(a.id)) {
      seen.add(a.id);
      added.push(a);
    }
  }
  if (added.length === 0) return { alerts: existing, added };
  const alerts = [...added, ...existing].sort((a, b) => b.ts - a.ts).slice(0, MAX_ALERTS);
  return { alerts, added };
}

/** Pure reducer applying one WebSocket message to the state. */
export function applyMessage(state: LiveState, msg: WsMessage, now: number): LiveState {
  switch (msg.type) {
    case "snapshot": {
      const tables: Record<string, TableRow> = {};
      const receivedAt: Record<string, number> = {};
      for (const t of msg.tables) {
        tables[t.table_id] = t;
        receivedAt[t.table_id] = now;
      }
      return { ...state, tables, receivedAt, loaded: true, lastMessageAt: now };
    }
    case "table_update":
      return {
        ...state,
        tables: { ...state.tables, [msg.table.table_id]: msg.table },
        receivedAt: { ...state.receivedAt, [msg.table.table_id]: now },
        lastMessageAt: now,
      };
    case "alert": {
      const { alerts } = mergeAlerts(state.alerts, [msg.alert]);
      return { ...state, alerts, lastMessageAt: now };
    }
    case "system":
      return { ...state, system: msg.system, systemAt: now, lastMessageAt: now };
  }
}

/** Minimal WebSocket surface used by the store (lets tests inject a fake). */
export interface SocketLike {
  onopen: ((ev: Event) => void) | null;
  onmessage: ((ev: MessageEvent) => void) | null;
  onclose: ((ev: CloseEvent) => void) | null;
  onerror: ((ev: Event) => void) | null;
  close(code?: number, reason?: string): void;
  readonly readyState: number;
}

export interface LiveStoreDeps {
  url: string;
  createSocket: (url: string) => SocketLike;
  fetchTables: () => Promise<TableRow[]>;
  fetchSystem: () => Promise<SystemStats>;
  fetchHealth: () => Promise<Health>;
  fetchAlerts: () => Promise<Alert[]>;
  /** optional: GET /api/settings, used for the client-side staleness threshold (`stale_after_s`) */
  fetchSettings?: () => Promise<{ stale_after_s?: unknown }>;
  now?: () => number;
  random?: () => number;
  /** polling interval for /api/tables while the socket is down */
  pollTablesMs?: number;
  /** polling interval for /api/system + /api/health (always, low frequency) */
  pollSystemMs?: number;
  /** reconnect when no message was received for this long on an open socket */
  watchdogMs?: number;
  /** coalesce table updates into one emit per window */
  emitThrottleMs?: number;
}

type Listener = () => void;
type AlertListener = (alerts: Alert[]) => void;

export class LiveStore {
  private state: LiveState = initialLiveState();
  private readonly listeners = new Set<Listener>();
  private readonly alertListeners = new Set<AlertListener>();
  private socket: SocketLike | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pollTimer: ReturnType<typeof setInterval> | null = null;
  private systemTimer: ReturnType<typeof setInterval> | null = null;
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private emitTimer: ReturnType<typeof setTimeout> | null = null;
  private started = false;
  private readonly deps: Required<Omit<LiveStoreDeps, "fetchSettings">> & Pick<LiveStoreDeps, "fetchSettings">;

  constructor(deps: LiveStoreDeps) {
    this.deps = {
      now: () => Date.now(),
      random: Math.random,
      pollTablesMs: 3_000,
      pollSystemMs: 5_000,
      watchdogMs: 15_000,
      emitThrottleMs: 60,
      ...deps,
    };
  }

  // ------------------------------------------------------------ subscription
  getState = (): LiveState => this.state;

  subscribe = (fn: Listener): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  /** Called with alerts that were not seen before (after de-duplication). */
  onNewAlerts(fn: AlertListener): () => void {
    this.alertListeners.add(fn);
    return () => this.alertListeners.delete(fn);
  }

  private set(next: LiveState, immediate = true): void {
    this.state = next;
    if (immediate) {
      if (this.emitTimer) {
        clearTimeout(this.emitTimer);
        this.emitTimer = null;
      }
      this.emit();
    } else if (!this.emitTimer) {
      this.emitTimer = setTimeout(() => {
        this.emitTimer = null;
        this.emit();
      }, this.deps.emitThrottleMs);
    }
  }

  private emit(): void {
    for (const l of this.listeners) l();
  }

  // ------------------------------------------------------------ lifecycle
  start(): void {
    if (this.started) return;
    this.started = true;
    this.connect();
    void this.refreshSystem();
    void this.loadAlerts();
    this.systemTimer = setInterval(() => void this.refreshSystem(), this.deps.pollSystemMs);
    this.watchdogTimer = setInterval(() => this.checkWatchdog(), Math.max(1_000, this.deps.watchdogMs / 3));
  }

  stop(): void {
    this.started = false;
    for (const t of [this.reconnectTimer, this.emitTimer]) if (t) clearTimeout(t);
    for (const t of [this.pollTimer, this.systemTimer, this.watchdogTimer]) if (t) clearInterval(t);
    this.reconnectTimer = this.emitTimer = null;
    this.pollTimer = this.systemTimer = this.watchdogTimer = null;
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onclose = s.onerror = s.onmessage = s.onopen = null;
      s.close(1000, "client stopped");
    }
    this.set({ ...this.state, wsStatus: "closed", transport: "none", nextRetryAt: null });
  }

  /** Force an immediate reconnect attempt (e.g. user clicked the status indicator). */
  reconnectNow(): void {
    if (!this.started) return;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
    this.dropSocket();
    this.connect();
  }

  // ------------------------------------------------------------ websocket
  private connect(): void {
    if (!this.started) return;
    this.set({
      ...this.state,
      wsStatus: this.state.reconnectAttempt > 0 ? "reconnecting" : "connecting",
      nextRetryAt: null,
    });
    let sock: SocketLike;
    try {
      sock = this.deps.createSocket(this.deps.url);
    } catch (err) {
      this.handleClose(err instanceof Error ? err.message : "WebSocket unavailable");
      return;
    }
    this.socket = sock;
    sock.onopen = () => {
      if (this.socket !== sock) return;
      const wasDown = this.state.reconnectAttempt > 0;
      this.stopPolling();
      // alerts broadcast while the socket was down are only available over REST
      if (wasDown) void this.loadAlerts();
      this.set({
        ...this.state,
        wsStatus: "open",
        transport: "websocket",
        reconnectAttempt: 0,
        nextRetryAt: null,
        error: null,
        pollFailed: false,
        lastMessageAt: this.deps.now(),
      });
    };
    sock.onmessage = (ev: MessageEvent) => {
      if (this.socket !== sock) return;
      const msg = parseWsMessage(ev.data);
      if (!msg) return;
      const now = this.deps.now();
      if (msg.type === "alert") {
        const { added } = mergeAlerts(this.state.alerts, [msg.alert]);
        this.set(applyMessage(this.state, msg, now), true);
        if (added.length) for (const l of this.alertListeners) l(added);
        return;
      }
      // table updates arrive at up to 4/s per table: coalesce renders
      this.set(applyMessage(this.state, msg, now), msg.type === "snapshot");
    };
    sock.onerror = () => {
      /* onclose follows and handles reconnection */
    };
    sock.onclose = (ev: CloseEvent) => {
      if (this.socket !== sock) return;
      this.socket = null;
      this.handleClose(ev.reason || `socket closed (${ev.code})`);
    };
  }

  private dropSocket(): void {
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onclose = s.onerror = s.onmessage = s.onopen = null;
      try {
        s.close(4000, "reconnect");
      } catch {
        /* already closed */
      }
    }
  }

  private handleClose(reason: string): void {
    if (!this.started) return;
    const attempt = this.state.reconnectAttempt;
    const delay = backoffDelay(attempt, this.deps.random);
    this.set({
      ...this.state,
      wsStatus: "reconnecting",
      reconnectAttempt: attempt + 1,
      nextRetryAt: this.deps.now() + delay,
      error: this.state.error ?? reason,
    });
    this.startPolling();
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  private checkWatchdog(): void {
    if (this.state.wsStatus !== "open" || !this.socket) return;
    const last = this.state.lastMessageAt ?? 0;
    if (this.deps.now() - last > this.deps.watchdogMs) {
      this.dropSocket();
      this.handleClose("no data received; reconnecting");
    }
  }

  // ------------------------------------------------------------ polling fallback
  private startPolling(): void {
    if (this.pollTimer) return;
    void this.pollTables();
    this.pollTimer = setInterval(() => {
      void this.pollTables();
      void this.loadAlerts();
    }, this.deps.pollTablesMs);
  }

  private stopPolling(): void {
    if (this.pollTimer) clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  /** Fetch /api/tables once and replace the table set (snapshot semantics). */
  async pollTables(): Promise<void> {
    try {
      const rows = await this.deps.fetchTables();
      if (this.state.wsStatus === "open") return; // socket recovered meanwhile; it is authoritative
      const next = applyMessage(this.state, { type: "snapshot", tables: rows }, this.deps.now());
      this.set({ ...next, transport: "polling", error: null, pollFailed: false });
    } catch (err) {
      if (this.state.wsStatus === "open") return;
      this.set({ ...this.state, error: err instanceof Error ? err.message : String(err), pollFailed: true });
    }
  }

  async refreshSystem(): Promise<void> {
    const fetchSettings = this.deps.fetchSettings;
    const [sys, health, settings] = await Promise.allSettled([
      this.deps.fetchSystem(),
      this.deps.fetchHealth(),
      fetchSettings ? fetchSettings() : Promise.reject(new Error("no settings source")),
    ]);
    let next = this.state;
    if (settings.status === "fulfilled") {
      const v = settings.value?.stale_after_s;
      if (typeof v === "number" && Number.isFinite(v) && v > 0 && v !== next.staleAfterS) next = { ...next, staleAfterS: v };
    }
    const now = this.deps.now();
    // The WebSocket pushes `system` every 2 s; only use the REST value when it is older than that.
    if (sys.status === "fulfilled" && (next.systemAt === null || now - next.systemAt > 4_000)) {
      next = { ...next, system: sys.value, systemAt: now };
    }
    if (health.status === "fulfilled") next = { ...next, health: health.value };
    if (next !== this.state) this.set(next);
  }

  async loadAlerts(): Promise<void> {
    try {
      const list = await this.deps.fetchAlerts();
      const { alerts } = mergeAlerts(this.state.alerts, list);
      // history from REST is not "new": do not trigger desktop notifications for it
      if (alerts !== this.state.alerts) this.set({ ...this.state, alerts });
    } catch {
      /* alerts endpoint optional for the live view */
    }
  }
}
