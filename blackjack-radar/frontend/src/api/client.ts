/**
 * Typed REST client for the Blackjack Radar backend (`/api`, see ARCHITECTURE.md).
 *
 * All requests are same-origin: in development Vite proxies `/api` to the
 * FastAPI server, in production FastAPI serves the built bundle itself.
 */
import type {
  Alert,
  AlertConfig,
  AlertTestResult,
  AnalyticsSummary,
  AppSettings,
  BettingConfig,
  EvModelStatus,
  ExportKind,
  Health,
  PaperBet,
  PaperSummary,
  ProviderInfo,
  SimConfig,
  SimRun,
  SimRunAccepted,
  SimRunListItem,
  SystemStats,
  TableDetail,
  TableRow,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly path: string;
  readonly detail: string;

  constructor(path: string, status: number, detail: string) {
    super(`${status} ${path}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.path = path;
    this.detail = detail;
  }
}

const DEFAULT_TIMEOUT_MS = 10_000;

/** Extract a human-readable message from a FastAPI error body. */
export function extractErrorDetail(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => {
          if (d && typeof d === "object" && "msg" in d) {
            const loc = "loc" in d && Array.isArray(d.loc) ? `${d.loc.join(".")}: ` : "";
            return `${loc}${String(d.msg)}`;
          }
          return JSON.stringify(d);
        })
        .join("; ");
    }
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const outer = init.signal;
  if (outer) {
    if (outer.aborted) controller.abort();
    else outer.addEventListener("abort", () => controller.abort(), { once: true });
  }
  try {
    const res = await fetch(path, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...(init.body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...init.headers,
      },
    });
    const text = await res.text();
    let body: unknown = null;
    if (text) {
      try {
        body = JSON.parse(text);
      } catch {
        body = text;
      }
    }
    if (!res.ok) {
      throw new ApiError(path, res.status, extractErrorDetail(body, res.statusText || "request failed"));
    }
    return body as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(path, 0, outer?.aborted ? "aborted" : `timed out after ${timeoutMs} ms`);
    }
    throw new ApiError(path, 0, err instanceof Error ? err.message : String(err));
  } finally {
    clearTimeout(timer);
  }
}

const get = <T>(path: string, signal?: AbortSignal) => request<T>(path, signal ? { signal } : {});
const send = <T>(method: "POST" | "PUT", path: string, body?: unknown) =>
  request<T>(path, { method, body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  health: (signal?: AbortSignal) => get<Health>("/api/health", signal),
  system: (signal?: AbortSignal) => get<SystemStats>("/api/system", signal),
  providers: (signal?: AbortSignal) => get<ProviderInfo[]>("/api/providers", signal),

  tables: (signal?: AbortSignal) => get<TableRow[]>("/api/tables", signal),
  table: (id: string, signal?: AbortSignal) => get<TableDetail>(`/api/tables/${encodeURIComponent(id)}`, signal),

  settings: (signal?: AbortSignal) => get<AppSettings>("/api/settings", signal),
  saveSettings: (s: AppSettings) => send<AppSettings>("PUT", "/api/settings", s),

  bettingConfig: (signal?: AbortSignal) => get<BettingConfig>("/api/betting/config", signal),
  saveBettingConfig: (c: BettingConfig) => send<BettingConfig>("PUT", "/api/betting/config", c),

  alerts: (limit = 200, signal?: AbortSignal) => get<Alert[]>(`/api/alerts?limit=${limit}`, signal),
  alertConfig: (signal?: AbortSignal) => get<AlertConfig>("/api/alerts/config", signal),
  saveAlertConfig: (c: AlertConfig) => send<AlertConfig>("PUT", "/api/alerts/config", c),
  testAlert: () => send<AlertTestResult>("POST", "/api/alerts/test"),

  runSimulation: (cfg: Partial<SimConfig>) => send<SimRunAccepted>("POST", "/api/sim/run", cfg),
  comparePenetration: (cfg: Partial<SimConfig>, penetrations: number[]) =>
    send<SimRunAccepted>("POST", "/api/sim/compare-penetration", { config: cfg, penetrations }),
  simRuns: (signal?: AbortSignal) => get<SimRunListItem[]>("/api/sim/runs", signal),
  simRun: (id: string, signal?: AbortSignal) => get<SimRun>(`/api/sim/runs/${encodeURIComponent(id)}`, signal),

  paperSummary: (signal?: AbortSignal) => get<PaperSummary>("/api/paper/summary", signal),
  paperBets: (limit = 500, signal?: AbortSignal) => get<PaperBet[]>(`/api/paper/bets?limit=${limit}`, signal),
  paperEnable: (enabled: boolean) => send<PaperSummary>("POST", "/api/paper/enable", { enabled }),
  paperReset: () => send<PaperSummary>("POST", "/api/paper/reset"),

  analytics: (signal?: AbortSignal) => get<AnalyticsSummary>("/api/analytics/summary", signal),
  evModels: (signal?: AbortSignal) => get<EvModelStatus[]>("/api/ev/models", signal),
};

/** URL of a CSV export (downloaded by the browser via a plain link). */
export function exportUrl(kind: ExportKind): string {
  return `/api/analytics/export.csv?kind=${encodeURIComponent(kind)}`;
}

/** Absolute WebSocket URL for `/ws` on the current origin. */
export function wsUrl(loc: Pick<Location, "protocol" | "host"> = window.location): string {
  const proto = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${loc.host}/ws`;
}
