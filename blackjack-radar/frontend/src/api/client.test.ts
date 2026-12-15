import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, exportUrl, extractErrorDetail, wsUrl } from "./client";

afterEach(() => vi.unstubAllGlobals());

describe("client helpers", () => {
  it("builds the WebSocket URL from the page origin", () => {
    expect(wsUrl({ protocol: "http:", host: "localhost:5173" })).toBe("ws://localhost:5173/ws");
    expect(wsUrl({ protocol: "https:", host: "radar.example" })).toBe("wss://radar.example/ws");
  });

  it("builds CSV export URLs", () => {
    expect(exportUrl("shoes")).toBe("/api/analytics/export.csv?kind=shoes");
  });

  it("extracts FastAPI error details", () => {
    expect(extractErrorDetail({ detail: "nope" }, "x")).toBe("nope");
    expect(extractErrorDetail({ detail: [{ loc: ["body", "rounds"], msg: "too small" }] }, "x")).toBe("body.rounds: too small");
    expect(extractErrorDetail("plain", "fallback")).toBe("fallback");
  });
});

describe("api requests", () => {
  it("GETs JSON", async () => {
    const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify([{ key: "simulated" }]), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const out = await api.providers();
    expect(out).toEqual([{ key: "simulated" }]);
    expect(fetchMock.mock.calls[0]![0]).toBe("/api/providers");
  });

  it("PUTs JSON bodies with a content type", async () => {
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => new Response(String(init?.body), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api.paperEnable(true);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/api/paper/enable");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ enabled: true }));
    expect((init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("sends an empty JSON body with a JSON content type on body-less actions (server CSRF guard)", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api.paperReset();
    await api.testAlert();
    for (const [, init] of fetchMock.mock.calls) {
      expect(init?.method).toBe("POST");
      expect(init?.body).toBe("{}");
      expect((init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
    }
  });

  it("encodes path parameters", async () => {
    const fetchMock = vi.fn(async (_url: string) => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api.table("a/b c");
    expect(fetchMock.mock.calls[0]![0]).toBe("/api/tables/a%2Fb%20c");
  });

  it("throws ApiError with the server detail on HTTP errors", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "unknown table" }), { status: 404 })));
    await expect(api.table("x")).rejects.toMatchObject({ name: "ApiError", status: 404, detail: "unknown table" });
  });

  it("wraps network failures", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }));
    const err = await api.health().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(0);
    expect((err as ApiError).detail).toBe("Failed to fetch");
  });
});
