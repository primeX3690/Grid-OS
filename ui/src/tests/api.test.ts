import { afterEach, describe, expect, it, vi } from "vitest";
import { V2Client, getJSON, HttpError, wsUrl } from "../api";

afterEach(() => vi.unstubAllGlobals());
const resp = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });

describe("api", () => {
  it("getJSON throws a typed error on HTTP failure", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => resp(500, {})));
    await expect(getJSON("/x")).rejects.toBeInstanceOf(HttpError);
  });
  it("login keeps the token in memory and sends it as a bearer token afterwards", async () => {
    const f = vi.fn(async (u: string, _init?: RequestInit) => (u.endsWith("/login") ? resp(200, { token: "tok", role: "operator" }) : resp(200, { ok: 1 })));
    vi.stubGlobal("fetch", f);
    const c = new V2Client();
    expect(await c.login("u", "p")).toBe("ok");
    expect(c.role).toBe("operator");
    await c.call("/api/v2/me");
    const init = f.mock.calls[1]?.[1] as RequestInit;
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer tok");
    c.logout();
    expect(c.token).toBeNull();
  });
  it("distinguishes lock-out (429) from a wrong password", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => resp(429, {})));
    expect(await new V2Client().login("u", "p")).toBe("locked");
    vi.stubGlobal("fetch", vi.fn(async () => resp(401, {})));
    expect(await new V2Client().login("u", "p")).toBe("failed");
  });
  it("derives the websocket scheme from the page scheme", () => {
    expect(wsUrl({ protocol: "https:", host: "a.b" })).toBe("wss://a.b/ws/v2/stream");
    expect(wsUrl({ protocol: "http:", host: "localhost:8080" })).toBe("ws://localhost:8080/ws/v2/stream");
  });
});
