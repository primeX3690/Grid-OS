export class HttpError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new HttpError(r.status, `${url}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

export interface ApiResult<T> { ok: boolean; status: number; body: T | null }

/** Bearer-token client for /api/v2 (login, scenario template/validate). The token lives in memory only. */
export class V2Client {
  token: string | null = null;
  role: string | null = null;

  async call<T>(path: string, init: RequestInit = {}): Promise<ApiResult<T>> {
    const headers: Record<string, string> = { "Content-Type": "application/json", ...((init.headers as Record<string, string>) ?? {}) };
    if (this.token) headers.Authorization = `Bearer ${this.token}`;
    const r = await fetch(path, { ...init, headers });
    let body: T | null = null;
    try { body = (await r.json()) as T; } catch { /* empty body */ }
    return { ok: r.ok, status: r.status, body };
  }

  async login(username: string, password: string): Promise<"ok" | "locked" | "failed"> {
    const r = await this.call<{ token: string; role: string }>("/api/v2/login", { method: "POST", body: JSON.stringify({ username, password }) });
    if (!r.ok || !r.body) return r.status === 429 ? "locked" : "failed";
    this.token = r.body.token; this.role = r.body.role;
    return "ok";
  }
  logout(): void { this.token = null; this.role = null; }
}

export const wsUrl = (loc: Pick<Location, "protocol" | "host"> = location): string => `${loc.protocol === "https:" ? "wss:" : "ws:"}//${loc.host}/ws/v2/stream`;
