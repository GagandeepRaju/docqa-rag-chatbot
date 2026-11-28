import type { ChatEvent, DocumentInfo, Health } from "./types";

// API paths are resolved against the page's own address, so the app works at
// "/" and under a path prefix such as "/docqa/" alike. Set VITE_API_URL only
// when the API is hosted on a different origin.
const BASE: string = import.meta.env.VITE_API_URL ?? document.baseURI;

function url(path: string): string {
  return new URL(path, BASE).toString();
}

/**
 * A random id that scopes uploads to this browser. It is remembered in
 * localStorage when available so documents survive a page refresh.
 */
function loadSessionId(): string {
  const key = "docqa-session";
  try {
    const saved = localStorage.getItem(key);
    if (saved) return saved;
    const created = crypto.randomUUID();
    localStorage.setItem(key, created);
    return created;
  } catch {
    return crypto.randomUUID();
  }
}

const SESSION_ID = loadSessionId();

export class ApiError extends Error {}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(url(path), {
      ...init,
      headers: { "X-Session-Id": SESSION_ID, ...init.headers },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Can't reach the server. Check your connection and try again.");
  }
  if (!response.ok) {
    let detail = `The server returned an error (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Not JSON; keep the generic message.
    }
    throw new ApiError(detail);
  }
  return response;
}

export async function getHealth(): Promise<Health> {
  return (await request("api/health")).json();
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  return (await request("api/documents")).json();
}

export async function uploadDocument(file: File): Promise<DocumentInfo> {
  const body = new FormData();
  body.append("file", file);
  return (await request("api/documents", { method: "POST", body })).json();
}

export async function addSampleDocument(): Promise<DocumentInfo> {
  return (await request("api/documents/sample", { method: "POST" })).json();
}

export async function deleteDocument(id: string): Promise<void> {
  await request(`api/documents/${id}`, { method: "DELETE" });
}

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

/** Ask a question and yield the server-sent events of the streamed answer. */
export async function* streamChat(
  question: string,
  history: HistoryTurn[],
  signal: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const response = await request("api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
    signal,
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    // Events are separated by a blank line; keep any partial event buffered.
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const event of events) {
      const data = event.split("\n").find((line) => line.startsWith("data: "));
      if (data) yield JSON.parse(data.slice(6)) as ChatEvent;
    }
  }
}
