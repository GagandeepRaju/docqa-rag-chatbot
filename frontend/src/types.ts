export interface DocumentInfo {
  id: string;
  filename: string;
  pages: number;
  chunks: number;
  uploaded_at: string;
}

export interface Health {
  status: string;
  llm_configured: boolean;
  model: string;
  embeddings: string;
  limits: {
    max_upload_mb: number;
    max_pages: number;
    max_docs: number;
    retention_hours: number;
  };
}

/** A passage retrieved for a question. `sentences` is what Claude can cite. */
export interface Source {
  index: number;
  doc_id: string;
  filename: string;
  page: number;
  sentences: string[];
  /** Positions in `sentences` that are section headings. */
  headings: number[];
  score: number;
}

/** A sentence range within a source; `end` is exclusive. */
export interface Citation {
  source: number;
  start: number;
  end: number;
}

/** One block of answer text plus the citations that support it. */
export interface Segment {
  block: number;
  text: string;
  citations: Citation[];
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  /** The question, for user messages. */
  text: string;
  /** The answer, for assistant messages. */
  segments: Segment[];
  sources: Source[];
  status: "streaming" | "done" | "error";
  error?: string;
}

export type ChatEvent =
  | { type: "sources"; sources: Source[] }
  | { type: "text"; block: number; text: string }
  | { type: "citation"; block: number; source: number; start: number; end: number }
  | { type: "done"; stop_reason: string }
  | { type: "error"; message: string };
