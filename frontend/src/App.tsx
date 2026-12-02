import { useEffect, useRef, useState } from "react";
import type { DragEvent, FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
  addSampleDocument,
  deleteDocument,
  getHealth,
  listDocuments,
  streamChat,
  uploadDocument,
} from "./api";
import type { HistoryTurn } from "./api";
import { Answer } from "./components/Answer";
import { Documents } from "./components/Documents";
import { SourcePanel } from "./components/SourcePanel";
import type { Citation, DocumentInfo, Health, Message, Segment } from "./types";

const SAMPLE_FILENAME = "sample-handbook.pdf";
const SAMPLE_QUESTIONS = [
  "How much parental leave do new parents get?",
  "Can I work from another country?",
  "What should I do if my laptop is stolen?",
];
const GENERAL_QUESTIONS = [
  "What is this document about?",
  "What are the key points?",
  "Which dates or deadlines are mentioned?",
];

const uid = () => crypto.randomUUID();
const errorText = (error: unknown) =>
  error instanceof ApiError ? error.message : "Something went wrong. Try again.";

function appendText(segments: Segment[], block: number, text: string): Segment[] {
  if (segments.some((s) => s.block === block)) {
    return segments.map((s) => (s.block === block ? { ...s, text: s.text + text } : s));
  }
  return [...segments, { block, text, citations: [] }];
}

function addCitation(segments: Segment[], block: number, citation: Citation): Segment[] {
  if (segments.some((s) => s.block === block)) {
    return segments.map((s) =>
      s.block === block ? { ...s, citations: [...s.citations, citation] } : s,
    );
  }
  return [...segments, { block, text: "", citations: [citation] }];
}

/** Completed question and answer pairs, as plain text for the next request. */
function toHistory(messages: Message[]): HistoryTurn[] {
  const history: HistoryTurn[] = [];
  for (let i = 0; i + 1 < messages.length; i++) {
    const question = messages[i];
    const answer = messages[i + 1];
    if (question.role !== "user" || answer.role !== "assistant") continue;
    const content = answer.segments.map((s) => s.text).join("");
    if (answer.status !== "done" || !content) continue;
    history.push({ role: "user", content: question.text }, { role: "assistant", content });
  }
  return history;
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [adding, setAdding] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [focus, setFocus] = useState<{ messageId: string; source: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const streaming = messages.some((m) => m.status === "streaming");
  const maxDocs = health?.limits.max_docs ?? 5;

  useEffect(() => {
    Promise.all([getHealth(), listDocuments()])
      .then(([healthInfo, docs]) => {
        setHealth(healthInfo);
        setDocuments(docs);
      })
      .catch((error) => setNotice(errorText(error)))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    threadEnd.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  async function addFiles(files: File[]) {
    if (files.length === 0 || adding) return;
    setAdding(true);
    setNotice(null);
    for (const file of files) {
      try {
        const created = await uploadDocument(file);
        setDocuments((current) => [...current, created]);
      } catch (error) {
        setNotice(`${file.name} was not added. ${errorText(error)}`);
        break;
      }
    }
    setAdding(false);
  }

  async function addSample() {
    if (adding) return;
    setAdding(true);
    setNotice(null);
    try {
      const sample = await addSampleDocument();
      setDocuments((current) =>
        current.some((d) => d.id === sample.id) ? current : [...current, sample],
      );
    } catch (error) {
      setNotice(errorText(error));
    }
    setAdding(false);
  }

  async function removeDocument(document: DocumentInfo) {
    try {
      await deleteDocument(document.id);
      setDocuments((current) => current.filter((d) => d.id !== document.id));
    } catch (error) {
      setNotice(`${document.filename} was not removed. ${errorText(error)}`);
    }
  }

  async function ask(text: string) {
    const question = text.trim();
    if (!question || streaming) return;
    const answerId = uid();
    const history = toHistory(messages);
    setMessages((current) => [
      ...current,
      { id: uid(), role: "user", text: question, segments: [], sources: [], status: "done" },
      { id: answerId, role: "assistant", text: "", segments: [], sources: [], status: "streaming" },
    ]);
    setDraft("");

    const update = (change: (message: Message) => Message) =>
      setMessages((current) => current.map((m) => (m.id === answerId ? change(m) : m)));
    const abort = new AbortController();
    controller.current = abort;
    // On wide screens the source panel sits beside the answer, so open the
    // first cited passage as soon as it arrives.
    let openFirstSource = window.matchMedia("(min-width: 900px)").matches;

    try {
      for await (const event of streamChat(question, history, abort.signal)) {
        switch (event.type) {
          case "sources":
            update((m) => ({ ...m, sources: event.sources }));
            break;
          case "text":
            update((m) => ({ ...m, segments: appendText(m.segments, event.block, event.text) }));
            break;
          case "citation":
            update((m) => ({ ...m, segments: addCitation(m.segments, event.block, event) }));
            if (openFirstSource) {
              openFirstSource = false;
              setFocus({ messageId: answerId, source: event.source });
            }
            break;
          case "error":
            update((m) => ({ ...m, status: "error", error: event.message }));
            break;
          case "done":
            update((m) => ({ ...m, status: "done" }));
            break;
        }
      }
      // The stream closed without a final event: the connection dropped.
      update((m) =>
        m.status === "streaming"
          ? { ...m, status: "error", error: "The answer was cut off. Ask again." }
          : m,
      );
    } catch (error) {
      if (abort.signal.aborted) {
        update((m) => ({ ...m, status: "done" }));
      } else {
        update((m) => ({ ...m, status: "error", error: errorText(error) }));
      }
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void ask(draft);
  }

  function onComposerKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void ask(draft);
    }
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    void addFiles([...event.dataTransfer.files]);
  }

  const focusedMessage = focus ? (messages.find((m) => m.id === focus.messageId) ?? null) : null;
  const hasSample = documents.some((d) => d.filename === SAMPLE_FILENAME);
  const suggestions = hasSample ? SAMPLE_QUESTIONS : GENERAL_QUESTIONS;
  const chatOff = health !== null && !health.llm_configured;

  return (
    <div className="app">
      <header className="top">
        <p className="brand">
          <span className="brand-mark" aria-hidden="true" />
          DocQA
        </p>
        <a className="home-link" href="../">
          Gagandeep Raju's portfolio
        </a>
        {documents.length > 0 && (
          <Documents
            documents={documents}
            busy={adding}
            maxDocs={maxDocs}
            onAdd={addFiles}
            onRemove={removeDocument}
          />
        )}
      </header>

      {notice && (
        <div className="notice" role="alert">
          <span>{notice}</span>
          <button type="button" className="notice-dismiss" onClick={() => setNotice(null)}>
            Dismiss
          </button>
        </div>
      )}
      {chatOff && (
        <div className="notice">
          <span>
            Questions are turned off because the server has no Anthropic API key. Set
            ANTHROPIC_API_KEY and restart it.
          </span>
        </div>
      )}

      <main className="desk">
        <section className="chat" aria-label="Questions and answers">
          <div className="thread">
            {loading ? null : documents.length === 0 ? (
              <div
                className="welcome"
                data-dragging={dragging}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
              >
                <h1>Ask your PDFs a question and check the answer against the page.</h1>
                <p className="welcome-lead">
                  Add a document, ask in plain language, and every answer links to the exact
                  sentences it was drawn from.
                </p>
                <div className="welcome-actions">
                  <input
                    ref={fileInput}
                    type="file"
                    accept="application/pdf,.pdf"
                    multiple
                    hidden
                    onChange={(event) => {
                      void addFiles([...(event.target.files ?? [])]);
                      event.target.value = "";
                    }}
                  />
                  <button
                    type="button"
                    className="button"
                    disabled={adding}
                    onClick={() => fileInput.current?.click()}
                  >
                    {adding ? "Adding…" : "Add PDF"}
                  </button>
                  <button
                    type="button"
                    className="button button-quiet"
                    disabled={adding}
                    onClick={addSample}
                  >
                    Use the sample handbook
                  </button>
                </div>
                <p className="welcome-limits">
                  Drop files anywhere here. PDFs with selectable text, up to{" "}
                  {health?.limits.max_upload_mb ?? 10} MB and {health?.limits.max_pages ?? 150}{" "}
                  pages each.
                  {health && health.limits.retention_hours > 0 && (
                    <> Uploads are deleted after {health.limits.retention_hours} hours.</>
                  )}
                </p>

                <figure className="specimen">
                  <figcaption>What an answer looks like</figcaption>
                  <p className="question">How much parental leave do new parents get?</p>
                  <p className="answer-text">
                    New parents get 16 weeks of fully paid leave, which can be split into two
                    blocks.<span className="cite cite-static">1</span>
                  </p>
                  <p className="passage-text">
                    <mark>
                      Larkspur Robotics offers 16 weeks of fully paid parental leave to all new
                      parents, including adoptive parents.
                    </mark>{" "}
                    <mark>
                      The leave can be taken in up to two blocks within the first 12 months.
                    </mark>
                  </p>
                </figure>
              </div>
            ) : messages.length === 0 ? (
              <div className="starter">
                <h1>
                  {documents.length === 1
                    ? "Your document is ready."
                    : `Your ${documents.length} documents are ready.`}
                </h1>
                <p className="welcome-lead">Ask anything, or start with one of these.</p>
                <ul className="suggestions">
                  {suggestions.map((suggestion) => (
                    <li key={suggestion}>
                      <button type="button" disabled={chatOff} onClick={() => void ask(suggestion)}>
                        {suggestion}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <ol className="exchanges" aria-live="polite" aria-busy={streaming}>
                {messages.map((message) =>
                  message.role === "user" ? (
                    <li key={message.id} className="question">
                      {message.text}
                    </li>
                  ) : (
                    <li key={message.id}>
                      <Answer
                        message={message}
                        selectedSource={focus?.messageId === message.id ? focus.source : null}
                        onSelectSource={(source) => setFocus({ messageId: message.id, source })}
                      />
                    </li>
                  ),
                )}
              </ol>
            )}
            <div ref={threadEnd} />
          </div>

          {documents.length > 0 && (
            <form className="composer" onSubmit={submit}>
              <label className="visually-hidden" htmlFor="question">
                Your question
              </label>
              <textarea
                id="question"
                rows={1}
                value={draft}
                maxLength={2000}
                placeholder="Ask about your documents"
                disabled={chatOff}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={onComposerKey}
              />
              {streaming ? (
                <button
                  type="button"
                  className="button button-quiet"
                  onClick={() => controller.current?.abort()}
                >
                  Stop
                </button>
              ) : (
                <button type="submit" className="button" disabled={chatOff || !draft.trim()}>
                  Ask
                </button>
              )}
            </form>
          )}
        </section>

        <SourcePanel
          message={focusedMessage}
          selectedSource={focusedMessage ? (focus?.source ?? null) : null}
          onSelectSource={(source) =>
            focusedMessage && setFocus({ messageId: focusedMessage.id, source })
          }
          onClose={() => setFocus(null)}
        />
      </main>
    </div>
  );
}
