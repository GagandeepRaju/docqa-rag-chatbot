import { useRef } from "react";
import type { DocumentInfo } from "../types";

interface Props {
  documents: DocumentInfo[];
  busy: boolean;
  maxDocs: number;
  onAdd: (files: File[]) => void;
  onRemove: (document: DocumentInfo) => void;
}

/** The document shelf in the header: what is loaded, plus adding and removing. */
export function Documents({ documents, busy, maxDocs, onAdd, onRemove }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const full = documents.length >= maxDocs;

  return (
    <div className="shelf">
      <ul className="shelf-list" aria-label="Your documents">
        {documents.map((document) => (
          <li key={document.id} className="shelf-item">
            <span className="shelf-name" title={document.filename}>
              {document.filename}
            </span>
            <span className="shelf-meta">
              {document.pages} {document.pages === 1 ? "page" : "pages"}
            </span>
            <button
              type="button"
              className="shelf-remove"
              aria-label={`Remove ${document.filename}`}
              onClick={() => onRemove(document)}
            >
              <svg viewBox="0 0 12 12" width="10" height="10" aria-hidden="true">
                <path d="M2 2l8 8M10 2l-8 8" stroke="currentColor" strokeWidth="1.6" />
              </svg>
            </button>
          </li>
        ))}
      </ul>
      <input
        ref={input}
        type="file"
        accept="application/pdf,.pdf"
        multiple
        hidden
        onChange={(event) => {
          onAdd([...(event.target.files ?? [])]);
          event.target.value = "";
        }}
      />
      <button
        type="button"
        className="button button-quiet"
        disabled={busy || full}
        title={full ? `You can keep up to ${maxDocs} documents.` : undefined}
        onClick={() => input.current?.click()}
      >
        {busy ? "Adding…" : "Add PDF"}
      </button>
    </div>
  );
}
