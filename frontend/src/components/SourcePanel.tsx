import { Fragment, useEffect, useRef } from "react";
import type { Message } from "../types";
import { citationOrder } from "./Answer";

interface Props {
  message: Message | null;
  selectedSource: number | null;
  onSelectSource: (source: number) => void;
  onClose: () => void;
}

export function SourcePanel({ message, selectedSource, onSelectSource, onClose }: Props) {
  const passage = useRef<HTMLElement>(null);
  const order = message ? citationOrder(message.segments) : [];
  const source =
    message && selectedSource !== null ? message.sources[selectedSource] : undefined;

  // Every sentence of this source that the answer cites, across all citations.
  const cited = new Set<number>();
  if (message && source) {
    for (const segment of message.segments) {
      for (const citation of segment.citations) {
        if (citation.source !== source.index) continue;
        for (let i = citation.start; i < citation.end; i++) cited.add(i);
      }
    }
  }

  // Bring the first highlighted sentence into view when the passage changes.
  const messageId = message?.id;
  useEffect(() => {
    passage.current?.querySelector("mark")?.scrollIntoView({ block: "center" });
  }, [messageId, selectedSource]);

  return (
    <aside className="sources" data-open={source ? "true" : "false"} aria-label="Source passage">
      <div className="sources-head">
        <h2>Source</h2>
        {order.length > 0 && (
          <div className="sources-tabs" role="group" aria-label="Cited sources">
            {order.map((index, position) => (
              <button
                key={index}
                type="button"
                className="cite"
                aria-pressed={selectedSource === index}
                aria-label={`Show source ${position + 1}`}
                onClick={() => onSelectSource(index)}
              >
                {position + 1}
              </button>
            ))}
          </div>
        )}
        <button type="button" className="sources-close" onClick={onClose}>
          Close
        </button>
      </div>

      {source ? (
        <article className="passage" ref={passage}>
          <header className="passage-head">
            <span className="passage-file">{source.filename}</span>
            <span className="passage-page">Page {source.page}</span>
          </header>
          <p className="passage-text">
            {source.sentences.map((sentence, i) => {
              const text = cited.has(i) ? <mark>{sentence}</mark> : sentence;
              return source.headings.includes(i) ? (
                <span key={i} className="passage-heading">
                  {text}
                </span>
              ) : (
                <Fragment key={i}>{text} </Fragment>
              );
            })}
          </p>
          <p className="passage-foot">
            Highlighted sentences are the ones this answer relies on.
          </p>
        </article>
      ) : (
        <p className="sources-empty">
          Select a number in an answer to read the passage it came from.
        </p>
      )}
    </aside>
  );
}
