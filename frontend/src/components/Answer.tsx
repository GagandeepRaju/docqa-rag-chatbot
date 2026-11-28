import { Fragment } from "react";
import type { Message, Segment } from "../types";

/**
 * Sources in the order the answer first cites them. Citation numbers come
 * from this order, so an answer always reads 1, 2, 3 from top to bottom.
 */
export function citationOrder(segments: Segment[]): number[] {
  const order: number[] = [];
  for (const segment of segments) {
    for (const citation of segment.citations) {
      if (!order.includes(citation.source)) order.push(citation.source);
    }
  }
  return order;
}

interface Props {
  message: Message;
  selectedSource: number | null;
  onSelectSource: (source: number) => void;
}

export function Answer({ message, selectedSource, onSelectSource }: Props) {
  const order = citationOrder(message.segments);
  const waiting = message.status === "streaming" && message.segments.length === 0;

  return (
    <div className="answer">
      {waiting && <p className="answer-status">Reading your documents…</p>}
      {message.segments.length > 0 && (
        <p className="answer-text">
          {message.segments.map((segment) => {
            const sources = [...new Set(segment.citations.map((c) => c.source))];
            // Citation markers sit right after the words, before any line
            // break that ends the paragraph.
            const body = segment.text.trimEnd();
            const trailing = segment.text.slice(body.length);
            return (
              <Fragment key={segment.block}>
                <span>{body}</span>
                {sources.map((source) => {
                  const number = order.indexOf(source) + 1;
                  return (
                    <button
                      key={source}
                      type="button"
                      className="cite"
                      aria-pressed={selectedSource === source}
                      aria-label={`Show source ${number}`}
                      onClick={() => onSelectSource(source)}
                    >
                      {number}
                    </button>
                  );
                })}
                {trailing}
              </Fragment>
            );
          })}
          {message.status === "streaming" && <span className="caret" aria-hidden="true" />}
        </p>
      )}
      {message.status === "error" && (
        <p className="answer-error" role="alert">
          {message.error}
        </p>
      )}
      {message.status === "done" && order.length === 0 && message.segments.length > 0 && (
        <p className="answer-note">This answer cites no passages.</p>
      )}
    </div>
  );
}
