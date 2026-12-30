import { useEffect, useState } from "react";
import { getVocab, type VocabEntry } from "../api";
import { formatToken } from "./tokenFormat";

type TokenBrowserProps = {
  selectedTokenId: number | null;
  onSelect: (entry: VocabEntry) => void;
};

// Full GPT-2 vocab is ~50k entries — cheap to hold client-side and filter
// locally rather than adding a server-side search endpoint (see api.ts's
// getVocab caching).
const MAX_RESULTS = 50;

export function TokenBrowser({ selectedTokenId, onSelect }: TokenBrowserProps) {
  const [vocab, setVocab] = useState<VocabEntry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  useEffect(() => {
    let cancelled = false;
    getVocab()
      .then((entries) => {
        if (!cancelled) setVocab(entries);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const trimmed = query.trim().toLowerCase();
  const matches =
    vocab && trimmed
      ? vocab.filter((e) => e.token.toLowerCase().includes(trimmed)).slice(0, MAX_RESULTS)
      : [];

  return (
    <div className="token-browser">
      <input
        type="text"
        className="token-browser__search"
        placeholder={vocab ? `Search ${vocab.length.toLocaleString()} tokens…` : "Loading vocabulary…"}
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        disabled={!vocab}
      />
      {error && <p className="token-browser__status token-browser__status--error">{error}</p>}
      {trimmed && (
        <ul className="token-browser__results">
          {matches.length === 0 && <li className="token-browser__empty">No matches</li>}
          {matches.map((entry) => (
            <li key={entry.token_id}>
              <button
                type="button"
                className={`token-browser__result${entry.token_id === selectedTokenId ? " token-browser__result--selected" : ""}`}
                onClick={() => onSelect(entry)}
              >
                {formatToken(entry.token)}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
