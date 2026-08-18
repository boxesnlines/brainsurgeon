import type { CSSProperties } from "react";
import type { LogitLensLayer } from "../api";
import { formatToken } from "./tokenFormat";

type LogitLensPanelProps = {
  token: string;
  layers: LogitLensLayer[] | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
};

export function LogitLensPanel({ token, layers, loading, error, onClose }: LogitLensPanelProps) {
  const lastLayer = layers ? layers[layers.length - 1].layer : null;

  return (
    <aside className="logit-lens-panel">
      <div className="logit-lens-panel__header">
        <div>
          <h2>Logit lens</h2>
          <p className="logit-lens-panel__subtitle">
            What the model would have predicted next, layer by layer, from{" "}
            <span className="logit-lens-panel__token">{formatToken(token)}</span>
          </p>
        </div>
        <button
          type="button"
          className="logit-lens-panel__close"
          onClick={onClose}
          aria-label="Close"
        >
          ×
        </button>
      </div>

      {loading && <p className="logit-lens-panel__status">Loading…</p>}
      {error && <p className="logit-lens-panel__status logit-lens-panel__status--error">{error}</p>}

      {layers && (
        <ol className="logit-lens-panel__layers">
          {layers.map((layer) => (
            <li key={layer.layer} className="logit-lens-layer">
              <div className="logit-lens-layer__label">
                layer {layer.layer}
                {layer.layer === lastLayer && (
                  <span className="logit-lens-layer__final"> (final)</span>
                )}
              </div>
              <div className="logit-lens-layer__candidates">
                {layer.candidates.map((c) => (
                  <div
                    key={c.token_id}
                    className="logit-lens-candidate"
                    style={{ "--prob-pct": `${Math.round(c.prob * 100)}%` } as CSSProperties}
                    title={`token_id: ${c.token_id}\nprob: ${c.prob.toFixed(4)}\nlogprob: ${c.logprob.toFixed(4)}`}
                  >
                    <span className="logit-lens-candidate__text">{formatToken(c.token)}</span>
                    <span className="logit-lens-candidate__prob">
                      {(c.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}
