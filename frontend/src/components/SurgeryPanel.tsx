import { useState } from "react";
import type { BoostResult, VocabEntry } from "../api";
import { TokenBrowser } from "./TokenBrowser";
import { formatToken } from "./tokenFormat";

function formatPercent(p: number): string {
  return p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(1)}%`;
}

type SurgeryPanelProps = {
  token: string;
  onBoost: (targetTokenId: number) => Promise<BoostResult>;
};

export function SurgeryPanel({ token, onBoost }: SurgeryPanelProps) {
  const [selected, setSelected] = useState<VocabEntry | null>(null);
  const [boosting, setBoosting] = useState(false);
  const [result, setResult] = useState<BoostResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  function handleSelect(entry: VocabEntry) {
    setSelected(entry);
    setResult(null);
    setError(null);
  }

  async function handleBoost() {
    if (!selected || boosting) return;
    setBoosting(true);
    setError(null);
    setResult(null);
    try {
      const res = await onBoost(selected.token_id);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBoosting(false);
    }
  }

  return (
    <div className="surgery-panel">
      <h3>Fine-tune this branch</h3>
      <p className="surgery-panel__hint">
        Pick a token below to become the model's next choice after{" "}
        <span className="surgery-panel__token">{formatToken(token)}</span>, then boost it.
      </p>

      <TokenBrowser selectedTokenId={selected?.token_id ?? null} onSelect={handleSelect} />

      {selected && (
        <div className="surgery-panel__target">
          Target: <span className="surgery-panel__token">{formatToken(selected.token)}</span>
        </div>
      )}

      <button
        type="button"
        className="surgery-panel__boost"
        disabled={!selected || boosting}
        onClick={handleBoost}
      >
        {boosting ? "Boosting…" : "Boost"}
      </button>

      {error && <p className="surgery-panel__status surgery-panel__status--error">{error}</p>}
      {result && selected && (
        <p className="surgery-panel__status">
          <span className="surgery-panel__token">{formatToken(selected.token)}</span> here:{" "}
          {formatPercent(result.prob_before)} → {formatPercent(result.prob_after)}
        </p>
      )}
    </div>
  );
}
