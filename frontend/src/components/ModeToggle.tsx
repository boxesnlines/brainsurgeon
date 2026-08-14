import type { Mode } from "../types";

type ModeToggleProps = {
  mode: Mode;
  onChange: (mode: Mode) => void;
  disabled?: boolean;
};

export function ModeToggle({ mode, onChange, disabled }: ModeToggleProps) {
  return (
    <div className="mode-toggle" role="group" aria-label="Application mode">
      <button
        type="button"
        className={`mode-toggle__option${mode === "xray" ? " mode-toggle__option--active" : ""}`}
        aria-pressed={mode === "xray"}
        disabled={disabled}
        onClick={() => onChange("xray")}
      >
        X-Ray
      </button>
      <button
        type="button"
        className={`mode-toggle__option${mode === "surgery" ? " mode-toggle__option--active" : ""}`}
        aria-pressed={mode === "surgery"}
        disabled={disabled}
        onClick={() => onChange("surgery")}
      >
        Surgery
      </button>
    </div>
  );
}
