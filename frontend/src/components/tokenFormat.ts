// Display tokens as their literal text (no quoting/escaping) so whitespace
// reads naturally; newlines are the one thing swapped out, since a raw
// linebreak would break single-line layouts.
export function formatToken(token: string): string {
  return token.replace(/\r\n|\r|\n/g, "↵");
}
