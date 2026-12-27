/**
 * Cross-language context formatter — TypeScript mirror of
 * `format_field_context` in ml/generate_dataset.py.
 *
 * Contract: section=... | tag=... | type=... | label=... | placeholder=... |
 * aria=... | name=... | id=... | ac=... | opts=... | hint=...
 * Each slot: whitespace runs collapsed to one space, trimmed, clamped to
 * 180 code points. Golden cases: schema/feature_format_spec.json (asserted
 * in both Python and TS test suites).
 */
export const MAX_SLOT_CHARS = 180;
export const TEXT_SLOTS = [
  'section', 'tag', 'type', 'label', 'placeholder', 'aria',
  'name', 'id', 'ac', 'opts', 'hint',
] as const;
export type TextSlot = (typeof TEXT_SLOTS)[number];
export type FieldContextInput = Partial<Record<TextSlot, string | string[] | null | undefined>>;

export function normalizeSlot(value: FieldContextInput[TextSlot]): string {
  let text: string;
  if (value === null || value === undefined) text = '';
  else if (Array.isArray(value)) text = value.join(',');
  else text = String(value);
  text = text.replace(/\s+/g, ' ').trim();
  return Array.from(text).slice(0, MAX_SLOT_CHARS).join('');
}

export function formatFieldContext(field: FieldContextInput): string {
  return TEXT_SLOTS.map((slot) => `${slot}=${normalizeSlot(field[slot] ?? '')}`).join(' | ');
}

export function parseFieldContext(ctx: string): Record<TextSlot, string> {
  const out = Object.fromEntries(TEXT_SLOTS.map((s) => [s, ''])) as Record<TextSlot, string>;
  for (const chunk of ctx.split(' | ')) {
    const eq = chunk.indexOf('=');
    if (eq > 0) {
      const k = chunk.slice(0, eq) as TextSlot;
      if (k in out) out[k] = chunk.slice(eq + 1);
    }
  }
  return out;
}
