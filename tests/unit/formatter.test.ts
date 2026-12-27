import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { formatFieldContext, normalizeSlot } from '../../extension/src/shared/context-formatter';

const ROOT = resolve(__dirname, '../..');

describe('context formatter (TS side of the cross-language spec)', () => {
  it('matches all 50 Python golden cases character-for-character', () => {
    const spec = JSON.parse(readFileSync(resolve(ROOT, 'schema/feature_format_spec.json'), 'utf-8'));
    expect(spec.cases.length).toBeGreaterThanOrEqual(50);
    for (const c of spec.cases) {
      expect(formatFieldContext(c.input), JSON.stringify(c.input)).toBe(c.expected);
    }
  });

  it('collapses whitespace and clamps slots to 180 code points', () => {
    expect(normalizeSlot('  a\n\n b\tc  ')).toBe('a b c');
    expect(normalizeSlot('x'.repeat(500))).toHaveLength(180);
    expect(normalizeSlot(['a', 'b'])).toBe('a,b');
    expect(normalizeSlot(undefined)).toBe('');
    expect(normalizeSlot(null)).toBe('');
  });
});
