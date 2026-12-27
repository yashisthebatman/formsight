import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { UnigramTokenizer, type TokenizerJson } from '../../extension/src/shared/unigram-tokenizer';

const ROOT = resolve(__dirname, '../..');
const MODELS = resolve(ROOT, 'extension/public/models');

const tinyJson: TokenizerJson = {
  model: {
    unk_id: 3,
    vocab: [
      ['<s>', 0], ['<pad>', 0], ['</s>', 0], ['<unk>', 0],
      ['▁', -2], ['▁full', -3], ['▁name', -3], ['full', -4], ['name', -4],
      ['▁pin', -3], ['▁code', -3],
    ],
  },
  added_tokens: [
    { id: 0, content: '<s>', special: true }, { id: 1, content: '<pad>', special: true },
    { id: 2, content: '</s>', special: true }, { id: 3, content: '<unk>', special: true },
  ],
};

describe('UnigramTokenizer (standalone)', () => {
  it('wraps with <s>..</s> and segments with Metaspace prefix', () => {
    const tok = new UnigramTokenizer(tinyJson);
    expect(tok.encodeToIds('full name')).toEqual([0, 5, 6, 2]);
    expect(tok.encodeToIds('PIN code'.toLowerCase())).toEqual([0, 9, 10, 2]);
    expect(tok.encodeToIds('')).toEqual([0, 2]);
  });
  it('unknown spans collapse to a single <unk>', () => {
    const tok = new UnigramTokenizer(tinyJson);
    const ids = tok.encodeToIds('full ₹₹');
    // ▁full + ▁(unk run)
    expect(ids).toContain(3);
    expect(ids.filter((i) => i === 3)).toHaveLength(1);
  });
});

const parityCasesPath = resolve(MODELS, 'vocab_parity_cases.json');
const tokenizerPath = resolve(MODELS, 'tokenizer.json');
const hasArtifacts = existsSync(parityCasesPath) && existsSync(tokenizerPath);

describe.skipIf(!hasArtifacts)('Python <-> JS Unigram parity (real pruned tokenizer)', () => {
  it('produces identical token IDs on all 50 parity strings', () => {
    const tok = new UnigramTokenizer(JSON.parse(readFileSync(tokenizerPath, 'utf-8')));
    const cases = JSON.parse(readFileSync(parityCasesPath, 'utf-8')) as Array<{ text: string; input_ids: number[] }>;
    expect(cases.length).toBe(50);
    for (const c of cases) {
      expect(tok.encodeToIds(c.text), JSON.stringify(c.text)).toEqual(c.input_ids);
    }
  });
  it('all ids are within the pruned vocab', () => {
    const tok = new UnigramTokenizer(JSON.parse(readFileSync(tokenizerPath, 'utf-8')));
    for (const s of ['Full Name', 'Pita ji ka Naam', 'emoji 😀 field']) {
      for (const id of tok.encodeToIds(s)) expect(id).toBeLessThan(tok.vocabSize);
    }
  });
});
