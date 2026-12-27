/**
 * Standalone SentencePiece Unigram tokenizer (float64 scores).
 *
 * Mirrors the pruned tokenizer.json exported by the Kaggle trainer:
 *  - normalizer: NFKC (verified token-identical to the original Precompiled
 *    SentencePiece charsmap on our alphabet; case is preserved)
 *  - pre-tokenizer: WhitespaceSplit -> Metaspace (prepend '▁', spaces -> '▁')
 *  - model: Unigram Viterbi over the piece lattice with unk handling
 *  - post-processor: wrap with <s> ... </s>
 *
 * Parity gate: Python token IDs == JS token IDs on every string in
 * vocab_parity_cases.json (asserted in vitest). Scores are JS numbers
 * (float64) parsed from the exact decimals written by Python's json.
 */
export interface TokenizerJson {
  model?: { vocab?: Array<[string, number]>; unk_id?: number };
  added_tokens?: Array<{ id: number; content: string; special?: boolean }>;
  [key: string]: unknown;
}

interface PieceInfo { id: number; score: number }

const UNK_PENALTY = 100; // per-code-point penalty for unknown spans (Viterbi fallback)

export class UnigramTokenizer {
  readonly vocabSize: number;
  readonly padId: number;
  private readonly pieces = new Map<string, PieceInfo>();
  private readonly unkId: number;
  private readonly clsId: number;
  private readonly sepId: number;
  private readonly specials: Array<{ content: string; id: number }>;
  private readonly maxPieceLen: number;
  private readonly minScore: number;
  private firstChars = new Set<string>();

  constructor(json: TokenizerJson) {
    const vocab = json.model?.vocab ?? [];
    this.unkId = json.model?.unk_id ?? 3;
    let maxLen = 1;
    let min = 0;
    vocab.forEach(([piece, score], idx) => {
      this.pieces.set(piece, { id: idx, score: Number(score) });
      const len = Array.from(piece).length;
      if (len > maxLen) maxLen = len;
      if (Number(score) < min) min = Number(score);
      const first = Array.from(piece)[0];
      if (first !== undefined) this.firstChars.add(first);
    });
    this.maxPieceLen = maxLen;
    this.minScore = min;
    this.specials = [];
    for (const at of json.added_tokens ?? []) {
      this.specials.push({ content: at.content, id: at.id });
      // added tokens also present in the vocab list keep their id there;
      // the added_tokens table is authoritative for special ids.
      if (this.pieces.has(at.content)) this.pieces.set(at.content, { id: at.id, score: this.pieces.get(at.content)!.score });
    }
    this.specials.sort((a, b) => b.content.length - a.content.length);
    const byContent = new Map(this.specials.map((s) => [s.content, s.id]));
    this.clsId = byContent.get('<s>') ?? 0;
    this.sepId = byContent.get('</s>') ?? 2;
    this.padId = byContent.get('<pad>') ?? 1;
    this.vocabSize = vocab.length > 0 ? Math.max(...vocab.map((_, i) => i), ...this.specials.map((s) => s.id)) + 1 : 0;
  }

  /** Ids for one Metaspace piece (e.g. "▁Full") via Unigram Viterbi. */
  private encodePiece(piece: string): number[] {
    const chars = Array.from(piece);
    const n = chars.length;
    if (n === 0) return [];
    const best = new Array<number>(n + 1).fill(-Infinity);
    const back = new Array<{ from: number; id: number; unk: boolean }>(n + 1).fill(null as never);
    best[0] = 0;
    const unkScore = this.minScore - UNK_PENALTY;
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(best[i])) continue;
      // known pieces starting at i, shortest first (strict > keeps first on ties)
      let sub = '';
      const maxJ = Math.min(n, i + this.maxPieceLen);
      for (let j = i; j < maxJ; j++) {
        sub += chars[j];
        const info = this.pieces.get(sub);
        if (info && sub !== '<unk>') {
          const cand = best[i] + info.score;
          if (cand > best[j + 1]) {
            best[j + 1] = cand;
            back[j + 1] = { from: i, id: info.id, unk: false };
          }
          if (sub.length >= 2 && this.firstChars.has(chars[i])) {
            // longer pieces may still exist; keep extending
          }
        }
      }
      // unknown fallback: single code point (merged in reconstruction)
      const candUnk = best[i] + unkScore;
      if (candUnk > best[i + 1]) {
        best[i + 1] = candUnk;
        back[i + 1] = { from: i, id: this.unkId, unk: true };
      }
    }
    // reconstruct
    const ids: number[] = [];
    let pos = n;
    let prevWasUnk = false;
    while (pos > 0) {
      const step = back[pos];
      if (!step) break; // unreachable in practice (unk fallback always exists)
      if (!(step.unk && prevWasUnk)) ids.push(step.id);
      prevWasUnk = step.unk;
      pos = step.from;
    }
    ids.reverse();
    return ids;
  }

  /** Tokenize one whitespace-free chunk with added-token splitting. */
  private encodeWithSpecials(text: string): number[] {
    if (this.specials.length === 0) return this.encodeNormalized(text);
    const out: number[] = [];
    let rest = text;
    while (rest.length > 0) {
      let hit: { content: string; id: number; index: number } | null = null;
      for (const sp of this.specials) {
        const idx = rest.indexOf(sp.content);
        if (idx >= 0 && (hit === null || idx < hit.index || (idx === hit.index && sp.content.length > hit.content.length))) {
          hit = { ...sp, index: idx };
        }
      }
      if (!hit) {
        out.push(...this.encodeNormalized(rest));
        break;
      }
      if (hit.index > 0) out.push(...this.encodeNormalized(rest.slice(0, hit.index)));
      out.push(hit.id);
      rest = rest.slice(hit.index + hit.content.length);
    }
    return out;
  }

  private encodeNormalized(text: string): number[] {
    const normalized = text.normalize('NFKC');
    const ids: number[] = [];
    for (const piece of normalized.split(/\s+/u)) {
      if (!piece) continue;
      const metaspace = '▁' + piece.replace(/ /g, '▁');
      ids.push(...this.encodePiece(metaspace));
    }
    return ids;
  }

  encode(text: string): { input_ids: number[]; attention_mask: number[] } {
    const body = this.encodeWithSpecials(text);
    const input_ids = [this.clsId, ...body, this.sepId];
    return { input_ids, attention_mask: input_ids.map(() => 1) };
  }

  encodeToIds(text: string): number[] {
    return this.encode(text).input_ids;
  }
}
