import type { FieldContextInput } from '../shared/context-formatter';

export interface FieldTriple {
  prev: FieldContextInput;
  cur: FieldContextInput;
  next: FieldContextInput;
}

export interface Prediction {
  canonical_key: string;
  /** Calibrated confidence in [0,1] (temperature-scaled for MiniLM). */
  confidence: number;
  engine: string;
}

/**
 * Pluggable inference interface. Implementations receive ONLY sanitised DOM
 * context triples — never user values. They emit canonical_key + confidence;
 * real values are fetched from the encrypted vault and injected by the content
 * script. No implementation may touch the network with page/vault data.
 */
export interface InferenceEngine {
  readonly name: string;
  predict(triples: FieldTriple[]): Promise<Prediction[]>;
}
