/**
 * Deterministic format transforms: inferred from HTML field attributes
 * (type/pattern/maxlength/placeholder/hints/select options) and applied to
 * vault values at injection time. The ML model only predicts the canonical
 * key — all value shaping happens here, deterministically.
 */
import type { FieldContextInput } from './context-formatter';

export interface FieldAttrs {
  type?: string;
  pattern?: string;
  maxLength?: number;
  placeholder?: string;
  label?: string;
  hint?: string;
  opts?: string[];
}

export interface TransformResult {
  value: string;
  warning?: string;
}

// ---------------------------------------------------------------- dates
export type DateFormat = 'YYYY-MM-DD' | 'DD/MM/YYYY' | 'MM/DD/YYYY' | 'DD-MM-YYYY' | 'Month YYYY';

export function detectDateFormat(field: FieldAttrs): DateFormat {
  const hay = `${field.placeholder ?? ''} ${field.hint ?? ''} ${field.label ?? ''} ${field.pattern ?? ''}`;
  const low = hay.toLowerCase();
  if (low.includes('month yyyy') || low.includes('mmm yyyy') || low.includes('month, yyyy')) return 'Month YYYY';
  if (low.includes('yyyy-mm-dd') || low.includes('yyyy/mm/dd')) return 'YYYY-MM-DD';
  if (low.includes('mm/dd/yyyy') || low.includes('mm-dd-yyyy')) return 'MM/DD/YYYY';
  if (low.includes('dd/mm/yyyy')) return 'DD/MM/YYYY';
  if (low.includes('dd-mm-yyyy') || low.includes('dd.mm.yyyy')) return 'DD-MM-YYYY';
  if (field.type === 'date') return 'YYYY-MM-DD';
  // example placeholder like 17-05-2002 / 17/05/2002 (Indian portals: day first)
  const m = hay.match(/(\d{1,2})[/-](\d{1,2})[/-](\d{4})/);
  if (m) {
    const sep = hay.includes('/') ? '/' : '-';
    const first = parseInt(m[1], 10);
    if (first > 12) return sep === '/' ? 'DD/MM/YYYY' : 'DD-MM-YYYY';
    return sep === '/' ? 'DD/MM/YYYY' : 'DD-MM-YYYY';
  }
  return 'YYYY-MM-DD';
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December'];

export function parseFlexibleDate(value: string): { y: number; mo: number; d: number } | null {
  const v = value.trim();
  let m = v.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/);
  if (m) return { y: +m[1], mo: +m[2], d: +m[3] };
  m = v.match(/^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$/);
  if (m) {
    const a = +m[1]; const b = +m[2];
    if (a > 12) return { y: +m[3], mo: b, d: a };
    if (b > 12) return { y: +m[3], mo: a, d: b };
    return { y: +m[3], mo: b, d: a }; // default day-first (Indian formats)
  }
  m = v.match(/^([A-Za-z]+)\s+(\d{4})$/);
  if (m) {
    const idx = MONTHS.findIndex((x) => x.toLowerCase().startsWith(m![1].toLowerCase().slice(0, 3)));
    if (idx >= 0) return { y: +m[2], mo: idx + 1, d: 1 };
  }
  return null;
}

const pad2 = (n: number) => String(n).padStart(2, '0');

export function formatDate(value: string, fmt: DateFormat): string {
  const p = parseFlexibleDate(value);
  if (!p) return value;
  switch (fmt) {
    case 'YYYY-MM-DD': return `${p.y}-${pad2(p.mo)}-${pad2(p.d)}`;
    case 'DD/MM/YYYY': return `${pad2(p.d)}/${pad2(p.mo)}/${p.y}`;
    case 'MM/DD/YYYY': return `${pad2(p.mo)}/${pad2(p.d)}/${p.y}`;
    case 'DD-MM-YYYY': return `${pad2(p.d)}-${pad2(p.mo)}-${p.y}`;
    case 'Month YYYY': return `${MONTHS[p.mo - 1]} ${p.y}`;
  }
}

// ---------------------------------------------------------------- phones
export type PhoneFormat = 'full_intl' | 'full_dash' | 'local10' | 'country_only';

export function detectPhoneFormat(canonicalKey: string, field: FieldAttrs): PhoneFormat {
  if (canonicalKey === 'contact.phone_country_code') return 'country_only';
  const hay = `${field.placeholder ?? ''} ${field.hint ?? ''} ${field.label ?? ''}`;
  if (field.maxLength === 10) return 'local10';
  if (/\+91\s*-/.test(hay) || /\+91-/.test(hay)) return 'full_dash';
  if (/without (country|country code)|10-digit|10 digit/.test(hay.toLowerCase())) return 'local10';
  if (/^\s*\+91/.test(field.placeholder ?? '') || /with country code/.test(hay.toLowerCase())) return 'full_intl';
  if (field.type === 'tel') return 'full_intl';
  return 'local10';
}

export function phoneParts(full: string): { country: string; local: string } {
  const digits = full.replace(/[^\d+]/g, '');
  const m = digits.match(/^\+?(\d{1,3})?(\d{10})$/);
  if (m && m[1] && digits.length > 10) return { country: `+${m[1]}`, local: m[2] };
  const local = digits.replace(/^\+/, '').slice(-10);
  return { country: '+91', local };
}

export function formatPhone(canonicalKey: string, fullValue: string, field: FieldAttrs): string {
  const { country, local } = phoneParts(fullValue);
  switch (detectPhoneFormat(canonicalKey, field)) {
    case 'country_only': return country;
    case 'local10': return local;
    case 'full_dash': return `${country}-${local}`;
    case 'full_intl': return `${country}${local}`;
  }
}

// ---------------------------------------------------------------- casing / numbers
export function shouldUppercase(field: FieldAttrs): boolean {
  const hay = `${field.hint ?? ''} ${field.label ?? ''}`;
  if (/capital/i.test(hay)) return true;
  const label = (field.label ?? '').trim();
  const letters = label.replace(/[^A-Za-z]/g, '');
  if (letters.length >= 4 && letters === letters.toUpperCase() && letters !== letters.toLowerCase()) return true;
  const ph = (field.placeholder ?? '').trim().replace(/[^A-Za-z]/g, '');
  return ph.length >= 4 && ph === ph.toUpperCase() && ph !== ph.toLowerCase();
}

export function applyNameCasing(value: string, field: FieldAttrs): string {
  return shouldUppercase(field) ? value.toUpperCase() : value;
}

// ---------------------------------------------------------------- select matching
export const SYNONYM_GROUPS: string[][] = [
  ['up', 'uttar pradesh'], ['mh', 'maharashtra'], ['dl', 'delhi'], ['ka', 'karnataka'],
  ['tn', 'tamil nadu'], ['wb', 'west bengal'], ['gj', 'gujarat'], ['rj', 'rajasthan'],
  ['mp', 'madhya pradesh'], ['br', 'bihar'], ['kl', 'kerala'], ['ts', 'telangana'], ['ap', 'andhra pradesh'],
  ['male', 'm'], ['female', 'f'], ['other', 'o', 'prefer not to say'],
  ['yes', 'y', 'true'], ['no', 'n', 'false'],
  ['b.tech', 'btech', 'be', 'bachelor of technology', 'bachelor of engineering'],
  ['m.tech', 'mtech', 'me', 'master of technology'],
  ['b.sc', 'bsc', 'bachelor of science'], ['m.sc', 'msc', 'master of science'],
  ['bca', 'bachelor of computer applications'], ['mca', 'master of computer applications'],
  ['mba', 'master of business administration'],
  ['cse', 'computer science and engineering', 'computer science'],
  ['it', 'information technology'], ['ece', 'electronics and communication'],
  ['eee', 'electrical and electronics engineering'], ['me', 'mechanical engineering'],
  ['ce', 'civil engineering'],
  ['cbse', 'central board of secondary education'],
  ['icse', 'indian certificate of secondary education'],
  ['isc', 'indian school certificate'],
  ['india', 'in', 'bharat'], ['usa', 'us', 'united states', 'america'],
  ['single', 'unmarried'], ['married', 'spouse'],
];

function normOption(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().replace(/\s+/g, ' ');
}

function synonymKey(s: string): string {
  const n = normOption(s);
  for (const group of SYNONYM_GROUPS) {
    if (group.some((g) => normOption(g) === n)) return normOption(group[0]);
  }
  return n;
}

function diceBigrams(a: string, b: string): number {
  const grams = (s: string) => {
    const out = new Map<string, number>();
    const t = ` ${s} `;
    for (let i = 0; i < t.length - 1; i++) {
      const g = t.slice(i, i + 2);
      out.set(g, (out.get(g) ?? 0) + 1);
    }
    return out;
  };
  const ga = grams(a); const gb = grams(b);
  let inter = 0;
  for (const [g, c] of ga) inter += Math.min(c, gb.get(g) ?? 0);
  const total = [...ga.values()].reduce((x, y) => x + y, 0) + [...gb.values()].reduce((x, y) => x + y, 0);
  return total === 0 ? 0 : (2 * inter) / total;
}

export interface SelectMatch {
  index: number; option: string; mode: 'exact' | 'synonym' | 'fuzzy'; confidence: number;
}

export function matchSelectOption(rawValue: string, options: string[]): SelectMatch | null {
  if (options.length === 0 || !rawValue) return null;
  const target = normOption(rawValue);
  for (let i = 0; i < options.length; i++) {
    if (normOption(options[i]) === target) return { index: i, option: options[i], mode: 'exact', confidence: 1 };
  }
  const tKey = synonymKey(rawValue);
  for (let i = 0; i < options.length; i++) {
    if (synonymKey(options[i]) === tKey) return { index: i, option: options[i], mode: 'synonym', confidence: 0.92 };
  }
  let best: SelectMatch | null = null;
  for (let i = 0; i < options.length; i++) {
    const dice = diceBigrams(target, normOption(options[i]));
    const tokenOverlap = (() => {
      const a = new Set(target.split(' ')); const b = new Set(normOption(options[i]).split(' '));
      const inter = [...a].filter((x) => b.has(x)).length;
      return inter / Math.max(1, Math.min(a.size, b.size));
    })();
    const score = Math.max(dice, tokenOverlap * 0.9);
    if (!best || score > best.confidence) {
      best = { index: i, option: options[i], mode: 'fuzzy', confidence: Math.round(score * 1000) / 1000 };
    }
  }
  return best && best.confidence >= 0.55 ? best : null;
}

// ---------------------------------------------------------------- top-level transform
const DATE_KEYS = new Set(['person.dob']);
const NAME_KEYS = new Set(['person.full_name', 'person.first_name', 'person.middle_name', 'person.last_name',
  'person.father_name', 'person.mother_name', 'person.guardian_name', 'person.preferred_name']);

export function transformValueForField(
  canonicalKey: string,
  rawValue: string,
  field: FieldAttrs,
  profile?: Record<string, string>,
): TransformResult {
  let value = rawValue.trim();
  if (DATE_KEYS.has(canonicalKey)) {
    return { value: formatDate(value, detectDateFormat(field)) };
  }
  if (canonicalKey.startsWith('contact.phone') || canonicalKey === 'contact.alt_phone') {
    const full = canonicalKey === 'contact.phone_local_10' || canonicalKey === 'contact.phone_country_code'
      ? (profile?.['contact.phone_full'] ?? value)
      : value;
    return { value: formatPhone(canonicalKey, full, field), };
  }
  if (canonicalKey === 'edu.ug_cgpa') {
    const labelText = `${field.label ?? ''} ${field.placeholder ?? ''}`.toLowerCase();
    const num = value.replace('%', '').trim();
    if (labelText.includes('%') || labelText.includes('percent')) {
      return { value: num, warning: 'Profile has CGPA but this field looks like a percentage — verify before submitting.' };
    }
    return { value: num };
  }
  if (canonicalKey === 'edu.ug_percentage' || canonicalKey.endsWith('_percentage')) {
    const labelText = `${field.label ?? ''}`.toLowerCase();
    const num = value.replace('%', '').trim();
    if (labelText.includes('cgpa') || labelText.includes('gpa')) {
      return { value: num, warning: 'Profile has a percentage but this field looks like CGPA — verify before submitting.' };
    }
    return { value: num };
  }
  if (canonicalKey.endsWith('postal_code')) {
    return { value: value.replace(/\s+/g, '') };
  }
  if (NAME_KEYS.has(canonicalKey)) {
    return { value: applyNameCasing(value, field) };
  }
  if (canonicalKey.endsWith('_year') || canonicalKey.endsWith('_years') || canonicalKey === 'edu.backlogs_count') {
    if (/^\d+\.\d+$/.test(value)) value = String(Math.round(parseFloat(value)));
    return { value };
  }
  return { value };
}

export type { FieldContextInput };
