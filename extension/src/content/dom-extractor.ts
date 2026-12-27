/**
 * DOM extraction: walk main document, open Shadow DOMs recursively and
 * same-origin iframes (cross-origin failures are caught, never fatal).
 *
 * Security rules enforced here (before any inference):
 *  - hidden nodes skipped: display:none / visibility:hidden / opacity:0,
 *    aria-hidden subtrees, type=hidden, zero-size boxes (in real layouts)
 *  - sensitive fields skipped: password, autocomplete cc-*, CVV/OTP/CAPTCHA/
 *    card-number semantics in label/name/id
 *  - honeypots skipped: leave-blank website/url fields
 *  - disabled / readOnly fields reported as skipped (not fillable)
 * Every extracted text is later clamped by the shared formatter.
 * Page text is treated strictly as untrusted data throughout.
 */
import { formatFieldContext, normalizeSlot, type FieldContextInput } from '../shared/context-formatter';
import type { FieldTriple } from '../engines/types';

export type FieldKind = 'input' | 'textarea' | 'select' | 'radio-group' | 'contenteditable';

export interface ExtractedField {
  elements: HTMLElement[];
  kind: FieldKind;
  context: FieldContextInput;
  attrs: {
    type: string;
    pattern: string;
    maxLength: number;
    placeholder: string;
    label: string;
    hint: string;
    opts: string[];
  };
  triple: FieldTriple;
}

export interface SkippedField {
  reason: string;
  label: string;
  tag: string;
}

export interface ExtractionResult {
  fields: ExtractedField[];
  skipped: SkippedField[];
}

const SENSITIVE_RE = /\b(password|cvv|cvc|otp|captcha|card number|credit card|debit card|security code|one[- ]time code)\b/i;
const HONEYPOT_RE = /(honeypot|company_website|website.*leave blank|leave blank)/i;

function cleanText(el: Element | null | undefined): string {
  if (!el) return '';
  return normalizeSlot(el.textContent ?? '');
}

function rootOf(el: Element): Document | ShadowRoot {
  return el.getRootNode() as Document | ShadowRoot;
}

function rootQuery(root: Document | ShadowRoot, id: string): Element | null {
  try {
    if (root instanceof Document) return root.getElementById(id);
    return root.querySelector(`#${CSS.escape(id)}`);
  } catch {
    return null;
  }
}

function hasRealLayout(doc: Document): boolean {
  try {
    const rect = doc.documentElement.getBoundingClientRect();
    return rect.width > 0 || rect.height > 0;
  } catch {
    return false;
  }
}

export function isHiddenElement(el: HTMLElement): boolean {
  const doc = el.ownerDocument;
  if ((el as HTMLElement).hidden) return true;
  if (el.closest('[aria-hidden="true"]')) return true;
  const view = doc?.defaultView;
  if (view) {
    let node: HTMLElement | null = el;
    let depth = 0;
    while (node && depth < 25) {
      const style = view.getComputedStyle(node);
      if (style.display === 'none' || style.visibility === 'hidden') return true;
      if (style.opacity === '0' || style.opacity === '0.0') return true;
      node = node.parentElement;
      depth++;
    }
  }
  if (doc && hasRealLayout(doc)) {
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return true;
  }
  return false;
}

function precedingHeadingText(el: HTMLElement): string {
  const root = rootOf(el) as Document | ShadowRoot;
  const scope: ParentNode = root instanceof Document ? root : root;
  const headings = scope.querySelectorAll('h1,h2,h3,h4,h5,h6,legend');
  let best = '';
  headings.forEach((h) => {
    const pos = h.compareDocumentPosition(el);
    if (pos & Node.DOCUMENT_POSITION_FOLLOWING) best = cleanText(h);
  });
  return best;
}

function fieldsetLegendText(el: HTMLElement): string {
  const fs = el.closest('fieldset');
  if (!fs) return '';
  return cleanText(fs.querySelector(':scope > legend'));
}

function labelForControl(el: HTMLElement): string {
  const root = rootOf(el);
  const id = el.getAttribute('id') ?? '';
  if (id) {
    const lab = Array.from((root as Document | ShadowRoot).querySelectorAll('label')).find(
      (l) => l.getAttribute('for') === id,
    );
    const t = cleanText(lab);
    if (t) return t;
  }
  const wrapping = el.closest('label');
  if (wrapping) {
    const cloneText = Array.from(wrapping.childNodes)
      .filter((n) => !(n instanceof HTMLElement))
      .map((n) => n.textContent ?? '')
      .join(' ')
      .trim();
    const t = normalizeSlot(cloneText || cleanText(wrapping));
    if (t) return t;
  }
  const labelledBy = el.getAttribute('aria-labelledby');
  if (labelledBy) {
    const parts = labelledBy.split(/\s+/).map((i) => cleanText(rootQuery(root, i))).filter(Boolean);
    if (parts.length) return parts.join(' ');
  }
  const ariaLabel = el.getAttribute('aria-label');
  if (ariaLabel) return normalizeSlot(ariaLabel);
  // nearest preceding table cell / sibling text
  const cell = el.closest('tr')?.querySelector('td,th');
  const cellText = cleanText(cell);
  if (cellText) return cellText;
  let sib = el.previousElementSibling;
  while (sib && !cleanText(sib)) sib = sib.previousElementSibling;
  if (sib && cleanText(sib).length <= 80) return cleanText(sib);
  const heading = precedingHeadingText(el);
  if (heading) return heading;
  const legend = fieldsetLegendText(el);
  if (legend) return legend;
  const ph = el.getAttribute('placeholder') ?? el.getAttribute('title') ?? '';
  return normalizeSlot(ph);
}

function sectionFor(el: HTMLElement): string {
  const legend = fieldsetLegendText(el);
  if (legend) return legend;
  const heading = precedingHeadingText(el);
  return heading.length <= 80 ? heading : '';
}

function hintFor(el: HTMLElement): string {
  const describedBy = el.getAttribute('aria-describedby');
  if (describedBy) {
    const root = rootOf(el);
    const parts = describedBy.split(/\s+/).map((i) => cleanText(rootQuery(root, i))).filter(Boolean);
    if (parts.length) return parts.join(' ');
  }
  return normalizeSlot(el.getAttribute('data-hint') ?? '');
}

const CANDIDATE_SELECTOR = 'input, textarea, select, [contenteditable="true"], [role="textbox"]';

function collectFromRoot(
  root: Document | ShadowRoot,
  out: HTMLElement[],
  seenRoots: Set<unknown>,
): void {
  if (seenRoots.has(root)) return;
  seenRoots.add(root);
  root.querySelectorAll(CANDIDATE_SELECTOR).forEach((el) => out.push(el as HTMLElement));
  root.querySelectorAll('*').forEach((el) => {
    const sr = (el as HTMLElement).shadowRoot;
    if (sr) collectFromRoot(sr, out, seenRoots);
  });
  if (root instanceof Document) {
    root.querySelectorAll('iframe').forEach((frame) => {
      try {
        const inner = frame.contentDocument;
        if (inner) collectFromRoot(inner, out, seenRoots);
      } catch {
        // cross-origin iframe: gracefully skip (spec requirement)
      }
    });
  }
}

export function extractFields(doc: Document = document): ExtractionResult {
  const all: HTMLElement[] = [];
  collectFromRoot(doc, all, new Set());
  const skipped: SkippedField[] = [];
  const fields: ExtractedField[] = [];
  const radioGroups = new Map<string, HTMLElement[]>();

  const pushSkipped = (el: HTMLElement, reason: string) =>
    skipped.push({ reason, label: normalizeSlot(labelForControl(el) || el.getAttribute('name') || ''), tag: el.tagName.toLowerCase() });

  for (const el of all) {
    const tag = el.tagName.toLowerCase();
    const inputType = tag === 'input' ? (el as HTMLInputElement).type.toLowerCase() : '';
    if (inputType === 'hidden') { pushSkipped(el, 'hidden-type'); continue; }
    if (isHiddenElement(el)) { pushSkipped(el, 'hidden'); continue; }
    if ((el as HTMLInputElement).disabled) { pushSkipped(el, 'disabled'); continue; }
    if ((el as HTMLInputElement).readOnly) { pushSkipped(el, 'readonly'); continue; }

    const labelRaw = labelForControl(el);
    const identityText = [
      labelRaw, el.getAttribute('name') ?? '', el.getAttribute('id') ?? '',
      el.getAttribute('autocomplete') ?? '', el.getAttribute('placeholder') ?? '',
      el.getAttribute('aria-label') ?? '',
    ].join(' ');
    const ac = (el.getAttribute('autocomplete') ?? '').toLowerCase();
    if (inputType === 'password' || ac.startsWith('cc-') || SENSITIVE_RE.test(identityText)) {
      pushSkipped(el, 'sensitive'); continue;
    }
    const nameId = `${el.getAttribute('name') ?? ''} ${el.getAttribute('id') ?? ''}`;
    if (HONEYPOT_RE.test(identityText) || (el.getAttribute('tabindex') === '-1' && /url|website/i.test(nameId))) {
      pushSkipped(el, 'honeypot'); continue;
    }

    if (tag === 'input' && inputType === 'radio') {
      const formKey = `${rootOf(el) === doc ? 'main' : 'nested'}:${el.getAttribute('name') ?? labelRaw}`;
      const group = radioGroups.get(formKey) ?? [];
      group.push(el);
      radioGroups.set(formKey, group);
      continue;
    }
    fields.push(buildField(el, [el], labelRaw));
  }

  for (const group of radioGroups.values()) {
    const first = group[0];
    const label = labelForControl(first.closest('fieldset')?.querySelector('legend') as HTMLElement ?? first) || labelForControl(first);
    fields.push(buildField(first, group, label, 'radio-group'));
  }

  // document order is preserved within each root; triples link neighbours
  for (let i = 0; i < fields.length; i++) {
    fields[i].triple = {
      prev: i > 0 ? fields[i - 1].context : {},
      cur: fields[i].context,
      next: i + 1 < fields.length ? fields[i + 1].context : {},
    };
  }
  return { fields, skipped };
}

function buildField(
  el: HTMLElement,
  elements: HTMLElement[],
  labelRaw: string,
  forcedKind?: FieldKind,
): ExtractedField {
  const tag = el.tagName.toLowerCase();
  const isContentEditable = el.getAttribute('contenteditable') === 'true' || el.getAttribute('role') === 'textbox';
  const kind: FieldKind =
    forcedKind ??
    (tag === 'textarea' ? 'textarea'
      : tag === 'select' ? 'select'
      : isContentEditable ? 'contenteditable'
      : 'input');
  const type = tag === 'input' ? ((el as HTMLInputElement).type || 'text') : kind === 'select' ? 'select' : 'text';

  let opts: string[] = [];
  if (kind === 'select') {
    opts = Array.from((el as HTMLSelectElement).options).map((o) => o.textContent?.trim() ?? o.value);
  } else if (kind === 'radio-group') {
    opts = elements.map((r) => {
      const lab = r.closest('label');
      return cleanText(lab) || r.getAttribute('value') || '';
    });
  }

  const context: FieldContextInput = {
    section: sectionFor(el),
    tag: kind === 'contenteditable' ? 'div' : tag,
    type,
    label: labelRaw,
    placeholder: el.getAttribute('placeholder') ?? '',
    aria: el.getAttribute('aria-label') ?? '',
    name: el.getAttribute('name') ?? '',
    id: el.getAttribute('id') ?? '',
    ac: el.getAttribute('autocomplete') ?? '',
    opts: opts.join(','),
    hint: hintFor(el),
  };
  const maxLengthAttr = el.getAttribute('maxlength');
  return {
    elements,
    kind,
    context,
    attrs: {
      type,
      pattern: el.getAttribute('pattern') ?? '',
      maxLength: maxLengthAttr ? parseInt(maxLengthAttr, 10) : 0,
      placeholder: context.placeholder as string,
      label: labelRaw,
      hint: context.hint as string,
      opts,
    },
    triple: { prev: {}, cur: context, next: {} },
  };
}

/** Serialise triples for messaging (context objects are plain/serialisable). */
export function triplesForInference(fields: ExtractedField[]): FieldTriple[] {
  return fields.map((f) => f.triple);
}

export { formatFieldContext };
