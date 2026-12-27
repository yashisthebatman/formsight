/**
 * Framework-safe injector.
 *
 * React controlled inputs track `.value` via an own-property descriptor on
 * the element instance; assigning `el.value = x` updates the DOM node but
 * React's tracker sees "no change" and ignores the dispatched input event.
 * The fix (used by every serious autofill tool): set the value through the
 * *prototype* native setter, then dispatch input/change/blur with
 * { bubbles: true, composed: true } so React/Vue/Angular all register.
 */
import { matchSelectOption, transformValueForField } from '../shared/format-transforms';
import type { ExtractedField } from './dom-extractor';

export interface FillRecord {
  field: ExtractedField;
  canonicalKey: string;
  appliedValue: string;
  warning?: string;
  undo: () => void;
}

function dispatch(el: HTMLElement, type: string): void {
  const view = el.ownerDocument?.defaultView ?? window;
  let ev: Event;
  if (type === 'input') {
    ev = new view.InputEvent('input', { bubbles: true, composed: true, inputType: 'insertText', data: (el as HTMLInputElement).value ?? el.textContent ?? '' });
  } else if (type === 'blur') {
    ev = new view.FocusEvent('blur', { bubbles: true, composed: true });
  } else {
    ev = new view.Event(type, { bubbles: true, composed: true });
  }
  el.dispatchEvent(ev);
}

function nativeSetValue(el: HTMLInputElement | HTMLTextAreaElement, value: string): void {
  const view = el.ownerDocument?.defaultView ?? window;
  const proto = el instanceof view.HTMLTextAreaElement ? view.HTMLTextAreaElement.prototype : view.HTMLInputElement.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, 'value');
  if (desc?.set) desc.set.call(el, value);
  else el.value = value;
}

function currentValue(field: ExtractedField): string {
  const el = field.elements[0];
  if (field.kind === 'select') {
    const sel = el as HTMLSelectElement;
    return sel.options[sel.selectedIndex]?.value ?? '';
  }
  if (field.kind === 'radio-group') {
    const checked = field.elements.find((r) => (r as HTMLInputElement).checked);
    return checked ? (checked.getAttribute('value') ?? '') : '';
  }
  if (field.kind === 'contenteditable') return el.textContent ?? '';
  return (el as HTMLInputElement).value ?? '';
}

function applyRaw(field: ExtractedField, value: string): boolean {
  const el = field.elements[0];
  if (!el) return false;
  if (field.kind === 'select') {
    const sel = el as HTMLSelectElement;
    const match = matchSelectOption(value, Array.from(sel.options).map((o) => o.textContent?.trim() || o.value));
    // also honour a direct value match
    const byValue = Array.from(sel.options).find((o) => o.value === value);
    const opt = byValue ?? (match ? sel.options[match.index] : undefined);
    if (!opt) return false;
    sel.value = opt.value;
    dispatch(sel, 'input');
    dispatch(sel, 'change');
    return true;
  }
  if (field.kind === 'radio-group') {
    const match = matchSelectOption(value, field.attrs.opts.length ? field.attrs.opts : field.elements.map((r) => r.getAttribute('value') ?? ''));
    const target =
      field.elements.find((r) => (r.getAttribute('value') ?? '') === value) ??
      (match ? field.elements[match.index] : undefined);
    if (!target) return false;
    (target as HTMLInputElement).click();
    dispatch(target, 'change');
    return true;
  }
  if (field.kind === 'contenteditable') {
    el.focus();
    el.textContent = value;
    dispatch(el, 'input');
    dispatch(el, 'change');
    return true;
  }
  const input = el as HTMLInputElement | HTMLTextAreaElement;
  input.focus();
  nativeSetValue(input, value);
  dispatch(input, 'input');
  dispatch(input, 'change');
  dispatch(input, 'blur');
  return true;
}

/**
 * Transform `rawValue` (from the vault) for this field and inject it.
 * Returns a FillRecord with an undo closure, or null when injection is
 * impossible (e.g. no matching <select> option).
 */
export function fillField(
  field: ExtractedField,
  canonicalKey: string,
  rawValue: string,
  profile?: Record<string, string>,
): FillRecord | null {
  const previous = currentValue(field);
  const { value, warning } = transformValueForField(canonicalKey, rawValue, field.attrs, profile);
  if (!applyRaw(field, value)) return null;
  // Verify the DOM actually took the value (some frameworks revert otherwise).
  const now = currentValue(field);
  if (field.kind !== 'radio-group' && now !== value && field.kind !== 'select') {
    // contenteditable/select read back differently; only hard-fail text inputs
    if (field.kind === 'input' || field.kind === 'textarea') return null;
  }
  return {
    field,
    canonicalKey,
    appliedValue: value,
    warning,
    undo: () => { applyRaw(field, previous); },
  };
}

export function fieldIsEmpty(field: ExtractedField): boolean {
  return currentValue(field).trim() === '';
}

export { applyRaw, currentValue };
