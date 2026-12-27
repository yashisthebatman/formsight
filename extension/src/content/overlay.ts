/**
 * Isolated overlay badges rendered inside a Shadow DOM root so host-page CSS
 * can never break (or be broken by) our UI. Every string is assigned via
 * textContent / setAttribute — page-sourced strings are NEVER interpolated
 * into innerHTML anywhere in this extension.
 *
 * Colour semantics (calibrated confidence):
 *  >= 0.80  green  — auto-filled, editable
 *  0.50-0.79 amber — needs review (tooltip: predicted key + confidence)
 *  < 0.50 / UNKNOWN — skipped, no badge
 * Clicking a badge undoes that single field.
 */
import type { FillRecord } from './injector';

export interface BadgeInfo {
  record: FillRecord;
  status: 'green' | 'amber';
  confidence: number;
}

export class OverlayManager {
  private host: HTMLDivElement;
  private shadow: ShadowRoot;
  private badges = new Map<HTMLElement, HTMLButtonElement>();
  private onScroll = () => this.reposition();

  constructor(private doc: Document = document) {
    this.host = doc.createElement('div');
    this.host.id = 'formsight-overlay-host';
    this.host.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';
    this.shadow = this.host.attachShadow({ mode: 'open' });
    const style = doc.createElement('style');
    style.textContent = `
      .fs-badge{position:absolute;pointer-events:auto;border:none;border-radius:9999px;
        width:20px;height:20px;font:700 12px/20px system-ui,sans-serif;color:#fff;
        cursor:pointer;text-align:center;padding:0;box-shadow:0 1px 4px rgba(0,0,0,.35)}
      .fs-green{background:#16a34a}.fs-amber{background:#d97706}
    `;
    this.shadow.appendChild(style);
    doc.documentElement.appendChild(this.host);
    doc.addEventListener('scroll', this.onScroll, true);
    doc.addEventListener('resize', this.onScroll);
  }

  private reposition(): void {
    this.badges.forEach((badge, el) => {
      try {
        const rect = el.getBoundingClientRect();
        badge.style.left = `${Math.max(0, rect.right - 22)}px`;
        badge.style.top = `${Math.max(0, rect.top - 10)}px`;
      } catch { /* element detached */ }
    });
  }

  show(infos: BadgeInfo[]): void {
    this.clear();
    for (const info of infos) {
      const el = info.record.field.elements[0];
      if (!el) continue;
      const badge = this.doc.createElement('button');
      badge.type = 'button';
      badge.className = `fs-badge ${info.status === 'green' ? 'fs-green' : 'fs-amber'}`;
      badge.textContent = info.status === 'green' ? '✓' : '!';
      const confPct = Math.round(info.confidence * 100);
      badge.setAttribute('title',
        `${info.record.canonicalKey} · ${confPct}% confidence` +
        (info.record.warning ? ` · ${info.record.warning}` : '') +
        ' · click to undo');
      badge.setAttribute('aria-label', `FormSight filled ${info.record.canonicalKey}. Click to undo.`);
      badge.addEventListener('click', () => {
        info.record.undo();
        this.remove(el);
      });
      this.shadow.appendChild(badge);
      this.badges.set(el, badge);
    }
    this.reposition();
  }

  private remove(el: HTMLElement): void {
    const badge = this.badges.get(el);
    badge?.remove();
    this.badges.delete(el);
  }

  clear(): void {
    this.badges.forEach((b) => b.remove());
    this.badges.clear();
  }

  destroy(): void {
    this.doc.removeEventListener('scroll', this.onScroll, true);
    this.doc.removeEventListener('resize', this.onScroll);
    this.clear();
    this.host.remove();
  }

  get badgeCount(): number { return this.badges.size; }
}
