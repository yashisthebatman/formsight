/**
 * Background service worker: message router only (no page data, no vault
 * plaintext). Responsibilities:
 *  - ensure the offscreen document exists and forward inference requests
 *  - remember the last non-extension tab so the popup can target the page
 *    the user was on (real popup usage: the active tab)
 *  - relay fill/undo commands from popup -> tab content script
 */
let offscreenPromise: Promise<void> | null = null;

async function ensureOffscreen(): Promise<void> {
  if (!chrome.offscreen) throw new Error('offscreen API unavailable');
  const has = await chrome.offscreen.hasDocument();
  if (has) return;
  offscreenPromise ??= chrome.offscreen.createDocument({
    url: 'src/offscreen/offscreen.html',
    reasons: ['WORKERS' as unknown as chrome.offscreen.Reason],
    justification: 'Run local ONNX/WASM inference off the host page main thread.',
  }).then(() => undefined).catch((e) => { offscreenPromise = null; throw e; });
  await offscreenPromise;
}

async function rememberTab(tabId?: number): Promise<void> {
  if (tabId === undefined) return;
  try {
    await chrome.storage.session.set({ formsight_last_tab: tabId });
  } catch { /* session storage may be unavailable in some test contexts */ }
}

chrome.tabs?.onActivated?.addListener(async ({ tabId }) => {
  try {
    const tab = await chrome.tabs.get(tabId);
    if (tab.url && !tab.url.startsWith('chrome-extension://')) await rememberTab(tabId);
  } catch { /* tab gone */ }
});

chrome.tabs?.onUpdated?.addListener(async (tabId, changeInfo, tab) => {
  if (changeInfo.status === 'complete' && tab.url && !tab.url.startsWith('chrome-extension://')) {
    await rememberTab(tabId);
  }
});

async function lastTabId(): Promise<number | undefined> {
  try {
    const res = await chrome.storage.session.get('formsight_last_tab');
    return res.formsight_last_tab as number | undefined;
  } catch {
    return undefined;
  }
}

async function targetTabId(explicit?: number): Promise<number | undefined> {
  if (explicit !== undefined) return explicit;
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (active?.id !== undefined && active.url && !active.url.startsWith('chrome-extension://')) return active.id;
  return lastTabId();
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const msg = message as { type?: string; triples?: unknown; tabId?: number; payload?: unknown; engine?: string; count?: number };
  if (msg.type === 'FORMSIGHT_FORM_DETECTED') {
    const tabId = _sender.tab?.id;
    if (tabId !== undefined && chrome.action?.setBadgeText) {
      const label = !msg.count ? '' : msg.count > 9 ? '9+' : String(msg.count);
      chrome.action.setBadgeText({ tabId, text: label }).catch(() => undefined);
      chrome.action.setBadgeBackgroundColor({ tabId, color: '#4f46e5' }).catch(() => undefined);
    }
    return false;
  }
  if (msg.type === 'FORMSIGHT_PREDICT') {
    (async () => {
      try {
        await ensureOffscreen();
        const res = await chrome.runtime.sendMessage({ type: 'OFFSCREEN_PREDICT', triples: msg.triples });
        sendResponse(res ?? { ok: false, error: 'offscreen did not respond' });
      } catch (e) {
        sendResponse({ ok: false, error: String(e) });
      }
    })();
    return true;
  }
  if (msg.type === 'FORMSIGHT_RELAY_TAB') {
    (async () => {
      try {
        const tabId = await targetTabId(msg.tabId);
        if (tabId === undefined) { sendResponse({ error: 'No target tab found' }); return; }
        const res = await chrome.tabs.sendMessage(tabId, (msg as { message?: unknown }).message);
        sendResponse(res ?? {});
      } catch (e) {
        sendResponse({ error: String(e) });
      }
    })();
    return true;
  }
  if (msg.type === 'FORMSIGHT_FILL_TAB') {
    (async () => {
      try {
        const tabId = await targetTabId(msg.tabId);
        if (tabId === undefined) { sendResponse({ error: 'No target tab found' }); return; }
        const res = await chrome.tabs.sendMessage(tabId, { type: 'FORMSIGHT_FILL', payload: msg.payload });
        sendResponse(res ?? { error: 'Content script did not respond' });
      } catch (e) {
        sendResponse({ error: String(e) });
      }
    })();
    return true;
  }
  if (msg.type === 'FORMSIGHT_UNDO_TAB') {
    (async () => {
      try {
        const tabId = await targetTabId(msg.tabId);
        if (tabId === undefined) { sendResponse({ undone: 0 }); return; }
        const res = await chrome.tabs.sendMessage(tabId, { type: 'FORMSIGHT_UNDO' });
        sendResponse(res ?? { undone: 0 });
      } catch {
        sendResponse({ undone: 0 });
      }
    })();
    return true;
  }
  if (msg.type === 'FORMSIGHT_GET_LAST_TAB') {
    lastTabId().then((id) => sendResponse({ tabId: id })).catch(() => sendResponse({}));
    return true;
  }
  return false;
});
