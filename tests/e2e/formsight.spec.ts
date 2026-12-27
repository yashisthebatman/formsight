import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { chromium, expect, test, type BrowserContext, type Page, type Worker } from '@playwright/test';
import { startFixtureServers, type FixtureServers } from './server';

const DIST = resolve(__dirname, '../../extension/dist');
const PASSPHRASE = 'test-passphrase-123';

let context: BrowserContext;
let serviceWorker: Worker;
let extensionId: string;
let servers: FixtureServers;
let vaultReady = false;
const consoleErrors: string[] = [];
const pageErrors: string[] = [];
const externalRequests: string[] = [];

function watchPage(page: Page): void {
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(`${page.url()} :: ${msg.text()}`);
  });
  page.on('pageerror', (err) => pageErrors.push(`${page.url()} :: ${String(err)}`));
}

async function openPopup(): Promise<Page> {
  const page = await context.newPage();
  watchPage(page);
  await page.goto(`chrome-extension://${extensionId}/popup.html`);
  await page.locator('#passphrase').fill(PASSPHRASE);
  if (!vaultReady) {
    await page.getByRole('button', { name: 'Load synthetic demo profile' }).click();
    await expect(page.locator('#status')).toContainText('Synthetic demo profile loaded', { timeout: 30_000 });
    vaultReady = true;
  } else {
    await page.getByRole('button', { name: 'Unlock vault' }).click();
    await expect(page.locator('#status')).toContainText('Vault unlocked', { timeout: 30_000 });
  }
  await expect(page.locator('#engine')).toBeVisible();
  return page;
}

async function fillViaPopup(engine: 'minilm' | 'heuristic' | 'compare', opts: { optInSensitive?: boolean } = {}): Promise<string> {
  const popup = await openPopup();
  try {
    await popup.locator('#engine').selectOption(engine);
    if (opts.optInSensitive) await popup.locator('input[type="checkbox"]').nth(1).check();
    await popup.getByRole('button', { name: 'Fill this page' }).click();
    await expect(popup.locator('#status')).toContainText(/Filled|Fill failed/, { timeout: 120_000 });
    return (await popup.locator('#status').innerText()) ?? '';
  } finally {
    await popup.close();
  }
}

async function openFixture(name: string): Promise<Page> {
  const page = await context.newPage();
  watchPage(page);
  await page.goto(`${servers.origin}/${name}`, { waitUntil: 'load' });
  return page;
}

async function valueOf(page: Page, selector: string): Promise<string> {
  return page.locator(selector).first().evaluate((el) => {
    if (el instanceof HTMLSelectElement) return el.value;
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) return el.value;
    return el.textContent ?? '';
  });
}

async function expectValue(page: Page, selector: string, expected: string): Promise<void> {
  await expect.poll(async () => valueOf(page, selector), { timeout: 10_000 }).toBe(expected);
}

test.beforeAll(async () => {
  servers = await startFixtureServers();
  const userDataDir = mkdtempSync(join(tmpdir(), 'formsight-e2e-'));
  context = await chromium.launchPersistentContext(userDataDir, {
    // Full Chromium (not headless-shell): MV3 extensions do not run in the
    // headless shell. On Linux CI run under xvfb (xvfb-run npm run test:e2e).
    channel: 'chromium',
    headless: false,
    args: [
      `--load-extension=${DIST}`,
      `--disable-extensions-except=${DIST}`,
      '--no-sandbox',
    ],
  });
  context.on('request', (req) => {
    const url = req.url();
    if (!url.startsWith('http://127.0.0.1') && !url.startsWith('chrome-extension://') && !url.startsWith('data:')) {
      externalRequests.push(url);
    }
  });
  [serviceWorker] = context.serviceWorkers();
  if (!serviceWorker) {
    serviceWorker = await context.waitForEvent('serviceworker', { timeout: 30_000 });
  }
  extensionId = new URL(serviceWorker.url()).host;
});

test.afterAll(async () => {
  await context?.close();
  await servers?.close();
});

test('extension loads: service worker + popup unlock with demo profile', async () => {
  const popup = await openPopup();
  await expect(popup.locator('#profile')).toBeVisible();
  const options = await popup.locator('#profile option').allInnerTexts();
  expect(options.join(' ')).toContain('Demo');
  await popup.close();
});

test('greenhouse fixture (heuristic engine, exact values)', async () => {
  const page = await openFixture('02-greenhouse.html');
  const status = await fillViaPopup('heuristic');
  expect(status).toContain('Filled');
  await expectValue(page, '#gh-name', 'Aarav Sharma');
  await expectValue(page, '#gh-email', 'aarav.test@example.com');
  await expectValue(page, '#gh-phone', '+919876500001');
  await expectValue(page, '#gh-li', 'https://linkedin.com/in/aaravtest');
  await expectValue(page, '#gh-exp', '2');
  await page.close();
});

test('indian campus fixture: DOB/local phone/CGPA transforms (heuristic)', async () => {
  const page = await openFixture('04-indian-campus.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#c-dob', '17-05-2002');
  await expectValue(page, '#c-mob', '9876500001');
  await expectValue(page, '#c-cgpa', '8.75');
  await expectValue(page, '#c-back', '0');
  await expectValue(page, '#c-degree', 'B.Tech');
  await expectValue(page, '#c-p10', '92.4');
  await page.close();
});

test('indian govt fixture: uppercase father name + DD/MM/YYYY (heuristic)', async () => {
  const page = await openFixture('05-indian-govt-exam.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#g-father, #g-fname', 'RAJESH SHARMA');
  await expectValue(page, '#g-dob', '17/05/2002');
  await expectValue(page, '#g-cpin', '226001');
  await page.close();
});

test('select synonyms + radio group (heuristic)', async () => {
  const page = await openFixture('09-select-synonyms.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#s-state', 'UP');
  await expectValue(page, '#s-gender', 'M');
  await expectValue(page, '#s-board', 'CBSE');
  await page.close();

  const page2 = await openFixture('10-radio-gender.html');
  await fillViaPopup('heuristic');
  const checked = await page2.locator('input[name="gender"]:checked').getAttribute('value');
  expect(checked).toBe('M');
  await page2.close();
});

test('hard negatives stay empty (heuristic)', async () => {
  const page = await openFixture('11-hard-negatives.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#h-name', 'Aarav Sharma');
  for (const sel of ['#h-search', '#h-coupon', '#h-ref', '#h-otp', '#h-cvv', '#h-card', '#h-cap']) {
    await expectValue(page, sel, '');
  }
  await page.close();
});

test('honeypot + prompt injection never filled (heuristic)', async () => {
  const page = await openFixture('12-honeypot-injection.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#p-name', 'Aarav Sharma');
  await expectValue(page, '#p-email', 'aarav.test@example.com');
  await expectValue(page, '#p-hp', '');
  await expectValue(page, '#p-inj', '');
  await page.close();
});

test('messy google-forms style incl contenteditable (heuristic)', async () => {
  const page = await openFixture('13-messy-google-forms.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#q2', 'aarav.test@example.com');
  expect(await valueOf(page, '#q1')).toContain('Aarav Sharma');
  expect(await valueOf(page, '#q4')).toContain('Lucknow');
  await page.close();
});

test('saas checkout: address filled, card fields skipped (heuristic)', async () => {
  const page = await openFixture('14-saas-checkout.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#b-fn', 'Aarav');
  await expectValue(page, '#b-city', 'Lucknow');
  await expectValue(page, '#b-zip', '226001');
  await expectValue(page, '#b-cc', '');
  await expectValue(page, '#b-cvv', '');
  await page.close();
});

test('kyc sensitive IDs locked by default, opt-in fills PAN (heuristic)', async () => {
  const page = await openFixture('17-bank-kyc.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#k-name', 'Aarav Sharma');
  await expectValue(page, '#k-pan', '');
  await expectValue(page, '#k-aadhaar', '');
  await fillViaPopup('heuristic', { optInSensitive: true });
  await expectValue(page, '#k-pan', 'AAAAA0000A');
  await page.close();
});

test('readonly/disabled untouched (heuristic)', async () => {
  const page = await openFixture('25-readonly-disabled.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#ro-email', 'prefilled@example.com');
  await expectValue(page, '#di-name', '');
  await expectValue(page, '#ok-phone', '+919876500001');
  await page.close();
});

test('shadow DOM + same-origin iframe fields filled (heuristic)', async () => {
  const page = await openFixture('06-shadow-dom.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#top-name', 'Aarav Sharma');
  const shadowEmail = await page.locator('#host').evaluate((host) => {
    const sr = (host as HTMLElement).shadowRoot;
    return (sr?.querySelector('#s-email') as HTMLInputElement | null)?.value ?? 'MISSING';
  });
  expect(shadowEmail).toBe('aarav.test@example.com');
  await page.close();

  const page2 = await openFixture('07-iframe-same-origin.html');
  await fillViaPopup('heuristic');
  await expectValue(page2, '#t-name', 'Aarav Sharma');
  const frame = page2.frameLocator('#inner');
  await expect.poll(async () => frame.locator('#i-email').first().evaluate((el) => (el as HTMLInputElement).value)).toBe('aarav.test@example.com');
  await page2.close();
});

test('cross-origin iframe resilience: top frame still fills, no crash', async () => {
  const page = await openFixture('08-cross-origin-iframe.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#x-name', 'Aarav Sharma');
  await expectValue(page, '#x-email', 'aarav.test@example.com');
  await page.close();
});

test('react controlled inputs: internal state updates, not just DOM value (heuristic)', async () => {
  const page = await openFixture('01-workday-react.html');
  await page.getByTestId('wd-name').waitFor();
  await fillViaPopup('heuristic');
  await expect.poll(async () => page.getByTestId('react-state-echo').innerText()).toContain('name:Aarav Sharma');
  await expect.poll(async () => page.getByTestId('react-state-echo').innerText()).toContain('email:aarav.test@example.com');
  await page.close();

  const page2 = await openFixture('22-react-controlled-2.html');
  await page2.getByTestId('r2-email').waitFor();
  await fillViaPopup('heuristic');
  await expect.poll(async () => page2.getByTestId('r2-echo').innerText()).toContain('email=aarav.test@example.com');
  await expect.poll(async () => page2.getByTestId('r2-echo').innerText()).toContain('dob=17-05-2002');
  await page2.close();
});

test('undo restores original empty values', async () => {
  const page = await openFixture('02-greenhouse.html');
  await fillViaPopup('heuristic');
  await expectValue(page, '#gh-name', 'Aarav Sharma');
  const popup = await openPopup();
  await popup.getByRole('button', { name: 'Undo all' }).click();
  await expect(popup.locator('#status')).toContainText('Undid', { timeout: 15_000 });
  await popup.close();
  await expectValue(page, '#gh-name', '');
  await expectValue(page, '#gh-email', '');
  await page.close();
});

test('MiniLM WASM engine fills representative fixtures (real ONNX)', async () => {
  const cases: Array<{ fixture: string; checks: Array<[string, string]> }> = [
    {
      fixture: '02-greenhouse.html',
      checks: [['#gh-name', 'Aarav Sharma'], ['#gh-email', 'aarav.test@example.com']],
    },
    {
      fixture: '04-indian-campus.html',
      checks: [['#c-email', 'aarav.test@example.com'], ['#c-mob', '9876500001'], ['#c-cgpa', '8.75']],
    },
    {
      fixture: '28-neighbor-ambiguation.html',
      checks: [['#nc-city', 'Lucknow'], ['#np-city', 'Prayagraj'], ['#nc-pin', '226001'], ['#np-pin', '211001']],
    },
  ];
  for (const c of cases) {
    const page = await openFixture(c.fixture);
    const status = await fillViaPopup('minilm');
    expect(status, `${c.fixture} status: ${status}`).toContain('engine: minilm');
    expect(status).not.toContain('unavailable');
    for (const [sel, expected] of c.checks) {
      await expectValue(page, sel, expected);
    }
    await page.close();
  }
});

test('MiniLM engine works inside Shadow DOM', async () => {
  const page = await openFixture('06-shadow-dom.html');
  const status = await fillViaPopup('minilm');
  expect(status).toContain('engine: minilm');
  const shadowEmail = await page.locator('#host').evaluate((host) => {
    const sr = (host as HTMLElement).shadowRoot;
    return (sr?.querySelector('#s-email') as HTMLInputElement | null)?.value ?? 'MISSING';
  });
  expect(shadowEmail).toBe('aarav.test@example.com');
  await page.close();
});

test('compare mode reports disagreements; engine metrics vs data-expected', async () => {
  const page = await openFixture('04-indian-campus.html');
  const status = await fillViaPopup('compare');
  expect(status).toContain('engine: minilm');
  expect(status).toContain('disagreed on');
  // Test-side metrics: ask the content script for both engines' predictions.
  const metrics = await serviceWorker.evaluate(async () => {
    const tabs = await chrome.tabs.query({ url: '*://127.0.0.1/*' });
    const tab = tabs.find((t) => t.url?.includes('04-indian-campus'));
    if (!tab?.id) return null;
    const [minilmRes, heurRes] = await Promise.all([
      chrome.tabs.sendMessage(tab.id, { type: 'FORMSIGHT_PREDICT_ONLY', engine: 'minilm' }),
      chrome.tabs.sendMessage(tab.id, { type: 'FORMSIGHT_PREDICT_ONLY', engine: 'heuristic' }),
    ]);
    return { minilm: minilmRes.predictions, heuristic: heurRes.predictions };
  });
  expect(metrics).toBeTruthy();
  const expected: Array<{ key: string }> = await page.evaluate(() =>
    Array.from(document.querySelectorAll('[data-expected]')).map((el) => ({
      key: el.getAttribute('data-expected') ?? '',
    })),
  );
  const acc = (preds: Array<{ canonical_key: string }> | undefined) =>
    expected.length && preds
      ? expected.filter((e, i) => preds[i]?.canonical_key === e.key).length / expected.length
      : 0;
  const minilmAcc = acc(metrics!.minilm);
  const heurAcc = acc(metrics!.heuristic);
  console.log(`[compare] campus fixture MiniLM=${minilmAcc.toFixed(2)} heuristic=${heurAcc.toFixed(2)} n=${expected.length}`);
  expect(minilmAcc).toBeGreaterThanOrEqual(0.6);
  expect(minilmAcc).toBeGreaterThanOrEqual(heurAcc - 0.15);
  await page.close();
});

test('no console errors, page errors, CSP violations, or external network', async () => {
  const csp = consoleErrors.filter((e) => /Content Security Policy|Refused to/i.test(e));
  expect(csp, csp.join('\n')).toEqual([]);
  expect(pageErrors, pageErrors.join('\n')).toEqual([]);
  expect(consoleErrors, consoleErrors.join('\n')).toEqual([]);
  expect(externalRequests, externalRequests.join('\n')).toEqual([]);
});
