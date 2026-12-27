import { render } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import { VaultStore, chromeStorageAdapter, type VaultProfile } from '../vault/vault-store';

type EngineChoice = 'minilm' | 'heuristic' | 'compare';

interface FillResponse {
  outcomes?: Array<{ canonicalKey: string; confidence: number; status: string; reason?: string }>;
  engineUsed?: string;
  disagreements?: number;
  fillable?: number;
  error?: string;
}

function App() {
  const storeRef = useRef<VaultStore | null>(null);
  if (!storeRef.current) storeRef.current = new VaultStore(chromeStorageAdapter());
  const store = storeRef.current;

  const [passphrase, setPassphrase] = useState('');
  const [unlocked, setUnlocked] = useState(false);
  const [hasVault, setHasVault] = useState(false);
  const [profiles, setProfiles] = useState<Array<{ id: string; name: string }>>([]);
  const [selectedId, setSelectedId] = useState('');
  const [engine, setEngine] = useState<EngineChoice>('minilm');
  const [overwrite, setOverwrite] = useState(false);
  const [optInSensitive, setOptInSensitive] = useState(false);
  const [status, setStatus] = useState('Vault locked. Enter a passphrase to create or unlock your local vault.');
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    setHasVault(await store.hasVault());
    if (store.isUnlocked) {
      const list = store.listProfiles();
      setProfiles(list);
      if (!selectedId && list[0]) setSelectedId(list[0].id);
      setUnlocked(true);
    } else {
      setUnlocked(false);
      setProfiles([]);
    }
  };
  useEffect(() => { void refresh(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const selectedProfile = (): VaultProfile | undefined =>
    unlocked ? store.getProfile(selectedId) : undefined;

  const handleUnlockOrCreate = async () => {
    setBusy(true);
    try {
      if (!(await store.hasVault())) {
        await store.create(passphrase);
        setStatus('Vault created (encrypted locally). Now load the synthetic demo profile or add your own.');
      } else {
        await store.unlock(passphrase);
        setStatus('Vault unlocked.');
      }
      await refresh();
    } catch (e) {
      setStatus(`Error: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const handleDemo = async () => {
    setBusy(true);
    try {
      if (!store.isUnlocked) {
        if (!(await store.hasVault())) await store.create(passphrase);
        else await store.unlock(passphrase);
      }
      const p = await store.loadDemoProfile();
      setSelectedId(p.id);
      await refresh();
      setStatus('Synthetic demo profile loaded (Aarav Sharma — fake test data only).');
    } catch (e) {
      setStatus(`Error: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const handleFill = async () => {
    const profile = selectedProfile();
    if (!profile) { setStatus('Unlock the vault and select a profile first.'); return; }
    setBusy(true);
    setStatus('Filling…');
    try {
      const res = await chrome.runtime.sendMessage({
        type: 'FORMSIGHT_FILL_TAB',
        payload: { values: profile.values, engine, overwrite, optInSensitive },
      }) as FillResponse;
      if (!res || res.error) {
        setStatus(`Fill failed: ${res?.error ?? 'no response — open a form page and try again.'}`);
        return;
      }
      const outcomes = res.outcomes ?? [];
      const filled = outcomes.filter((o) => o.status.startsWith('filled')).length;
      const skipped = outcomes.length - filled;
      let msg = `Filled ${filled} field(s), skipped ${skipped} (engine: ${res.engineUsed ?? engine}).`;
      if (res.disagreements !== undefined) {
        msg += `\nCompare mode: MiniLM and heuristics disagreed on ${res.disagreements} field(s).`;
      }
      setStatus(msg);
    } catch (e) {
      setStatus(`Fill failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const handleUndo = async () => {
    try {
      const res = await chrome.runtime.sendMessage({ type: 'FORMSIGHT_UNDO_TAB' }) as { undone?: number };
      setStatus(`Undid ${res?.undone ?? 0} field(s).`);
    } catch (e) {
      setStatus(`Undo failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const handleExport = async () => {
    try {
      const blob = await store.exportEncrypted();
      const url = URL.createObjectURL(new Blob([JSON.stringify(blob, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = 'formsight-vault.encrypted.json';
      a.click();
      URL.revokeObjectURL(url);
      setStatus('Encrypted vault exported (ciphertext only).');
    } catch (e) {
      setStatus(`Export failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const handleLock = () => {
    store.lock();
    setUnlocked(false);
    setProfiles([]);
    setPassphrase('');
    setStatus('Vault locked. Keys cleared from memory.');
  };

  return (
    <div>
      <h1>FormSight</h1>
      <div class="sub">Local AI autofill — models never see your values. Zero servers, no auto-submit.</div>

      <label for="passphrase">Vault passphrase</label>
      <input id="passphrase" type="password" autocomplete="current-password"
        value={passphrase} onInput={(e: Event) => setPassphrase((e.target as HTMLInputElement).value)} />
      {!unlocked ? (
        <button onClick={handleUnlockOrCreate} disabled={busy || passphrase.length < 8}>
          {hasVault ? 'Unlock vault' : 'Create vault'}
        </button>
      ) : (
        <button class="secondary" onClick={handleLock}>Lock vault</button>
      )}
      <button class="secondary" onClick={handleDemo} disabled={busy}>Load synthetic demo profile</button>

      {unlocked && (
        <div>
          <label for="profile">Profile</label>
          <select id="profile" value={selectedId}
            onChange={(e: Event) => setSelectedId((e.target as HTMLSelectElement).value)}>
            {profiles.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <label for="engine">Engine</label>
          <select id="engine" value={engine}
            onChange={(e: Event) => setEngine((e.target as HTMLSelectElement).value as EngineChoice)}>
            <option value="minilm">FormSight MiniLM (local AI)</option>
            <option value="compare">Compare vs basic heuristics</option>
            <option value="heuristic">Basic heuristics only</option>
          </select>
          <label class="check"><input type="checkbox" checked={overwrite}
            onChange={(e: Event) => setOverwrite((e.target as HTMLInputElement).checked)} /> Overwrite existing values</label>
          <label class="check"><input type="checkbox" checked={optInSensitive}
            onChange={(e: Event) => setOptInSensitive((e.target as HTMLInputElement).checked)} /> Allow PAN/Aadhaar/passport (opt-in, off by default)</label>
          <button onClick={handleFill} disabled={busy || profiles.length === 0}>Fill this page</button>
          <div class="row">
            <button class="secondary" onClick={handleUndo} disabled={busy}>Undo all</button>
            <button class="secondary" onClick={handleExport} disabled={busy}>Export encrypted</button>
          </div>
        </div>
      )}
      <div id="status" role="status">{status}</div>
      <div class="privacy">Your profile is stored only as AES-256-GCM ciphertext in this browser.
        Sensitive fields (passwords, card/CVV/OTP, CAPTCHA) are always skipped. PAN/Aadhaar/passport
        are locked unless you opt in above. FormSight never clicks Submit.</div>
    </div>
  );
}

render(<App />, document.getElementById('root')!);
