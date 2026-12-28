import { render, type ComponentChildren } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import { VaultStore, chromeStorageAdapter, type VaultProfile } from '../vault/vault-store';

/**
 * FormSight popup — user-first design.
 *
 * Main screen: your profile + "a form was found on this page" + Review & fill.
 * Everything technical (AI engine choice, overwriting, sensitive IDs,
 * backup/restore, sample profile) lives in Settings.
 * First run: a short profile form (essentials first, more sections expandable),
 * then an optional password step — encryption happens under the hood.
 */

type EngineChoice = 'minilm' | 'heuristic' | 'compare';
type View = 'loading' | 'unlock' | 'setup' | 'password' | 'main' | 'preview' | 'settings';

interface Settings { engine: EngineChoice; overwrite: boolean; optInSensitive: boolean }
const DEFAULT_SETTINGS: Settings = { engine: 'minilm', overwrite: false, optInSensitive: false };
const SETTINGS_KEY = 'formsight_settings_v1';
const MODE_KEY = 'formsight_vault_mode'; // 'password' | 'device'
const DEVICE_KEY = 'formsight_device_key';

interface PreviewItem {
  index: number; label: string; canonicalKey: string; confidence: number;
  action: 'fill' | 'skip'; reason?: string; value?: string; warning?: string;
}

async function storageGet<T>(key: string): Promise<T | undefined> {
  try { const r = await chrome.storage.local.get(key); return r[key] as T | undefined; } catch { return undefined; }
}
async function storageSet(key: string, value: unknown): Promise<void> {
  try { await chrome.storage.local.set({ [key]: value }); } catch { /* */ }
}
async function storageRemove(key: string): Promise<void> {
  try { await chrome.storage.local.remove(key); } catch { /* */ }
}

async function getOrCreateDeviceKey(): Promise<string> {
  const existing = await storageGet<string>(DEVICE_KEY);
  if (existing) return existing;
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const key = Array.from(bytes).map((b) => b.toString(16).padStart(2, '0')).join('');
  await storageSet(DEVICE_KEY, key);
  return key;
}

async function relayToTab(message: unknown): Promise<Record<string, unknown> | undefined> {
  try {
    return await chrome.runtime.sendMessage({ type: 'FORMSIGHT_RELAY_TAB', message }) as Record<string, unknown> | undefined;
  } catch { return undefined; }
}

// ---------------------------------------------------------------- profile form
interface FieldDef { key: string; label: string; type?: string; options?: string[]; placeholder?: string }
const INDIAN_STATES = ['Andhra Pradesh', 'Bihar', 'Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh',
  'Jammu and Kashmir', 'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Odisha',
  'Punjab', 'Rajasthan', 'Tamil Nadu', 'Telangana', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal', 'Other'];
const COUNTRIES = ['India', 'United States', 'United Kingdom', 'Canada', 'Australia', 'Other'];

const ESSENTIALS: FieldDef[] = [
  { key: 'person.full_name', label: 'Full name', placeholder: 'e.g. Aarav Sharma' },
  { key: 'contact.email', label: 'Email', type: 'email', placeholder: 'you@example.com' },
  { key: 'contact.phone_full', label: 'Mobile phone', type: 'tel', placeholder: '+91 …' },
  { key: 'person.dob', label: 'Date of birth', type: 'date' },
  { key: 'addr_curr.line1', label: 'Street address' },
  { key: 'addr_curr.line2', label: 'Address line 2 (optional)' },
  { key: 'addr_curr.city', label: 'City' },
  { key: 'addr_curr.state', label: 'State', type: 'select', options: INDIAN_STATES },
  { key: 'addr_curr.postal_code', label: 'PIN code' },
];
const PERSONAL: FieldDef[] = [
  { key: 'person.first_name', label: 'First name' },
  { key: 'person.last_name', label: 'Last name' },
  { key: 'person.middle_name', label: 'Middle name' },
  { key: 'person.preferred_name', label: 'Name you go by' },
  { key: 'person.father_name', label: "Father's name" },
  { key: 'person.mother_name', label: "Mother's name" },
  { key: 'person.guardian_name', label: 'Guardian name' },
  { key: 'person.gender', label: 'Gender', type: 'select', options: ['Male', 'Female', 'Other', 'Prefer not to say'] },
  { key: 'person.marital_status', label: 'Marital status', type: 'select', options: ['Single', 'Married', 'Other'] },
  { key: 'person.nationality', label: 'Nationality', placeholder: 'India' },
];
const PERM_ADDR: FieldDef[] = [
  { key: 'addr_perm.line1', label: 'Street address' },
  { key: 'addr_perm.line2', label: 'Address line 2' },
  { key: 'addr_perm.city', label: 'City' },
  { key: 'addr_perm.district', label: 'District' },
  { key: 'addr_perm.state', label: 'State', type: 'select', options: INDIAN_STATES },
  { key: 'addr_perm.postal_code', label: 'PIN code' },
  { key: 'addr_perm.country', label: 'Country', type: 'select', options: COUNTRIES },
];
const MORE_CONTACT: FieldDef[] = [
  { key: 'contact.alt_email', label: 'Alternate email', type: 'email' },
  { key: 'contact.alt_phone', label: 'Alternate phone', type: 'tel' },
  { key: 'addr_curr.landmark', label: 'Landmark (current address)' },
  { key: 'addr_curr.district', label: 'District (current address)' },
  { key: 'addr_curr.country', label: 'Country (current address)', type: 'select', options: COUNTRIES },
];
const EDUCATION: FieldDef[] = [
  { key: 'edu.ug_college', label: 'College / university' },
  { key: 'edu.ug_degree', label: 'Degree', type: 'select', options: ['B.Tech', 'B.E.', 'B.Sc', 'BCA', 'MBA', 'M.Tech', 'Other'] },
  { key: 'edu.ug_branch', label: 'Branch', placeholder: 'e.g. Computer Science and Engineering' },
  { key: 'edu.ug_roll_number', label: 'Roll number' },
  { key: 'edu.ug_cgpa', label: 'CGPA (out of 10)' },
  { key: 'edu.ug_percentage', label: 'Percentage' },
  { key: 'edu.backlogs_count', label: 'Active backlogs' },
  { key: 'edu.ug_start_year', label: 'Course start year' },
  { key: 'edu.ug_grad_year', label: 'Graduation year' },
  { key: 'edu.class10_school', label: 'Class 10 school' },
  { key: 'edu.class10_board', label: 'Class 10 board', type: 'select', options: ['CBSE', 'ICSE', 'State Board', 'Other'] },
  { key: 'edu.class10_percentage', label: 'Class 10 percentage' },
  { key: 'edu.class10_year', label: 'Class 10 passing year' },
  { key: 'edu.class12_school', label: 'Class 12 school' },
  { key: 'edu.class12_board', label: 'Class 12 board', type: 'select', options: ['CBSE', 'ISC', 'State Board', 'Other'] },
  { key: 'edu.class12_percentage', label: 'Class 12 percentage' },
  { key: 'edu.class12_year', label: 'Class 12 passing year' },
];
const WORK: FieldDef[] = [
  { key: 'work.current_company', label: 'Current company' },
  { key: 'work.current_title', label: 'Job title' },
  { key: 'work.total_exp_years', label: 'Total experience (years)' },
  { key: 'work.notice_period_days', label: 'Notice period (days)' },
  { key: 'work.current_ctc', label: 'Current CTC (LPA)' },
  { key: 'work.expected_ctc', label: 'Expected CTC (LPA)' },
  { key: 'work.willing_to_relocate', label: 'Willing to relocate?', type: 'select', options: ['Yes', 'No'] },
];
const GOV_IDS: FieldDef[] = [
  { key: 'gov_id.pan_masked_optin', label: 'PAN number (optional)' },
  { key: 'gov_id.aadhaar_masked_optin', label: 'Aadhaar number (optional)' },
  { key: 'gov_id.passport_optin', label: 'Passport number (optional)' },
];
const LINKS: FieldDef[] = [
  { key: 'links.linkedin', label: 'LinkedIn URL', type: 'url' },
  { key: 'links.github', label: 'GitHub URL', type: 'url' },
  { key: 'links.portfolio', label: 'Portfolio URL', type: 'url' },
  { key: 'links.leetcode_or_coding', label: 'LeetCode / coding profile', type: 'url' },
];

function FieldInput(props: { def: FieldDef; value: string; onChange: (v: string) => void }) {
  const id = `profile-${props.def.key.replace(/[._]/g, '-')}`;
  return (
    <div>
      <label class="f" for={id}>{props.def.label}</label>
      {props.def.type === 'select' ? (
        <select id={id} value={props.value} onChange={(e: Event) => props.onChange((e.target as HTMLSelectElement).value)}>
          <option value="">Select…</option>
          {(props.def.options ?? []).map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      ) : (
        <input id={id} type={props.def.type ?? 'text'} placeholder={props.def.placeholder ?? ''}
          value={props.value} onInput={(e: Event) => props.onChange((e.target as HTMLInputElement).value)} />
      )}
    </div>
  );
}

function ProfileForm(props: {
  initial: Record<string, string>;
  submitLabel: string;
  onSave: (values: Record<string, string>) => void;
  busy?: boolean;
}) {
  const [values, setValues] = useState<Record<string, string>>({ ...props.initial });
  const [sameAsCurrent, setSameAsCurrent] = useState(false);
  const set = (k: string, v: string) => setValues((prev) => ({ ...prev, [k]: v }));
  const hasAny = (defs: FieldDef[]) => defs.some((d) => (props.initial[d.key] ?? '').trim() !== '');

  const save = () => {
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(values)) if (v && v.trim() !== '') out[k] = v.trim();
    if (sameAsCurrent) {
      const map: Record<string, string> = {
        'addr_perm.line1': 'addr_curr.line1', 'addr_perm.line2': 'addr_curr.line2',
        'addr_perm.city': 'addr_curr.city', 'addr_perm.district': 'addr_curr.district',
        'addr_perm.state': 'addr_curr.state', 'addr_perm.postal_code': 'addr_curr.postal_code',
        'addr_perm.country': 'addr_curr.country',
      };
      for (const [perm, curr] of Object.entries(map)) if (out[curr]) out[perm] = out[curr];
    }
    // Derive one-line full addresses from their parts (for forms that ask
    // for the whole address in a single field).
    const joinAddr = (keys: string[]) =>
      keys.map((k) => out[k]).filter((v) => v && v.trim() !== '').join(', ');
    if (!out['addr_curr.full']) {
      const full = joinAddr(['addr_curr.line1', 'addr_curr.line2', 'addr_curr.landmark', 'addr_curr.city', 'addr_curr.district', 'addr_curr.state', 'addr_curr.postal_code', 'addr_curr.country']);
      if (full) out['addr_curr.full'] = full;
    }
    if (!out['addr_perm.full']) {
      const full = joinAddr(['addr_perm.line1', 'addr_perm.line2', 'addr_perm.city', 'addr_perm.district', 'addr_perm.state', 'addr_perm.postal_code', 'addr_perm.country']);
      if (full) out['addr_perm.full'] = full;
    }
    // Keep derived phone fields consistent for the filler.
    const full = out['contact.phone_full'];
    if (full) {
      const digits = full.replace(/[^\d+]/g, '');
      const local = digits.replace(/^\+/, '').slice(-10);
      if (!out['contact.phone_local_10']) out['contact.phone_local_10'] = local;
      if (!out['contact.phone_country_code']) out['contact.phone_country_code'] = full.startsWith('+') ? `+${digits.replace(/^\+/, '').slice(0, digits.replace(/^\+/, '').length - 10)}` : '+91';
      if (!out['contact.phone_country_code'] || out['contact.phone_country_code'] === '+') out['contact.phone_country_code'] = '+91';
    }
    props.onSave(out);
  };

  const section = (title: string, defs: FieldDef[], extra?: ComponentChildren) => (
    <details class="section" open={hasAny(defs) || undefined}>
      <summary>{title}</summary>
      {extra}
      {defs.map((d) => <FieldInput key={d.key} def={d} value={values[d.key] ?? ''} onChange={(v) => set(d.key, v)} />)}
    </details>
  );

  return (
    <div>
      <div class="card">
        <h2>About you</h2>
        <p>Just the essentials to get started. Everything stays on this device.</p>
        {ESSENTIALS.map((d) => <FieldInput key={d.key} def={d} value={values[d.key] ?? ''} onChange={(v) => set(d.key, v)} />)}
        {section('Personal details', PERSONAL)}
        {section('Permanent address', PERM_ADDR, (
          <label class="switch-row">
            <span class="txt">Same as current address</span>
            <input type="checkbox" class="switch" checked={sameAsCurrent}
              onChange={(e: Event) => setSameAsCurrent((e.target as HTMLInputElement).checked)} />
          </label>
        ))}
        {section('More contact details', MORE_CONTACT)}
        {section('Education', EDUCATION)}
        {section('Work', WORK)}
        {section('Profile links', LINKS)}
        {section('Government IDs (sensitive, optional)', GOV_IDS, (
          <p class="muted" style="margin-top:6px">Only filled when you turn on “Include sensitive ID fields” in Settings. Stored encrypted on this device like everything else.</p>
        ))}
      </div>
      <button class="btn-primary" onClick={save} disabled={props.busy}>{props.submitLabel}</button>
    </div>
  );
}

// ---------------------------------------------------------------- app
function App() {
  const storeRef = useRef<VaultStore | null>(null);
  if (!storeRef.current) storeRef.current = new VaultStore(chromeStorageAdapter());
  const store = storeRef.current;

  const [view, setView] = useState<View>('loading');
  const [passphrase, setPassphrase] = useState('');
  const [mode, setMode] = useState<'password' | 'device' | null>(null);
  const [profiles, setProfiles] = useState<Array<{ id: string; name: string }>>([]);
  const [selectedId, setSelectedId] = useState('');
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const [detected, setDetected] = useState<number | null>(null);
  const [lastFill, setLastFill] = useState(0);
  const [preview, setPreview] = useState<PreviewItem[]>([]);
  const [pendingValues, setPendingValues] = useState<Record<string, string> | null>(null);
  const [editingId, setEditingId] = useState<string | 'new' | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [newPassword, setNewPassword] = useState('');

  const selectedProfile = (): VaultProfile | undefined =>
    store.isUnlocked ? store.getProfile(selectedId) : undefined;

  const refreshProfiles = () => {
    if (!store.isUnlocked) { setProfiles([]); return; }
    const list = store.listProfiles();
    setProfiles(list);
    if (list.length > 0 && !list.some((p) => p.id === selectedId)) setSelectedId(list[0].id);
    if (list.length === 0) setSelectedId('');
  };

  const refreshDetection = async () => {
    const res = await relayToTab({ type: 'FORMSIGHT_COUNT' });
    setDetected(typeof res?.count === 'number' ? res.count : 0);
    const lf = await relayToTab({ type: 'FORMSIGHT_LAST_FILL' });
    setLastFill(typeof lf?.count === 'number' ? lf.count : 0);
  };

  useEffect(() => {
    (async () => {
      const saved = await storageGet<Settings>(SETTINGS_KEY);
      if (saved) setSettings({ ...DEFAULT_SETTINGS, ...saved });
      const savedMode = await storageGet<'password' | 'device'>(MODE_KEY);
      setMode(savedMode ?? null);
      const has = await store.hasVault();
      if (!has) { setView('setup'); return; }
      if (savedMode === 'device') {
        const key = await storageGet<string>(DEVICE_KEY);
        if (key) {
          try {
            await store.unlock(key);
            refreshProfiles();
            setView('main');
            void refreshDetection();
            return;
          } catch { /* fall through to unlock */ }
        }
      }
      setView('unlock');
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const persistSettings = (next: Settings) => {
    setSettings(next);
    void storageSet(SETTINGS_KEY, next);
  };

  const finishFirstRun = async (usePassword: boolean) => {
    if (!pendingValues) return;
    setBusy(true);
    try {
      const pass = usePassword ? passphrase : await getOrCreateDeviceKey();
      if (usePassword && pass.length < 8) { setStatus('Please choose a password of at least 8 characters — or skip it below.'); return; }
      await store.create(pass);
      await storageSet(MODE_KEY, usePassword ? 'password' : 'device');
      setMode(usePassword ? 'password' : 'device');
      const name = pendingValues['person.full_name']?.trim() || 'My profile';
      const p = await store.upsertProfile(name, pendingValues);
      setSelectedId(p.id);
      refreshProfiles();
      setStatus('Your profile is saved on this device. You can edit it anytime in Settings.');
      setView('main');
      void refreshDetection();
    } catch (e) {
      setStatus(`Could not save: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const saveProfile = async (values: Record<string, string>) => {
    setBusy(true);
    try {
      const name = values['person.full_name']?.trim() || 'My profile';
      const p = editingId && editingId !== 'new'
        ? await store.upsertProfile(name, values, editingId)
        : await store.upsertProfile(name, values);
      setSelectedId(p.id);
      refreshProfiles();
      setStatus('Profile saved.');
      setView('main');
      void refreshDetection();
    } catch (e) {
      setStatus(`Could not save: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const handleProfileFormSave = (values: Record<string, string>) => {
    if (!store.isUnlocked && view === 'setup' && !editingId) {
      setPendingValues(values);
      setView('password');
      return;
    }
    void saveProfile(values);
  };

  const handleUnlock = async () => {
    setBusy(true);
    try {
      await store.unlock(passphrase);
      refreshProfiles();
      setStatus('');
      setView('main');
      void refreshDetection();
    } catch {
      setStatus("That password doesn't look right — please try again.");
    } finally { setBusy(false); }
  };

  const handleReset = async () => {
    if (!confirmReset) { setConfirmReset(true); return; }
    await store.wipe();
    await storageRemove(MODE_KEY);
    await storageRemove(DEVICE_KEY);
    setConfirmReset(false);
    setPassphrase('');
    setPendingValues(null);
    setEditingId(null);
    setMode(null);
    setView('setup');
    setStatus('Everything was erased from this device. You can start fresh.');
  };

  const handleLock = () => {
    store.lock();
    setPassphrase('');
    setView('unlock');
    setStatus('Locked. Your profile is safe on this device.');
  };

  const fillPayload = () => {
    const profile = selectedProfile();
    if (!profile) return null;
    return { values: profile.values, engine: settings.engine, overwrite: settings.overwrite, optInSensitive: settings.optInSensitive };
  };

  const handleReview = async () => {
    const payload = fillPayload();
    if (!payload) { setStatus('Add your details first — tap “Edit profile”.'); return; }
    setBusy(true);
    try {
      const res = await relayToTab({ type: 'FORMSIGHT_PREVIEW', payload });
      const items = (res?.items as PreviewItem[] | undefined) ?? [];
      if (!items.length && res?.error) { setStatus('Could not look at this page — try refreshing it.'); return; }
      setPreview(items);
      if (res?.engineUsed && String(res.engineUsed).includes('unavailable')) {
        setStatus('Smart filling is unavailable right now — showing basic matching instead.');
      }
      setView('preview');
    } finally { setBusy(false); }
  };

  const handleConfirmFill = async () => {
    const payload = fillPayload();
    if (!payload) return;
    const indices = preview.filter((p) => p.action === 'fill').map((p) => p.index);
    setBusy(true);
    try {
      const res = await chrome.runtime.sendMessage({
        type: 'FORMSIGHT_FILL_TAB',
        payload: { ...payload, indices },
      }) as { filled?: number; disagreements?: number; error?: string } | undefined;
      if (res?.error) { setStatus(`Filling didn't work: ${res.error}`); return; }
      const n = res?.filled ?? indices.length;
      let msg = `Filled ${n} field${n === 1 ? '' : 's'} on this page.`;
      if (typeof res?.disagreements === 'number') msg += `\n(Basic matching disagreed on ${res.disagreements} — those are marked amber.)`;
      setStatus(msg);
      setView('main');
      void refreshDetection();
    } catch (e) {
      setStatus(`Filling didn't work: ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  };

  const handleUndo = async () => {
    try {
      const res = await chrome.runtime.sendMessage({ type: 'FORMSIGHT_UNDO_TAB' }) as { undone?: number } | undefined;
      setStatus(`Undid ${res?.undone ?? 0} field${(res?.undone ?? 0) === 1 ? '' : 's'}.`);
      void refreshDetection();
    } catch { setStatus('Nothing to undo on this page.'); }
  };

  const handleExport = async () => {
    try {
      const blob = await store.exportEncrypted();
      const url = URL.createObjectURL(new Blob([JSON.stringify(blob, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = url; a.download = 'formsight-backup.json'; a.click();
      URL.revokeObjectURL(url);
      setStatus('Backup downloaded (encrypted).');
    } catch (e) { setStatus(`Backup failed: ${e instanceof Error ? e.message : String(e)}`); }
  };

  const handleImport = async (file: File) => {
    try {
      const text = await file.text();
      const blob = JSON.parse(text);
      const pass = mode === 'device' ? (await getOrCreateDeviceKey()) : passphrase;
      if (!pass) { setStatus('Enter your current password first, then choose the backup file.'); return; }
      await store.importEncrypted(blob, pass);
      refreshProfiles();
      setStatus('Backup restored.');
    } catch { setStatus("That backup file didn't work with this password."); }
  };

  const handleChangePassword = async () => {
    try {
      await store.changePassphrase(newPassword);
      await storageSet(MODE_KEY, 'password');
      setMode('password');
      setNewPassword('');
      setPassphrase(newPassword);
      setStatus('Password updated.');
    } catch (e) { setStatus(e instanceof Error ? e.message : String(e)); }
  };

  const hero = (
    <header class="hero">
      <div class="brand"><div class="logo">◉</div><h1>FormSight</h1></div>
      <p>Fill forms in one tap with your own details — processed entirely on this device. Nothing you type ever leaves your computer.</p>
    </header>
  );

  const topbar = (title: string, back: () => void) => (
    <div class="topbar">
      <button class="backbtn" onClick={back}>← Back</button>
      <span class="title">{title}</span>
    </div>
  );

  if (view === 'loading') return <div class="app">{hero}<div class="content"><p class="muted">Loading…</p></div></div>;

  if (view === 'unlock') {
    return (
      <div class="app">
        {hero}
        <div class="content">
          <div class="card">
            <h2>Welcome back</h2>
            <p>Enter your password to view and use your profile.</p>
            <label class="f" for="passphrase">Password</label>
            <input id="passphrase" type="password" autocomplete="current-password" value={passphrase}
              onInput={(e: Event) => setPassphrase((e.target as HTMLInputElement).value)} />
            <button class="btn-primary" onClick={handleUnlock} disabled={busy || !passphrase}>Unlock</button>
            {status && <div class="status">{status}</div>}
            <button class="btn-ghost" onClick={() => void handleReset()}>
              {confirmReset ? 'Tap again to erase everything and start over' : 'Forgot password? Start over'}
            </button>
          </div>
          <p class="privacy">Your profile is encrypted and stored only in this browser.</p>
        </div>
      </div>
    );
  }

  if (view === 'setup') {
    const isEdit = editingId !== null;
    const initial = isEdit && editingId !== 'new'
      ? (store.getProfile(editingId)?.values ?? {})
      : (pendingValues ?? {});
    return (
      <div class="app">
        {hero}
        <div class="content">
          {isEdit && topbar(isEdit && editingId !== 'new' ? 'Edit profile' : 'New profile', () => setView('main'))}
          {!isEdit && <div class="card" style="margin-bottom:12px"><h2>Let's set up your profile</h2><p>Tell FormSight who you are once — it'll fill forms for you in one tap, on any website.</p></div>}
          <ProfileForm key={`${editingId ?? 'first'}-${selectedId}`}
            initial={initial}
            submitLabel={isEdit ? 'Save profile' : 'Continue'}
            busy={busy}
            onSave={handleProfileFormSave} />
          {status && <div class="status">{status}</div>}
        </div>
      </div>
    );
  }

  if (view === 'password') {
    return (
      <div class="app">
        {hero}
        <div class="content">
          <div class="card">
            <h2>Keep your profile private</h2>
            <p>Your details are encrypted and never leave this device. A password adds protection if someone else uses this computer. It's optional.</p>
            <label class="f" for="passphrase">Create a password (optional)</label>
            <input id="passphrase" type="password" autocomplete="new-password" value={passphrase}
              placeholder="At least 8 characters"
              onInput={(e: Event) => setPassphrase((e.target as HTMLInputElement).value)} />
            <button class="btn-primary" onClick={() => void finishFirstRun(true)} disabled={busy}>Create my profile</button>
            <button class="btn-ghost" onClick={() => void finishFirstRun(false)} disabled={busy}>Skip — just save on this device</button>
            <button class="btn-ghost" onClick={() => setView('setup')}>← Back to my details</button>
            {status && <div class="status">{status}</div>}
          </div>
        </div>
      </div>
    );
  }

  if (view === 'preview') {
    const ready = preview.filter((p) => p.action === 'fill' && p.confidence >= 0.8 && !p.warning);
    const review = preview.filter((p) => p.action === 'fill' && !(p.confidence >= 0.8 && !p.warning));
    const skipped = preview.filter((p) => p.action === 'skip');
    const fillCount = ready.length + review.length;
    const row = (p: PreviewItem) => {
      const tone = p.action === 'skip' ? 'grey' : (p.confidence >= 0.8 && !p.warning ? 'green' : 'amber');
      const conf = p.action === 'skip' ? '' : p.warning ? 'Check this' : p.confidence >= 0.8 ? 'Looks good' : 'Worth a check';
      return (
        <div class="preview-item" key={p.index}>
          <span class={`dot ${tone}`} />
          <div>
            <div class="lbl">{p.label}</div>
            <div class="val">{p.action === 'fill' ? p.value : p.reason}{p.warning ? ` · ${p.warning}` : ''}</div>
          </div>
          <span class="conf">{conf}</span>
        </div>
      );
    };
    return (
      <div class="app">
        <div class="content" style="padding-top:16px">
          {topbar('Review before filling', () => setView('main'))}
          <div class="card">
            <p><span class="badge-chip">{fillCount} ready</span>{' '}
              {review.length > 0 && <span class="badge-chip" style="background:#fef3c7;color:#92400e">{review.length} to check</span>}{' '}
              {skipped.length > 0 && <span class="badge-chip" style="background:#f3f4f6;color:#4b5563">{skipped.length} skipped</span>}</p>
            {ready.map(row)}{review.map(row)}{skipped.map(row)}
            {preview.length === 0 && <p>Nothing to fill on this page.</p>}
          </div>
          <button class="btn-primary" id="confirm-fill" onClick={() => void handleConfirmFill()} disabled={busy || fillCount === 0}>
            Fill {fillCount} field{fillCount === 1 ? '' : 's'}
          </button>
          <button class="btn-ghost" onClick={() => setView('main')}>Not now</button>
          {status && <div class="status">{status}</div>}
          <p class="privacy">Nothing is submitted for you — forms are only filled, never sent.</p>
        </div>
      </div>
    );
  }

  if (view === 'settings') {
    return (
      <div class="app">
        <div class="content" style="padding-top:16px">
          {topbar('Settings', () => setView('main'))}
          <div class="card">
            <h2>Your profiles</h2>
            {profiles.length === 0 && <p>No profile yet.</p>}
            {profiles.map((p) => (
              <div class="switch-row" key={p.id}>
                <span class="txt">{p.name}{p.id === selectedId ? ' ' : ''}</span>
                {p.id !== selectedId && <button class="btn-soft" onClick={() => { setSelectedId(p.id); setStatus(`Now using “${p.name}”.`); }}>Use</button>}
              </div>
            ))}
            <button class="btn-soft" onClick={() => { setEditingId('new'); setView('setup'); }}>＋ New profile</button>
            <button class="btn-soft" onClick={() => { setEditingId(selectedId); setView('setup'); }} disabled={!selectedId}>Edit current profile</button>
            <button class="btn-soft" onClick={async () => {
              const p = await store.loadDemoProfile();
              setSelectedId(p.id); refreshProfiles();
              setStatus('Sample profile loaded — try filling a form with it.');
            }}>Try a sample profile</button>
            {selectedId && (
              <button class="btn-soft btn-danger-soft" onClick={async () => {
                if (!confirmDelete) { setConfirmDelete(true); return; }
                await store.deleteProfile(selectedId);
                setConfirmDelete(false); setSelectedId(''); refreshProfiles();
                setStatus('Profile deleted.');
              }}>{confirmDelete ? 'Tap again to delete this profile' : 'Delete current profile'}</button>
            )}
          </div>

          <div class="card">
            <h2>How filling works</h2>
            <label class="f" for="engine-select">Matching style</label>
            <select id="engine-select" value={settings.engine}
              onChange={(e: Event) => persistSettings({ ...settings, engine: (e.target as HTMLSelectElement).value as EngineChoice })}>
              <option value="minilm">Smart — on-device AI (recommended)</option>
              <option value="heuristic">Simple — basic matching only</option>
              <option value="compare">Smart + compare with basic</option>
            </select>
            <label class="switch-row">
              <span><span class="txt">Replace existing answers</span><div class="sub">Off by default — fields that already have text are left alone.</div></span>
              <input type="checkbox" class="switch" id="overwrite-toggle" checked={settings.overwrite}
                onChange={(e: Event) => persistSettings({ ...settings, overwrite: (e.target as HTMLInputElement).checked })} />
            </label>
            <label class="switch-row">
              <span><span class="txt">Include sensitive ID fields</span><div class="sub">PAN, Aadhaar and passport fields. Off unless you enable it here.</div></span>
              <input type="checkbox" class="switch" id="optin-sensitive" checked={settings.optInSensitive}
                onChange={(e: Event) => persistSettings({ ...settings, optInSensitive: (e.target as HTMLInputElement).checked })} />
            </label>
          </div>

          <div class="card">
            <h2>Security & backup</h2>
            <p>Your profile is encrypted and stored only in this browser.</p>
            {mode === 'password' ? (
              <div>
                <label class="f" for="new-password">Change password</label>
                <input id="new-password" type="password" autocomplete="new-password" value={newPassword}
                  placeholder="New password (8+ characters)"
                  onInput={(e: Event) => setNewPassword((e.target as HTMLInputElement).value)} />
                <button class="btn-soft" onClick={() => void handleChangePassword()} disabled={newPassword.length < 8}>Update password</button>
                <button class="btn-soft" onClick={handleLock}>Lock now</button>
              </div>
            ) : (
              <div>
                <label class="f" for="new-password">Add a password</label>
                <input id="new-password" type="password" autocomplete="new-password" value={newPassword}
                  placeholder="New password (8+ characters)"
                  onInput={(e: Event) => setNewPassword((e.target as HTMLInputElement).value)} />
                <button class="btn-soft" onClick={() => void handleChangePassword()} disabled={newPassword.length < 8}>Protect with password</button>
              </div>
            )}
            <div style="margin-top:10px">
              <button class="btn-soft" onClick={() => void handleExport()}>Download encrypted backup</button>
              <label class="btn-soft" style="display:inline-block;cursor:pointer">
                Restore backup
                <input type="file" accept="application/json" style="display:none"
                  onChange={(e: Event) => {
                    const f = (e.target as HTMLInputElement).files?.[0];
                    if (f) void handleImport(f);
                  }} />
              </label>
            </div>
          </div>

          <div class="card">
            <h2>About</h2>
            <p>FormSight {chrome.runtime.getManifest().version} · Works entirely offline on this device. Forms are filled, never submitted for you. Model: Apache-2.0 (MiniLM), design inspired by Mozilla's form-autofill project.</p>
          </div>
          {status && <div class="status">{status}</div>}
        </div>
      </div>
    );
  }

  // main view
  const profile = selectedProfile();
  return (
    <div class="app">
      {hero}
      <div class="content">
        {profiles.length === 0 ? (
          <div class="card">
            <h2>Create your profile</h2>
            <p>Add your details once and FormSight fills forms for you in one tap.</p>
            <button class="btn-primary" onClick={() => { setEditingId('new'); setView('setup'); }}>Add my details</button>
          </div>
        ) : (
          <>
            <div class="card" id="detected-card">
              {detected === null ? (
                <p>Looking for a form on this page…</p>
              ) : detected > 0 ? (
                <>
                  <h2>Form found on this page</h2>
                  <p>{detected} field{detected === 1 ? '' : 's'} detected{profile ? ` — we'll fill them from “${profile.name}”` : ''}.</p>
                  <button class="btn-primary" onClick={() => void handleReview()} disabled={busy}>Review &amp; fill</button>
                </>
              ) : (
                <>
                  <h2>No form here</h2>
                  <p>We couldn't find a fillable form on this page.</p>
                  <button class="btn-soft" onClick={() => void refreshDetection()}>Look again</button>
                </>
              )}
            </div>
            {lastFill > 0 && (
              <div class="card">
                <h2>Last fill</h2>
                <p>{lastFill} field{lastFill === 1 ? '' : 's'} filled on this page.</p>
                <button class="btn-soft" onClick={() => void handleUndo()}>Undo last fill</button>
              </div>
            )}
            <div class="card">
              <div class="switch-row" style="padding:0">
                <span>
                  <span class="txt">{profile?.name ?? 'My profile'}</span>
                  <div class="sub">Saved only on this device</div>
                </span>
                <span>
                  <button class="btn-soft" onClick={() => { setEditingId(selectedId); setView('settings'); }}>Settings</button>
                  {mode === 'password' && <button class="btn-soft" onClick={handleLock}>Lock</button>}
                </span>
              </div>
              {profiles.length > 1 && (
                <select aria-label="Active profile" value={selectedId} style="margin-top:8px"
                  onChange={(e: Event) => setSelectedId((e.target as HTMLSelectElement).value)}>
                  {profiles.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                </select>
              )}
            </div>
          </>
        )}
        {status && <div class="status">{status}</div>}
        <p class="privacy">Private by design: your details never leave this device, and FormSight never submits forms for you.</p>
      </div>
    </div>
  );
}

render(<App />, document.getElementById('root')!);
