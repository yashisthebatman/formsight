/**
 * Encrypted multi-profile vault over a pluggable storage adapter
 * (chrome.storage.local in the extension, in-memory in tests).
 *
 * Plaintext profiles exist only in memory while unlocked; `lock()` clears
 * them and the derived key. An inactivity timer auto-locks. The session key
 * is never written to persistent storage.
 */
import { decryptJson, encryptJson, type EncryptedBlob } from './crypto';

export interface StorageAdapter {
  get(key: string): Promise<unknown>;
  set(key: string, value: unknown): Promise<void>;
  remove(key: string): Promise<void>;
}

export class MemoryStorage implements StorageAdapter {
  private map = new Map<string, unknown>();
  async get(key: string): Promise<unknown> { return this.map.get(key); }
  async set(key: string, value: unknown): Promise<void> { this.map.set(key, value); }
  async remove(key: string): Promise<void> { this.map.delete(key); }
}

export function chromeStorageAdapter(): StorageAdapter {
  return {
    async get(key) {
      const res = await chrome.storage.local.get(key);
      return res[key];
    },
    async set(key, value) { await chrome.storage.local.set({ [key]: value }); },
    async remove(key) { await chrome.storage.local.remove(key); },
  };
}

export interface VaultProfile {
  id: string;
  name: string;
  values: Record<string, string>;
  updatedAt: number;
}

interface VaultPayload { profiles: VaultProfile[] }

const STORAGE_KEY = 'formsight_vault_v1';

/** Clearly synthetic demo persona — placeholders only, never real PII. */
export const DEMO_PROFILE: VaultProfile = {
  id: 'demo-synthetic',
  name: 'Demo (synthetic)',
  updatedAt: 0,
  values: {
    'person.full_name': 'Aarav Sharma',
    'person.first_name': 'Aarav',
    'person.middle_name': '',
    'person.last_name': 'Sharma',
    'person.preferred_name': 'Aarav',
    'person.father_name': 'Rajesh Sharma',
    'person.mother_name': 'Priya Sharma',
    'person.guardian_name': 'Rajesh Sharma',
    'person.dob': '2002-05-17',
    'person.gender': 'Male',
    'person.nationality': 'India',
    'person.marital_status': 'Single',
    'contact.email': 'aarav.test@example.com',
    'contact.alt_email': 'aarav.alt@example.com',
    'contact.phone_full': '+919876500001',
    'contact.phone_country_code': '+91',
    'contact.phone_local_10': '9876500001',
    'contact.alt_phone': '+919876500002',
    'addr_curr.line1': '42 MG Road, Hazratganj',
    'addr_curr.line2': 'Near Example Mall',
    'addr_curr.landmark': 'Example Mall',
    'addr_curr.city': 'Lucknow',
    'addr_curr.district': 'Lucknow',
    'addr_curr.state': 'Uttar Pradesh',
    'addr_curr.postal_code': '226001',
    'addr_curr.country': 'India',
    'addr_curr.full': '42 MG Road, Hazratganj, Lucknow, Uttar Pradesh 226001, India',
    'addr_perm.line1': '7 Civil Lines',
    'addr_perm.line2': 'Sector 3',
    'addr_perm.city': 'Prayagraj',
    'addr_perm.district': 'Prayagraj',
    'addr_perm.state': 'Uttar Pradesh',
    'addr_perm.postal_code': '211001',
    'addr_perm.country': 'India',
    'addr_perm.full': '7 Civil Lines, Prayagraj, Uttar Pradesh 211001, India',
    'edu.ug_college': 'Example Institute of Technology',
    'edu.ug_degree': 'B.Tech',
    'edu.ug_branch': 'Computer Science and Engineering',
    'edu.ug_roll_number': '2021CS1042',
    'edu.ug_cgpa': '8.75',
    'edu.ug_percentage': '83.1',
    'edu.ug_start_year': '2021',
    'edu.ug_grad_year': '2025',
    'edu.backlogs_count': '0',
    'edu.class12_school': 'Example Senior Secondary School',
    'edu.class12_board': 'CBSE',
    'edu.class12_percentage': '89.2',
    'edu.class12_year': '2020',
    'edu.class10_school': 'Example High School',
    'edu.class10_board': 'CBSE',
    'edu.class10_percentage': '92.4',
    'edu.class10_year': '2018',
    'work.current_company': 'Example Tech Pvt Ltd',
    'work.current_title': 'Software Engineer',
    'work.total_exp_years': '2',
    'work.notice_period_days': '30',
    'work.current_ctc': '12.0',
    'work.expected_ctc': '18.0',
    'work.willing_to_relocate': 'Yes',
    'work.work_authorization': 'Yes',
    'links.linkedin': 'https://linkedin.com/in/aaravtest',
    'links.github': 'https://github.com/aaravtest',
    'links.portfolio': 'https://aaravtest.example.com',
    'links.leetcode_or_coding': 'https://leetcode.com/aaravtest',
    // Clearly fake test-pattern stubs; only ever filled with explicit opt-in.
    'gov_id.pan_masked_optin': 'AAAAA0000A',
    'gov_id.aadhaar_masked_optin': '0000 0000 0000',
    'gov_id.passport_optin': 'X0000000',
  },
};

export class VaultStore {
  private profiles: VaultProfile[] | null = null;
  private passphrase: string | null = null;
  private lockTimer: ReturnType<typeof setTimeout> | null = null;
  private autoLockMs = 5 * 60 * 1000;
  onLock?: () => void;

  constructor(private storage: StorageAdapter) {}

  async hasVault(): Promise<boolean> {
    return (await this.storage.get(STORAGE_KEY)) !== undefined;
  }

  get isUnlocked(): boolean {
    return this.profiles !== null && this.passphrase !== null;
  }

  async create(passphrase: string): Promise<void> {
    if (passphrase.length < 8) throw new Error('Passphrase must be at least 8 characters');
    this.profiles = [];
    this.passphrase = passphrase;
    await this.persist();
    this.armAutoLock();
  }

  async unlock(passphrase: string): Promise<void> {
    const blob = (await this.storage.get(STORAGE_KEY)) as EncryptedBlob | undefined;
    if (!blob) throw new Error('No vault exists yet — create one first');
    const payload = await decryptJson<VaultPayload>(passphrase, blob); // throws on wrong passphrase / tampering
    this.profiles = payload.profiles ?? [];
    this.passphrase = passphrase;
    this.armAutoLock();
  }

  /** Erase the stored vault entirely (used by "start over" after confirmation). */
  async wipe(): Promise<void> {
    await this.storage.remove(STORAGE_KEY);
    this.lock();
  }

  lock(): void {
    this.profiles = null;
    this.passphrase = null;
    if (this.lockTimer) clearTimeout(this.lockTimer);
    this.lockTimer = null;
    this.onLock?.();
  }

  touch(): void { if (this.isUnlocked) this.armAutoLock(); }

  setAutoLockMs(ms: number): void {
    this.autoLockMs = ms;
    if (this.isUnlocked) this.armAutoLock();
  }

  private armAutoLock(): void {
    if (this.lockTimer) clearTimeout(this.lockTimer);
    if (this.autoLockMs > 0) {
      this.lockTimer = setTimeout(() => this.lock(), this.autoLockMs);
    }
  }

  private requireUnlocked(): { profiles: VaultProfile[]; passphrase: string } {
    if (!this.isUnlocked) throw new Error('Vault is locked');
    return { profiles: this.profiles!, passphrase: this.passphrase! };
  }

  private async persist(): Promise<void> {
    const { profiles, passphrase } = this.requireUnlocked();
    const blob = await encryptJson(passphrase, { profiles } satisfies VaultPayload);
    await this.storage.set(STORAGE_KEY, blob);
  }

  listProfiles(): Array<{ id: string; name: string }> {
    return this.requireUnlocked().profiles.map((p) => ({ id: p.id, name: p.name }));
  }

  getProfile(id: string): VaultProfile | undefined {
    return this.requireUnlocked().profiles.find((p) => p.id === id);
  }

  async upsertProfile(name: string, values: Record<string, string>, id?: string): Promise<VaultProfile> {
    const { profiles } = this.requireUnlocked();
    const existing = id ? profiles.find((p) => p.id === id) : undefined;
    const profile: VaultProfile = {
      id: existing?.id ?? (id ?? `profile-${Date.now().toString(36)}`),
      name,
      values: { ...values },
      updatedAt: Date.now(),
    };
    const idx = profiles.findIndex((p) => p.id === profile.id);
    if (idx >= 0) profiles[idx] = profile; else profiles.push(profile);
    await this.persist();
    this.touch();
    return profile;
  }

  async deleteProfile(id: string): Promise<void> {
    const { profiles } = this.requireUnlocked();
    this.profiles = profiles.filter((p) => p.id !== id);
    await this.persist();
  }

  async loadDemoProfile(): Promise<VaultProfile> {
    return this.upsertProfile(DEMO_PROFILE.name, { ...DEMO_PROFILE.values }, DEMO_PROFILE.id);
  }

  /** Re-encrypt the vault under a new passphrase (profiles are in memory). */
  async changePassphrase(newPassphrase: string): Promise<void> {
    if (newPassphrase.length < 8) throw new Error('Passphrase must be at least 8 characters');
    this.requireUnlocked();
    this.passphrase = newPassphrase;
    await this.persist();
    this.touch();
  }

  async exportEncrypted(): Promise<EncryptedBlob> {
    const blob = (await this.storage.get(STORAGE_KEY)) as EncryptedBlob | undefined;
    if (!blob) {
      const { profiles, passphrase } = this.requireUnlocked();
      return encryptJson(passphrase, { profiles } satisfies VaultPayload);
    }
    return blob;
  }

  async importEncrypted(blob: EncryptedBlob, passphrase: string): Promise<void> {
    // validate by decrypting before replacing anything
    await decryptJson<VaultPayload>(passphrase, blob);
    await this.storage.set(STORAGE_KEY, blob);
    await this.unlock(passphrase);
  }
}
