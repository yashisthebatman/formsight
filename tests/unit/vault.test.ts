import { describe, expect, it, vi, afterEach } from 'vitest';
import { decryptText, decryptJson, encryptJson, encryptText, PBKDF2_ITERATIONS } from '../../extension/src/vault/crypto';
import { MemoryStorage, VaultStore, DEMO_PROFILE } from '../../extension/src/vault/vault-store';

const PASS = 'correct horse battery staple';

describe('crypto (AES-256-GCM + PBKDF2)', () => {
  it('round-trips text and JSON', async () => {
    const blob = await encryptText(PASS, 'hello vault');
    expect(await decryptText(PASS, blob)).toBe('hello vault');
    const j = await encryptJson(PASS, { a: 1 });
    expect(await decryptJson(PASS, j)).toEqual({ a: 1 });
    expect(PBKDF2_ITERATIONS).toBe(250_000);
  });
  it('rejects wrong passphrase and tampered ciphertext', async () => {
    const blob = await encryptText(PASS, 'secret');
    await expect(decryptText('wrong passphrase!', blob)).rejects.toThrow();
    const tampered = { ...blob, ciphertext: blob.ciphertext.slice(0, -4) + 'AAAA' };
    await expect(decryptText(PASS, tampered)).rejects.toThrow();
  });
  it('uses a fresh IV/salt per encryption', async () => {
    const a = await encryptText(PASS, 'same'); const b = await encryptText(PASS, 'same');
    expect(a.iv).not.toBe(b.iv);
    expect(a.salt).not.toBe(b.salt);
  });
});

describe('VaultStore', () => {
  afterEach(() => { vi.useRealTimers(); });

  it('creates, profiles are isolated, persists only ciphertext', async () => {
    const storage = new MemoryStorage();
    const store = new VaultStore(storage);
    await store.create(PASS);
    const p1 = await store.upsertProfile('Campus Placement', { 'contact.email': 'a@example.com' });
    const p2 = await store.upsertProfile('Job Application', { 'contact.email': 'b@example.com' });
    expect(store.listProfiles()).toHaveLength(2);
    expect(store.getProfile(p1.id)?.values['contact.email']).toBe('a@example.com');
    expect(store.getProfile(p2.id)?.values['contact.email']).toBe('b@example.com');
    const raw = JSON.stringify(await storage.get('formsight_vault_v1'));
    expect(raw).not.toContain('a@example.com'); // ciphertext only
    store.lock();
    await store.unlock(PASS);
    expect(store.getProfile(p1.id)?.values['contact.email']).toBe('a@example.com');
  });

  it('wrong passphrase on unlock throws and leaves vault locked', async () => {
    const store = new VaultStore(new MemoryStorage());
    await store.create(PASS);
    store.lock();
    await expect(store.unlock('nope-nope-nope')).rejects.toThrow();
    expect(store.isUnlocked).toBe(false);
    expect(() => store.listProfiles()).toThrow(/locked/i);
  });

  it('lock clears keys; auto-lock fires', async () => {
    vi.useFakeTimers();
    const store = new VaultStore(new MemoryStorage());
    await store.create(PASS);
    // crypto.subtle awaits run on microtasks; flush with real timers briefly
    vi.useRealTimers();
    await store.loadDemoProfile();
    vi.useFakeTimers();
    store.setAutoLockMs(1000);
    vi.advanceTimersByTime(1001);
    expect(store.isUnlocked).toBe(false);
    expect(() => store.getProfile(DEMO_PROFILE.id)).toThrow(/locked/i);
  });

  it('changePassphrase re-encrypts (old password stops working)', async () => {
    const store = new VaultStore(new MemoryStorage());
    await store.create(PASS);
    await store.upsertProfile('P', { 'contact.email': 'x@example.com' });
    await store.changePassphrase('brand new passphrase 42');
    store.lock();
    await expect(store.unlock(PASS)).rejects.toThrow();
    await store.unlock('brand new passphrase 42');
    expect(store.listProfiles()).toHaveLength(1);
  });

  it('demo profile is synthetic and complete', async () => {
    const store = new VaultStore(new MemoryStorage());
    await store.create(PASS);
    const p = await store.loadDemoProfile();
    expect(p.values['person.full_name']).toBe('Aarav Sharma');
    expect(p.values['contact.email']).toBe('aarav.test@example.com');
    expect(p.values['contact.phone_local_10']).toBe('9876500001');
    expect(Object.keys(p.values).length).toBeGreaterThanOrEqual(60);
  });
});
