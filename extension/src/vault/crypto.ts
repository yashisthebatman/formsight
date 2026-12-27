/**
 * AES-256-GCM vault cryptography (Web Crypto).
 * Key: PBKDF2-HMAC-SHA256, 250_000 iterations, random 16-byte salt.
 * Each encryption: fresh random 12-byte IV. Only {salt, iv, ciphertext}
 * (base64) is ever persisted — never key material, never plaintext.
 */
export const PBKDF2_ITERATIONS = 250_000;

export interface EncryptedBlob {
  version: 1;
  salt: string;
  iv: string;
  ciphertext: string;
}

const enc = new TextEncoder();
const dec = new TextDecoder();

export function bytesToBase64(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function deriveKey(passphrase: string, salt: Uint8Array): Promise<CryptoKey> {
  const material = await crypto.subtle.importKey('raw', enc.encode(passphrase), 'PBKDF2', false, ['deriveKey']);
  return crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt: salt as BufferSource, iterations: PBKDF2_ITERATIONS, hash: 'SHA-256' },
    material,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt'],
  );
}

export async function encryptText(passphrase: string, plaintext: string): Promise<EncryptedBlob> {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(passphrase, salt);
  const ct = await crypto.subtle.encrypt({ name: 'AES-GCM', iv: iv as BufferSource }, key, enc.encode(plaintext));
  return {
    version: 1,
    salt: bytesToBase64(salt),
    iv: bytesToBase64(iv),
    ciphertext: bytesToBase64(new Uint8Array(ct)),
  };
}

export async function decryptText(passphrase: string, blob: EncryptedBlob): Promise<string> {
  if (blob.version !== 1) throw new Error('Unsupported vault version');
  const key = await deriveKey(passphrase, base64ToBytes(blob.salt));
  const pt = await crypto.subtle.decrypt(
    { name: 'AES-GCM', iv: base64ToBytes(blob.iv) as BufferSource },
    key,
    base64ToBytes(blob.ciphertext) as BufferSource,
  );
  return dec.decode(pt);
}

export async function encryptJson<T>(passphrase: string, data: T): Promise<EncryptedBlob> {
  return encryptText(passphrase, JSON.stringify(data));
}

export async function decryptJson<T>(passphrase: string, blob: EncryptedBlob): Promise<T> {
  return JSON.parse(await decryptText(passphrase, blob)) as T;
}
