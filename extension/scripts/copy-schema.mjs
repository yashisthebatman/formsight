// Copies the single-source-of-truth schema into the extension bundle input.
// A unit test asserts the copy is byte-identical to schema/canonical_fields.json.
import { copyFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(here, '../../schema/canonical_fields.json');
const dst = resolve(here, '../src/shared/canonical_fields.json');
mkdirSync(dirname(dst), { recursive: true });
copyFileSync(src, dst);
console.log(`[copy-schema] ${src} -> ${dst}`);
