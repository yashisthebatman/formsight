import { createServer, type Server } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, extname } from 'node:path';

export interface FixtureServers {
  origin: string;
  altOrigin: string;
  close: () => Promise<void>;
}

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json',
  '.png': 'image/png',
};

async function listen(server: Server): Promise<number> {
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const addr = server.address();
  return typeof addr === 'object' && addr ? addr.port : 0;
}

/**
 * Localhost-only static servers for fixtures (test harness only — the
 * extension itself makes zero network requests). The alt origin exists so
 * the cross-origin iframe fixture has a genuinely different origin.
 */
export async function startFixtureServers(): Promise<FixtureServers> {
  const fixturesDir = resolve(__dirname, '../fixtures');
  let altPort = 0;
  const alt = createServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end('<!doctype html><title>alt origin</title><p>cross-origin frame</p>');
  });
  altPort = await listen(alt);
  const altOrigin = `http://127.0.0.1:${altPort}`;

  const main = createServer(async (req, res) => {
    try {
      const url = new URL(req.url ?? '/', 'http://127.0.0.1');
      const name = decodeURIComponent(url.pathname.replace(/^\//, ''));
      if (name === 'favicon.ico') { res.writeHead(204); res.end(); return; }
      if (!name || name.includes('..')) { res.writeHead(400); res.end('bad path'); return; }
      let body = await readFile(resolve(fixturesDir, name));
      if (name.endsWith('.html')) {
        body = Buffer.from(body.toString('utf-8').replaceAll('__ALT_ORIGIN__', altOrigin));
      }
      res.writeHead(200, { 'content-type': MIME[extname(name)] ?? 'application/octet-stream' });
      res.end(body);
    } catch {
      res.writeHead(404); res.end('not found');
    }
  });
  const port = await listen(main);
  return {
    origin: `http://127.0.0.1:${port}`,
    altOrigin,
    close: async () => {
      await new Promise<void>((r) => main.close(() => r()));
      await new Promise<void>((r) => alt.close(() => r()));
    },
  };
}
