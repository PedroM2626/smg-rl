'use strict';
// Serves the editor to this computer only. See README.md for the folders it reads.
const http = require('http'), fs = require('fs'), path = require('path');
const { encode } = require('./public/wire.js');
const { page, editorScript } = require('./page');
const { Galaxy, modId } = require('./galaxy');
const { play } = require('./play');
const dolphin = require('./dolphin'), emulator = require('./emulator');

const ROOT = path.resolve(__dirname, '../..'), LOCAL = path.join(ROOT, '.local');
function settings() {
  const home = path.join(LOCAL, 'level-editor'), file = path.join(home, 'settings.json');
  let saved = {};
  try { saved = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (error) { if (error.code !== 'ENOENT') throw new Error(`${file}: ${error.message}`); }
  return { home, port: 8765, launcher: path.join(LOCAL, 'sms-launcher-src'), galaxyFiles: '', galaxy2Files: '', library: path.join(home, 'library'), sunshineDisc: '', dolphin: '', dolphinFolder: path.join(process.env.APPDATA || home, 'Dolphin Emulator'), sm64Rom: '', sm64Source: '', mupen64plus: '', sm64dsRom: '', desmume: '', nebulaSource: path.join(LOCAL, 'nebula-release-src'),
    nebulaInstall: path.join(LOCAL, 'nebula-portable/versions/2.0.0'), nebulaPak: path.join(LOCAL, 'nebula-portable/content/game.pak'), ...saved };
}

const slug = name => String(name || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'level';
const free = make => { for (let n = 1; ; n++) { const at = make(n > 1 ? `-${n}` : ''); if (!fs.existsSync(at)) return at; } };

// What Galaxy 1's engine could not take of a Galaxy 2 stage, in one sentence.
const leftOut = list => list?.length ? ` Left out, for Galaxy 1's engine has nothing like them: ${list.reduce((n, o) => n + o.count, 0)} objects of ${list.length} kinds (${list.slice(0, 4).map(o => o.name).join(', ')}${list.length > 4 ? '…' : ''}).` : '';

function createApp(config) {
  const games = {}, cache = path.join(config.home, 'cache'), exports = path.join(config.home, 'exports');
  const open = {
    galaxy: () => { if (!config.galaxyFiles) throw new Error('Set galaxyFiles in .local/level-editor/settings.json to the folder with the extracted StageData and ObjectData.'); return new Galaxy({ launcher: config.launcher, files: config.galaxyFiles, files2: config.galaxy2Files, nebulaSource: config.nebulaSource, nebulaInstall: config.nebulaInstall, cache }); },
    sunshine: () => { if (!config.sunshineDisc) throw new Error('Set sunshineDisc in .local/level-editor/settings.json to your Super Mario Sunshine disc image.'); const { Sunshine } = require('./sunshine'); fs.mkdirSync(cache, { recursive: true }); return new Sunshine({ launcher: config.launcher, disc: config.sunshineDisc, cache }); },
    sm64: () => { if (!config.sm64Rom) throw new Error('Set sm64Rom in .local/level-editor/settings.json to your own Super Mario 64 ROM.'); const { Sm64 } = require('./sm64'); return new Sm64({ rom: config.sm64Rom, source: config.sm64Source }); },
    sm64ds: () => { if (!config.sm64dsRom) throw new Error('Set sm64dsRom in .local/level-editor/settings.json to your own Super Mario 64 DS ROM.'); const { Sm64ds } = require('./sm64ds'); return new Sm64ds({ rom: config.sm64dsRom }); },
  };
  const lib = game => games[game] ||= open[game]();
  const code = path.join(config.home, 'editor_mod.dll');
  const levelsDir = game => path.join(config.home, 'levels', game);
  const levelFile = (game, file) => { const at = path.resolve(String(file || '')); if (path.dirname(at) !== path.resolve(levelsDir(game)) || !at.endsWith('.json')) throw new Error('That level is not in the editor\'s folder.'); return at; };
  const checked = (game, input) => {
    if (!input || input.format !== 'sms-world') throw new Error('This is not a level of this editor.');
    if ((input.game || 'sunshine') !== game) throw new Error(`This level is for Super Mario ${{ galaxy: 'Galaxy', sm64: '64', sm64ds: '64 DS' }[input.game] || 'Sunshine'}.`);
    if (game === 'sunshine') return lib(game).clean(input);
    lib(game).known(input.base);
    return { ...input, name: String(input.name || 'My level').slice(0, 60) };
  };

  // What the page may ask for, by game: the launcher's own calls, and Galaxy's tables and physics.
  const calls = {
    games: () => ({ galaxy: Boolean(config.galaxyFiles), sunshine: Boolean(config.sunshineDisc), sm64: Boolean(config.sm64Rom), sm64ds: Boolean(config.sm64dsRom) }),
    levels: g => lib(g).levels(), catalog: g => lib(g).catalog(), load: (g, scene) => lib(g).load(scene), model: (g, ref) => lib(g).model(ref),
    budget: (g, p, episode) => g !== 'sunshine' ? {} : lib(g).budget(p, episode),
    textures: (g, base, list) => g !== 'sunshine' ? [] : lib(g).textures(base, list), models: (g, base, list) => g !== 'sunshine' ? [] : lib(g).models(base, list),
    retexturable: (g, ref) => g !== 'sunshine' ? [] : lib(g).retexturable(ref), stagePlan: (g, p) => g !== 'sunshine' ? { room: null, stages: [] } : lib(g).stagePlan(p),
    properties: (g, id) => lib(g).properties(id), tableList: (g, scene) => lib('galaxy').tableList(scene), table: (g, at) => lib('galaxy').gameTable(at), physics: () => lib('galaxy').facts.physics,
    save(g, input) {
      const { file: _, ...project } = checked(g, input);
      fs.mkdirSync(levelsDir(g), { recursive: true });
      let file = null;
      try { file = input.file && levelFile(g, input.file); } catch (_) { /* saved elsewhere: a new file here */ }
      file ||= free(n => path.join(levelsDir(g), `${slug(project.name)}${n}.json`));
      fs.writeFileSync(`${file}.new`, JSON.stringify({ ...project, savedAt: new Date().toISOString() }, null, 1));
      fs.renameSync(`${file}.new`, file);
      return { file };
    },
    projects(g) {
      if (!fs.existsSync(levelsDir(g))) return [];
      return fs.readdirSync(levelsDir(g)).filter(name => name.endsWith('.json')).flatMap(name => {
        const file = path.join(levelsDir(g), name);
        try { const p = JSON.parse(fs.readFileSync(file, 'utf8')); return [{ file, name: p.name, base: p.base, savedAt: p.savedAt }]; } catch (_) { return []; }
      }).sort((a, b) => String(b.savedAt).localeCompare(String(a.savedAt)));
    },
    open: (g, file) => { const at = levelFile(g, file); return { ...checked(g, JSON.parse(fs.readFileSync(at, 'utf8'))), file: at }; },
    import: (g, project) => { const { file: _, ...rest } = checked(g, project); return rest; },
    delete: (g, file) => { fs.rmSync(levelFile(g, file), { force: true }); },
    export(g, input, kind) {
      const { file: _, ...project } = checked(g, input);
      fs.mkdirSync(exports, { recursive: true });
      if (kind === 'project') { const at = free(n => path.join(exports, `${slug(project.name)}${n}.json`)); fs.writeFileSync(at, JSON.stringify(project, null, 1)); return { file: at, message: `Exported ${at}` }; }
      if (g === 'galaxy') {
        const built = lib(g).buildMod(project, free(n => path.join(exports, `${modId(project.name)}${n}`)), { code });
        return { file: built.folder, message: `Exported ${built.folder} (${built.tables} tables, ${built.numbers} of Mario's numbers). Copy it to Nebula's mods folder and turn it on.${leftOut(built.left)}${built.brought ? ' It holds files of your Galaxy 2 disc: keep it to yourself.' : ''}` };
      }
      const { name, data } = lib(g).file(project, kind), dir = free(n => path.join(exports, `${slug(project.name)}${n}`));
      fs.mkdirSync(dir);
      fs.writeFileSync(path.join(dir, name), data);
      return { file: path.join(dir, name), message: `Exported ${path.join(dir, name)}` };
    },
    async play(g, input, scenario, character) {
      if (g === 'sunshine') return dolphin.play({ dolphin: config.dolphin, owner: config.dolphinFolder, root: path.join(config.home, 'play-sunshine'), ...lib(g).playable(checked(g, input)) });
      if (g === 'sm64' || g === 'sm64ds') {
        const program = g === 'sm64' ? config.mupen64plus : config.desmume, rom = lib(g).build(checked(g, input), { play: { star: scenario, character } });
        return emulator[g === 'sm64' ? 'playN64' : 'playDs']({ program, root: path.join(config.home, `play-${g}`), rom });
      }
      const project = checked(g, input), galaxy = lib(g);
      if (!galaxy.isGalaxy(project.base)) throw new Error('A zone is part of a galaxy: open the galaxy it is in to play it.');
      const started = await play({ id: modId(project.name), install: config.nebulaInstall, pak: config.nebulaPak, importer: path.join(config.home, 'importer.exe'), library: config.library, root: path.join(config.home, 'play'), build: folder => galaxy.buildMod(project, folder, { code, play: { stage: project.base, scenario: Number.isInteger(scenario) && scenario > 0 ? scenario : 1, character } }) });
      return { ...started, message: started.message + leftOut(started.left) };
    },
  };

  const TYPES = { '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2' };
  const three = [path.join(config.launcher, 'node_modules/three/build'), path.join(config.home, 'three')];
  function asset(url) {
    const within = (dir, name) => { const at = path.resolve(dir, `.${path.sep}${name}`); return at.startsWith(path.resolve(dir) + path.sep) && fs.existsSync(at) && fs.statSync(at).isFile() ? at : null; };
    if (url.startsWith('/public/')) return within(path.join(__dirname, 'public'), url.slice(8));
    if (url.startsWith('/src/')) return within(path.join(config.launcher, 'src'), url.slice(5));
    if (url.startsWith('/node_modules/three/build/')) return three.map(dir => within(dir, url.slice(26))).find(Boolean) || null;
    return null;
  }

  return http.createServer(async (request, response) => {
    const send = (status, type, body) => { response.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
      'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'" }); response.end(body); };
    try {
      // only pages of this server: another site cannot name this host or send this header
      if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/.test(request.headers.host || '')) return send(403, 'text/plain', 'Only on this computer.');
      const url = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
      if (request.method === 'POST' && url.startsWith('/api/')) {
        if (request.headers['x-level-editor'] !== '1') return send(403, 'text/plain', 'Only from the editor.');
        const [game, name] = url.slice(5).split('/'), chunks = [];
        let size = 0;
        for await (const chunk of request) { size += chunk.length; if (size > 256e6) return send(413, 'text/plain', 'Too big.'); chunks.push(chunk); }
        if (!Object.hasOwn(open, game) || !Object.hasOwn(calls, name)) return send(404, 'text/plain', 'No such call.');
        try { return send(200, 'application/octet-stream', Buffer.from(encode(await calls[name](game, ...JSON.parse(Buffer.concat(chunks).toString('utf8') || '[]')) ?? null))); }
        catch (error) { console.error(`${game} ${name}: ${error.stack || error}`); return send(400, 'text/plain; charset=utf-8', error.message || String(error)); }
      }
      if (request.method !== 'GET') return send(405, 'text/plain', 'No.');
      if (url === '/') return send(200, 'text/html; charset=utf-8', page(config.launcher));
      if (url === '/src/world-editor.js') return send(200, TYPES['.js'], editorScript(fs.readFileSync(path.join(config.launcher, 'src/world-editor.js'), 'utf8')));
      const file = asset(url);
      return file ? send(200, TYPES[path.extname(file)] || 'application/octet-stream', fs.readFileSync(file)) : send(404, 'text/plain', 'Not found.');
    } catch (error) { console.error(error); if (!response.headersSent) send(500, 'text/plain; charset=utf-8', error.message || String(error)); }
  });
}

if (require.main === module) {
  const config = settings();
  createApp(config).listen(config.port, '127.0.0.1', () => console.log(`Level editor: http://127.0.0.1:${config.port}`));
}
module.exports = { createApp, settings };
