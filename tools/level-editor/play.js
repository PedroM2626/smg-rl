'use strict';
// Starts Nebula in the edited stage with only the edited mod on, on a data and save folder of the editor's own.
const fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const wait = ms => new Promise(done => setTimeout(done, ms));

// The game's validator writes one line per finding: f, rule number, 0 for an error, line, column, file, words.
function findings(file) {
  let text;
  try { text = fs.readFileSync(file, 'utf8'); } catch (_) { return null; }
  if (!/^end /m.test(text)) return null;
  return text.split('\n').filter(line => line.startsWith('f\t')).map(line => { const p = line.split('\t'); return { rule: Number(p[1]), error: p[2] === '0', words: (p[6] || '').replace(/^[^:]+: layers\/base\//, '') }; });
}

// The game's folder again, of links to its files, with our own program where the game looks for its converter
// (native/importer.c, overlay.js): converted objects are then kept, and new ones converted side by side.
function mirror(install, importer, to) {
  const stamp = [importer, path.join(install, 'nebula-import.exe')].map(file => { const s = fs.statSync(file); return `${file} ${s.size} ${s.mtimeMs}`; }).join('\n'), mark = path.join(to, 'mirror.txt');
  if (fs.existsSync(mark) && fs.readFileSync(mark, 'utf8') === stamp) return to;
  fs.rmSync(to, { recursive: true, force: true });
  const copy = (from, into) => {
    fs.mkdirSync(into, { recursive: true });
    for (const entry of fs.readdirSync(from, { withFileTypes: true })) {
      const a = path.join(from, entry.name), b = path.join(into, entry.name);
      if (entry.isDirectory()) copy(a, b); else if (entry.name === 'nebula-import.exe') fs.copyFileSync(importer, b); else try { fs.linkSync(a, b); } catch (_) { fs.copyFileSync(a, b); }
    }
  };
  copy(install, to);
  fs.writeFileSync(mark, stamp);
  return to;
}

async function play({ id, install, pak, root, importer, library, build, hidden = false, extra = [] }) {
  const real = path.join(install, 'nebula-import.exe'), ours = importer && library && fs.existsSync(importer) && fs.existsSync(real);
  const home = ours ? mirror(install, importer, path.join(root, 'nebula')) : install;
  const exe = path.join(home, 'NebulaVk.exe'), data = path.join(root, 'data'), saves = path.join(root, 'saves'), log = path.join(root, 'game.log');
  for (const file of [exe, pak]) if (!fs.existsSync(file)) throw new Error(`Nebula is not set up here: ${file} is missing.`);
  if (fs.existsSync(log)) { try { fs.renameSync(log, `${log}.last`); } catch (_) { throw new Error('The game is still open. Close it, then play again.'); } }
  // The last level goes, and the library mod the game puts there, or the game would stop to ask about its code; .cooked,
  // what the game made of its files, stays.
  if (fs.existsSync(path.join(data, 'mods'))) for (const name of fs.readdirSync(path.join(data, 'mods'))) if (name !== '.cooked') fs.rmSync(path.join(data, 'mods', name), { recursive: true, force: true });
  fs.rmSync(saves, { recursive: true, force: true });  // the editor's own save: made new each time by the mod's code
  for (const dir of [path.join(data, 'mods'), saves]) fs.mkdirSync(dir, { recursive: true });
  const built = build(path.join(data, 'mods', id));
  fs.writeFileSync(path.join(data, 'mods.ini'), `[${built.id}]\nenabled=1\norder=0\n[lumakit]\nenabled=0\n`);
  if (!fs.existsSync(path.join(data, 'config.ini'))) fs.writeFileSync(path.join(data, 'config.ini'), 'display_mode=windowed\nwindow_width=1280\nwindow_height=720\naspect=16:9\nframe_generation=off\n');
  const out = fs.openSync(log, 'w');
  const check = path.join(data, 'mods/.cooked/validate', `${built.id}.check`);
  fs.rmSync(check, { force: true });  // what the game found last time says nothing of this level
  const game = spawn(exe, ['--pak', pak, '--saves', saves, '--data', data, '--console-log', '1', '--mod-dev', built.id, '--home', '0', ...hidden ? ['--hidden', '1'] : [], ...extra], { cwd: root, env: { ...process.env, LEVEL_EDITOR_NODE: process.execPath, LEVEL_EDITOR_OVERLAY: path.join(__dirname, 'overlay.js'), LEVEL_EDITOR_IMPORTER: real, LEVEL_EDITOR_LIBRARY: library || '' }, detached: true, stdio: ['ignore', out, out] });
  fs.closeSync(out);
  let failed = null;
  game.on('error', error => { failed = error; });
  game.unref();
  // Changed files are prepared at the first screen, and then the game starts itself again: the second start counts.
  let left = 100;
  for (let preparing = false; left > 0; left--) {
    await wait(200);
    if (failed) throw failed;
    const text = fs.readFileSync(log, 'utf8'), again = text.lastIndexOf('handing over to a new process'), now = text.slice(Math.max(0, again)), found = findings(check);
    if (text.includes('the game is already running')) throw new Error('Nebula is already open. Close it, then play again.');
    const errors = (found || []).filter(f => f.error);
    if (errors.length || text.includes('THIS MOD HAS ERRORS')) throw new Error(`The game refused the level: ${errors.map(e => e.words).join(' · ') || 'see its Mods page'}`);
    const crash = /crash: .*/.exec(now);
    if (crash) { const at = now.slice(0, crash.index).match(/level editor: placing .*/g); throw new Error(`The game closed${at ? ` while it made ${at.at(-1).slice(22).trim()}` : ''}. Its log is ${log}.`); }
    const reached = now.match(/initialize Scene: Game/g)?.length > 1;
    if (found && reached) return { ...built, log, message: 'The game is open in your level.' };
    if (now.includes('mods: preparing their files')) { if (!preparing) left += 900; preparing = true; } else if (preparing && again >= 0) { preparing = false; left = 150; }
    if (game.exitCode && again < 0) throw new Error(`Nebula closed at once (${game.exitCode}). Its log is ${log}.`);
  }
  return { ...built, log, message: 'The game is starting. It has not said yet whether it took the level.' };
}
module.exports = { play, findings };
