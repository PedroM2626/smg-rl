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

async function play({ id, install, pak, root, build, hidden = false, extra = [] }) {
  const exe = path.join(install, 'NebulaVk.exe'), data = path.join(root, 'data'), saves = path.join(root, 'saves'), log = path.join(root, 'game.log');
  for (const file of [exe, pak]) if (!fs.existsSync(file)) throw new Error(`Nebula is not set up here: ${file} is missing.`);
  if (fs.existsSync(log)) { try { fs.renameSync(log, `${log}.last`); } catch (_) { throw new Error('The game is still open. Close it, then play again.'); } }
  fs.rmSync(path.join(data, 'mods'), { recursive: true, force: true });
  fs.rmSync(saves, { recursive: true, force: true });  // the editor's own save: made new each time by the mod's code
  for (const dir of [path.join(data, 'mods'), saves]) fs.mkdirSync(dir, { recursive: true });
  const built = build(path.join(data, 'mods', id));
  fs.writeFileSync(path.join(data, 'mods.ini'), `[${built.id}]\nenabled=1\norder=0\n`);
  if (!fs.existsSync(path.join(data, 'config.ini'))) fs.writeFileSync(path.join(data, 'config.ini'), 'display_mode=windowed\nwindow_width=1280\nwindow_height=720\naspect=16:9\nframe_generation=off\n');
  const out = fs.openSync(log, 'w');
  const game = spawn(exe, ['--pak', pak, '--saves', saves, '--data', data, '--console-log', '1', '--mod-dev', built.id, ...hidden ? ['--hidden', '1'] : [], ...extra], { cwd: root, detached: true, stdio: ['ignore', out, out] });
  fs.closeSync(out);
  let failed = null;
  game.on('error', error => { failed = error; });
  game.unref();
  const check = path.join(data, 'mods/.cooked/validate', `${built.id}.check`);
  for (let i = 0; i < 100; i++) {
    await wait(200);
    if (failed) throw failed;
    const text = fs.readFileSync(log, 'utf8'), found = findings(check);
    if (text.includes('the game is already running')) throw new Error('Nebula is already open. Close it, then play again.');
    const errors = (found || []).filter(f => f.error);
    if (errors.length || text.includes('THIS MOD HAS ERRORS')) throw new Error(`The game refused the level: ${errors.map(e => e.words).join(' · ') || 'see its Mods page'}`);
    if (found && text.includes(`${built.id} (mod.dll) started`)) return { ...built, log, message: 'The game is open in your level.' };
    if (game.exitCode) throw new Error(`Nebula closed at once (${game.exitCode}). Its log is ${log}.`);
  }
  return { ...built, log, message: 'The game is starting. It has not said yet whether it took the level.' };
}
module.exports = { play, findings };
