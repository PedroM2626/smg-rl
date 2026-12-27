'use strict';
// Starts the player's emulator on an edited cartridge, away from the page: closing the editor leaves the game open.
const fs = require('fs'), path = require('path');
const { spawn } = require('child_process');

async function start(program, args, { name, setting, cwd = path.dirname(program), wait = 1500 }) {
  if (!program || !fs.existsSync(program)) throw new Error(`Set ${setting} in .local/level-editor/settings.json to your ${name}.`);
  const game = spawn(program, args, { cwd, detached: true, stdio: 'ignore' });
  let failed = null;
  game.on('error', error => { failed = error; });
  game.unref();
  await new Promise(done => setTimeout(done, wait));
  if (failed) throw failed;
  if (game.exitCode !== null) throw new Error(`${name} closed at once (${game.exitCode}).`);
  return game.pid;
}

// Mupen64Plus, with settings and saves of its own under `root`.
async function playN64({ program, root, rom }) {
  const config = path.join(root, 'config'), saves = path.join(root, 'save'), file = path.join(root, 'level.z64');
  for (const dir of [config, saves]) fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(file, rom);
  const pid = await start(program, ['--windowed', '--resolution', '960x720', '--configdir', config, '--set', `Core[SaveSRAMPath]=${saves}`, file], { name: 'mupen64plus-ui-console.exe', setting: 'mupen64plus' });
  return { pid, message: 'Mupen64Plus is opening your level. On the keyboard: arrows walk, Shift jumps, Ctrl hits, Z crouches, Enter pauses, I J K L turn the camera.' };
}

// DeSmuME, which keeps saves next to its program: the level's cartridge has a name of its own, so no game of yours is touched.
async function playDs({ program, root, rom }) {
  const file = path.join(root, 'level-editor.nds');
  fs.mkdirSync(root, { recursive: true });
  try { fs.writeFileSync(file, rom); } catch (error) { throw new Error(error.code === 'EBUSY' || error.code === 'EPERM' ? 'Close the DeSmuME that is playing a level first.' : error.message); }
  const pid = await start(program, [file], { name: 'DeSmuME.exe', setting: 'desmume' });
  return { pid, message: 'DeSmuME is opening your level. It uses your own keys: Config, Control Config shows them.' };
}

module.exports = { start, playN64, playDs };
