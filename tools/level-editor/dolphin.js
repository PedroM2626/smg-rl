'use strict';
// Play for Sunshine: Dolphin runs the player's own disc with the edited stage in place of the disc's, and goes straight
// to it. The disc is not changed; the emulator keeps a folder of its own, apart from the player's.
const fs = require('fs'), path = require('path');
const { spawn } = require('child_process');

const wait = ms => new Promise(done => setTimeout(done, ms));
const word = value => (value >>> 0).toString(16).padStart(8, '0').toUpperCase();

// The main program's sections: [{ at: address in memory, data }]
function sections(dol) {
  const out = [];
  for (let i = 0; i < 18; i++) {
    const from = dol.readUInt32BE(i * 4), at = dol.readUInt32BE(72 + i * 4), size = dol.readUInt32BE(144 + i * 4);
    if (size) out.push({ at, data: dol.subarray(from, from + size) });
  }
  return out;
}

// After its logos the game names the title as the next place and shows the opening. There it is told to make the stage at
// once. The code is found by its shape, so discs of other regions, whose addresses differ, do as well.
//   li r3,15 / li r0,0 / stb r3,18(r31) / stb r0,19(r31) / sth r0,20(r31)
const TITLE = [0x3860000f, 0x38000000, 0x987f0012, 0x981f0013, 0xb01f0014];
//   mr r3,r31 / bl isThereAMovie / clrlwi. r0,r3,24 / beq   : where the game makes a stage
function startPatch(dol, area, episode) {
  for (const { at, data } of sections(dol)) {
    const read = i => data.readUInt32BE(i * 4), words = data.length >> 2, found = [];
    for (let i = 2; i + 5 < words; i++) if (TITLE.every((v, k) => read(i + k) === v)) found.push(i - 2);
    if (found.length !== 1) continue;
    const here = found[0];
    let make = -1;
    for (let i = here - 1; i > here - 128 && i >= 0; i--) if (read(i) === 0x7fe3fb78 && (read(i + 1) & 0xfc000003) >>> 0 === 0x48000001 && read(i + 2) === 0x5460063f && read(i + 3) >>> 16 === 0x4182) { make = i; break; }
    if (make < 0) break;
    const code = [
      0x38600000 | area << 8 | episode,                      // li r3, area and episode
      0xb07f000e, 0xb07f0012,                                // sth r3,14(r31) / sth r3,18(r31): this place, and the next
      0x38000005, 0x981f0008,                                // li r0,5 / stb r0,8(r31): the game is in a stage
      (0x48000000 | (make - here - 5) * 4 & 0x3fffffc) >>> 0, // b: make it
    ];
    return code.map((value, k) => ({ at: at + (here + k) * 4, value, was: read(here + k) }));
  }
  throw new Error('This disc\'s program is not one this editor knows how to start in a stage.');
}

const escape = text => String(text).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);
// The disc as Dolphin is to see it: one file and a few words of memory changed.
function patchFile({ gameId, scene, patch }) {
  return `<wiidisc version="1">
<id game="${escape(gameId.slice(0, 4))}"/>
<options><section name="Level"><option name="Level" default="1"><choice name="On"><patch id="level"/></choice></option></section></options>
<patch id="level">
<file disc="/data/scene/${escape(scene)}.szs" external="/${escape(scene)}.szs"/>
${patch.map(p => `<memory offset="0x${word(p.at)}" value="${word(p.value)}" original="${word(p.was)}"/>`).join('\n')}
</patch>
</wiidisc>
`;
}

const ini = groups => Object.entries(groups).map(([name, values]) => `[${name}]\n${Object.entries(values).map(([k, v]) => `${k} = ${v}`).join('\n')}\n`).join('\n');

// The emulator's own folder: the player's buttons and picture settings are copied once, the rest is ours.
function profile(folder, owner) {
  const config = path.join(folder, 'Config');
  fs.mkdirSync(config, { recursive: true });
  for (const name of ['GCPadNew.ini', 'GFX.ini', 'Hotkeys.ini']) if (!fs.existsSync(path.join(config, name)) && owner && fs.existsSync(path.join(owner, 'Config', name))) fs.copyFileSync(path.join(owner, 'Config', name), path.join(config, name));
  const main = path.join(config, 'Dolphin.ini');
  if (!fs.existsSync(main)) fs.writeFileSync(main, ini({
    Interface: { ConfirmStop: 'False', UsePanicHandlers: 'True' }, Display: { RenderToMain: 'False', RenderWindowWidth: 1280, RenderWindowHeight: 960 },
    Core: { SkipIPL: 'True', SIDevice0: 6, SlotA: 8, SlotB: 255, EnableCheats: 'False' }, Analytics: { Enabled: 'False', PermissionAsked: 'True' }, AutoUpdate: { UpdateTrack: '' } }));
}

// Writes what Dolphin opens and returns its path. `dol`: the disc's program; `data`: the edited scene archive.
function write({ disc, gameId, scene, area, episode, data, dol, root }) {
  const patch = startPatch(dol, area, episode), files = path.join(root, 'level');
  fs.rmSync(files, { recursive: true, force: true });
  fs.mkdirSync(files, { recursive: true });
  fs.writeFileSync(path.join(files, `${scene}.szs`), data);
  fs.writeFileSync(path.join(files, 'level.xml'), patchFile({ gameId, scene, patch }));
  const start = path.join(files, 'level.json');
  fs.writeFileSync(start, JSON.stringify({ type: 'dolphin-game-mod-descriptor', version: 1, 'base-file': disc.replace(/\\/g, '/'), 'display-name': 'Level editor',
    riivolution: { patches: [{ xml: 'level.xml', root: '.', options: [{ 'section-name': 'Level', 'option-name': 'Level', choice: 1 }] }] } }, null, 1));
  return start;
}

async function play({ dolphin, owner, root, ...level }) {
  if (!dolphin || !fs.existsSync(dolphin)) throw new Error('Set dolphin in .local/level-editor/settings.json to your Dolphin.exe.');
  const start = write({ root, ...level }), user = path.join(root, 'user');
  profile(user, owner);
  const game = spawn(dolphin, ['--batch', '--user', user, '--exec', start], { cwd: root, detached: true, stdio: 'ignore' });
  let failed = null;
  game.on('error', error => { failed = error; });
  game.unref();
  await wait(2500);
  if (failed) throw failed;
  if (game.exitCode !== null) throw new Error(`Dolphin closed at once (${game.exitCode}).`);
  return { pid: game.pid, message: 'Dolphin is opening your level: it comes after the logos.' };
}

module.exports = { play, write, startPatch, patchFile, sections };
