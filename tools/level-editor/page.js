'use strict';
// The launcher's World editor page, made to stand on its own: its markup, style and script are taken from the
// launcher's source as it is, with the few changes Galaxy needs made to the script as it is served.
const fs = require('fs'), path = require('path');

// [what the launcher has, what the editor runs]. Each must be there exactly once, so a launcher update that
// changes one of these lines stops with its name instead of misbehaving.
const CHANGES = [
  // an object keeps its changed properties when it is moved
  ['else project.edits[id] = { transform };', 'else project.edits[id] = { ...project.edits[id], transform };'],
  // copies keep them too
  ['model: object.model, note: object.note, name: object.name, transform: cloneTransform(object.transform) } };', 'model: object.model, note: object.note, name: object.name, ...window.smsGalaxy.carried(object, project), transform: cloneTransform(object.transform) } };'],
  ['model: object.model, note: object.note, transform: t };', 'model: object.model, note: object.note, ...window.smsGalaxy.carried(object, project), transform: t };'],
  // Galaxy's projects have table and physics changes
  ["retextures: {}, wires: [], sun: '' };", "retextures: {}, wires: [], sun: '', ...(levels.game === 'galaxy' ? { game: 'galaxy', tables: {}, physics: {} } : window.smsGalaxy.plain ? { game: levels.game } : {}) };"],
  ["project.wires = []; project.sun = '';", "project.wires = []; project.sun = ''; if (levels.game === 'galaxy') { project.tables = {}; project.physics = {}; }"],
  // what the Show menu and the star filter leave out
  ['if (hiddenIds().has(object.id)) return false;', 'if (hiddenIds().has(object.id) || window.smsGalaxy.hides(object)) return false;'],
  ['const every = objects().filter(object => object.transform), all', 'const every = objects().filter(object => object.transform && !window.smsGalaxy.hides(object)), all'],
  // things stand on the surface they are put on, whichever way it faces
  ['rotation: [0, ghostYaw, 0], scale: [...(item.scale || [1, 1, 1])] } };', "rotation: levels.game === 'galaxy' ? window.smsGalaxy.standing(hit.normal, ghostYaw) : [0, ghostYaw, 0], scale: [...(item.scale || [1, 1, 1])] } };"],
  ['ghost.rotation.set(0, ghostYaw * DEG, 0); ghost.scale', "ghost.rotation.set(...(levels.game === 'galaxy' ? window.smsGalaxy.standing(hit.normal, ghostYaw) : [0, ghostYaw, 0]).map(v => v * DEG), 'ZYX'); ghost.scale"],
  // planets, ground and sky are moved by their arrows only, not by dragging them
  ['    if (picked) {\n      const object = objectById(picked.id);', '    if (picked && !objectById(picked.id)?.fixed) {\n      const object = objectById(picked.id);'],
  // Sunshine's own: plain levels, stages with only their ground, the fly-in points
  ['  select.append(fresh);', "  if (!window.smsGalaxy.plain) select.append(fresh);"],
  ['for (const scene of world.scenes) group.append(new Option(levels.scenes[scene].label, scene), new Option(', "for (const scene of world.scenes) if (window.smsGalaxy.plain) group.append(new Option(levels.scenes[scene].label, scene)); else group.append(new Option(levels.scenes[scene].label, scene), new Option("],
  ['catalogBase = withFlyInPoints(withStagePieces(await window.sms.worldCatalog()));', "catalogBase = window.smsGalaxy.plain ? await window.sms.worldCatalog() : withFlyInPoints(withStagePieces(await window.sms.worldCatalog()));"],
  ['function renderInspector() {', 'function renderInspector() {\n  window.smsGalaxy.inspect();'],
];
const EXPORTS = `
window.smsEditor = {
  get level() { return level; }, get levels() { return levels; }, get project() { return project; }, get dirty() { return dirty; }, get selected() { return selected && level ? objectById(selected) : null; },
  change, flash, refresh() { syncScene(); renderOutline(); },
};
`;

function editorScript(source) {
  let out = source.replace(/\r\n/g, '\n');
  for (const [from, to] of CHANGES) {
    if (out.split(from).length !== 2) throw new Error(`The launcher's world-editor.js has changed: this line is not there exactly once: ${from.slice(0, 90)}`);
    out = out.replace(from, () => to);
  }
  return out + EXPORTS;
}

const GALAXY_TOOLS = `<div class="gx-tools gx-only">
  <label class="world-level-picker gx-ds"><span>Play as</span><select id="gx-character" aria-label="Who plays"><option>Mario</option><option>Luigi</option><option>Wario</option><option>Yoshi</option></select></label>
  <label class="world-level-picker"><span>Star</span><select id="gx-star" aria-label="Show the layers of one star"></select></label>
  <button id="gx-show" class="subtle gx-galaxy" popovertarget="gx-show-menu">Show</button>
  <button id="gx-tables" class="subtle gx-galaxy" title="Every table of this stage and of the whole game: stars, cameras, lights, rails, object settings">Tables</button>
  <button id="gx-physics" class="subtle gx-galaxy" title="Mario's own numbers: jumps, speeds, gravity">Mario's physics</button>
  <div id="gx-show-menu" class="world-menu" popover></div>
</div>`;
const PROPERTIES = '<div id="gx-properties" class="gx-only"></div>';
const DIALOG = `<dialog id="gx-dialog"><div class="gx-dialog-head"><h2 id="gx-dialog-title"></h2><input id="gx-dialog-search" class="world-search" type="search" spellcheck="false"><button id="gx-dialog-close" class="subtle">Close</button></div>
<div class="gx-dialog-body"><div id="gx-dialog-list"></div><div id="gx-dialog-main"></div></div></dialog>`;

function page(launcher) {
  const html = fs.readFileSync(path.join(launcher, 'src/index.html'), 'utf8').replace(/\r\n/g, '\n');
  const from = html.indexOf('<section id="world-editor"'), to = html.indexOf('</section>', from);
  if (from < 0 || to < 0) throw new Error('The launcher\'s page has no World editor.');
  const put = (text, mark, added) => { if (text.split(mark).length !== 2) throw new Error(`The launcher's World editor page has changed: ${mark}`); return text.replace(mark, () => added); };
  let section = html.slice(from, to + 10);
  section = put(section, '<span class="world-toolbar-spacer"></span>', `${GALAXY_TOOLS}<span class="world-toolbar-spacer"></span>`);
  section = put(section, '<div id="world-piece-fields"', `${PROPERTIES}<div id="world-piece-fields"`);
  section = put(section, '<div id="world-export-menu" class="world-menu world-export-menu" popover>', `<div id="world-export-menu" class="world-menu world-export-menu" popover>
    <button class="world-menu-item gx-galaxy" data-world-export="mod"><strong>Nebula mod (folder)</strong><small>Table patches Nebula loads over your own game. Nothing of the game is in it.</small></button>
    <button class="world-menu-item gx-rom" data-world-export="rom"><strong>Whole ROM</strong><small>Your own cartridge with the level in it, for any emulator. It holds the whole game: keep it to yourself.</small></button>`);
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mario level editor</title>
<link rel="stylesheet" href="/src/style.css"><link rel="stylesheet" href="/public/editor.css"></head><body>
<header class="gx-header"><strong>Mario level editor</strong><div class="gx-games" role="group" aria-label="Game"><button data-game="galaxy">Super Mario Galaxy</button><button data-game="sunshine">Super Mario Sunshine</button><button data-game="sm64">Super Mario 64</button><button data-game="sm64ds">Super Mario 64 DS</button></div><span id="gx-notice"></span></header>
<main>${section.replace(' hidden>', '>')}</main>${DIALOG}
<script src="/public/wire.js"></script><script src="/public/shim.js"></script><script src="/src/world-build.js"></script><script src="/public/galaxy-panel.js"></script><script type="module" src="/src/world-editor.js"></script></body></html>`;
}
module.exports = { page, editorScript };
