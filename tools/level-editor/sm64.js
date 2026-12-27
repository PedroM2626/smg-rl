'use strict';
// Super Mario 64 (American cartridge): reads its courses from the player's own ROM and writes an edited ROM.
// Names of behaviours come from a local checkout of the decompilation, when there is one; nothing of it is kept here.
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const { Mesh, unpackMio0, packMio0, checksum, drawList } = require('./n64');
const { place, same, join } = require('./mesh');
const { matrix, angles, product } = require('./formats');

const ROM = '9bef1128717f958171a4afac3ed78ee2bb4e86ce';
const AT = { table: 0x2abca0, tableEnd: 0x2ac6b0, behaviours: 0x219e00, behavioursEnd: 0x21f4c0, macros: 0xec7e0, macroCount: 366, specials: 0xed350, common: 0x108a40, first: 0x108a1c, boot: 0x108a20, acts: 0x2a6240, saved: 0x34e44, moves: 0x4ec000, standing: 0xc5, wings: 0x0401ca00 };
// number: [id, name, group]
const LEVELS = {
  9: ['bob', 'Bob-omb Battlefield', 'course'], 24: ['wf', "Whomp's Fortress", 'course'], 12: ['jrb', 'Jolly Roger Bay', 'course'], 5: ['ccm', 'Cool, Cool Mountain', 'course'], 4: ['bbh', "Big Boo's Haunt", 'course'],
  7: ['hmc', 'Hazy Maze Cave', 'course'], 22: ['lll', 'Lethal Lava Land', 'course'], 8: ['ssl', 'Shifting Sand Land', 'course'], 23: ['ddd', 'Dire, Dire Docks', 'course'], 10: ['sl', "Snowman's Land", 'course'],
  11: ['wdw', 'Wet-Dry World', 'course'], 36: ['ttm', 'Tall, Tall Mountain', 'course'], 13: ['thi', 'Tiny-Huge Island', 'course'], 14: ['ttc', 'Tick Tock Clock', 'course'], 15: ['rr', 'Rainbow Ride', 'course'],
  17: ['bitdw', 'Bowser in the Dark World', 'bowser'], 30: ['bowser1', 'Bowser in the Dark World: fight', 'bowser'], 19: ['bitfs', 'Bowser in the Fire Sea', 'bowser'], 33: ['bowser2', 'Bowser in the Fire Sea: fight', 'bowser'],
  21: ['bits', 'Bowser in the Sky', 'bowser'], 34: ['bowser3', 'Bowser in the Sky: fight', 'bowser'],
  27: ['pss', "The Princess's Secret Slide", 'secret'], 28: ['cotmc', 'Cavern of the Metal Cap', 'secret'], 29: ['totwc', 'Tower of the Wing Cap', 'secret'], 18: ['vcutm', 'Vanish Cap Under the Moat', 'secret'], 31: ['wmotr', 'Wing Mario over the Rainbow', 'secret'], 20: ['sa', 'The Secret Aquarium', 'secret'],
  16: ['grounds', 'Castle grounds', 'castle'], 6: ['castle', 'Inside the castle', 'castle'], 26: ['courtyard', 'Castle courtyard', 'castle'],
};
const WORLDS = [['course', 'Courses'], ['bowser', 'Bowser'], ['secret', 'Secret courses'], ['castle', 'The castle']];
const CATEGORIES = [['items', 'Coins, stars & items'], ['enemies', 'Enemies'], ['bosses', 'Bosses'], ['npcs', 'Characters'], ['interactive', 'Platforms & switches'], ['decorations', 'Scenery'], ['effects', 'Sounds & effects'], ['markers', 'Warps & starts']].map(([id, label]) => ({ id, label }));
const COMMON = new Set([2, 3, 4, 0x13, 0x15, 0x16, 0x17]);  // what every course has loaded
const FORCE = new Set([0x0e, 0x24, 0x25, 0x27, 0x2c, 0x2d]);  // ground with one more number to a triangle

const humanize = name => name.replace(/^bhv/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
const word = (v, n = 8) => (v >>> 0).toString(16).padStart(n, '0');
// The game turns things about z, then x, then y; the page about x, then y, then z.
const fromZxy = ([x, y, z]) => x || z ? angles(product(matrix([0, y, 0]), product(matrix([x, 0, 0]), matrix([0, 0, z])))) : [0, y, 0];
function toZxy(turn) {
  const m = matrix(turn), x = Math.asin(Math.max(-1, Math.min(1, -m[1][2]))), deg = v => v * 180 / Math.PI;
  if (Math.abs(m[1][2]) > 0.99999) return [deg(x), deg(Math.atan2(-m[2][0], m[0][0])), 0];
  return [deg(x), deg(Math.atan2(m[0][2], m[2][2])), deg(Math.atan2(m[1][0], m[1][1]))];
}
const s16 = (v, what) => { const n = Math.round(v); if (n < -32768 || n > 32767) throw new Error(`${what} is outside what Super Mario 64 can hold (-32768 to 32767).`); return n; };

// The height of the ground under a point, or null over a fall or over ground that kills.
function floorUnder({ position: p, codes }, [x, y, z]) {
  let best = null, type = 0;
  for (let t = 0; t < codes.length; t++) {
    const i = t * 9, [ax, ay, az, bx, by, bz, cx, cy, cz] = p.slice(i, i + 9), area = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    if (area <= 0) continue;  // a wall, or a ceiling
    const v = ((z - az) * (cx - ax) - (x - ax) * (cz - az)) / area, w = ((bz - az) * (x - ax) - (bx - ax) * (z - az)) / area;
    if (v < 0 || w < 0 || v + w > 1) continue;
    const h = ay + (by - ay) * v + (cy - ay) * w;
    if (h <= y + 80 && (best === null || h > best)) { best = h; type = codes[t] >> 8; }
  }
  return [0x01, 0x0a, 0x22, 0x23, 0x24, 0x26, 0x27, 0x2d, 0x38].includes(type) ? null : best;
}

// The middle of the widest safe piece of ground.
function broadest(ground) {
  let best = [0, 0, 0], most = 0;
  for (let t = 0; t < ground.codes.length; t++) {
    const p = ground.position.slice(t * 9, t * 9 + 9), area = (p[5] - p[2]) * (p[6] - p[0]) - (p[3] - p[0]) * (p[8] - p[2]), middle = [0, 1, 2].map(k => Math.round((p[k] + p[k + 3] + p[k + 6]) / 3));
    if (area > most && floorUnder(ground, middle) !== null) { most = area; best = middle; }
  }
  return best;
}

class Sm64 {
  constructor({ rom, source }) {
    this.rom = fs.readFileSync(rom);
    if (crypto.createHash('sha1').update(this.rom).digest('hex') !== ROM) throw new Error('sm64Rom must be the American Super Mario 64, in .z64 order.');
    this.segments = new Map(); this.levels_ = new Map(); this.game = 'sm64';
    this.behaviours = this.readBehaviours(source);
    this.common = this.scan(AT.table, 0x15);
    this.numbers = Object.fromEntries(Object.entries(LEVELS).map(([n, l]) => [l[0], Number(n)]));
    this.sceneList = Object.keys(LEVELS).flatMap(n => Object.keys(this.level(Number(n)).areas).map(area => `${LEVELS[n][0]}-${area}`));
  }

  // Address of each behaviour script, from the size of its commands in the source; dropped unless the ROM agrees.
  readBehaviours(source) {
    const names = new Map(), file = source && path.join(source, 'data/behavior_data.c');
    if (!file || !fs.existsSync(file)) return names;
    let keep = true;
    const text = fs.readFileSync(file, 'utf8').replace(/\r/g, '').split('\n').filter(line => {
      if (/^#ifdef VERSION_JP|^#ifndef VERSION_US/.test(line)) { keep = false; return false; }
      if (/^#(ifndef|if|ifdef)/.test(line)) { keep = true; return false; }
      if (/^#endif/.test(line)) { keep = true; return false; }
      return keep;
    }).join('\n'), size = {};
    for (const m of text.matchAll(/#define (\w+)\([^)]*\) \\\n((?:.*\\\n)*.*)/g)) size[m[1]] = (m[2].match(/\bBC_\w+\(/g) || []).length;
    let at = 0;
    for (const m of text.matchAll(/^(?:UNUSED )?(?:static )?const (?:BehaviorScript (\w+)\[\] = \{\n([\s\S]*?)^\};|u64 )/gm)) {
      if (!m[1]) { at = (at + 7 & ~7) + 8; continue; }
      names.set(0x13000000 + at, m[1]);
      for (const c of m[2].matchAll(/^\s+([A-Z_0-9]+)\(/gm)) at += 4 * (size[c[1]] || 0);
    }
    const last = path.join(source, 'include/macro_presets.inc.c'), wanted = fs.existsSync(last) ? [...fs.readFileSync(last, 'utf8').matchAll(/\{\s*(bhv\w+),/g)].map(m => m[1]) : [];
    const wrong = wanted.length !== AT.macroCount || wanted.some((name, i) => names.get(this.rom.readUInt32BE(AT.macros + i * 8)) !== name);
    return wrong ? new Map() : names;
  }
  behaviour(address) { return this.behaviours.get(address) || `Behaviour ${word(address)}`; }

  segment({ start, end, packed }) {
    if (!this.segments.has(start)) this.segments.set(start, packed ? unpackMio0(this.rom, start) : this.rom.subarray(start, end));
    return this.segments.get(start);
  }
  // Runs a level script from `at` as the game would, keeping what it loads and places. base: its segment number.
  scan(start, segment, entry = 0, known = null) {
    const out = known || { files: new Map(), models: new Map(), areas: {}, mario: null };
    const code = known ? this.rom.subarray(start, known.end) : this.rom.subarray(AT.table, AT.tableEnd);
    let area = null;
    const run = (seg, from, depth) => {
      const data = seg === 0x15 ? this.rom.subarray(AT.table, AT.tableEnd) : code;
      for (let at = from, n = 0; at < data.length && n < 4000; n++) {
        const op = data[at], size = data[at + 1], u32 = k => data.readUInt32BE(at + k);
        if (!size || op === 0x02 || op === 0x07) return;
        if (!known && op === 0x11) return;  // the common part ends where the menu starts
        if (op === 0x06 && depth < 6 && (data[at + 4] === 0x0e || data[at + 4] === 0x15)) run(data[at + 4], u32(4) & 0xffffff, depth + 1);
        else if (op === 0x17 || op === 0x18 || op === 0x1a) out.files.set(data[at + 3], { start: u32(4), end: u32(8), packed: op !== 0x17, at: seg === 0x0e ? at : null });
        else if (op === 0x21 || op === 0x22) out.models.set(data[at + 3], { address: u32(4), list: op === 0x21 ? data[at + 2] >> 4 : -1 });
        else if (op === 0x1f) area = out.areas[data[at + 2]] = { geo: u32(4), objects: [], terrain: null, macros: null };
        else if (op === 0x20) area = null;
        else if (op === 0x24 && area && seg === 0x0e) area.objects.push(at);
        else if (op === 0x2e && area) area.terrain = { at, address: u32(4) };
        else if (op === 0x39 && area) area.macros = u32(4);
        else if (op === 0x2b) out.mario = { at, area: data[at + 2], yaw: data.readInt16BE(at + 4), position: [6, 8, 10].map(k => data.readInt16BE(at + k)) };
        at += size;
      }
    };
    run(segment, entry, 0);
    return out;
  }
  level(number) {
    if (this.levels_.has(number)) return this.levels_.get(number);
    const rom = this.rom;
    let jump = -1;
    for (let at = AT.table + 0x27c; rom[at] === 0x0c; at += 12) if (rom.readUInt32BE(at + 4) === number) jump = AT.table + (rom.readUInt32BE(at + 8) & 0xffffff);
    if (jump < 0) throw new Error(`The ROM has no level ${number}.`);
    const start = rom.readUInt32BE(jump + 4), end = rom.readUInt32BE(jump + 8), entry = rom.readUInt32BE(jump + 12) & 0xffffff;
    const out = this.scan(start, 0x0e, entry, { end, start, jump, number, files: new Map(this.common.files), models: new Map(this.common.models), areas: {}, mario: null });
    out.files.set(0x0e, { start, end, packed: false });
    out.files.set(0x15, { start: AT.table, end: AT.tableEnd, packed: false });
    out.files.set(2, { start: AT.common, packed: true });
    for (const [index, a] of Object.entries(out.areas)) if (!a.terrain) delete out.areas[index];
    this.levels_.set(number, out);
    return out;
  }
  find(level) { return address => { const file = level.files.get(address >>> 24), data = file && this.segment(file), at = address & 0xffffff; return data && at < data.length ? { data, at } : null; }; }
  scene(name) {
    if (!this.sceneList.includes(name)) throw new Error(`There is no stage called ${name}.`);
    const [id, area] = String(name).split('-'), number = this.numbers[id], level = this.level(number);
    return { level, number, index: Number(area), area: level.areas[area] };
  }
  known(name) { this.scene(name); return name; }
  label(name) { const { level, index, number } = this.scene(name); return LEVELS[number][1] + (Object.keys(level.areas).length > 1 ? ` · area ${index}` : ''); }

  levels() {
    const scenes = {}, worlds = WORLDS.map(([id, label]) => ({ id, name: label, scenes: [] })), order = Object.values(LEVELS).map(l => l[0]);
    const names = ['bob', 'wf', 'jrb', 'ccm', 'bbh', 'hmc', 'lll', 'ssl', 'ddd', 'sl', 'wdw', 'ttm', 'thi', 'ttc', 'rr'], rank = s => { const id = s.split('-')[0], i = names.indexOf(id); return i < 0 ? 100 + order.indexOf(id) : i; };
    for (const scene of [...this.sceneList].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))) { const world = LEVELS[this.scene(scene).number][2]; worlds.find(w => w.id === world).scenes.push(scene); scenes[scene] = { label: this.label(scene), world }; }
    return { game: this.game, disc: { gameId: 'NSME' }, worlds, scenes, surfaces: [], groundTypes: [], cameraTypes: [], palette: [], paletteGroups: [], prefabs: [], worldNames: Object.fromEntries(WORLDS), defaultScene: 'bob-1' };
  }

  // The collision of an area: triangles, the objects written among them, and the water.
  terrain(level, address) {
    const { data, at: start } = this.find(level)(address), out = { start, position: [], codes: [], specials: [], water: [], end: start, countAt: null };
    let at = start, verts = [];
    const next = () => { const v = data.readInt16BE(at); at += 2; return v; };
    for (let n = 0; n < 4000; n++) {
      const op = next();
      if (op === 0x42) break;
      if (op === 0x41) continue;
      if (op === 0x40) { const count = next(); verts = Array.from({ length: count }, () => [next(), next(), next()]); }
      else if (op === 0x43) {
        out.countAt = at;
        for (let count = next(); count > 0; count--) {
          const from = at, id = next() & 255, position = [next(), next(), next()], preset = this.special(id), extra = Array.from({ length: [0, 1, 2, 3, 1][preset.type] }, next);
          out.specials.push({ at: from, size: at - from, position, yaw: preset.type && preset.type !== 3 ? (extra[0] & 255) * 360 / 256 : 0, turns: Boolean(preset.type && preset.type !== 3), model: preset.model, behaviour: preset.behaviour,
            param: preset.type === 2 ? extra[1] << 16 >>> 0 : preset.type === 4 ? preset.param << 24 >>> 0 : 0, hasParam: preset.type === 2 });
        }
      } else if (op === 0x44) for (let count = next(); count > 0; count--) out.water.push({ id: next(), x1: next(), z1: next(), x2: next(), z2: next(), y: next() });
      else {
        for (let count = next(); count > 0; count--) { const t = [next(), next(), next()]; if (FORCE.has(op)) next(); for (const i of t) out.position.push(...verts[i] || [0, 0, 0]); out.codes.push(op * 256); }
      }
    }
    out.end = at;
    return out;
  }
  special(id) {
    for (let at = AT.specials; ; at += 8) {
      const r = this.rom;
      if (r[at] === id) return { type: r[at + 1], param: r[at + 2], model: r[at + 3], behaviour: r.readUInt32BE(at + 4) };
      if (r[at] === 255) throw new Error(`The ROM has no special object ${id}.`);
    }
  }
  macros(level, address) {
    const out = [];
    if (!address) return out;
    const { data, at: start } = this.find(level)(address);
    for (let at = start; ; at += 10) {
      const first = data.readUInt16BE(at), id = (first & 0x1ff) - 31;
      if (id < 0 || id >= AT.macroCount) return out;
      const o = AT.macros + id * 8, own = this.rom.readInt16BE(o + 6), raw = data.readUInt16BE(at + 8), param = own ? raw & 0xff00 | own & 0xff : raw;
      out.push({ at, position: [2, 4, 6].map(k => data.readInt16BE(at + k)), yaw: (first >> 9) * 360 / 128, model: this.rom.readInt16BE(o + 4), behaviour: this.rom.readUInt32BE(o), raw, own, param: ((param & 0xff) << 16 | param & 0xff00) >>> 0 });
    }
  }

  // Everything an area places: { id, kind, at, position, rotation, model, behaviour, param, acts }
  placed(name) {
    const { level, area } = this.scene(name), code = this.segment(level.files.get(0x0e)), out = [];
    for (const at of area.objects) out.push({ id: `${name}|obj|${at}`, kind: 'obj', at, acts: code[at + 2], model: code[at + 3], position: [4, 6, 8].map(k => code.readInt16BE(at + k)), rotation: fromZxy([10, 12, 14].map(k => code.readInt16BE(at + k))), param: code.readUInt32BE(at + 16), behaviour: code.readUInt32BE(at + 20) });
    this.macros(level, area.macros).forEach((m, i) => out.push({ ...m, id: `${name}|mac|${i}`, kind: 'mac', acts: 0x1f, rotation: [0, m.yaw, 0] }));
    this.terrain(level, area.terrain.address).specials.forEach((s, i) => out.push({ ...s, id: `${name}|spc|${i}`, kind: 'spc', acts: 0x1f, rotation: [0, s.yaw, 0] }));
    return out;
  }
  item(id) {
    const [scene, kind, at] = String(id).split('|'), found = this.sceneList.includes(scene) && this.placed(scene).find(o => o.id === `${scene}|${kind}|${at}`);
    if (!found) throw new Error('That object is not in the game.');
    return { ...found, scene };
  }
  category(name) {
    if (/Warp|Entrance|DDDPole.*Start|Checkpoint|Endpoint|Trajectory/i.test(name)) return 'markers';
    if (/Sound|Ambien|Waterfall|Music|Particle|Fog|Smoke|Bubble(?!ba)/i.test(name)) return 'effects';
    if (/KingBobomb|Bowser(?!Key|Sub)|Whomp.*Boss|WhompKing|BigBully|Wiggler|Eyerok|BigBoo\b|BalconyBigBoo|GhostHuntBigBoo/i.test(name)) return 'bosses';
    if (/Buddy|Toad|Koopa.*(Race|Quick)|Penguin|MIPS|Yoshi|Hoot|Ukiki|Dorrie|Lakitu|Dialog|Sign|MessagePanel/i.test(name)) return 'npcs';
    if (/Coin|Star(?!Door)|1up|1Up|Cap(?!Switch)|ExclamationBox|Shell|Key|Mushroom/i.test(name)) return 'items';
    if (/Goomba|Bobomb|Koopa|Chomp|Piranha|Boo|Bully|Mr?I\b|Amp|Thwomp|Whomp|Scuttle|Snufit|Swoop|Skeeter|Pokey|Klepto|Spindrift|Blizzard|FlyGuy|Moneybag|MadPiano|FlyingBook|HauntedChair|Chuckya|HeaveHo|Fire|Bub|Clam|Shark|Sushi|Eel|Manta|Bat|Tweester|Spindel|Grindel|Bullet|BowlingBall|Snowman|Snow_?Ball|Monty|Homing/i.test(name)) return 'enemies';
    if (/Tree|Static|Butterfl|Bird|Fish|Flag|Flame|Cloud|Snowball|Beta|Castle(?!FloorTrap)/i.test(name)) return 'decorations';
    return 'interactive';
  }
  title(item) { const name = humanize(this.behaviour(item.behaviour)); return /Static/.test(name) ? `Fixed piece ${word(item.model, 2)}` : name; }
  modelRef(scene, item) { return item.model && this.scene(scene).level.models.has(item.model) ? `model|${scene}|${item.model}|${item.behaviour}` : null; }
  note(item) {
    if (item.kind === 'mac') return 'Of the course\'s list of small objects: it stands upright and has 128 directions.';
    if (item.kind === 'spc') return item.turns ? 'Written in the course\'s ground: it stands upright and has 256 directions.' : 'Written in the course\'s ground: it has a place, and no direction of its own.';
    return '';
  }
  load(name) {
    const { level, area, index } = this.scene(name), ground = this.terrain(level, area.terrain.address);
    const objects = this.placed(name).map(item => ({ id: item.id, type: this.behaviour(item.behaviour), variant: { obj: 'Course script', mac: 'Small object', spc: 'In the ground' }[item.kind], name: '', label: this.title(item), category: this.category(this.behaviour(item.behaviour)),
      key: `${item.model}:${item.behaviour}`, transform: { position: item.position, rotation: item.rotation, scale: [1, 1, 1] }, model: this.modelRef(name, item), note: this.note(item), stars: item.acts === 0x1f ? 0xff : item.acts, zone: 0 }));
    const own = level.mario?.area === index, safe = objects.filter(o => { const y = floorUnder(ground, o.transform.position); return y !== null && o.transform.position[1] - y < 1500; }), warp = own ? null : safe.find(o => /Warp/.test(o.type)) || safe[0];
    const start = own ? { position: level.mario.position, rotation: [0, level.mario.yaw, 0] } : { position: warp?.transform.position || broadest(ground), rotation: warp?.transform.rotation || [0, 0, 0] };
    objects.unshift({ id: `${name}|start|0`, type: 'Mario', variant: '', name: '', label: "Mario's start", category: 'markers', key: 'start', transform: { ...start, scale: [1, 1, 1] }, model: `model|${name}|1|0`, note: 'Where Play puts Mario. Coming in from the castle, the game uses the course\'s warps.', stars: 0xff, zone: 0 });
    const acts = LEVELS[level.number][2] === 'course' ? 6 : 0;
    return { game: this.game, scene: name, label: this.label(name), objects, stageModels: [`stage|${name}`], mario: `model|${name}|1|0`, sky: '#6b8fd6', start,
      collision: { position: Float32Array.from(ground.position), codes: Uint32Array.from(ground.codes), ground: null }, zones: [{ name, place: null, layer: null }], scenarios: Array.from({ length: acts }, (_, i) => ({ number: i + 1, name: '' })) };
  }

  // --- Models ---
  // The first frame of the animation a behaviour starts with: { values(attribute) } or null.
  pose(level, behaviour, model) {
    if (model === 1) {  // Mario's own are in a list of their own, each with its two tables' places from its start
      const at = AT.moves + this.rom.readUInt32BE(AT.moves + 8 + AT.standing * 8), [values, indices] = [12, 16].map(k => at + this.rom.readUInt32BE(at + k));
      return { flags: 0, divisor: 0, value: k => this.rom.readInt16BE(values + 2 * this.rom.readUInt16BE(indices + k * 4 + 2)) };
    }
    const find = this.find(level), script = find(behaviour);
    if (!behaviour || !script) return null;
    let table = 0, index = 0;
    const size = { 0x02: 8, 0x04: 8, 0x0c: 8, 0x13: 8, 0x14: 8, 0x15: 8, 0x16: 8, 0x17: 8, 0x1c: 12, 0x23: 8, 0x27: 8, 0x29: 12, 0x2a: 8, 0x2b: 12, 0x2c: 12, 0x2e: 8, 0x2f: 8, 0x30: 20, 0x31: 8, 0x33: 8, 0x36: 8, 0x37: 8 };
    for (let at = script.at, n = 0; at + 4 <= script.data.length && n < 60; n++) {
      const op = script.data[at];
      if (op === 0x27) table = script.data.readUInt32BE(at + 4);
      if (op === 0x28) { index = script.data[at + 1]; break; }
      if (op === 0x09 || op === 0x0a || op === 0x04) break;
      at += size[op] || 4;
    }
    const list = table && find(table + index * 4), anim = list && find(list.data.readUInt32BE(list.at));
    if (!anim) return null;
    const values = find(anim.data.readUInt32BE(anim.at + 12)), indices = find(anim.data.readUInt32BE(anim.at + 16)), divisor = anim.data.readInt16BE(anim.at + 2), flags = anim.data.readInt16BE(anim.at);
    if (!values || !indices) return null;
    return { flags, divisor, value: k => { const at = values.at + 2 * indices.data.readUInt16BE(indices.at + k * 4 + 2); return at + 2 <= values.data.length && at >= 0 ? values.data.readInt16BE(at) : 0; } };
  }
  // Draws a geometry layout. whole: a course, with every room; otherwise one object, near and at rest.
  draw(mesh, find, start, { whole = false, pose = null } = {}) {
    const stack = [], calls = [], raw = v => v * 180 / 32768;
    let node = { m: same(), pick: null, seen: 0, skip: false }, last = node, attribute = 0, first = true, spot = find(start);
    const child = (m, more = {}) => {
      const skip = node.skip || node.pick === 'first' && node.seen > 0;
      node.seen++;
      return last = { m: m ? join(node.m, m) : node.m, pick: null, seen: 0, skip, ...more, ...skip && { skip: true } };
    };
    const drawn = new Set();  // rooms seen from several others are listed once for each
    const show = (layer, address) => { const key = `${address}|${last.m}`; if (!address || address === AT.wings || last.skip || drawn.has(key)) return; drawn.add(key); drawList(mesh, find, address, last.m, layer & 15); };
    for (let n = 0; spot && n < 20000; n++) {
      const { data: d, at } = spot, op = d[at], p = d[at + 1], s = k => d.readInt16BE(at + k), u = k => d.readUInt32BE(at + k);
      let size = 4;
      if (op === 0x01 || op === 0x03) { spot = calls.pop(); continue; }
      if (op === 0x00 || op === 0x02) { if (op === 0 || p) calls.push({ data: d, at: at + 8 }); spot = find(u(4)); continue; }
      if (op === 0x04) { stack.push(node); node = last; }
      else if (op === 0x05) { last = node; node = stack.pop() || node; }
      else if (op === 0x08) { size = 12; child(); }
      else if (op === 0x0a) { size = p ? 12 : 8; child(); }
      else if (op === 0x0d) { size = 8; const near = s(4), far = s(6); child(null, whole || near <= 300 && far > 300 ? {} : { skip: true }); }
      else if (op === 0x0e) { size = 8; child(null, { pick: whole ? null : 'first' }); }
      else if (op === 0x0f) { size = 20; child(); }
      else if (op === 0x10) {
        const kind = p >> 4 & 7;
        let t = [0, 0, 0], r = [0, 0, 0];
        if (kind === 0) { t = [s(4), s(6), s(8)]; r = [s(10), s(12), s(14)]; size = 16; } else if (kind === 1) { t = [s(2), s(4), s(6)]; size = 8; } else if (kind === 2) { r = [s(2), s(4), s(6)]; size = 8; } else r = [0, s(2), 0];
        child(place(matrix(fromZxy(r.map(raw))), t));
        if (p & 0x80) { show(p, u(size)); size += 4; }
      } else if (op === 0x11 || op === 0x14) { size = 8; child(place(matrix([0, 0, 0]), [s(2), s(4), s(6)])); if (p & 0x80) { show(p, u(8)); size = 12; } }
      else if (op === 0x12) { size = 8; child(place(matrix(fromZxy([s(2), s(4), s(6)].map(raw))), [0, 0, 0])); if (p & 0x80) { show(p, u(8)); size = 12; } }
      else if (op === 0x13) {
        size = 12;
        let t = [s(2), s(4), s(6)], r = [0, 0, 0];
        if (pose) {
          if (first) { if (!(pose.flags & 0x18) && !pose.divisor) t = t.map((v, k) => v + pose.value(k)); attribute = 3; first = false; }
          r = [0, 1, 2].map(k => raw(pose.value(attribute + k))); attribute += 3;
        }
        child(place(matrix(r), t)); show(p, u(8));
      } else if (op === 0x15) { size = 8; child(); show(p, u(4)); }
      else if (op === 0x1c) { size = 12; child(); }
      else if (op === 0x1d) { size = 8; child(place(matrix([0, 0, 0]), [0, 0, 0], u(4) / 65536)); if (p & 0x80) { show(p, u(8)); size = 12; } }
      else if (op === 0x16 || op === 0x18 || op === 0x19 || op === 0x1a || op === 0x1e) { size = 8; if (op !== 0x1a && op !== 0x1e) child(); }
      else if (op === 0x1f) size = 16;
      else if (op > 0x20) break;
      else if (op === 0x09 || op === 0x0b || op === 0x0c || op === 0x17 || op === 0x1b || op === 0x20) child();
      spot = { data: d, at: at + size };
    }
  }
  model(ref) {
    const [kind, name, model, behaviour] = String(ref).split('|'), { level, area } = this.scene(name), mesh = new Mesh(), find = this.find(level);
    if (kind === 'stage') {
      this.draw(mesh, find, area.geo, { whole: true });
      for (const w of this.terrain(level, area.terrain.address).water) if (w.id < 50 && w.y > -11000) {
        const c = [0.25, 0.5, 0.9, 0.45], [a, b, d, e] = [[w.x1, w.y, w.z1], [w.x1, w.y, w.z2], [w.x2, w.y, w.z2], [w.x2, w.y, w.z1]].map(p => ({ p, c }));
        for (const corners of [[a, b, d], [a, d, e]]) mesh.triangle({ translucent: true, doubleSided: true }, corners);
      }
    } else if (kind === 'model') {
      const entry = level.models.get(Number(model));
      if (!entry) throw new Error('That model is not in this course.');
      if (entry.list >= 0) drawList(mesh, find, entry.address, same(), entry.list); else this.draw(mesh, find, entry.address, { pose: this.pose(level, Number(behaviour), Number(model)) });
    } else throw new Error('That model is not in the game.');
    const built = mesh.build();
    return built.meshes.length ? built : null;
  }

  // --- What an object needs loaded ---
  needs(level, model, behaviour) {
    const used = new Map(), real = this.find(level), find = address => { const seg = address >>> 24; if (!COMMON.has(seg) && level.files.has(seg)) used.set(seg, level.files.get(seg).start); return real(address); };
    const entry = level.models.get(model), mesh = new Mesh();
    if (entry) { if (entry.list >= 0) drawList(mesh, find, entry.address, same(), 1); else this.draw(mesh, find, entry.address, { whole: true }); }
    const script = real(behaviour);
    for (let at = script?.at, n = 0; script && at + 8 <= script.data.length && n < 40; n++, at += 4) {
      const op = script.data.readUInt32BE(at) >>> 24;
      if (op === 0x09 || op === 0x0a) break;
      if (op === 0x27 || op === 0x2a) { find(script.data.readUInt32BE(at + 4)); at += 4; }
    }
    return used;
  }
  fits(needs, level) { return [...needs].every(([seg, start]) => level.files.get(seg)?.start === start); }
  catalog() {
    if (this.items) return this.items;
    const items = new Map();
    for (const scene of this.sceneList) {
      const { level, number } = this.scene(scene);
      for (const item of this.placed(scene)) {
        const key = `${item.model}:${item.behaviour}:${item.model ? level.models.get(item.model)?.address : 0}`, type = this.behaviour(item.behaviour);
        if (/Warp|Entrance/.test(type)) continue;
        let entry = items.get(key);
        if (!entry) items.set(key, entry = { key, type, variant: '', label: this.title(item), category: this.category(type), worlds: [], scenes: [], count: 0, model: this.modelRef(scene, item), source: { scene, id: item.id, fresh: true }, scale: [1, 1, 1], note: '', needs: this.needs(level, item.model, item.behaviour), search: '' });
        entry.count++;
        if (!entry.scenes.includes(scene)) entry.scenes.push(scene);
        const world = LEVELS[number][2];
        if (!entry.worlds.includes(world)) entry.worlds.push(world);
      }
    }
    for (const entry of items.values()) {
      const able = Object.keys(LEVELS).filter(n => this.fits(entry.needs, this.level(Number(n)))).map(n => LEVELS[n][1]);
      entry.note = able.length === Object.keys(LEVELS).length ? 'Works in every course.' : `Its model is only loaded in: ${able.join(', ')}.`;
      entry.search = `${entry.label} ${entry.type} ${able.length > 25 ? 'everywhere' : able.join(' ')}`.toLowerCase();
      delete entry.needs;
    }
    const order = CATEGORIES.map(c => c.id);
    return this.items = { version: 1, categories: CATEGORIES, items: [...items.values()].sort((a, b) => order.indexOf(a.category) - order.indexOf(b.category) || a.label.localeCompare(b.label)) };
  }

  // --- Properties ---
  properties(id) {
    if (String(id).includes('|start|')) return { columns: [] };
    const item = this.item(id), columns = [];
    const add = (name, value, max, label, fixed = false) => columns.push({ name, type: 'int', min: 0, max, value, label, fixed });
    [1, 2, 3, 4].forEach(n => add(`Obj_arg${n - 1}`, item.param >>> (32 - n * 8) & 255, 255, `Parameter ${n}`, item.kind === 'mac' ? n === 1 || n === 4 || n === 2 && Boolean(item.own) : item.kind === 'spc' ? !item.hasParam || n > 2 : false));
    if (item.kind === 'obj') for (let n = 1; n <= 6; n++) add(`Obj_arg_star${n}`, item.acts === 0x1f ? 1 : item.acts >> n - 1 & 1, 1, `There for star ${n}`);
    return { path: id, columns };
  }
  // Parameters and stars of an object with a project's changes on them.
  settled(item, values = {}) {
    let { param, acts } = item;
    for (const [name, value] of Object.entries(values)) {
      const column = this.properties(item.id).columns.find(c => c.name === name);
      if (!column || column.fixed || !Number.isInteger(value) || value < 0 || value > column.max) throw new Error(`${name} of ${this.title(item)} cannot be ${value}.`);
      const star = /star(\d)$/.exec(name), n = Number(/\d$/.exec(name)[0]);
      if (star) { if (acts === 0x1f) acts = 0x3f; acts = value ? acts | 1 << star[1] - 1 : acts & ~(1 << star[1] - 1); }
      else param = ((param & ~(255 << 24 - n * 8)) | value << 24 - n * 8) >>> 0;
    }
    return { param, acts: acts === 0x3f ? 0x1f : acts };
  }

  // --- Export ---
  // The edited ROM. play: { star } starts it in the course, on that star.
  build(project, { play = null } = {}) {
    const name = this.known(project.base), { level, area, number, index } = this.scene(name);
    const code = Buffer.from(this.segment(level.files.get(0x0e))), find = this.find(level), items = new Map(this.placed(name).map(o => [o.id, o])), changed = new Map();
    const copy = address => { const seg = address >>> 24; if (!changed.has(seg)) changed.set(seg, Buffer.from(this.segment(level.files.get(seg)))); return changed.get(seg); };
    const terrain = this.terrain(level, area.terrain.address), gone = [];
    let start = null;
    for (const [id, edit] of Object.entries(project.edits || {})) {
      if (id === `${name}|start|0`) { if (edit.removed) throw new Error("Mario's start cannot be removed."); start = edit.transform; continue; }
      const item = items.get(id);
      if (!item) throw new Error(`${id} is not part of ${name}.`);
      const what = this.title(item), t = edit.transform || item, { param, acts } = this.settled(item, edit.values);
      const position = t.position.map(v => s16(v, what)), turned = edit.transform?.rotation.some((v, i) => Math.abs(v - item.rotation[i]) > 5e-3);
      if (item.kind === 'obj') {
        if (edit.removed) { code[item.at + 2] = 0; continue; }
        code[item.at + 2] = acts;
        position.forEach((v, i) => code.writeInt16BE(v, item.at + 4 + i * 2));
        if (turned) toZxy(t.rotation).forEach((v, i) => code.writeInt16BE(Math.round(v), item.at + 10 + i * 2));
        code.writeUInt32BE(param, item.at + 16);
        continue;
      }
      const data = copy(item.kind === 'mac' ? area.macros : area.terrain.address), upright = turned ? toZxy(t.rotation) : [0, item.yaw, 0], yaw = (upright[1] % 360 + 360) % 360;
      if (turned && (Math.abs(upright[0]) > 1 || Math.abs(upright[2]) > 1)) throw new Error(`${what} can only stand upright. Add a copy of it to lean it.`);
      if (item.kind === 'mac') {
        if (edit.removed) { data.writeUInt16BE(0xff00, item.at + 8); continue; }  // as one the player has already used up
        if (turned) data.writeUInt16BE((Math.round(yaw * 128 / 360) & 127) << 9 | data.readUInt16BE(item.at) & 0x1ff, item.at);
        position.forEach((v, i) => data.writeInt16BE(v, item.at + 2 + i * 2));
        if (edit.values) data.writeUInt16BE((param >>> 8 & 255) << 8 | (item.own ? item.raw & 255 : param >>> 16 & 255), item.at + 8);
      } else {
        if (edit.removed) { gone.push(item); continue; }
        position.forEach((v, i) => data.writeInt16BE(v, item.at + 2 + i * 2));
        if (turned) { if (!item.turns) throw new Error(`${what} has no direction of its own. Add a copy of it to turn it.`); data.writeInt16BE(Math.round(yaw * 256 / 360) & 255, item.at + 8); }
        if (item.hasParam) data.writeUInt16BE(param >>> 16, item.at + 10);
      }
    }
    // an object of the ground is taken out of the list it is in, and what follows moves up
    for (const item of gone.sort((a, b) => b.at - a.at)) { const data = copy(area.terrain.address); data.copy(data, item.at, item.at + item.size, terrain.end); data.writeInt16BE(data.readInt16BE(terrain.countAt) - 1, terrain.countAt); }

    // new objects: the course's line for its ground becomes a call to a list with that line and them
    const parts = [code], added = [], free = Array.from({ length: 255 }, (_, i) => 255 - i).filter(id => !level.models.has(id));
    const given = new Map();
    for (const add of project.added || []) {
      const source = this.item(add.source.id), from = this.scene(source.scene).level, what = add.label || this.title(source), { param, acts } = this.settled(source, add.values);
      if (!this.fits(this.needs(from, source.model, source.behaviour), level)) throw new Error(`${what} cannot be in ${LEVELS[number][1]}: its model is not loaded there. The Object library says where it can be.`);
      let model = source.model;
      const entry = from.models.get(model), here = level.models.get(model);
      if (entry && here?.address !== entry.address) {
        if (!given.has(entry.address)) {
          if (!free.length) throw new Error('This course has no room for another model.');
          const line = Buffer.alloc(8);
          given.set(entry.address, free[0]);
          line.set([entry.list >= 0 ? 0x21 : 0x22, 8, entry.list >= 0 ? entry.list << 4 : 0, free.shift()]); line.writeUInt32BE(entry.address, 4);
          added.unshift(line);
        }
        model = given.get(entry.address);
      }
      const line = Buffer.alloc(24);
      line.set([0x24, 24, acts, model]);
      add.transform.position.forEach((v, i) => line.writeInt16BE(s16(v, what), 4 + i * 2));
      toZxy(add.transform.rotation).forEach((v, i) => line.writeInt16BE(Math.round(v), 10 + i * 2));
      line.writeUInt32BE(param, 16); line.writeUInt32BE(source.behaviour, 20);
      added.push(line);
    }
    if (added.length) {
      const at = area.terrain.at, line = Buffer.from(code.subarray(at, at + 8));
      code.set([0x06, 8, 0, 0], at); code.writeUInt32BE(0x0e000000 + code.length, at + 4);
      parts.push(line, ...added, Buffer.from([7, 4, 0, 0]));
    }
    if (level.mario && (start || play) && (play || level.mario.area === index)) {
      const from = start || this.load(name).start, at = level.mario.at;
      code[at + 2] = index;
      code.writeInt16BE(Math.round(toZxy(from.rotation)[1]), at + 4);
      from.position.forEach((v, i) => code.writeInt16BE(s16(v, "Mario's start"), at + 6 + i * 2));
    }

    // everything changed goes after the end of the cartridge, on a line of 16 bytes
    const tail = [];
    let end = this.rom.length;
    const append = data => { const from = end, pad = Buffer.alloc((16 - data.length % 16) % 16); tail.push(data, pad); end += data.length + pad.length; return [from, end]; };
    for (const [seg, data] of changed) {
      const file = level.files.get(seg);
      if (file.at === null) throw new Error('This list of objects is shared by every course.');
      const [from, to] = append(file.packed ? packMio0(data) : data);
      code.writeUInt32BE(from, file.at + 4); code.writeUInt32BE(to, file.at + 8);
    }
    const [from, to] = append(Buffer.concat(parts));
    const rom = Buffer.alloc(Math.max(0x1000000, end), 0xff);
    this.rom.copy(rom); Buffer.concat(tail).copy(rom, this.rom.length);
    rom.writeUInt32BE(from, level.jump + 4); rom.writeUInt32BE(to, level.jump + 8);
    if (play) {
      const star = Number.isInteger(play.star) && play.star >= 1 && play.star <= 6 ? play.star : 1;
      rom.set([0x13, 4, 0, number], AT.first);
      rom[AT.boot + 3] = 0x15;
      [AT.table, AT.tableEnd, 0x15000000].forEach((v, i) => rom.writeUInt32BE(v, AT.boot + 4 + i * 4));
      // "is there a saved game?" answers yes: without one, the first course plays the story's opening with models only the castle has
      [0x03e00008, 0x24020001].forEach((v, i) => rom.writeUInt32BE(v, AT.saved + i * 4));
      // the menu of stars: keep the one asked for, and leave
      rom.set([0x13, 4, 0, star, 0x3c, 4, 0, 2, 0x05, 8, 0, 0, 0x14, 0, 1, 0xc0], AT.acts);
    }
    checksum(rom).forEach((v, i) => rom.writeUInt32BE(v, 0x10 + i * 4));
    return rom;
  }
  file(project) { return { name: `${String(project.name).replace(/[^\w -]+/g, '').trim() || 'level'}.z64`, data: this.build(project) }; }
}

module.exports = { Sm64, fromZxy, toZxy, LEVELS };
