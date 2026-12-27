'use strict';
// Super Mario Galaxy 2's stages in the form Galaxy 1's engine reads. The two games keep their stages in nearly the
// same tables; this joins Galaxy 2's archives of one stage, renames what Galaxy 1 calls differently, and says for each
// object what Galaxy 1 can make of it. Stages are called G2<name>, so they stand beside Galaxy 1's own.
const fs = require('fs'), path = require('path');
const { bcsv, writeBcsv, hash, hex } = require('./formats');

const PREFIX = 'G2';
// Columns only Galaxy 2 has, found by their hashes.
const COLUMNS = ['AreaShapeNo', 'SW_AWAKE', 'SW_PARAM', 'ParamScale', 'ParentId', 'GeneratorID', 'ClassName', 'PowerStarType', 'CometLimitTimer'];
const SHAPES = ['Cube', 'Cube', 'Sphere', 'Cylinder', 'Bowl'];
// Classes with another name, or none, in Galaxy 1: an object of the nearest one there.
const NEAREST = {
  RotateMoveObjClipParts: 'RotateMoveObj', RailMoveObjClipParts: 'RailMoveObj', RailAndRotateMoveObj: 'RailMoveObj', RailMoveObjSwitchWarpEnd: 'RailMoveObj', RailMoveShadowDropYObj: 'RailMoveObj',
  RailMoveLavaProjmapObj: 'RailMoveObj', RailMoveWithIndirectModelObj: 'RailMoveObj', SoundSyncSky: 'Sky', AfterMapObjDrawAir: 'Air',
};

class Second {
  // first: { objects: Galaxy 1's objects by lower-case name, columns } from facts.js, planets: the names in its planet table
  constructor({ archive, files, first }) {
    this.archive = archive; this.first = first;
    const folder = kind => [path.join(files, kind), path.join(files, kind, 'DATA/files', kind)].reverse().find(dir => fs.existsSync(dir));
    this.stageDir = folder('StageData'); this.objectDir = folder('ObjectData');
    if (!this.stageDir || !this.objectDir) throw new Error(`No extracted StageData and ObjectData of Galaxy 2 in ${files}.`);
    this.zones = fs.readdirSync(this.stageDir).filter(name => fs.existsSync(path.join(this.stageDir, name, `${name}Map.arc`)));
    this.names = this.zones.map(name => PREFIX + name).sort();
    this.objectFiles = new Map(fs.readdirSync(this.objectDir).filter(f => f.endsWith('.arc')).map(f => [f.slice(0, -4).toLowerCase(), f.slice(0, -4)]));
    this.columns = { ...first.columns };
    for (const name of COLUMNS) this.columns[hex(hash(name))] ||= name;
    for (const name of this.zones) for (const as of [name, PREFIX + name]) this.columns[hex(hash(as))] ||= as;
    this.likeOf = new Map();  // Galaxy 1's class: an object made by it
    for (const o of Object.values(first.objects)) if (!this.likeOf.has(o.class)) this.likeOf.set(o.class, o.name);
    const table = (arc, file) => this.has2(arc) ? bcsv(this.object(arc).get(file), this.columns).rows : [];
    this.classes = new Map(table('ProductMapObjDataTable', 'productmapobjdatatable.bcsv').map(r => [r.ModelName.toLowerCase(), r.ClassName]));
    this.planets = new Map(table('PlanetMapDataTable', 'planetmapdatatable.bcsv').map(r => [r.PlanetName.toLowerCase(), r]));
    this.made = new Map();
  }
  has2(name) { return this.objectFiles.has(String(name).toLowerCase()); }
  objectPath(name) { return path.join(this.objectDir, `${this.objectFiles.get(String(name).toLowerCase())}.arc`); }
  object(name) { return this.archive.rarc(fs.readFileSync(this.objectPath(name))); }
  raw(zone, part) { const file = path.join(this.stageDir, zone, `${zone}${part}.arc`); return fs.existsSync(file) ? this.archive.rarc(fs.readFileSync(file)) : null; }

  // What Galaxy 1's engine makes of an object: { how: 'same' | 'like' | 'planet' | 'none', like }
  support(table, name) {
    const key = `${table}:${name}`;
    if (!this.made.has(key)) this.made.set(key, this.supportOf(table, String(name)));
    return this.made.get(key);
  }
  supportOf(table, name) {
    const lower = name.toLowerCase();
    if (this.first.objects[lower] || this.first.planets.has(lower)) return { how: 'same' };
    if (!/^(objinfo|mappartsinfo)$/.test(table) || !this.has2(name)) return { how: 'none' };
    const files = this.object(name);
    if (!files.has(`${lower}.bdl`)) return { how: 'none' };  // built of parts by its own class
    if (this.planets.has(lower)) return { how: 'planet' };
    const type = this.classes.get(lower), like = type && (this.likeOf.get(type) || this.likeOf.get(NEAREST[type]));
    const ground = files.has(`${lower}.kcl`), needsGround = /Clip/.test(type);  // those classes close the game without it
    if (like && (ground || !needsGround)) return { how: 'like', like, type };
    // no class of Galaxy 1 moves it, but it can stand still
    return ground || like ? { how: 'like', like: this.likeOf.get('SimpleMapObj'), type: type || name, still: true } : { how: 'none' };
  }

  area(row) {
    const form = row.AreaShapeNo ?? 0, bare = row.name.replace(/Area$/, ''), shape = SHAPES[form] || 'Cube';
    const known = [`${bare}${shape}`, `${row.name}${shape}`, { BgmChangeArea: `ChangeBgm${shape}`, CameraArea: `CubeCamera${shape === 'Cube' ? 'Box' : shape}`, CubeCameraArea: `CubeCamera${shape === 'Cube' ? 'Box' : shape}`, CubeCamera: `CubeCamera${shape === 'Cube' ? 'Box' : shape}` }[row.name], row.name].find(name => name && this.first.objects[name.toLowerCase()]);
    if (!known) return row;
    const out = { ...row, name: this.first.objects[known.toLowerCase()].name }, made = this.first.objects[known.toLowerCase()].form;
    // one game stands this box on its place, the other hangs it around it: 1000 units high at scale 1
    const by = form === 0 && made === 'CenterOriginCube' ? 500 : form === 1 && made === 'BaseOriginCube' ? -500 : 0;
    if (by) {
      const { matrix, apply } = require('./formats');
      apply(matrix([row.dir_x, row.dir_y, row.dir_z]), [0, by * row.scale_y, 0]).forEach((v, i) => { out[`pos_${'xyz'[i]}`] += v; });
    }
    return out;
  }

  // The stage as one archive's files, with Galaxy 1's names.
  stage(name) {
    const zone = name.slice(PREFIX.length), out = new Map(), ids = new Map();
    for (const part of ['Map', 'Design', 'Sound']) for (const [file, data] of this.raw(zone, part) || []) {
      if (!file.startsWith('jmp/')) { if (part === 'Map') out.set(file, data); continue; }
      if (/^jmp\/(debug|path|list)\//.test(file)) { if (part === 'Map' && !file.startsWith('jmp/debug/')) out.set(file, data); continue; }
      const table = bcsv(data, this.columns), kind = file.split('/').pop(), folder = file.split('/')[1];
      for (const row of table.rows) {
        if (part !== 'Map' && 'CommonPath_ID' in row) row.CommonPath_ID = -1;  // its rails stay behind
        if ('l_id' in row && !/^(childobj|start)$/.test(folder)) { const next = ids.get(folder) || new Set(); while (part !== 'Map' && next.has(row.l_id)) row.l_id += 1000; next.add(row.l_id); ids.set(folder, next); }
      }
      if (kind === 'areaobjinfo' || kind === 'cameracubeinfo') table.rows = table.rows.map(row => this.area(row));
      if (kind === 'stageobjinfo') for (const row of table.rows) if (this.zones.includes(row.name)) row.name = PREFIX + row.name;
      const before = out.has(file) && bcsv(out.get(file), this.columns);
      out.set(file, writeBcsv(before ? { columns: before.columns, rows: [...before.rows, ...table.rows] } : table));
    }
    return out;
  }
  scenario(name) {
    const files = this.raw(name.slice(PREFIX.length), 'Scenario');
    if (!files) return null;
    const table = bcsv(files.get('scenariodata.bcsv'), this.columns), out = new Map();
    const columns = table.columns.map(c => this.zones.includes(c.name) ? { ...c, name: PREFIX + c.name, hash: hex(hash(PREFIX + c.name)) } : c);
    const rows = table.rows.map(row => Object.fromEntries(Object.entries(row).map(([k, v]) => [this.zones.includes(k) ? PREFIX + k : k, k === 'Comet' ? '' : v])));
    out.set('scenariodata.bcsv', writeBcsv({ columns, rows }));
    const zones = bcsv(files.get('zonelist.bcsv'), this.columns);
    for (const row of zones.rows) if (this.zones.includes(row.ZoneName)) row.ZoneName = PREFIX + row.ZoneName;
    out.set('zonelist.bcsv', writeBcsv(zones));
    return out;
  }
}
module.exports = { Second, PREFIX, COLUMNS };
