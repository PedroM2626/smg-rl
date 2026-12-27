'use strict';
// The Galaxy side of the editor: it answers the same calls as the launcher's Sunshine library (levels, catalog,
// load, model) from extracted disc files, and turns a project into a Nebula mod of table patches.
const fs = require('fs'), path = require('path');
const { bcsv, kcl, toWorld, toLocal, matrix, apply } = require('./formats');
const facts = require('./facts');

const CATEGORIES = [
  { id: 'buildings', label: 'Planets & terrain' }, { id: 'interactive', label: 'Map parts & switches' }, { id: 'enemies', label: 'Enemies' },
  { id: 'bosses', label: 'Bosses' }, { id: 'npcs', label: 'Characters' }, { id: 'items', label: 'Items' }, { id: 'vehicles', label: 'Rides' },
  { id: 'decorations', label: 'Scenery & sky' }, { id: 'nature', label: 'Gravity' }, { id: 'water', label: 'Areas & cameras' }, { id: 'effects', label: 'Sounds & effects' }, { id: 'markers', label: 'Starts, rails & points' },
];
// Only names the galaxy's own files make certain; the rest keep the game's internal name.
const TITLES = {
  AstroGalaxy: 'Comet Observatory', BeltConveyerExGalaxy: 'Sweet Sweet Galaxy', EggStarGalaxy: 'Good Egg Galaxy', HoneyBeeKingdomGalaxy: 'Honeyhive Galaxy',
  StarDustGalaxy: 'Space Junk Galaxy', BattleShipGalaxy: 'Battlerock Galaxy', CosmosGardenGalaxy: 'Gusty Garden Galaxy', IceVolcanoGalaxy: 'Freezeflame Galaxy', SandClockGalaxy: 'Dusty Dune Galaxy',
};
const AXES = ['x', 'y', 'z'];
const PLACED = /^jmp\/(placement|mapparts|childobj|start|generalpos)\/([^/]+)\/(\w+)$/;
const RAIL = /^jmp\/path\/commonpathpointinfo\.(\d+)$/;
// What ties a row to its own stage; a copy placed elsewhere starts without them.
const LINKS = /^(SW_|CommonPath_ID|ClippingGroupId|GroupId|DemoGroupId|ViewGroupId|CastId|MapParts_ID|Obj_ID|ParentID|ChildObjId|FollowId|CameraSetId|MessageId|AreaShapeNo$)/i;
const humanize = name => name.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
const pattern = glob => new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*\*\//g, '(?:.*/)?').replace(/\*/g, '[^/]*')}$`);

class Galaxy {
  // launcher: the sms-launcher source; files: folder with StageData and ObjectData; cache: where facts are kept
  constructor({ launcher, files, nebulaSource, nebulaInstall, cache }) {
    this.archive = require(path.join(launcher, 'src/archive.js'));
    this.j3d = require(path.join(launcher, 'src/j3d.js'));
    this.levelModel = require(path.join(launcher, 'src/level-model.js'));
    const folder = kind => [path.join(files, kind), path.join(files, kind, 'DATA/files', kind)].find(dir => fs.existsSync(dir) && fs.readdirSync(dir).some(f => f.endsWith('.arc')));
    this.stageDir = folder('StageData'); this.objectDir = folder('ObjectData');
    if (!this.stageDir || !this.objectDir) throw new Error(`No extracted StageData and ObjectData in ${files}.`);
    this.gameId = 'RMGE01';
    this.names = fs.readdirSync(this.stageDir).filter(f => f.endsWith('.arc')).map(f => f.slice(0, -4)).sort();
    this.objectFiles = new Map(fs.readdirSync(this.objectDir).filter(f => f.endsWith('.arc')).map(f => [f.slice(0, -4).toLowerCase(), f.slice(0, -4)]));
    this.archives = new Map(); this.collisions = new Map();
    this.facts = this.readFacts(cache, nebulaSource, nebulaInstall);
    this.keyRules = this.facts.keys.map(([glob, key]) => [pattern(glob), key]);
    this.cache = cache;
  }

  readFacts(cache, source, install) {
    const file = path.join(cache, 'facts.json');
    try { const saved = JSON.parse(fs.readFileSync(file, 'utf8')); if (saved.version === 1) return saved; } catch (_) { /* first run */ }
    const built = facts.build({ source, install, tables: this.everyTable(), stageNames: this.names });
    fs.mkdirSync(cache, { recursive: true });
    fs.writeFileSync(file, JSON.stringify(built));
    return built;
  }
  *everyTable() {
    for (const scene of this.names) {
      for (const [file, data] of this.stage(scene)) if (/^jmp\/|\.(bcsv|bcam|tbl)$/.test(file)) yield data;
      for (const [file, data] of this.scenario(scene) || []) if (file.endsWith('.bcsv')) yield data;
    }
    for (const name of this.objectFiles.values()) for (const [file, data] of this.object(name)) if (this.isObjectTable(file)) yield data;
  }
  isObjectTable(file) { return /\.(bcsv|banmt|pa|tbl)$|^groupinfo$/.test(file); }

  read(file) {
    if (this.archives.has(file)) { const kept = this.archives.get(file); this.archives.delete(file); this.archives.set(file, kept); return kept; }
    const files = this.archive.rarc(fs.readFileSync(file));
    this.archives.set(file, files);
    while (this.archives.size > 96) this.archives.delete(this.archives.keys().next().value);
    return files;
  }
  known(scene) { if (!this.names.includes(scene)) throw new Error(`There is no stage called ${scene}.`); return scene; }
  stage(scene) { return this.read(path.join(this.stageDir, `${this.known(scene)}.arc`)); }
  scenarioFile(scene) { return path.join(this.stageDir, scene, `${scene}Scenario.arc`); }
  scenario(scene) { return fs.existsSync(this.scenarioFile(this.known(scene))) ? this.read(this.scenarioFile(scene)) : null; }
  object(name) { const real = this.objectFiles.get(String(name).toLowerCase()); return real ? this.read(path.join(this.objectDir, `${real}.arc`)) : null; }
  table(data) { return bcsv(data, this.facts.columns); }
  isGalaxy(scene) { return fs.existsSync(this.scenarioFile(scene)); }
  label(scene) { return TITLES[scene] ? `${TITLES[scene]} (${scene})` : humanize(scene); }

  levels() {
    const worlds = [{ id: 'galaxy', name: 'Galaxies', scenes: [] }, { id: 'zone', name: 'Zones', scenes: [] }], scenes = {};
    for (const scene of this.names) {
      const world = worlds[this.isGalaxy(scene) ? 0 : 1];
      world.scenes.push(scene);
      scenes[scene] = { label: this.label(scene), world: world.id };
    }
    return { game: 'galaxy', disc: { gameId: this.gameId }, worlds, scenes, surfaces: [], groundTypes: [], cameraTypes: [], palette: [], paletteGroups: [], prefabs: [],
      worldNames: { galaxy: 'Galaxies', zone: 'Zones' }, defaultScene: this.names.includes('BeltConveyerExGalaxy') ? 'BeltConveyerExGalaxy' : worlds[0].scenes[0] };
  }

  // The zones a galaxy is made of, with their place: the galaxy itself has none.
  zones(scene) {
    const list = [{ name: scene, place: null, layer: null }];
    for (const [file, data] of this.stage(scene)) {
      const match = PLACED.exec(file);
      if (match?.[3] !== 'stageobjinfo') continue;
      for (const row of this.table(data).rows) if (this.names.includes(row.name)) list.push({ name: row.name, layer: match[2], place: { position: AXES.map(a => row[`pos_${a}`]), rotation: AXES.map(a => row[`dir_${a}`]) } });
    }
    return list;
  }
  scenarios(scene) {
    const data = this.scenario(scene)?.get('scenariodata.bcsv');
    if (!data) return [];
    const { columns, rows } = this.table(data), zones = columns.filter(c => this.names.includes(c.name)).map(c => c.name);
    return rows.map(row => ({ number: row.ScenarioNo, name: String(row.ScenarioName || ''), layers: Object.fromEntries(zones.map(zone => [zone, (row[zone] * 2) | 1])) })).sort((a, b) => a.number - b.number);
  }

  modelOf(name, row = {}) {
    if (!name) return null;
    const shaped = row.ShapeModelNo >= 0 ? `${name}${String(row.ShapeModelNo).padStart(2, '0')}` : null;
    for (const file of [shaped, name]) if (file && this.objectFiles.has(file.toLowerCase())) return `object|${this.objectFiles.get(file.toLowerCase())}`;
    return null;
  }
  category(table, name) {
    if (table === 'planetobjinfo') return /gravity/i.test(name) ? 'nature' : 'buildings';
    if (/^(areaobjinfo|cameracubeinfo|demoobjinfo)$/.test(table)) return 'water';
    if (table === 'soundinfo') return 'effects';
    if (/^(startinfo|generalposinfo|stageobjinfo)$/.test(table)) return 'markers';
    const fact = this.facts.objects[name.toLowerCase()];
    if (/sky|^VR/i.test(name) || fact?.folder === 'Map' && /Sky/.test(fact.class)) return 'decorations';
    if (/^(Coin|PurpleCoin|StarPiece|PowerStar|GrandStar|Kinoko|BlueChip|YellowChip)/.test(name)) return 'items';
    const folder = { Enemy: 'enemies', Boss: 'bosses', NPC: 'npcs', Ride: 'vehicles', Gravity: 'nature', AreaObj: 'water', Effect: 'effects' }[fact?.folder];
    return folder || (table === 'mappartsinfo' ? 'buildings' : /Simple|MapObjActor|Background|Astro/.test(fact?.class || '') ? 'decorations' : 'interactive');
  }

  // Every placed row of one stage file, in its own coordinates.
  placed(zone) {
    const out = [];
    for (const [file, data] of this.stage(zone)) {
      const rail = RAIL.exec(file), match = PLACED.exec(file);
      if (!rail && !match) continue;
      this.table(data).rows.forEach((row, index) => {
        const id = `${zone}|${file}|${index}`;
        if (rail) {
          out.push({ id, file, index, row, table: 'rail', layer: 'common', name: `Rail ${rail[1]}`, label: `Rail ${rail[1]} · point ${index}`, type: 'Rail point',
            local: { position: AXES.map(a => row[`pnt0_${a}`]), rotation: [0, 0, 0], scale: [1, 1, 1] } });
          return;
        }
        const [, , layer, table] = match, name = String(row.name ?? row.PosName ?? '') || table;
        const start = table === 'startinfo';
        out.push({ id, file, index, row, table, layer, name, label: start ? `Start ${row.MarioNo}` : humanize(name), type: start ? 'Start' : this.facts.objects[name.toLowerCase()]?.class || name,
          local: { position: AXES.map(a => row[`pos_${a}`] ?? 0), rotation: AXES.map(a => row[`dir_${a}`] ?? 0), scale: AXES.map(a => row[`scale_${a}`] ?? 1) } });
      });
    }
    return out;
  }

  load(scene) {
    const objects = [], zones = this.zones(scene), solid = { position: [], codes: [] };
    zones.forEach((zone, z) => {
      for (const item of this.placed(zone.name)) {
        const model = item.table === 'rail' ? null : item.table === 'startinfo' ? this.modelOf('Mario') : this.modelOf(item.name, item.row), transform = toWorld(zone.place, item.local);
        const main = z === 0 && item.table === 'startinfo' && item.row.MarioNo === 0;
        // a zone placed twice shows twice; both are the same rows
        const again = zones.slice(0, z).filter(other => other.name === zone.name).length;
        objects.push({ id: again ? `${item.id}|${again}` : item.id, type: main ? 'Mario' : item.type, variant: `${zone.name} · ${item.layer} · ${item.table}`, name: '', label: main ? "Mario's start" : item.label,
          category: item.table === 'rail' ? 'markers' : this.category(item.table, item.name), key: `${item.table}:${item.name}`, transform, model, note: this.note(item),
          zone: z, zoneName: zone.name, layer: item.layer, table: item.table, fixed: /^(planetobjinfo|mappartsinfo)$/.test(item.table) || /sky|^VR/i.test(item.name) });
        if (model && item.table !== 'startinfo') this.addSolid(solid, model.slice(7), transform);
      }
    });
    const start = objects.find(o => o.type === 'Mario') || objects.find(o => o.table === 'startinfo') || objects.find(o => o.model);
    return { game: 'galaxy', scene, label: this.label(scene), objects, stageModels: [], mario: this.modelOf('Mario'), sky: '#101a3a',
      start: { position: start?.transform.position || [0, 0, 0], rotation: start?.transform.rotation || [0, 0, 0] },
      collision: { position: Float32Array.from(solid.position), codes: Uint32Array.from(solid.codes), ground: null },
      zones, scenarios: this.scenarios(scene) };
  }
  note(item) {
    if (item.row.CommonPath_ID >= 0 || item.row.MapParts_ID >= 0) return `Here it ${item.row.CommonPath_ID >= 0 ? 'follows a rail' : 'is fixed to a map part'}. A copy in another stage starts without one, and some kinds cannot do without.`;
    if (item.table === 'rail') return 'A point of a rail. Moving it moves its curve handles too.';
    if (/^(areaobjinfo|cameracubeinfo)$/.test(item.table)) return 'An area: its scale is its size.';
    if (item.table === 'stageobjinfo') return 'Places a whole zone. Its objects move with it once the level is loaded again.';
    return '';
  }

  solid(name) {
    if (!this.collisions.has(name)) {
      const files = this.object(name), data = files?.get(`${name.toLowerCase()}.kcl`);
      let mesh = null;
      try { mesh = data ? kcl(data) : null; } catch (_) { /* drawn, but not clickable as ground */ }
      this.collisions.set(name, mesh);
    }
    return this.collisions.get(name);
  }
  addSolid(out, name, { position, rotation, scale }) {
    const mesh = this.solid(name);
    if (!mesh) return;
    const m = matrix(rotation), p = mesh.position;
    for (let i = 0; i < p.length; i += 3) for (const [k, v] of apply(m, [p[i] * scale[0], p[i + 1] * scale[1], p[i + 2] * scale[2]]).entries()) out.position.push(v + position[k]);
    for (const code of mesh.codes) out.codes.push(code);
  }

  model(ref) {
    const [kind, name] = String(ref).split('|'), files = kind === 'object' && this.object(name);
    if (!files) throw new Error('That model is not in the game files.');
    const models = [...files.keys()].filter(file => /^[^/]+\.b[dm][dl]$/.test(file));
    const file = models.find(f => f.replace(/\.\w+$/, '') === name.toLowerCase()) || models[0];
    if (!file) return null;
    return this.levelModel.bake(this.j3d.parseBmd(files.get(file)));
  }

  // Everything placed anywhere, once each, with the row a new copy starts from.
  catalog() {
    const file = path.join(this.cache, 'catalog.json'), version = 4;
    try { const saved = JSON.parse(fs.readFileSync(file, 'utf8')); if (saved.version === version) return saved; } catch (_) { /* first run */ }
    const items = new Map();
    for (const scene of this.names) for (const item of this.placed(scene)) {
      if (/^(rail|startinfo|stageobjinfo|childobjinfo)$/.test(item.table)) continue;
      const key = `${item.table}:${item.name}`, category = this.category(item.table, item.name);
      let entry = items.get(key);
      if (!entry) items.set(key, entry = { key, type: item.type, variant: '', label: item.label, category, worlds: [], scenes: [], count: 0, model: this.modelOf(item.name, item.row), source: { scene, id: item.id, fresh: true },
        scale: item.local.scale, note: this.note(item), search: `${item.label} ${item.name} ${item.type} ${item.table}`.toLowerCase() });
      entry.count++;
      const world = this.isGalaxy(scene) ? 'galaxy' : 'zone';
      if (!entry.worlds.includes(world)) entry.worlds.push(world);
      if (!entry.scenes.includes(scene)) entry.scenes.push(scene);
    }
    const order = CATEGORIES.map(c => c.id), result = { version, categories: CATEGORIES, items: [...items.values()].sort((a, b) => order.indexOf(a.category) - order.indexOf(b.category) || a.label.localeCompare(b.label)) };
    fs.writeFileSync(file, JSON.stringify(result));
    return result;
  }

  // --- Properties and tables ---
  row(id) {
    const [scene, file, index] = String(id).split('|'), data = this.stage(scene).get(file);
    if (!data) throw new Error('That object is not in the game files.');
    const table = this.table(data), row = table.rows[Number(index)];
    if (!row) throw new Error('That object is not in the game files.');
    return { scene, file, index: Number(index), row, columns: table.columns, path: `StageData/${scene}.arc/${file}` };
  }
  properties(id) {
    const { row, columns, file, path: gamePath } = this.row(id), args = this.facts.objects[String(row.name || '').toLowerCase()]?.args || {}, key = this.keyOf(gamePath);
    return { path: gamePath, file, columns: columns.filter(c => !/^(pos|dir|scale|pnt\d)_[xyz]$/.test(c.name)).map(c => ({
      name: c.name, type: c.type, min: c.min, max: c.max, value: row[c.name], label: args[c.name]?.label || '', fixed: c.name.startsWith('#') || key.includes(c.name) || c.name === 'name' })) };
  }
  keyOf(gamePath) { const at = gamePath.toLowerCase().replace(/\.arc(?=\/)/g, ''); return this.keyRules.find(([test]) => test.test(at))?.[1] || ['#']; }

  tableList(scene) {
    const list = [], add = (group, gamePath) => list.push({ group, path: gamePath, label: gamePath.split('/').slice(2).join('/') });
    if (this.scenario(scene)) for (const file of this.scenario(scene).keys()) if (file.endsWith('.bcsv')) list.push({ group: 'Stars and zones', path: `StageData/${scene}Scenario.arc/${file}`, label: file });
    for (const zone of new Set(this.zones(scene).map(z => z.name))) {
      for (const [file, data] of this.stage(zone)) if (/^jmp\/|\.(bcam|tbl|bcsv)$/.test(file) && data.readUInt32BE(0)) add(this.label(zone), `StageData/${zone}.arc/${file}`);
      const light = `light${zone.toLowerCase()}.bcsv`;
      if (this.object('LightData')?.has(light)) list.push({ group: this.label(zone), path: `ObjectData/LightData.arc/${light}`, label: 'Lights by area' });
    }
    list.push({ group: 'Whole game', path: 'ObjectData/LightData.arc/lightdata.bcsv', label: 'Light presets' });
    for (const name of this.objectFiles.values()) if (name !== 'LightData') for (const [file, data] of this.object(name)) if (/\.(bcsv|banmt|pa)$/.test(file) && data.length >= 16 && data.readUInt32BE(0)) list.push({ group: 'Whole game', path: `ObjectData/${name}.arc/${file}`, label: `${name} · ${file}` });
    return list.filter(entry => this.tableData(entry.path));
  }
  tableData(gamePath) {
    const match = /^(StageData|ObjectData)\/(.+?)\.arc\/(.+)$/.exec(String(gamePath));
    if (!match) return null;
    const [, kind, archive, file] = match;
    if (kind === 'ObjectData') return this.object(archive)?.get(file) || null;
    if (this.names.includes(archive)) return this.stage(archive).get(file) || null;
    const scene = archive.replace(/Scenario$/, '');  // a galaxy's own archive of stars, beside the stage's
    return this.names.includes(scene) ? this.scenario(scene)?.get(file) || null : null;
  }
  gameTable(gamePath) {
    const data = this.tableData(gamePath);
    if (!data) throw new Error('That table is not in the game files.');
    return { path: gamePath, key: this.keyOf(gamePath), ...this.table(data) };
  }

  // --- Export ---
  // The project's changes as patches: { "game path": { patch, key, set, add, remove } }, and Mario's numbers.
  patches(project) {
    const base = this.known(project.base), zones = this.zones(base), out = {};
    const patchOf = gamePath => out[gamePath] ||= { key: this.keyOf(gamePath), set: new Map(), remove: [], add: [] };
    const where = (gamePath, table, index) => {
      const key = this.keyOf(gamePath);
      if (key[0] === '#') return { '#': index };
      const row = table.rows[index], result = Object.fromEntries(key.map(name => [name, row[name]]));
      if (table.rows.filter(other => key.every(name => other[name] === row[name])).length > 1) throw new Error(`${gamePath} has more than one row called ${Object.values(result).join(', ')}; the game cannot tell them apart.`);
      return result;
    };
    const set = (gamePath, table, index, values) => {
      const patch = patchOf(gamePath), known = new Map(table.columns.map(c => [c.name, c]));
      for (const [name, value] of Object.entries(values)) {
        if (!known.has(name) || name.startsWith('#')) throw new Error(`${gamePath} has no column called ${name}.`);
        const { type, min, max } = known.get(name);
        if (type === 'text' ? typeof value !== 'string' : !Number.isFinite(value) || type === 'int' && (!Number.isInteger(value) || value < min || value > max)) throw new Error(`${name} in ${gamePath} cannot be ${JSON.stringify(value)}.`);
      }
      const entry = patch.set.get(index) || { where: where(gamePath, table, index), values: {} };
      Object.assign(entry.values, values);
      patch.set.set(index, entry);
    };
    const placeValues = (row, t, before) => {
      const values = {};
      for (const [field, list, old] of [['pos', t.position, before?.position], ['dir', t.rotation, before?.rotation], ['scale', t.scale, before?.scale]])
        // a turn is written whole: the same turn has several sets of angles, which must not be mixed
        AXES.forEach((axis, i) => { if (`${field}_${axis}` in row && (!old || (field === 'dir' ? list.some((v, k) => Math.abs(v - old[k]) > 5e-4) : Math.abs(list[i] - old[i]) > 5e-4))) values[`${field}_${axis}`] = Math.round(list[i] * 1e4) / 1e4; });
      return values;
    };

    for (const [id, edit] of Object.entries(project.edits || {})) {
      const copy = Number(String(id).split('|')[3] || 0), found = this.row(id), table = this.table(this.stage(found.scene).get(found.file));
      const zone = zones.filter(z => z.name === found.scene)[copy];
      if (!zone) throw new Error(`${id} is not part of ${base}.`);
      const item = this.placed(found.scene).find(p => p.file === found.file && p.index === found.index);
      if (edit.removed) {
        if (this.keyOf(found.path)[0] === '#') throw new Error('A rail point cannot be removed: later points would change places.');
        patchOf(found.path).remove.push(where(found.path, table, found.index));
        continue;
      }
      const values = { ...edit.values };
      if (edit.transform) {
        const local = toLocal(zone.place, edit.transform);
        if (item.table === 'rail') { local.position.forEach((v, i) => { const by = v - item.local.position[i]; if (Math.abs(by) > 5e-4) for (const k of [0, 1, 2]) values[`pnt${k}_${AXES[i]}`] = Math.round((found.row[`pnt${k}_${AXES[i]}`] + by) * 1e4) / 1e4; }); }
        else {
          // the zone's turn makes tiny differences; only what moved is written
          const before = toLocal(zone.place, toWorld(zone.place, item.local)), same = before.rotation.every((v, i) => Math.abs(v - local.rotation[i]) < 5e-3);
          Object.assign(values, placeValues(found.row, same ? { ...local, rotation: before.rotation } : local, before));
        }
      }
      if (Object.keys(values).length) set(found.path, table, found.index, values);
    }

    const used = new Map();
    for (const added of project.added || []) {
      const source = this.row(added.source.id), [, folder, , name] = /^jmp\/(\w+)\/(\w+)\/(\w+)$/.exec(source.file) || [];
      const layer = /^(common|layer[a-p])$/.test(added.layer || '') ? added.layer : 'common', file = `jmp/${folder}/${layer}/${name}`;
      if (!folder || /^(start|generalpos)$/.test(folder)) throw new Error(`${added.label} cannot be added as a new object.`);
      const data = this.stage(base).get(file);
      if (!data) throw new Error(`${base} has no ${layer} layer for ${added.label}.`);
      const target = this.table(data), gamePath = `StageData/${base}.arc/${file}`, group = `${folder}/${name}`;
      if (!used.has(group)) used.set(group, Math.max(-1, ...[...this.stage(base)].flatMap(([other, bytes]) => { const m = PLACED.exec(other); return m && m[1] === folder ? this.table(bytes).rows.map(r => r.l_id ?? -1) : []; })));
      const id = used.get(group) + 1;
      used.set(group, id);
      const row = { ...source.row };
      if (added.source.fresh || source.scene !== base) for (const column of Object.keys(row)) if (LINKS.test(column) && typeof row[column] === 'number') row[column] = -1;
      Object.assign(row, added.values, placeValues(row, added.transform), { l_id: id });
      const allowed = target.rows.length ? new Set(target.columns.map(c => c.name)) : null;
      patchOf(gamePath).add.push(Object.fromEntries(Object.entries(row).filter(([column]) => !column.startsWith('#') && (!allowed || allowed.has(column)))));
    }

    for (const [gamePath, rows] of Object.entries(project.tables || {})) {
      const table = this.gameTable(gamePath);
      for (const [index, values] of Object.entries(rows)) if (Object.keys(values).length) { if (!table.rows[index]) throw new Error(`${gamePath} has no row ${index}.`); set(gamePath, table, Number(index), values); }
    }
    return Object.fromEntries(Object.entries(out).map(([gamePath, { key, set: sets, remove, add }]) => {
      const gone = new Set(remove.map(w => JSON.stringify(w)));  // a removed row takes no other change
      const changed = [...sets.values()].filter(entry => !gone.has(JSON.stringify(entry.where)));
      return [gamePath, { patch: 1, key, ...changed.length && { set: changed }, ...add.length && { add }, ...remove.length && { remove } }];
    }));
  }

  physics(project) {
    const known = new Map(this.facts.physics.map(f => [f.name, f])), out = [];
    for (const [name, values] of Object.entries(project.physics || {})) for (const [index, value] of Object.entries(values)) {
      const field = known.get(name);
      if (!field || !(Number(index) in field.values) || !Number.isFinite(value) || field.whole && !Number.isInteger(value)) throw new Error(`Mario's ${name} cannot be ${value}.`);
      if (Math.fround(value) !== Math.fround(field.values[index])) out.push([name, Number(index), value]);
    }
    return out;
  }

  // Writes the mod to `folder` (made new). `play`: { stage, scenario } starts the game in the stage.
  buildMod(project, folder, { code, play = null } = {}) {
    const patches = this.patches(project), numbers = this.physics(project), id = modId(project.name);
    if (fs.existsSync(folder)) throw new Error(`${folder} is already there.`);
    const write = (file, data) => { const at = path.join(folder, file); fs.mkdirSync(path.dirname(at), { recursive: true }); fs.writeFileSync(at, data); };
    const needsCode = Boolean(numbers.length || play);
    if (needsCode && !fs.existsSync(code)) throw new Error('Mario\'s physics and Play need the editor\'s game code: run build-mod.bat once.');
    write('luma.json', JSON.stringify({ format: '1.0', id, version: '1.0.0', name: project.name, summary: `Changes to ${this.label(project.base)} made in the level editor.`.slice(0, 120), authors: ['level-editor'],
      game: { id: 'RMG', regions: [this.gameId] }, layers: [{ name: 'base' }], ...needsCode && { code: { platforms: ['windows-x64'] } } }, null, 2));
    fs.mkdirSync(path.join(folder, 'layers/base'), { recursive: true });
    for (const [gamePath, patch] of Object.entries(patches)) write(`layers/base/patches/${gamePath}.json`, JSON.stringify(patch, null, 1));
    if (needsCode) {
      fs.mkdirSync(path.join(folder, 'code/windows-x64'), { recursive: true });
      write('code/windows-x64/mod.dll', withSettings(fs.readFileSync(code), [...play ? [`stage ${play.stage} ${play.scenario}`] : [], ...numbers.map(([name, index, value]) => `number ${name} ${index} ${value.toFixed(6)}`), ''].join('\n')));
    }
    return { id, folder, tables: Object.keys(patches).length, numbers: numbers.length };
  }
}
// The settings go in the space native/editor_mod.c keeps for them.
function withSettings(library, text) {
  const start = library.indexOf('@LEVEL-SETTINGS\0'), end = library.indexOf('@SETTINGS-END\0'), room = start < 0 || end < start ? 0 : end - start - 16;
  const bytes = Buffer.from(text, 'ascii');
  if (bytes.length >= room) throw new Error(room ? 'Too many changed numbers for one mod.' : 'The editor\'s game code is out of date: run build-mod.bat again.');
  bytes.copy(library, start + 16);
  return library;
}
const modId = name => `level-${String(name).normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'edit'}`;

module.exports = { Galaxy, modId };
