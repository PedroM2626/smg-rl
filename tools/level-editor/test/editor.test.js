'use strict';
// Portable tests: made-up tables and stages, no game files.
const test = require('node:test'), assert = require('node:assert'), fs = require('fs'), os = require('os'), path = require('path'), http = require('http');
const { bcsv, writeBcsv, hash, hex, matrix, angles, apply, product, toWorld, toLocal, kcl } = require('../formats');
const { Galaxy, modId } = require('../galaxy');
const wire = require('../public/wire.js');
const { findings } = require('../play');
const { createApp } = require('../server');
const { Second } = require('../galaxy2');
const { split } = require('../overlay');
const pak = require('../pak');

const KIND = { int: [0, 4], float: [2, 4], short: [4, 2], byte: [5, 1], text: [6, 4] };
function table(columns, rows) {
  let size = 0;
  const fields = columns.map(([name, type, mask = 0xffffffff, shift = 0]) => { const at = size; size += KIND[type][1]; return { name, kind: KIND[type][0], at, mask, shift }; });
  size = Math.ceil(size / 4) * 4;
  const data = 16 + fields.length * 12, strings = [], out = Buffer.alloc(data + rows.length * size);
  let used = 0;
  out.writeUInt32BE(rows.length, 0); out.writeUInt32BE(fields.length, 4); out.writeUInt32BE(data, 8); out.writeUInt32BE(size, 12);
  fields.forEach((f, i) => { const at = 16 + i * 12; out.writeUInt32BE(hash(f.name), at); out.writeUInt32BE(f.mask, at + 4); out.writeUInt16BE(f.at, at + 8); out[at + 10] = f.shift; out[at + 11] = f.kind; });
  rows.forEach((row, r) => fields.forEach((f, i) => {
    const at = data + r * size + f.at, v = row[i];
    if (f.kind === 2) out.writeFloatBE(v, at); else if (f.kind === 4) out.writeInt16BE(v, at); else if (f.kind === 5) out[at] = v & 255;
    else if (f.kind === 6) { out.writeUInt32BE(used, at); const s = Buffer.from(`${v}\0`); strings.push(s); used += s.length; } else out.writeInt32BE(v, at);
  }));
  return Buffer.concat([out, ...strings]);
}
const names = list => Object.fromEntries(list.map(n => [hex(hash(n)), n]));

test('tables: every kind of cell, and columns with no known name', () => {
  const { columns, rows } = bcsv(table([['l_id', 'int'], ['pos_x', 'float'], ['SW_A', 'short'], ['PlayerLight0ColorR', 'byte'], ['Fix', 'byte'], ['name', 'text'], ['Unknown', 'int', 0xf0, 4]], [[7, 1.5, -1, 200, -2, 'Kuribo', 0x50]]), names(['l_id', 'pos_x', 'SW_A', 'PlayerLight0ColorR', 'Fix', 'name']));
  assert.deepStrictEqual(rows, [{ l_id: 7, pos_x: 1.5, SW_A: -1, PlayerLight0ColorR: 200, Fix: -2, name: 'Kuribo', [`#${hex(hash('Unknown'))}`]: 5 }]);
  assert.deepStrictEqual([columns[2].min, columns[2].max, columns[6].max], [-32768, 65535, 15]);
  assert.throws(() => bcsv(Buffer.from('not a table, too short to be one')));
});

test('turns: angles give back the same turn, also straight up', () => {
  for (const turn of [[0, 0, 0], [10, 20, 30], [-170, 60, 95], [33, 90, 0], [12, -90, 40], [180, 20, -180]]) {
    const a = matrix(turn).flat(), b = matrix(angles(matrix(turn))).flat();
    a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-5, `${turn}`));
  }
});

test('zones: into the galaxy and back', () => {
  const zone = { position: [100, -20, 5], rotation: [15, -35, 70] }, t = { position: [1, 2, 3], rotation: [5, 100, -60], scale: [1, 2, 3] }, back = toLocal(zone, toWorld(zone, t));
  back.position.forEach((v, i) => assert.ok(Math.abs(v - t.position[i]) < 1e-9));
  assert.deepStrictEqual(product(matrix(back.rotation), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).flat().map(v => +v.toFixed(4)), matrix(t.rotation).flat().map(v => +v.toFixed(4)));
  assert.deepStrictEqual(apply(matrix([0, 0, 90]), [1, 0, 0]).map(Math.round), [0, 1, 0]);
});

test('collision: one prism gives its triangle', () => {
  const out = Buffer.alloc(56 + 12 + 48 + 16), f = (at, list) => list.forEach((v, i) => out.writeFloatBE(v, at + i * 4)), r = Math.SQRT1_2;
  [56, 68, 116 - 16, 132].forEach((v, i) => out.writeUInt32BE(v, i * 4));
  f(56, [0, 0, 0]); f(68, [0, 1, 0, 0, 0, -1, -1, 0, 0, r, 0, r]);
  out.writeFloatBE(r, 116); [0, 0, 1, 2, 3, 9].forEach((v, i) => out.writeUInt16BE(v, 120 + i * 2));
  const { position, codes } = kcl(out);
  assert.deepStrictEqual([...codes], [9]);
  assert.deepStrictEqual([0, 3, 6].map(i => [...position.slice(i, i + 3)].map(v => Math.round(v) || 0).join()).sort(), ['0,0,0', '0,0,1', '1,0,0']);
});

test('answers: typed arrays cross the wire', () => {
  const bytes = wire.encode({ a: [1, { p: Float32Array.of(1, 2.5) }], b: Buffer.from('xyz'), n: null, e: new Uint32Array(0) }), back = wire.decode(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  assert.deepStrictEqual([...back.a[1].p], [1, 2.5]);
  assert.strictEqual(Buffer.from(back.b).toString(), 'xyz');
  assert.strictEqual(back.n, null);
});

// A galaxy of one stage and one turned zone, without reading files.
function madeUp() {
  const place = ['pos_x', 'pos_y', 'pos_z', 'dir_x', 'dir_y', 'dir_z', 'scale_x', 'scale_y', 'scale_z'], columns = [['name', 'text'], ['l_id', 'int'], ['Obj_arg0', 'int'], ['SW_A', 'short'], ...place.map(n => [n, 'float'])];
  const row = (name, id, at, turn = [0, 0, 0], arg = -1) => [name, id, arg, 3, ...at, ...turn, 1, 1, 1], file = 'jmp/placement/common/objinfo';
  const zone = [['name', 'text'], ['l_id', 'int'], ...place.slice(0, 6).map(n => [n, 'float'])];
  const stages = {
    HomeGalaxy: new Map([[file, table(columns, [row('Kuribo', 4, [1, 2, 3], [180, 10, 180]), row('Coin', 9, [0, 0, 0])])], ['jmp/placement/layera/objinfo', table(columns, [row('Coin', 12, [5, 5, 5])])], ['jmp/placement/common/stageobjinfo', table(zone, [['SideZone', 1, 1000, 0, 0, 0, 90, 0]])]]),
    SideZone: new Map([[file, table(columns, [row('Kuribo', 4, [10, 0, 0])])]]),
  };
  const g = Object.create(Galaxy.prototype);
  Object.assign(g, { names: Object.keys(stages), gameId: 'RMGE01', objectFiles: new Map(), collisions: new Map(), keyRules: [[/^stagedata\/[^/]*\/jmp\/placement\//, ['l_id']]],
    facts: { columns: names(columns.map(c => c[0])), objects: { kuribo: { name: 'Kuribo', class: 'Kuribo', folder: 'Enemy', args: { Obj_arg0: { label: 'State' } } } }, physics: [{ name: 'mJumpHeight', whole: false, values: [22, 26] }, { name: 'mTime', whole: true, values: [5] }] },
    stage(scene) { return stages[this.known(scene)]; }, scenario: () => null, scenarioFile: () => '' });
  return { g, file, home: `StageData/HomeGalaxy.arc/${file}` };
}
const project = extra => ({ format: 'sms-world', game: 'galaxy', name: 'My test', base: 'HomeGalaxy', edits: {}, added: [], tables: {}, physics: {}, ...extra });

test('export: what is not changed is not written', () => {
  const { g } = madeUp();
  for (const o of g.load('HomeGalaxy').objects) assert.deepStrictEqual(g.patches(project({ edits: { [o.id]: { transform: o.transform } } })), {});
});

test('export: move, turn, property and removal, by key', () => {
  const { g, file, home } = madeUp(), id = `HomeGalaxy|${file}|0`;
  const at = g.load('HomeGalaxy').objects.find(o => o.id === id).transform;
  const patch = g.patches(project({ edits: { [id]: { transform: { ...at, position: [1, 50, 3] }, values: { Obj_arg0: 2 } }, [`HomeGalaxy|${file}|1`]: { removed: true } } }))[home];
  assert.deepStrictEqual(patch, { patch: 1, key: ['l_id'], set: [{ where: { l_id: 4 }, values: { Obj_arg0: 2, pos_y: 50 } }], remove: [{ l_id: 9 }] });
  // the row keeps this turn as [180, 10, 180]: a new turn is written whole, not mixed with it
  const turned = g.patches(project({ edits: { [id]: { transform: { ...at, rotation: [180, 30, 180] } } } }))[home].set[0].values;
  assert.deepStrictEqual(Object.keys(turned), ['dir_x', 'dir_y', 'dir_z']);
});

test('export: an object of a turned zone is written in the zone\'s own place', () => {
  const { g, file } = madeUp(), id = `SideZone|${file}|0`, at = g.load('HomeGalaxy').objects.find(o => o.id === id).transform;
  assert.deepStrictEqual(at.position.map(Math.round), [1000, 0, -10]);
  const values = g.patches(project({ edits: { [id]: { transform: { ...at, position: [1000, 0, -30] } } } }))[`StageData/SideZone.arc/${file}`].set[0].values;
  assert.deepStrictEqual(values, { pos_x: 30 });
});

test('export: added objects get a new key and no links to another stage', () => {
  const { g, file, home } = madeUp(), added = { label: 'Kuribo', source: { scene: 'SideZone', id: `SideZone|${file}|0`, fresh: true }, transform: { position: [1, 2, 3], rotation: [0, 0, 0], scale: [2, 2, 2] }, values: { Obj_arg0: 6 } };
  const rows = g.patches(project({ added: [added, added] }))[home].add;
  assert.deepStrictEqual(rows.map(r => r.l_id), [13, 14]);
  assert.deepStrictEqual([rows[0].SW_A, rows[0].Obj_arg0, rows[0].scale_x, rows[0].name], [-1, 6, 2, 'Kuribo']);
});

test('export: an added object brings only the columns its new table has, an empty table too', () => {
  const { g, file } = madeUp(), stage = g.stage, bare = table([['name', 'text'], ['l_id', 'int'], ['pos_x', 'float']], []);
  g.stage = function (scene) { const files = stage.call(this, scene); return scene === 'HomeGalaxy' ? new Map([...files, [file, bare]]) : files; };
  const added = { label: 'Kuribo', source: { scene: 'SideZone', id: `SideZone|${file}|0`, fresh: true }, transform: { position: [1, 2, 3], rotation: [0, 0, 0], scale: [1, 1, 1] }, values: {} };
  assert.deepStrictEqual(g.patches(project({ added: [added] }))[`StageData/HomeGalaxy.arc/${file}`].add, [{ name: 'Kuribo', l_id: 13, pos_x: 1 }]);
});

test('export: values that do not fit are refused', () => {
  const { g, file, home } = madeUp(), edit = values => () => g.patches(project({ edits: { [`HomeGalaxy|${file}|0`]: { values } } }));
  assert.throws(edit({ Obj_arg0: 1.5 }), /cannot be/);
  assert.throws(edit({ SW_A: 70000 }), /cannot be/);
  assert.throws(edit({ Nothing: 1 }), /no column/);
  assert.throws(() => g.patches(project({ tables: { [home]: { 99: { Obj_arg0: 1 } } } })), /no row/);
  assert.throws(() => g.patches(project({ base: 'Nowhere' })), /no stage/);
});

test('physics: only changed numbers, each checked', () => {
  const { g } = madeUp();
  assert.deepStrictEqual(g.physics(project({ physics: { mJumpHeight: { 0: 40, 1: 26 } } })), [['mJumpHeight', 0, 40]]);
  for (const physics of [{ mNothing: { 0: 1 } }, { mJumpHeight: { 7: 1 } }, { mTime: { 0: 1.5 } }]) assert.throws(() => g.physics(project({ physics })), /cannot be/);
});

test('mod: a whole folder, with the settings inside its code', t => {
  const { g } = madeUp(), dir = fs.mkdtempSync(path.join(os.tmpdir(), 'level-editor-')), code = path.join(dir, 'editor_mod.dll');
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(code, Buffer.concat([Buffer.from('head@LEVEL-SETTINGS\0'), Buffer.alloc(200), Buffer.from('@SETTINGS-END\0\0\0tail')]));
  const built = g.buildMod(project({ physics: { mJumpHeight: { 0: 40 } } }), path.join(dir, 'mod'), { code, play: { stage: 'HomeGalaxy', scenario: 2 } });
  assert.strictEqual(JSON.parse(fs.readFileSync(path.join(built.folder, 'luma.json'), 'utf8')).id, 'level-my-test');
  assert.ok(fs.readFileSync(path.join(built.folder, 'code/windows-x64/mod.dll'), 'latin1').includes('stage HomeGalaxy 2\nnumber mJumpHeight 0 40.000000\n\0'));
  const luigi = g.buildMod(project(), path.join(dir, 'luigi'), { code, play: { stage: 'HomeGalaxy', scenario: 1, character: 'Luigi' } });
  assert.ok(fs.readFileSync(path.join(luigi.folder, 'code/windows-x64/mod.dll'), 'latin1').includes('stage HomeGalaxy 1 Luigi\n\0'));
  assert.throws(() => g.buildMod(project(), path.join(dir, 'mod'), { code }), /already there/);
  assert.strictEqual(modId('Ação & jump!'), 'level-acao-jump');
});

test('play: the validator\'s findings', t => {
  const file = path.join(os.tmpdir(), `level-editor-${process.pid}.check`);
  t.after(() => fs.rmSync(file, { force: true }));
  assert.strictEqual(findings(file), null);
  fs.writeFileSync(file, 'files 1\nf\t402\t0\t7\t1\tlayers/base/patches/a.json\tlevel-x: layers/base/patches/a.json line 7: a row exists.\tagain\nend 4\n');
  assert.deepStrictEqual(findings(file), [{ rule: 402, error: true, words: 'patches/a.json line 7: a row exists.' }]);
});

test('server: only the editor on this computer may ask', async t => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'level-editor-')), server = createApp({ home, launcher: home });
  t.after(() => { server.close(); fs.rmSync(home, { recursive: true, force: true }); });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  const ask = (url, headers = {}, method = 'POST') => new Promise((done, failed) => http.request({ port: server.address().port, host: '127.0.0.1', path: url, method, headers }, r => { r.resume(); done(r.statusCode); }).on('error', failed).end('[]'));
  assert.strictEqual(await ask('/api/galaxy/games', { 'X-Level-Editor': '1' }), 200);
  assert.strictEqual(await ask('/api/galaxy/games'), 403);
  assert.strictEqual(await ask('/api/galaxy/games', { 'X-Level-Editor': '1', Host: 'evil.example' }), 403);
  assert.strictEqual(await ask('/api/galaxy/constructor', { 'X-Level-Editor': '1' }), 404);
  assert.strictEqual(await ask('/public/..%2fserver.js', {}, 'GET'), 404);
  assert.strictEqual(await ask('/api/galaxy/levels', { 'X-Level-Editor': '1' }), 400);
});

test('tables: written back as they were read', () => {
  const data = table([['l_id', 'int'], ['pos_x', 'float'], ['SW_A', 'short'], ['Fix', 'byte'], ['name', 'text'], ['Low', 'int', 0x0f, 0], ['High', 'int', 0xf0, 4]], [[7, 1.5, -1, -2, 'Kuribo', 3, 9], [8, -4, 12, 5, 'Coin', 0, 15]]);
  const known = names(['l_id', 'pos_x', 'SW_A', 'Fix', 'name', 'Low', 'High']), read = bcsv(data, known);
  assert.deepStrictEqual(bcsv(writeBcsv(read), known).rows, read.rows);
});

// Galaxy 2 beside Galaxy 1, without reading files: a class both have, one only the second has, and what each can become.
function twoGames() {
  const { g, file } = madeUp(), objects = { ...g.facts.objects };
  for (const [name, kind, form] of [['MoveStep', 'RailMoveObj'], ['Board', 'SimpleMapObj'], ['SwitchCube', 'AreaObj', 'CenterOriginCube'], ['SwitchSphere', 'AreaObj', 'Sphere']]) objects[name.toLowerCase()] = { name, class: kind, form, args: {} };
  g.facts = { ...g.facts, objects };
  const s = Object.create(Second.prototype), archives = { NewLift: ['newlift.bdl'], NewRock: ['newrock.bdl', 'newrock.kcl'], NewLava: ['newlava.bdl'], NewGhost: ['newghost.bdl'], NewBridge: ['newbridge.kcl'], NewPlanet: ['newplanet.bdl'],
    NewCloud: ['newcloud.bdl', 'newcloud.kcl', 'actorinfo/shadow.bcsv'], CloudShadow: ['cloudshadow.bdl'] };
  Object.assign(s, { first: { objects, planets: new Set(['oldplanet']) }, names: ['G2Home'], made: new Map(), likeOf: new Map([['RailMoveObj', 'MoveStep'], ['SimpleMapObj', 'Board'], ['SimpleClipPartsObj', 'Cover']]), planets: new Map([['newplanet', { PlanetName: 'NewPlanet' }]]),
    classes: new Map([['newlift', 'RailMoveObj'], ['newrock', 'OnlyInTwo'], ['newlava', 'SimpleClipPartsObj'], ['newghost', 'OnlyInTwo']]), objectFiles: new Map(Object.keys(archives).map(n => [n.toLowerCase(), n])), object: name => new Map(archives[name].map(f => [f, f.endsWith('.bcsv') ? table([['Model', 'text']], [['CloudShadow']]) : null])) });
  g.facts.columns = { ...g.facts.columns, ...names(['Model']) };
  return Object.assign(g, { second: s, names: [...g.names, 'G2Home'], own: new Set(), file });
}

test('Galaxy 2: what Galaxy 1 makes of each object', () => {
  const g = twoGames(), how = (name, kind = 'objinfo') => g.support(kind, name);
  assert.deepStrictEqual([how('Kuribo').how, how('OldPlanet').how, how('NewPlanet').how, how('NewGhost').how, how('NoSuchThing').how], ['same', 'same', 'planet', 'none', 'none']);
  assert.deepStrictEqual(how('NewLift'), { how: 'like', like: 'MoveStep', type: 'RailMoveObj' });
  assert.deepStrictEqual([how('NewRock').like, how('NewRock').still, how('NewBridge').how, how('NewLava').like], ['Board', true, 'none', 'Board']);
  assert.deepStrictEqual(g.archivesOf('NewCloud'), ['NewCloud', 'CloudShadow']);
});

test('Galaxy 2: areas take Galaxy 1\'s shape names and origins', () => {
  const g = twoGames(), row = { name: 'SwitchArea', pos_x: 0, pos_y: 100, pos_z: 0, dir_x: 0, dir_y: 0, dir_z: 0, scale_x: 1, scale_y: 2, scale_z: 1 };
  assert.deepStrictEqual([g.second.area({ ...row, AreaShapeNo: 0 }).name, g.second.area({ ...row, AreaShapeNo: 0 }).pos_y], ['SwitchCube', 1100]);
  assert.strictEqual(g.second.area({ ...row, AreaShapeNo: 1 }).pos_y, 100);
  assert.strictEqual(g.second.area({ ...row, AreaShapeNo: 2 }).name, 'SwitchSphere');
});

test('Galaxy 2: an object keeps only the switches Galaxy 1 gives its class', () => {
  const g = twoGames(), row = { SW_A: 5, SW_B: 6, SW_APPEAR: 7, CommonPath_ID: 2, Obj_arg0: 1 };
  // the made-up stages of Galaxy 1 give Kuribo switch A, and nothing to the others
  assert.deepStrictEqual(g.fitting('objinfo', { name: 'Kuribo', ...row }), { name: 'Kuribo', ...row, SW_B: -1 });
  assert.deepStrictEqual(g.fitting('objinfo', { name: 'NewLift', ...row }), { name: 'NewLift', ...row, SW_A: -1, SW_B: -1 });
  assert.deepStrictEqual(g.fitting('objinfo', { name: 'NewRock', ...row }), { name: 'NewRock', SW_A: -1, SW_B: -1, SW_APPEAR: 7, CommonPath_ID: -1, Obj_arg0: -1 });
  assert.deepStrictEqual(g.fitting('areaobjinfo', { name: 'SwitchCube', ...row }), { name: 'SwitchCube', ...row });
});

test('play: converted objects are added to the game\'s store of a level', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pak-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const store = (name, folder, files) => {
    const at = path.join(dir, name), fd = fs.openSync(at, 'w+'), children = [];
    let end = 64;
    for (const [file, text] of Object.entries(files)) { fs.writeSync(fd, Buffer.from(text), 0, text.length, end); children.push({ name: file, flags: 0, at: end, size: text.length }); end += text.length; }
    pak.writeIndex(fd, end, { version: 9, id: Buffer.from('RMGE01\0\0'), root: { name: '', flags: 1, children: [{ name: folder, flags: 1, children: [{ name: `Of${name}`, flags: 3, children }] }] } });
    fs.closeSync(fd);
    return at;
  };
  const level = store('Level', 'StageData', { 'a.bin': 'stage' }), rock = store('Rock', 'ObjectData', { 'rock.bdl': 'model', 'rock.kcl': 'ground!' });
  assert.strictEqual(pak.addStores(level, [rock], 'ObjectData'), 1);
  assert.strictEqual(pak.addStores(level, [rock], 'ObjectData'), 0);
  const fd = fs.openSync(level, 'r'), { root } = pak.readIndex(fd);
  t.after(() => fs.closeSync(fd));
  const text = node => { const out = Buffer.alloc(node.size); fs.readSync(fd, out, 0, node.size, node.at); return out.toString(); };
  assert.deepStrictEqual(root.children.map(c => [c.name, c.children[0].name, c.children[0].children.map(text)]), [['StageData', 'OfLevel', ['stage']], ['ObjectData', 'OfRock', ['model', 'ground!']]]);
  assert.deepStrictEqual(pak.pathHash('A/b'), pak.pathHash('a/B'));
  assert.deepStrictEqual(pak.pathHash('a').map(v => v.toString(16)), ['af63dc4c', '8601ec8c']);  // FNV-1a's published value
});

test('play: a plan\'s object archives are told from the rest', () => {
  const plan = split('RMGE01\nbase\tC:/game.pak\n/ObjectData/Rock.arc\tC:/mods/Rock.arc\n/StageData/G2Home.arc\tC:/mods/G2Home.arc\n');
  assert.deepStrictEqual([plan.objects.map(o => o.name), plan.head.length, plan.rest.length], [['Rock'], 2, 3]);
});
