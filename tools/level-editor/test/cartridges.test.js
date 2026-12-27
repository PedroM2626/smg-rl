'use strict';
// Super Mario 64, its DS version and Sunshine's Play, on made-up data: no game files.
const test = require('node:test'), assert = require('node:assert'), fs = require('fs'), os = require('os'), path = require('path');
const { unpackMio0, packMio0 } = require('../n64');
const { fromZxy, toZxy } = require('../sm64');
const { Cartridge, unpackLz, unpackBlz, crc16 } = require('../nds');
const { texture, ground, turn, pose, drawModel } = require('../bmd');
const { Mesh } = require('../mesh');
const { matrix } = require('../formats');
const { startPatch, patchFile, write } = require('../dolphin');
const emulator = require('../emulator');

test('N64: what is packed is unpacked the same', () => {
  const text = Buffer.from('coin coin coin goomba coin '.repeat(300)), noise = Buffer.from(Array.from({ length: 999 }, (_, i) => i * i * 31 >> 3 & 255));
  for (const data of [text, noise, Buffer.from('ab')]) assert.deepStrictEqual(unpackMio0(packMio0(data), 0).subarray(0, data.length), data);
  assert.ok(packMio0(text).length < text.length / 5);
});

test('N64: turns go to the game\'s order and back', () => {
  for (const t of [[0, 90, 0], [10, 20, 30], [-40, 170, 5]]) { const [a, b] = [t, fromZxy(toZxy(t))].map(v => matrix(v).flat()); assert.ok(a.every((v, i) => Math.abs(v - b[i]) < 1e-9), `${t}`); }
});

test('DS: compressed data', () => {
  // "abc" as it is, then 9 bytes from 3 back
  assert.strictEqual(unpackLz(Buffer.from([0x10, 12, 0, 0, 0x10, 97, 98, 99, 0x60, 2])).toString(), 'abcabcabcabc');
  assert.strictEqual(unpackLz(Buffer.from([...Buffer.from('LZ77'), 0x10, 3, 0, 0, 0, 97, 98, 99])).toString(), 'abc');
  const plain = Buffer.from('nothing packed\0\0\0\0\0\0');
  assert.deepStrictEqual(unpackBlz(plain), plain);
  assert.strictEqual(crc16(Buffer.from('123456789')), 0x4b37);  // the published check value
});

// A cartridge of 128 KB: a program, one overlay, one file in a folder.
function cartridge() {
  const rom = Buffer.alloc(0x20000), base = 0x2004000, w = (v, at) => rom.writeUInt32LE(v, at);
  rom.write('MADE', 12, 'latin1');
  w(0x4000, 0x20); w(base, 0x28); w(0x5000, 0x2c); w(0x10000, 0x40); w(0x10100, 0x48); w(0x10200, 0x50); w(32, 0x54); w(0x11000, 0x80);
  w(0, 0x4100); rom.set([0x21, 0x06, 0xc0, 0xde], 0x4108);          // the program's table: nothing compressed
  w(16, 0x10000); rom.writeUInt16LE(1, 0x10004); rom.writeUInt16LE(2, 0x10006);
  w(24, 0x10008); rom.writeUInt16LE(1, 0x1000c);
  rom.set([0x84, ...Buffer.from('data'), 1, 0xf0, 0], 0x10010); rom.set([5, ...Buffer.from('a.txt'), 0], 0x10018);
  w(0x10400, 0x10100); w(0x10410, 0x10104); w(0x10500, 0x10108); w(0x10505, 0x1010c);
  [0, 0x2100000, 16, 8, 0x2100000, 0x2100004, 0, 0].forEach((v, i) => w(v, 0x10200 + i * 4));
  rom.write('the overlay 1234', 0x10400, 'latin1'); rom.write('hello', 0x10500, 'latin1');
  return rom;
}
test('DS: a cartridge is read, and written with changes', () => {
  const old = new Cartridge(cartridge());
  assert.deepStrictEqual([old.code, old.file('data/a.txt').toString(), old.overlay(0).toString(), old.overlays[0].bss], ['MADE', 'hello', 'the overlay 1234', 8]);
  assert.throws(() => old.file('data/b.txt'), /no file/);
  const rom = old.write({ program: [[0x2004200, 0x1234]], overlays: new Map([[0, Buffer.from('a longer overlay than before')]]) }), made = new Cartridge(rom);
  assert.deepStrictEqual([made.overlay(0).toString(), made.overlays[0].bss, made.file('data/a.txt').toString(), made.program.data.readUInt32LE(0x200)], ['a longer overlay than before', 0, 'hello', 0x1234]);
  assert.strictEqual(rom.length, 0x40000);
  assert.strictEqual(crc16(rom.subarray(0, 0x15e)), rom.readUInt16LE(0x15e));
  assert.throws(() => old.write({ program: [[0x2009000, 0]] }), /compressed/);
});

test('DS: textures', () => {
  const palette = Buffer.alloc(8); palette.writeUInt16LE(31, 2); palette.writeUInt16LE(31 << 5, 4);
  const two = texture(Buffer.from([0b10010100, 0, 0, 0]), 0, 4, 4, 1, 2, palette, true);
  assert.deepStrictEqual([...two.rgba.subarray(0, 16)], [0, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255]);
  const direct = Buffer.alloc(4); direct.writeUInt16LE(0x8000 | 31 << 10, 0);
  assert.deepStrictEqual([...texture(direct, 0, 4, 2, 1, 7, null).rgba], [0, 0, 255, 255, 0, 0, 0, 0]);
  // blocks: a clear corner, and the mean of two colours
  const blocks = Buffer.alloc(6); blocks.writeUInt32LE(0b1110, 0); blocks.writeUInt16LE(1 << 14, 4);
  const pair = Buffer.alloc(4); pair.writeUInt16LE(31, 0);
  const four = texture(blocks, 0, 6, 4, 4, 5, pair).rgba;
  assert.deepStrictEqual([[...four.subarray(0, 4)], four[7], four[8]], [[127, 0, 0, 255].map((v, i) => i ? v : four[0]), 0, 255]);
  assert.ok(Math.abs(four[0] - 127.5) <= 1);
});

test('DS: the ground\'s prisms give triangles in the stage\'s units', () => {
  // the right-angled triangle (0,0,0) (0,0,100) (100,0,0), facing up
  const s = Math.SQRT1_2, normals = [[0, 1, 0], [0, 0, -1], [-1, 0, 0], [s, 0, s]], data = Buffer.alloc(56 + 12 + 24 + 16 + 4);
  [56, 68, 92 - 16, 108].forEach((v, i) => data.writeUInt32LE(v, i * 4));
  [10, 20, 30].forEach((v, i) => data.writeInt32LE(v * 64, 56 + i * 4));
  normals.flat().forEach((v, i) => data.writeInt16LE(Math.round(v * 1024), 68 + i * 2));
  data.writeUInt32LE(Math.round(100 * s * 65536), 92); [0, 0, 1, 2, 3, 7].forEach((v, i) => data.writeUInt16LE(v, 96 + i * 2));
  const { position, codes } = ground(data), corners = [0, 3, 6].map(i => position.slice(i, i + 3).map(Math.round).join()).sort();
  assert.deepStrictEqual([corners, codes], [['10,20,130', '10,20,30', '110,20,30'], [7 * 256]]);
  const [a, b, c] = [0, 3, 6].map(i => position.slice(i, i + 3));
  assert.ok((b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]) > 0, 'it faces up');
});

test('DS: a model\'s lists of commands become triangles, moved by its bones', () => {
  const data = Buffer.alloc(0x200), w = (v, at) => data.writeUInt32LE(v >>> 0, at), one = 4096;
  data[0] = 1; w(1, 4); w(0x40, 8); w(1, 12); w(0x80, 16); w(1, 0x24); w(0xa0, 0x28); w(0xf0, 0x2c);
  [0x10, 0x14, 0x18].forEach(k => w(one, 0x40 + k)); w(5 * one, 0x40 + 0x28); data.writeUInt16LE(1, 0x70); w(0x100, 0x74); w(0x101, 0x78);  // up by 5
  w(1, 0x80); w(0x88, 0x84); w(0, 0x88); w(0, 0x8c); w(24, 0x90); w(0x110, 0x94);
  w(0xffff, 0xa4); w(31 << 16 | 0x80, 0xa0 + 0x24);
  // begin triangles, colour, then three corners of 10 bits each
  data.set([0x40, 0x20, 0x24, 0x24], 0x110); w(0, 0x114); w(31, 0x118); w(0, 0x11c); w(64, 0x120); data.set([0x24, 0, 0, 0], 0x124); w(64 << 10, 0x128);
  w(28, 0x90);
  const mesh = new Mesh(), places = drawModel(mesh, data), built = mesh.build();
  assert.deepStrictEqual([places.length, built.meshes.length, [...built.meshes[0].position]], [1, 1, [0, 80, 0, 16, 80, 0, 0, 96, 0]]);
  assert.deepStrictEqual([...built.meshes[0].color.subarray(0, 4)], [1, 0, 0, 1]);
  assert.strictEqual(built.meshes[0].doubleSided, false);
});

test('DS: turns and the first place of a motion', () => {
  assert.ok(turn(0, 1024, 0).flat().every((v, i) => Math.abs(v - [0, 0, 1, 0, 1, 0, -1, 0, 0][i]) < 1e-9));  // a quarter about y
  const data = Buffer.alloc(24 + 4 + 4 + 8 + 0x24);
  [24, 28, 32, 40].forEach((v, i) => data.writeUInt32LE(v, 8 + i * 4));
  data.writeInt32LE(4096, 24); data.writeInt16LE(1024, 30); data.writeInt32LE(8192, 36);
  data.writeUInt16LE(1, 40 + 4 * 4 + 2); data.writeUInt16LE(1, 40 + 7 * 4 + 2);
  assert.deepStrictEqual([pose(data)(0), pose(data)(1)], [{ scale: [1, 1, 1], turn: [0, 1024, 0], move: [0, 2, 0] }, null]);
});

// A Sunshine program with only the code Play looks for.
function program() {
  const code = Buffer.alloc(0x200), dol = Buffer.alloc(0x100 + code.length), put = (words, i) => words.forEach((v, k) => code.writeUInt32BE(v, (i + k) * 4));
  put([0x7fe3fb78, 0x48000101, 0x5460063f, 0x41820020], 10);
  put([0x11111111, 0x22222222, 0x3860000f, 0x38000000, 0x987f0012, 0x981f0013, 0xb01f0014], 30);
  dol.writeUInt32BE(0x100, 0); dol.writeUInt32BE(0x80003000, 72); dol.writeUInt32BE(code.length, 144); code.copy(dol, 0x100);
  return dol;
}
test('Sunshine: Play finds where the game chooses its first place', t => {
  const patch = startPatch(program(), 2, 3);
  assert.deepStrictEqual(patch[0], { at: 0x80003000 + 30 * 4, value: 0x38600203, was: 0x11111111 });
  assert.strictEqual(patch.at(-1).value, (0x48000000 | (10 - 35) * 4 & 0x3fffffc) >>> 0);
  assert.throws(() => startPatch(Buffer.alloc(0x100), 1, 0), /knows how to start/);
  assert.match(patchFile({ gameId: 'GMSP01', scene: 'bianco0', patch }), /<id game="GMSP"\/>[\s\S]*bianco0\.szs[\s\S]*offset="0x80003078" value="38600203" original="11111111"/);
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dolphin-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const start = JSON.parse(fs.readFileSync(write({ disc: 'C:\\games\\sun.iso', gameId: 'GMSP01', scene: 'bianco0', area: 2, episode: 0, data: Buffer.from('stage'), dol: program(), root }), 'utf8'));
  assert.deepStrictEqual([start['base-file'], fs.readFileSync(path.join(root, 'level/bianco0.szs'), 'utf8')], ['C:/games/sun.iso', 'stage']);
});

test('play: a missing emulator is named with its setting', async () => {
  await assert.rejects(emulator.playN64({ program: '', root: fs.mkdtempSync(path.join(os.tmpdir(), 'n64-')), rom: Buffer.alloc(4) }), /Set mupen64plus in/);
  await assert.rejects(emulator.playDs({ program: '', root: fs.mkdtempSync(path.join(os.tmpdir(), 'nds-')), rom: Buffer.alloc(4) }), /Set desmume in/);
});
