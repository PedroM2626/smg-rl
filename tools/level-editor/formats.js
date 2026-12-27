'use strict';
// Super Mario Galaxy's own formats the Sunshine launcher does not read: BCSV tables and KCL collision.

const textDecoder = new TextDecoder('shift_jis');
const hash = name => { let h = 0; for (const c of Buffer.from(name)) h = (Math.imul(h, 31) + c) | 0; return h >>> 0; };
const hex = value => (value >>> 0).toString(16).padStart(8, '0');
// Bytes the game reads as 0 to 255; its other bytes are signed.
const COLOR = /(Color[RGBA]|Ambient[RGBA]|Alpha\d)$/;
const TYPES = ['int', 'text', 'float', 'int', 'int', 'int', 'text'];

// { columns: [{ name, hash, type }], rows: [{ column name: value }] }. `names` maps a hash (hex) to its name;
// a column with no known name is called "#<hash>" and is read only (a patch names columns).
function bcsv(buffer, names = {}) {
  if (buffer.length < 16) throw new Error('This is not a game table.');
  const count = buffer.readUInt32BE(0), fields = buffer.readUInt32BE(4), data = buffer.readUInt32BE(8), size = buffer.readUInt32BE(12);
  const strings = data + count * size;
  if (fields > 512 || 16 + fields * 12 > buffer.length || strings > buffer.length) throw new Error('This is not a game table.');
  const text = (at, most = Infinity) => {
    let end = at;
    while (end < buffer.length && end - at < most && buffer[end]) end++;
    return textDecoder.decode(buffer.subarray(at, end));
  };
  const columns = [];
  for (let i = 0; i < fields; i++) {
    const at = 16 + i * 12, id = buffer.readUInt32BE(at), kind = buffer[at + 11];
    if (kind >= TYPES.length) throw new Error(`Unknown column type ${kind}.`);
    columns.push({ name: names[hex(id)] || `#${hex(id)}`, hash: id, type: TYPES[kind], kind, mask: buffer.readUInt32BE(at + 4), offset: buffer.readUInt16BE(at + 8), shift: buffer[at + 10] });
  }
  const rows = [];
  for (let r = 0; r < count; r++) {
    const row = {};
    for (const c of columns) {
      const at = data + r * size + c.offset;
      let value;
      if (c.kind === 1) value = text(at, 32);
      else if (c.kind === 2) value = buffer.readFloatBE(at);
      else if (c.kind === 6) value = text(strings + buffer.readUInt32BE(at));
      else if (c.kind === 4) value = (((buffer.readUInt16BE(at) & c.mask) >>> c.shift) << 16) >> 16;
      else if (c.kind === 5) { value = (buffer[at] & c.mask) >>> c.shift; if (!COLOR.test(c.name)) value = (value << 24) >> 24; }
      else value = ((buffer.readUInt32BE(at) & c.mask) >>> c.shift) | 0;
      row[c.name] = value;
    }
    rows.push(row);
  }
  // the whole numbers a column holds: signed or not at its width, or a bit field's own (and -1, all its bits)
  const range = ({ type, kind, mask, shift }) => {
    if (type !== 'int') return {};
    const bits = { 4: 16, 5: 8 }[kind] || 32, held = (mask & (2 ** bits - 1)) >>> 0, whole = shift === 0 && held === 2 ** bits - 1;
    return whole ? { min: -(2 ** (bits - 1)), max: 2 ** bits - 1 } : { min: -1, max: held >>> shift };
  };
  return { columns: columns.map(c => ({ name: c.name, hash: hex(c.hash), type: c.type, ...range(c), raw: { kind: c.kind, mask: c.mask, offset: c.offset, shift: c.shift } })), rows };
}

// The bytes of the game's text: the reverse of the decoder, which is all a browser or Node has.
let encoding = null;
function encodeText(text) {
  if (!encoding) {
    encoding = new Map();
    const add = bytes => { const c = textDecoder.decode(Uint8Array.from(bytes)); if ([...c].length === 1 && c !== '\ufffd' && !encoding.has(c)) encoding.set(c, bytes); };
    for (let i = 0; i < 256; i++) add([i]);
    for (let a = 0x81; a <= 0xfc; a++) if (a < 0xa0 || a > 0xdf) for (let b = 0x40; b <= 0xfc; b++) add([a, b]);
  }
  return Buffer.from([...String(text)].flatMap(c => { const bytes = encoding.get(c); if (!bytes) throw new Error(`The game's text has no letter ${c}.`); return bytes; }));
}

// The table `bcsv` read, as the game's bytes again, with its rows as they are now.
const WIDTH = [4, 32, 4, 4, 2, 1, 4];
function writeBcsv({ columns, rows }) {
  const size = Math.ceil(Math.max(4, ...columns.map(c => c.raw.offset + WIDTH[c.raw.kind])) / 4) * 4, data = 16 + columns.length * 12;
  const out = Buffer.alloc(data + rows.length * size), strings = [], places = new Map();
  let used = 0;
  [rows.length, columns.length, data, size].forEach((v, i) => out.writeUInt32BE(v, i * 4));
  columns.forEach(({ hash: id, raw }, i) => { const at = 16 + i * 12; out.writeUInt32BE(parseInt(id, 16), at); out.writeUInt32BE(raw.mask, at + 4); out.writeUInt16BE(raw.offset, at + 8); out[at + 10] = raw.shift; out[at + 11] = raw.kind; });
  rows.forEach((row, r) => { for (const { name, raw: { kind, mask, offset, shift } } of columns) {
    const at = data + r * size + offset, value = row[name] ?? (kind === 1 || kind === 6 ? '' : kind === 2 ? 0 : -1), put = Math.trunc(value);
    if (kind === 1) encodeText(value).copy(out, at, 0, 31);
    else if (kind === 2) out.writeFloatBE(value, at);
    else if (kind === 6) {
      if (!places.has(value)) { const bytes = Buffer.concat([encodeText(value), Buffer.alloc(1)]); places.set(value, used); strings.push(bytes); used += bytes.length; }
      out.writeUInt32BE(places.get(value), at);
    } else if (kind === 4) out.writeUInt16BE((out.readUInt16BE(at) | (put << shift) & mask & 0xffff) & 0xffff, at);
    else if (kind === 5) out[at] |= (put << shift) & mask & 0xff;
    else out.writeUInt32BE((out.readUInt32BE(at) | (put << shift) & mask) >>> 0, at);
  } });
  return Buffer.concat([out, ...strings]);
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// A KCL's triangles: { position: nine floats each, codes: each one's row in the .pa table }.
function kcl(buffer) {
  const at = [0, 4, 8, 12].map(o => buffer.readUInt32BE(o)), prisms = at[2] + 16;
  const vector = (base, i) => { const o = base + i * 12; return [buffer.readFloatBE(o), buffer.readFloatBE(o + 4), buffer.readFloatBE(o + 8)]; };
  const count = Math.floor((at[3] - prisms) / 16), position = [], codes = [];
  for (let i = 0; i < count; i++) {
    const o = prisms + i * 16, u = k => buffer.readUInt16BE(o + 4 + k * 2), length = buffer.readFloatBE(o);
    const anchor = vector(at[0], u(0)), face = vector(at[1], u(1)), far = vector(at[1], u(4));
    const corner = side => {
      const along = cross(face, vector(at[1], u(side))), by = dot(far, along);
      return Math.abs(by) < 1e-12 ? null : anchor.map((v, k) => v + along[k] * length / by);
    };
    const b = corner(3), c = corner(2);
    if (!b || !c) continue;
    // wound so the normal is the prism's own
    const n = cross(b.map((v, k) => v - anchor[k]), c.map((v, k) => v - anchor[k]));
    position.push(...anchor, ...(dot(n, face) < 0 ? [...c, ...b] : [...b, ...c]));
    codes.push(u(5));
  }
  return { position: Float32Array.from(position), codes: Uint32Array.from(codes) };
}

// Rotations as the game applies them: Rz * Ry * Rx, in degrees. Matrices are three rows.
const RAD = Math.PI / 180;
function matrix([x, y, z]) {
  const [sx, sy, sz] = [x, y, z].map(v => Math.sin(v * RAD)), [cx, cy, cz] = [x, y, z].map(v => Math.cos(v * RAD));
  return [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], [-sy, cy * sx, cy * cx]];
}
const clean = v => Math.round(v * 1e4) / 1e4 || 0;
function angles(m) {
  const y = Math.asin(Math.max(-1, Math.min(1, -m[2][0])));
  if (Math.abs(m[2][0]) > 0.9999999) return [clean(Math.atan2(-m[1][2], m[1][1]) / RAD), clean(y / RAD), 0];
  return [Math.atan2(m[2][1], m[2][2]), y, Math.atan2(m[1][0], m[0][0])].map(v => clean(v / RAD));
}
const apply = (m, v) => m.map(row => dot(row, v));
const product = (a, b) => a.map(row => [0, 1, 2].map(k => row[0] * b[0][k] + row[1] * b[1][k] + row[2] * b[2][k]));
const transpose = m => [0, 1, 2].map(i => [0, 1, 2].map(k => m[k][i]));

// A zone's place in its galaxy, and a transform taken into and out of it.
function toWorld(zone, t) {
  if (!zone) return t;
  const m = matrix(zone.rotation);
  return { position: apply(m, t.position).map((v, i) => v + zone.position[i]), rotation: angles(product(m, matrix(t.rotation))), scale: [...t.scale] };
}
function toLocal(zone, t) {
  if (!zone) return t;
  const m = transpose(matrix(zone.rotation));
  return { position: apply(m, t.position.map((v, i) => v - zone.position[i])), rotation: angles(product(m, matrix(t.rotation))), scale: [...t.scale] };
}

module.exports = { bcsv, writeBcsv, kcl, hash, hex, matrix, angles, apply, product, transpose, toWorld, toLocal };
