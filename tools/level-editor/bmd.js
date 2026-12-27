'use strict';
// Models (BMD), the first frame of their animations (BCA) and the ground (KCL) of Super Mario 64 DS.
const { place, same, join, point, facing } = require('./mesh');

const ANGLE = Math.PI / 2048;  // turns are 4096 to a circle
function turn(x, y, z) {
  const [a, b, c] = [x, y, z].map(v => v * ANGLE), [sx, cx, sy, cy, sz, cz] = [Math.sin(a), Math.cos(a), Math.sin(b), Math.cos(b), Math.sin(c), Math.cos(c)];
  return [[cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz], [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz], [-sy, sx * cy, cx * cy]];
}
const colour = v => [v & 31, v >> 5 & 31, v >> 10 & 31].map(c => c / 31);

// A texture of the DS as colours. format: 1 to 7 as the hardware numbers them.
function texture(data, at, size, width, height, format, palette, clear) {
  const rgba = new Uint8ClampedArray(width * height * 4), pal = i => { const v = palette && i * 2 + 2 <= palette.length ? palette.readUInt16LE(i * 2) : 0; return [v & 31, v >> 5 & 31, v >> 10 & 31]; };
  const put = (i, [r, g, b], a) => { rgba[i * 4] = r * 255 / 31; rgba[i * 4 + 1] = g * 255 / 31; rgba[i * 4 + 2] = b * 255 / 31; rgba[i * 4 + 3] = a; };
  const byte = i => data[at + i] || 0, count = width * height;
  if (format === 1) for (let i = 0; i < count; i++) put(i, pal(byte(i) & 31), (byte(i) >> 5) * 255 / 7);
  else if (format === 6) for (let i = 0; i < count; i++) put(i, pal(byte(i) & 7), (byte(i) >> 3) * 255 / 31);
  else if (format === 7) for (let i = 0; i < count; i++) { const v = data.readUInt16LE(at + i * 2); put(i, [v & 31, v >> 5 & 31, v >> 10 & 31], v >> 15 ? 255 : 0); }
  else if (format === 5) {
    for (let block = 0; block < count / 16; block++) {
      const bits = data.readUInt32LE(at + block * 4), info = data.readUInt16LE(at + count / 4 + block * 2), base = (info & 0x3fff) * 2, mode = info >> 14;
      const a = pal(base), b = pal(base + 1), mix = (m, n, k) => a.map((v, i) => (v * m + b[i] * n) / k);
      const colours = mode === 0 ? [a, b, pal(base + 2), null] : mode === 1 ? [a, b, mix(1, 1, 2), null] : mode === 2 ? [a, b, pal(base + 2), pal(base + 3)] : [a, b, mix(5, 3, 8), mix(3, 5, 8)];
      const bx = block % (width / 4) * 4, by = Math.floor(block / (width / 4)) * 4;
      for (let k = 0; k < 16; k++) { const c = colours[bits >>> k * 2 & 3]; put((by + (k >> 2)) * width + bx + (k & 3), c || [0, 0, 0], c ? 255 : 0); }
    }
  } else {
    const bits = { 2: 2, 3: 4, 4: 8 }[format];
    if (!bits) return null;
    for (let i = 0; i < count; i++) { const v = byte(i * bits >> 3) >> i * bits % 8 & (1 << bits) - 1; put(i, pal(v), clear && !v ? 0 : 255); }
  }
  return { width, height, rgba };
}

// The place of each bone at the start of an animation: bone -> { scale, turn, move }
function pose(data) {
  const at = [8, 12, 16, 20].map(k => data.readUInt32LE(k));
  return bone => {
    const track = at[3] + bone * 0x24;
    if (track + 0x24 > data.length) return null;
    const read = (n, k) => { const index = data.readUInt16LE(track + (n * 3 + k) * 4 + 2); return n === 1 ? data.readInt16LE(at[1] + index * 2) : data.readInt32LE(at[n === 0 ? 0 : 2] + index * 4) / 4096; };
    return { scale: [0, 1, 2].map(k => read(0, k)), turn: [0, 1, 2].map(k => read(1, k)), move: [0, 1, 2].map(k => read(2, k)) };
  };
}

const ARGS = { 0x10: 1, 0x12: 1, 0x13: 1, 0x14: 1, 0x16: 16, 0x17: 12, 0x18: 16, 0x19: 12, 0x1a: 9, 0x1b: 3, 0x1c: 3, 0x20: 1, 0x21: 1, 0x22: 1, 0x23: 2, 0x24: 1, 0x25: 1, 0x26: 1, 0x27: 1, 0x28: 1, 0x29: 1, 0x2a: 1, 0x2b: 1, 0x30: 1, 0x31: 1, 0x32: 1, 0x33: 1, 0x34: 32, 0x40: 1 };
// Puts a model into `mesh`, in the units of the stage. size: what 1 is in it, 1000 for a stage. key: names its textures apart from other models'.
// Returns where each bone is.
function drawModel(mesh, data, { key = '', matrix = same(), motion = null, size = 8 } = {}) {
  const u = at => data.readUInt32LE(at), i16 = at => data.readInt16LE(at), u16 = at => data.readUInt16LE(at), text = at => { let end = at; while (data[end]) end++; return data.toString('latin1', at, end); };
  const root = join(matrix, place([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0], size * 2 ** data[0])), [bones, boneAt] = [u(4), u(8)], groupAt = u(0x10), map = u(0x2c), sun = [0.35, 0.8, 0.49], places = [];
  for (let i = 0; i < bones; i++) {
    const at = boneAt + i * 0x40, own = motion && motion(i), up = i16(at + 8);
    const scale = own?.scale || [0x10, 0x14, 0x18].map(k => data.readInt32LE(at + k) / 4096), angles = own?.turn || [0x1c, 0x1e, 0x20].map(k => i16(at + k)), move = own?.move || [0x24, 0x28, 0x2c].map(k => data.readInt32LE(at + k) / 4096);
    const local = place(turn(...angles).map(row => row.map((v, k) => v * scale[k])), move);
    places.push(join(up && places[i + up] ? places[i + up] : root, local));
  }
  const material = id => {
    const at = u(0x28) + id * 0x30, t = u(at + 4), p = u(at + 8), params = u(at + 0x20), poly = u(at + 0x24), light = u(at + 0x28), emission = u(at + 0x2c) >>> 16, alpha = poly >> 16 & 31;
    let index = -1, across = [8, 8], see = false, cut = false;
    if (t < u(0x14)) {
      const o = u(0x18) + t * 0x14, flags = u(o + 0x10), format = flags >> 26 & 7, q = p < u(0x1c) ? u(0x20) + p * 0x10 : 0, wrap = (repeat, flip) => !(params >> repeat & 1) ? 'clamp' : params >> flip & 1 ? 'mirror' : 'repeat';
      across = [u16(o + 0xc), u16(o + 0xe)];
      see = format === 1 || format === 6; cut = format === 5 || format === 7 || Boolean(flags >> 29 & 1);
      index = mesh.texture(`${key}${text(u(o))}:${p}`, wrap(16, 18), wrap(17, 19), () => texture(data, u(o + 4), u(o + 8), ...across, format, q ? data.subarray(u(q + 4), u(q + 4) + u(q + 8)) : null, flags >> 29 & 1));
    }
    const mode = params >>> 30, scale = mode ? [data.readInt32LE(at + 0xc) / 4096, data.readInt32LE(at + 0x10) / 4096] : [1, 1], a = u16(at + 0x14) * ANGLE / 16, move = mode ? [data.readInt32LE(at + 0x18) / 4096, data.readInt32LE(at + 0x1c) / 4096] : [0, 0];
    return { hidden: poly >>> 31, look: { texture: index, doubleSided: (poly >> 6 & 3) === 3, translucent: see || alpha > 0 && alpha < 31, cutout: cut, decal: (poly >> 4 & 3) === 1 && index >= 0 }, flip: (poly >> 6 & 3) === 1, lights: poly & 15, alpha: alpha ? alpha / 31 : 1, light, emission,
      uv: (s, v) => { if (mode) [s, v] = [(s * Math.cos(a) - v * Math.sin(a)) * scale[0], (s * Math.sin(a) + v * Math.cos(a)) * scale[1]]; return [(s / 16 + move[0]) / across[0], (v / 16 + move[1]) / across[1]]; } };
  };
  const list = (record, m, own) => {
    const slots = u(record + 4), count = u(record), start = u(record + 0xc), end = start + u(record + 8);
    const slot = k => { const id = k < count ? data[slots + k] : 255, bone = id === 255 ? own : u16(map + id * 2); return places[bone] || places[own]; };
    let now = count ? slot(0) : places[own], at = start, c = m.light >> 15 & 1 ? colour(m.light) : [1, 1, 1], uv = [0, 0], n = null, last = [0, 0, 0], kind = -1, strip = [];
    const [diffuse, ambient, glow] = [colour(m.light), colour(m.light >>> 16), colour(m.emission)];
    const put = (x, y, z) => {
      last = [x, y, z];
      strip.push({ p: point(now, last), n, uv, c: [...c, m.alpha] });
      const k = strip.length, tri = (...v) => { if (m.flip) v.reverse(); mesh.triangle(m.look, v.map(i => strip[i])); };
      if (kind === 0 && k === 3) { tri(0, 1, 2); strip = []; }
      else if (kind === 1 && k === 4) { tri(0, 1, 2); tri(0, 2, 3); strip = []; }
      else if (kind === 2 && k >= 3) { if (k % 2) tri(k - 3, k - 2, k - 1); else tri(k - 2, k - 3, k - 1); }
      else if (kind === 3 && k >= 4 && k % 2 === 0) { tri(k - 4, k - 3, k - 1); tri(k - 4, k - 1, k - 2); }
    };
    const fixed = (v, shift, bits) => (v >>> shift & (1 << bits) - 1) << 32 - bits >> 32 - bits;
    while (at + 4 <= end) {
      const ops = [data[at], data[at + 1], data[at + 2], data[at + 3]];
      at += 4;
      for (const op of ops) {
        const args = op === 0x11 || op === 0x15 || op === 0x41 || !op ? 0 : ARGS[op];
        if (args === undefined || at + args * 4 > data.length) return;
        const w = args ? u(at) : 0;
        if (op === 0x14) now = slot(w & 31);
        else if (op === 0x1b) now = join(now, [0, 1, 2].map(i => [0, 1, 2, 3].map(k => i === k ? data.readInt32LE(at + i * 4) / 4096 : 0)));
        else if (op === 0x20) c = colour(w);
        else if (op === 0x21) {
          n = facing(now, [0, 10, 20].map(k => fixed(w, k, 10) / 512));
          const shine = m.lights ? Math.max(0, n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]) : 0;
          c = [0, 1, 2].map(i => Math.min(1, glow[i] + ambient[i] * (m.lights ? 0.6 : 0) + diffuse[i] * shine));
        } else if (op === 0x22) uv = m.uv(fixed(w, 0, 16), fixed(w, 16, 16));
        else if (op === 0x23) put(fixed(w, 0, 16) / 4096, fixed(w, 16, 16) / 4096, fixed(u(at + 4), 0, 16) / 4096);
        else if (op === 0x24) put(...[0, 10, 20].map(k => fixed(w, k, 10) / 64));
        else if (op === 0x25) put(fixed(w, 0, 16) / 4096, fixed(w, 16, 16) / 4096, last[2]);
        else if (op === 0x26) put(fixed(w, 0, 16) / 4096, last[1], fixed(w, 16, 16) / 4096);
        else if (op === 0x27) put(last[0], fixed(w, 0, 16) / 4096, fixed(w, 16, 16) / 4096);
        else if (op === 0x28) put(...[0, 10, 20].map((k, i) => last[i] + fixed(w, k, 10) / 4096));
        else if (op === 0x40) { kind = w & 3; strip = []; }
        at += args * 4;
      }
    }
  };
  const looks = new Map();
  for (let i = 0; i < bones; i++) {
    const at = boneAt + i * 0x40;
    for (let k = 0; k < u16(at + 0x30); k++) {
      const id = data[u(at + 0x34) + k], group = groupAt + data[u(at + 0x38) + k] * 8;
      if (!looks.has(id)) looks.set(id, material(id));
      if (!looks.get(id).hidden) for (let n = 0; n < u(group); n++) list(u(group + 4) + n * 16, looks.get(id), i);
    }
  }
  return places;
}

// The triangles of a stage's ground, in the units its objects use.
function ground(data) {
  const [pointAt, normalAt, before, tree] = [0, 4, 8, 12].map(k => data.readUInt32LE(k)), position = [], codes = [];
  const point = i => [0, 4, 8].map(k => data.readInt32LE(pointAt + i * 12 + k) / 64), normal = i => [0, 2, 4].map(k => data.readInt16LE(normalAt + i * 6 + k) / 1024);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (let at = before + 16; at + 16 <= tree; at += 16) {
    const length = data.readUInt32LE(at) / 65536, [p, f, a, b, c, kind] = [4, 6, 8, 10, 12, 14].map(k => data.readUInt16LE(at + k)), start = point(p), up = normal(f), far = normal(c);
    const corners = [b, a].map(side => { const way = cross(up, normal(side)), k = length / dot(way, far); return start.map((v, i) => v + way[i] * k); });
    if (![...corners[0], ...corners[1]].every(Number.isFinite)) continue;
    const [m, n] = corners, order = dot(cross(m.map((v, i) => v - start[i]), n.map((v, i) => v - start[i])), up) < 0 ? [n, m] : [m, n];
    position.push(...start, ...order[0], ...order[1]); codes.push(kind * 256);
  }
  return { position, codes };
}
module.exports = { texture, pose, drawModel, ground, turn };
