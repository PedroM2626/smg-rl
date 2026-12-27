'use strict';
// Nintendo 64 formats Super Mario 64 is made of: MIO0 compression, the cartridge's checksum, textures and display lists.
const { Mesh, point, facing } = require('./mesh');

function unpackMio0(data, from = 0) {
  if (data.toString('latin1', from, from + 4) !== 'MIO0') throw new Error('This is not MIO0 data.');
  const size = data.readUInt32BE(from + 4), out = Buffer.alloc(size);
  let bits = from + 16, pairs = from + data.readUInt32BE(from + 8), plain = from + data.readUInt32BE(from + 12), at = 0;
  for (let n = 0; at < size; n++) {
    if (data[bits + (n >> 3)] >> (7 - (n & 7)) & 1) out[at++] = data[plain++];
    else {
      const pair = data.readUInt16BE(pairs), back = (pair & 0xfff) + 1;
      pairs += 2;
      for (let k = (pair >> 12) + 3; k > 0 && at < size; k--, at++) out[at] = out[at - back];
    }
  }
  return out;
}
function packMio0(data) {
  const flags = [], pairs = [], plain = [], heads = new Map(), key = i => data[i] | data[i + 1] << 8 | data[i + 2] << 16;
  const keep = i => { if (i + 2 < data.length) { const k = key(i), list = heads.get(k); if (list) { list.push(i); if (list.length > 256) list.splice(0, 128); } else heads.set(k, [i]); } };
  for (let at = 0; at < data.length;) {
    let best = 0, from = 0;
    if (at + 2 < data.length) {
      const list = heads.get(key(at)) || [];
      for (let c = list.length - 1; c >= 0 && at - list[c] <= 4096 && best < 18; c--) {
        let n = 3;
        while (n < 18 && at + n < data.length && data[list[c] + n] === data[at + n]) n++;
        if (n > best) { best = n; from = list[c]; }
      }
    }
    if (best >= 3) { flags.push(0); pairs.push(best - 3 << 12 | at - from - 1); for (let k = 0; k < best; k++) keep(at + k); at += best; }
    else { flags.push(1); plain.push(data[at]); keep(at++); }
  }
  const bits = Buffer.alloc(Math.ceil(flags.length / 32) * 4), first = 16 + bits.length, second = first + pairs.length * 2, out = Buffer.alloc(second + plain.length);
  flags.forEach((f, i) => { if (f) bits[i >> 3] |= 128 >> (i & 7); });
  out.write('MIO0', 0, 'latin1'); out.writeUInt32BE(data.length, 4); out.writeUInt32BE(first, 8); out.writeUInt32BE(second, 12);
  bits.copy(out, 16); pairs.forEach((p, i) => out.writeUInt16BE(p, first + i * 2)); Buffer.from(plain).copy(out, second);
  return out;
}

// The two sums the console checks before it starts a cartridge of this kind (6102).
function checksum(rom) {
  let [a, b, c, d, e, f] = Array(6).fill(0xf8ca4ddc);
  for (let at = 0x1000; at < 0x101000; at += 4) {
    const v = rom.readUInt32BE(at), k = v & 31, turned = k ? (v << k | v >>> 32 - k) >>> 0 : v, sum = (f + v) >>> 0;
    if (sum < f) d = (d + 1) >>> 0;
    f = sum; c = (c ^ v) >>> 0; e = (e + turned) >>> 0;
    b = (b > v ? b ^ turned : b ^ f ^ v) >>> 0;
    a = (a + ((e ^ v) >>> 0)) >>> 0;
  }
  return [(f ^ d ^ c) >>> 0, (e ^ b ^ a) >>> 0];
}

const five = v => v << 3 | v >> 2;
// fmt: 0 RGBA, 2 palette, 3 IA, 4 I; size: 0 is 4 bits a texel, 1 is 8, 2 is 16, 3 is 32
function texture(data, at, fmt, size, width, height, palette) {
  const rgba = new Uint8Array(width * height * 4), bits = 4 << size;
  if (width * height > 1 << 16 || at + (width * height * bits >> 3) > data.length) return null;
  for (let i = 0; i < width * height; i++) {
    let r, g, b, a = 255;
    const o = at + (i * bits >> 3), low = size === 0 ? data[o] >> (i & 1 ? 0 : 4) & 15 : data[o];
    const colour = v => { r = five(v >> 11 & 31); g = five(v >> 6 & 31); b = five(v >> 1 & 31); a = v & 1 ? 255 : 0; };
    if (fmt === 0 && size === 2) colour(data.readUInt16BE(o));
    else if (fmt === 0 && size === 3) { r = data[o]; g = data[o + 1]; b = data[o + 2]; a = data[o + 3]; }
    else if (fmt === 2) { if (!palette) return null; colour(palette.data.readUInt16BE(palette.at + low * 2)); }
    else if (fmt === 3 && size === 2) { r = g = b = data[o]; a = data[o + 1]; }
    else if (fmt === 3 && size === 1) { r = g = b = (low >> 4) * 17; a = (low & 15) * 17; }
    else if (fmt === 3) { r = g = b = Math.round((low >> 1) * 255 / 7); a = low & 1 ? 255 : 0; }
    else if (fmt === 4) { r = g = b = a = size === 0 ? low * 17 : low; }
    else return null;
    rgba.set([r, g, b, a], i * 4);
  }
  return { width, height, rgba };
}

// Runs a display list (the first Fast3D kind) into `mesh`. find(address) gives { data, at } or null.
function drawList(mesh, find, start, matrix, layer) {
  const verts = [], sun = [0.35, 0.8, 0.49];
  const state = { lit: true, cullBack: true, on: false, scale: [1, 1], light: [[1, 1, 1], [0.4, 0.4, 0.4]], image: null, load: null, tile: null, size: [32, 32], env: [1, 1, 1, 1], combine: '', texgen: false, palette: null };
  let current = null;
  const material = () => {
    if (current) return current;
    let index = -1;
    const { tile, load } = state;
    if (state.on && tile && load && /texel/.test(state.combine)) {
      const [w, h] = state.size, wrap = (cm, mask) => cm & 2 || !mask ? 'clamp' : cm & 1 ? 'mirror' : 'repeat';
      const image = find(load.address);
      if (image) index = mesh.texture(`${load.address}:${tile.fmt}:${tile.size}:${w}x${h}`, wrap(tile.cms, tile.masks), wrap(tile.cmt, tile.maskt), () => texture(image.data, image.at, tile.fmt, tile.size, w, h, state.palette && find(state.palette)));
    }
    return current = { texture: index, doubleSided: !state.cullBack, translucent: layer >= 5, cutout: layer === 4, decal: index >= 0 && state.combine === 'texel over shade' };
  };
  const run = (address, depth) => {
    const list = find(address);
    if (!list || depth > 12) return;
    for (let at = list.at, n = 0; at + 8 <= list.data.length && n < 20000; at += 8, n++) {
      const d = list.data, op = d[at], w0 = d.readUInt32BE(at), w1 = d.readUInt32BE(at + 4);
      if (op === 0xb8) return;
      if (op === 0x06) { run(w1, depth + 1); if (d[at + 1] === 1) return; }
      else if (op === 0x04) {
        const count = (d[at + 1] >> 4) + 1, first = d[at + 1] & 15, from = find(w1);
        for (let k = 0; from && k < count; k++) {
          const o = from.at + k * 16, b = from.data, p = [b.readInt16BE(o), b.readInt16BE(o + 2), b.readInt16BE(o + 4)];
          let n = null, c = [b[o + 12] / 255, b[o + 13] / 255, b[o + 14] / 255, b[o + 15] / 255];
          if (state.lit) { n = facing(matrix, [b.readInt8(o + 12), b.readInt8(o + 13), b.readInt8(o + 14)]); const shine = Math.max(0, n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]); c = [...[0, 1, 2].map(i => Math.min(1, state.light[1][i] + state.light[0][i] * shine)), c[3]]; }
          verts[first + k] = { p: point(matrix, p), n, c, st: [b.readInt16BE(o + 8), b.readInt16BE(o + 10)] };
        }
      } else if (op === 0xbf) {
        const m = material(), corners = [5, 6, 7].map(k => verts[d[at + k] / 10]);
        if (corners.every(Boolean)) mesh.triangle(m, corners.map(v => ({ p: v.p, n: v.n, uv: state.texgen && v.n ? [v.n[0] / 2 + 0.5, 0.5 - v.n[1] / 2] : [v.st[0] * state.scale[0] / 32 / state.size[0], v.st[1] * state.scale[1] / 32 / state.size[1]],
          c: state.combine === 'plain' ? state.env : [v.c[0], v.c[1], v.c[2], layer >= 5 ? v.c[3] * state.env[3] : v.c[3]] })));
      } else if (op === 0x03 && (d[at + 1] === 0x86 || d[at + 1] === 0x88)) { const l = find(w1); if (l) state.light[d[at + 1] === 0x86 ? 0 : 1] = [0, 1, 2].map(i => l.data[l.at + i] / 255); }
      else if (op === 0xb7 || op === 0xb6) { const on = op === 0xb7; current = null; if (w1 & 0x20000) state.lit = on; if (w1 & 0x2000) state.cullBack = on; if (w1 & 0x40000) state.texgen = on; }
      else if (op === 0xbb) { current = null; state.on = Boolean(w0 & 1); state.scale = [(w1 >>> 16) / 65536, (w1 & 0xffff) / 65536]; }
      else if (op === 0xfd) state.image = { address: w1 };
      else if (op === 0xf3) { current = null; state.load = state.image; }
      else if (op === 0xf0) { current = null; state.palette = state.image?.address; }
      else if (op === 0xf5 && (w1 >>> 24 & 7) === 0) { current = null; state.tile = { fmt: w0 >> 21 & 7, size: w0 >> 19 & 3, cms: w1 >> 8 & 3, cmt: w1 >> 18 & 3, masks: w1 >> 4 & 15, maskt: w1 >> 14 & 15 }; }
      else if (op === 0xf2) { current = null; state.size = [((w1 >> 12 & 0xfff) >> 2) + 1, ((w1 & 0xfff) >> 2) + 1]; }
      else if (op === 0xfb) { current = null; state.env = [w1 >>> 24, w1 >> 16 & 255, w1 >> 8 & 255, w1 & 255].map(v => v / 255); }
      else if (op === 0xfc) {
        current = null;  // (a - b) * c + d of the first colour cycle
        const a = w0 >> 20 & 15, c = w0 >> 15 & 31, b = w1 >>> 28, e = w1 >> 15 & 7;
        state.combine = a === 1 && c === 4 ? 'texel times shade' : a === 1 && b === 4 && e === 4 ? 'texel over shade' : a === 1 || e === 1 ? 'texel' : e === 4 || a === 4 ? 'shade' : e === 5 ? 'plain' : 'shade';
      }
    }
  };
  run(start, 0);
}

module.exports = { unpackMio0, packMio0, checksum, texture, drawList, Mesh };
