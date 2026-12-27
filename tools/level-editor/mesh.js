'use strict';
// Triangles with one texture and their own colours, as the launcher's page draws its models.
const wrapOf = { clamp: 0, repeat: 1, mirror: 2 };

class Mesh {
  constructor() { this.batches = new Map(); this.textures = []; this.known = new Map(); }
  // A texture's place in the list; make() gives { width, height, rgba }.
  texture(key, wrapS, wrapT, make) {
    const id = `${key}|${wrapS}|${wrapT}`;
    if (!this.known.has(id)) { const t = make(); this.known.set(id, t ? this.textures.push({ ...t, wrapS: wrapOf[wrapS], wrapT: wrapOf[wrapT], name: String(key), mipmapped: true }) - 1 : -1); }
    return this.known.get(id);
  }
  // corners: three of { p: [x,y,z], n: normal or null, uv, c: [r,g,b,a] in 0 to 1 }
  triangle({ texture = -1, doubleSided = false, translucent = false, cutout = false, decal = false }, corners) {
    const key = [texture, doubleSided, translucent, cutout, decal].join();
    let b = this.batches.get(key);
    if (!b) this.batches.set(key, b = { texture, doubleSided, translucent, cutout, decal, p: [], n: [], uv: [], c: [] });
    const [a, m, z] = corners.map(v => v.p), u = m.map((v, i) => v - a[i]), w = z.map((v, i) => v - a[i]);
    const flat = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], size = Math.hypot(...flat) || 1;
    for (const v of corners) { b.p.push(...v.p); b.n.push(...v.n || flat.map(x => x / size)); b.uv.push(...v.uv || [0, 0]); b.c.push(...v.c || [1, 1, 1, 1]); }
  }
  build() {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity], meshes = [];
    for (const b of this.batches.values()) {
      for (let i = 0; i < b.p.length; i++) { min[i % 3] = Math.min(min[i % 3], b.p[i]); max[i % 3] = Math.max(max[i % 3], b.p[i]); }
      const uv = Float32Array.from(b.uv), has = b.texture >= 0, plain = { lighting: false, matSource: 1, ambSource: 0, litMask: 0 };
      // the texture's colour times the corner's; without a texture the corner's alone
      const stage = { texMap: b.texture, texCoord: has ? 0 : -1, channel: 4, kColorSel: 0, kAlphaSel: 0, colorIn: has ? [15, 8, 10, 15] : [15, 15, 15, 10], colorOp: 0, colorBias: 0, colorScale: 0, colorClamp: true, colorReg: 0,
        alphaIn: has ? [7, 4, 5, 7] : [7, 7, 7, 5], alphaOp: 0, alphaBias: 0, alphaScale: 0, alphaClamp: true, alphaReg: 0 };
      if (b.decal) stage.colorIn = [10, 8, 9, 15];
      const zero = [0, 0, 0, 0], one = [1, 1, 1, 1];
      meshes.push({ position: Float32Array.from(b.p), normal: Float32Array.from(b.n), uv, uv1: uv, color: Float32Array.from(b.c), index: Uint32Array.from({ length: b.p.length / 3 }, (_, i) => i), material: meshes.length,
        translucent: b.translucent, blendSrc: 4, blendDst: 5, doubleSided: b.doubleSided,
        tev: { stages: [stage], kColors: [one, one, one, one], tevColors: [zero, zero, zero, zero], channels: [plain, plain, plain, plain], matColors: [one, one], ambColors: [zero, zero], texGens: [null],
          alphaTest: { on: b.cutout, comp0: 6, ref0: 0.5, op: 0, comp1: 7, ref1: 0 } } });
    }
    return { meshes, textures: this.textures, bounds: meshes.length ? { min, max } : { min: [0, 0, 0], max: [0, 0, 0] } };
  }
}

// 4x4 matrices, by rows: [[a,b,c,x],[d,e,f,y],[g,h,i,z]]
const place = (turn, at, scale = 1) => turn.map((row, i) => [...row.map(v => v * scale), at[i]]);
const same = () => place([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]);
const join = (a, b) => a.map(row => [0, 1, 2, 3].map(k => row[0] * b[0][k] + row[1] * b[1][k] + row[2] * b[2][k] + (k === 3 ? row[3] : 0)));
const point = (m, v) => m.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3]);
const facing = (m, v) => { const t = m.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]), size = Math.hypot(...t) || 1; return t.map(x => x / size); };

module.exports = { Mesh, place, same, join, point, facing };
