'use strict';
// A Nintendo DS cartridge: its files, its program and overlays, and their two compressions.

function unpackBlz(data) {
  if (data.length < 8) return Buffer.from(data);
  const word = data.readUInt32LE(data.length - 8), extra = data.readUInt32LE(data.length - 4), head = word >>> 24, packed = word & 0xffffff;
  if (!extra) return Buffer.from(data);
  if (head < 8 || packed > data.length || head > packed) throw new Error('This compressed program is damaged.');
  const out = Buffer.concat([data, Buffer.alloc(extra)]), floor = data.length - packed;
  let read = data.length - head - 1, write = out.length - 1;
  while (write >= floor && read >= floor) {
    let flags = out[read--];
    for (let i = 0; i < 8 && write >= floor; i++, flags <<= 1) {
      if (flags & 0x80) { const pair = out[read] << 8 | out[read - 1]; read -= 2; for (let n = (pair >> 12) + 3; n > 0 && write >= floor; n--, write--) out[write] = out[write + (pair & 0xfff) + 3]; } else out[write--] = out[read--];
    }
  }
  return out;
}
function unpackLz(data) {
  if (data.toString('latin1', 0, 4) === 'LZ77') data = data.subarray(4);
  if (data[0] !== 0x10) return data;
  const out = Buffer.alloc(data.readUInt32LE(0) >>> 8);
  let read = 4, write = 0;
  while (write < out.length && read < data.length) {
    let flags = data[read++];
    for (let i = 0; i < 8 && write < out.length; i++, flags <<= 1) {
      if (flags & 0x80) { const pair = data[read] << 8 | data[read + 1]; read += 2; const back = (pair & 0xfff) + 1; for (let n = (pair >> 12) + 3; n > 0 && write < out.length; n--, write++) out[write] = out[write - back]; } else out[write++] = data[read++];
    }
  }
  return out;
}
function crc16(data) {
  let crc = 0xffff;
  for (const byte of data) { crc ^= byte; for (let i = 0; i < 8; i++) crc = crc & 1 ? crc >> 1 ^ 0xa001 : crc >> 1; }
  return crc;
}

class Cartridge {
  constructor(rom) {
    this.rom = rom;
    const u32 = at => rom.readUInt32LE(at);
    this.code = rom.toString('latin1', 12, 16); this.version = rom[0x1e];
    this.fat = u32(0x48); this.names = u32(0x40);
    this.program = { base: u32(0x28), data: null };
    const at = u32(0x20), size = u32(0x2c), stored = rom.subarray(at, at + size);
    // the program says where its compressed part ends; the words before "DEC00621" are its table
    const mark = stored.indexOf(Buffer.from([0x21, 0x06, 0xc0, 0xde]));
    if (mark < 0) throw new Error('This cartridge\'s program has an unknown form.');
    this.mark = mark - 8;
    const end = stored.readUInt32LE(this.mark);
    this.program.data = end ? unpackBlz(stored.subarray(0, end - this.program.base)) : Buffer.from(stored);
    this.overlays = Array.from({ length: u32(0x54) / 32 }, (_, i) => {
      const o = u32(0x50) + i * 32, word = u32(o + 28);
      return { id: u32(o), entry: o, base: u32(o + 4), size: u32(o + 8), bss: u32(o + 12), init: u32(o + 16), initEnd: u32(o + 20), file: u32(o + 24), packed: Boolean(word >>> 24 & 1) };
    });
    this.unpacked = new Map();
    this.paths = new Map();
    const table = this.names, walk = (id, prefix) => {
      const o = table + (id & 0xfff) * 8;
      let p = table + u32(o), file = rom.readUInt16LE(o + 4);
      for (let n = rom[p++]; n; n = rom[p++]) { const name = rom.toString('latin1', p, p + (n & 127)); p += n & 127; if (n & 128) { walk(rom.readUInt16LE(p), `${prefix}${name}/`); p += 2; } else this.paths.set(`${prefix}${name}`, file++); }
    };
    walk(0xf000, '');
  }
  stored(id) { const at = this.fat + id * 8; return this.rom.subarray(this.rom.readUInt32LE(at), this.rom.readUInt32LE(at + 4)); }
  overlay(id) { if (!this.unpacked.has(id)) { const o = this.overlays[id]; this.unpacked.set(id, o.packed ? unpackBlz(this.stored(o.file)) : Buffer.from(this.stored(o.file))); } return this.unpacked.get(id); }
  file(name) { if (!this.paths.has(name)) throw new Error(`The cartridge has no file ${name}.`); return unpackLz(this.stored(this.paths.get(name))); }

  // A new cartridge with changed words of the program's first 16 KB, which are stored as they are, and changed
  // overlays, which go unpacked after the end of the old one. program: [[address, value]]; overlays: Map(id -> data)
  write({ program = [], overlays = new Map() }) {
    const tail = [], pad = size => Buffer.alloc((512 - size % 512) % 512, 0xff), head = Buffer.from(this.rom.subarray(0, 0x4000)), first = pad(this.rom.length), changes = [];
    let end = this.rom.length + first.length;
    tail.push(first);
    for (const [address, value] of program) {
      if (address < this.program.base || address >= this.program.base + 0x4000) throw new Error('That part of the program is compressed.');
      changes.push([this.rom.readUInt32LE(0x20) + address - this.program.base, value]);
    }
    for (const [id, data] of overlays) {
      const o = this.overlays[id], at = end, rest = pad(data.length);
      tail.push(data, rest); end += data.length + rest.length;
      changes.push([o.entry + 8, data.length], [o.entry + 12, 0], [o.entry + 28, data.length], [this.fat + o.file * 8, at], [this.fat + o.file * 8 + 4, at + data.length]);
    }
    head.writeUInt32LE(end, 0x80);
    head[0x14] = Math.max(head[0x14], Math.ceil(Math.log2(end / 0x20000)));
    head.writeUInt16LE(crc16(head.subarray(0, 0x15e)), 0x15e);
    const out = Buffer.alloc(0x20000 * 2 ** head[0x14], 0xff);
    this.rom.copy(out); head.copy(out); Buffer.concat(tail).copy(out, this.rom.length);
    for (const [at, value] of changes) out.writeUInt32LE(value, at);
    return out;
  }
}
module.exports = { Cartridge, unpackBlz, unpackLz, crc16 };
