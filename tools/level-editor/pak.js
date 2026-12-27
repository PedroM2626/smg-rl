'use strict';
// Nebula's asset store (game.pak): its index read, and files of other stores added to one. The form is the
// one crates/nebula-import/src/cook/store.rs of Nebula 2.0.0 describes; another version is refused.
const fs = require('fs');

const HEADER = 64, VERSIONED = 'NBSTORE\0', ALIGN = 4096;
const lower = text => text.toLowerCase();
function pathHash(text) {  // FNV-1a, 64 bits, in two halves
  let hi = 0xcbf29ce4, lo = 0x84222325;
  for (const c of Buffer.from(text.replace(/[A-Z]/g, lower))) {
    lo = (lo ^ c) >>> 0;
    const low = lo * 0x1b3, carry = Math.floor(low / 2 ** 32);
    hi = (Math.imul(hi, 0x1b3) + carry + (lo << 8)) >>> 0;
    lo = low >>> 0;
  }
  return [hi, lo];
}
const readAt = (fd, at, size) => { const out = Buffer.alloc(size); if (fs.readSync(fd, out, 0, size, at) !== size) throw new Error('The game store is cut short.'); return out; };
const whole = (buffer, at) => Number(buffer.readBigUInt64LE(at));

// { version, id, end, root }: every folder { name, archive, children } and file { name, at, size, flags }
function readIndex(fd) {
  const head = readAt(fd, 0, HEADER);
  if (head.toString('latin1', 0, 8) !== VERSIONED) throw new Error('This is not a game store of Nebula.');
  const count = head.readUInt32LE(12), nodesAt = whole(head, 16), names = readAt(fd, whole(head, 32), whole(head, 40)), nodes = readAt(fd, nodesAt, count * 40);
  const name = at => names.toString('utf8', at, names.indexOf(0, at));
  const build = i => {
    const o = i * 40, flags = nodes.readUInt32LE(o + 24), node = { name: name(nodes.readUInt32LE(o + 16)), flags };
    if (!(flags & 1)) return Object.assign(node, { at: whole(nodes, o), size: whole(nodes, o + 8) });
    const first = nodes.readUInt32LE(o + 28);
    node.children = Array.from({ length: nodes.readUInt32LE(o + 32) }, (_, k) => build(first + k));
    return node;
  };
  return { version: head.readUInt32LE(8), id: Buffer.from(head.subarray(48, 56)), end: nodesAt, root: build(0) };
}

function writeIndex(fd, at, { version, id, root }) {
  const order = [root];
  root.parent = 0; root.path = '';
  for (let i = 0; i < order.length; i++) for (const child of order[i].children || []) { child.parent = i; child.path = order[i].path ? `${order[i].path}/${child.name}` : child.name; child.index = order.length; order.push(child); }
  for (let i = order.length - 1; i >= 0; i--) {
    const n = order[i];
    if (!n.children) { n.from = n.at; n.to = n.at + n.size; continue; }
    const held = n.children.filter(c => c.from !== undefined);
    if (held.length) { n.from = held.reduce((m, c) => Math.min(m, c.from), Infinity); n.to = held.reduce((m, c) => Math.max(m, c.to), 0); }
  }
  const table = Buffer.alloc(order.length * 40), hashes = [], names = [Buffer.alloc(1)];
  let used = 1;
  order.forEach((n, i) => {
    const o = i * 40, text = Buffer.from(`${n.name}\0`);
    table.writeBigUInt64LE(BigInt(n.from || 0), o); table.writeBigUInt64LE(BigInt((n.to || 0) - (n.from || 0)), o + 8);
    table.writeUInt32LE(n.name ? used : 0, o + 16); table.writeUInt32LE(n.parent, o + 20); table.writeUInt32LE(n.flags, o + 24);
    table.writeUInt32LE(n.children?.length ? n.children[0].index : 0, o + 28); table.writeUInt32LE(n.children?.length || 0, o + 32);
    if (n.name) { names.push(text); used += text.length; }
    hashes.push([...pathHash(n.path), i]);
  });
  hashes.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const list = Buffer.alloc(hashes.length * 16);
  hashes.forEach(([hi, lo, i], k) => { if (k && hashes[k - 1][0] === hi && hashes[k - 1][1] === lo) throw new Error('Two files of the store have one name.'); list.writeUInt32LE(lo, k * 16); list.writeUInt32LE(hi, k * 16 + 4); list.writeUInt32LE(i, k * 16 + 8); });
  const text = Buffer.concat(names), head = Buffer.alloc(HEADER);
  head.write(VERSIONED, 0, 'latin1'); head.writeUInt32LE(version, 8); head.writeUInt32LE(order.length, 12);
  [at, at + table.length, at + table.length + list.length, text.length].forEach((v, k) => head.writeBigUInt64LE(BigInt(v), 16 + k * 8));
  id.copy(head, 48);
  const body = Buffer.concat([table, list, text]);
  fs.writeSync(fd, body, 0, body.length, at);
  fs.ftruncateSync(fd, at + body.length);
  fs.writeSync(fd, head, 0, HEADER, 0);
}

// Adds what each store has under `folder` to the store at `target`: names it has already stay.
function addStores(target, stores, folder) {
  const fd = fs.openSync(target, 'r+');
  try {
    const index = readIndex(fd), into = index.root.children.find(c => lower(c.name) === lower(folder)) || (index.root.children.push({ name: folder, flags: 1, children: [] }), index.root.children.at(-1)), has = new Set(into.children.map(c => lower(c.name)));
    let at = index.end, added = 0;
    for (const store of stores) {
      const from = fs.openSync(store, 'r');
      try {
        const other = readIndex(from);
        if (other.version !== index.version) throw new Error(`${store} was made by another version of Nebula.`);
        const items = (other.root.children.find(c => lower(c.name) === lower(folder))?.children || []).filter(c => !has.has(lower(c.name)));
        if (!items.length) continue;
        at = Math.ceil(at / ALIGN) * ALIGN;  // its bytes stay side by side, at the same steps
        const data = readAt(from, 0, other.end), move = n => { if (n.children) n.children.forEach(move); else n.at += at; };
        fs.writeSync(fd, data, 0, data.length, at);
        for (const item of items) { move(item); into.children.push(item); has.add(lower(item.name)); added++; }
        at += data.length;
      } finally { fs.closeSync(from); }
    }
    writeIndex(fd, Math.ceil(at / ALIGN) * ALIGN, index);
    return added;
  } finally { fs.closeSync(fd); }
}
module.exports = { readIndex, writeIndex, addStores, pathHash };
