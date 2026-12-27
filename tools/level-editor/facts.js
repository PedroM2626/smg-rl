'use strict';
// Reads what the editor knows about the game from a local Nebula checkout and install: the names of table
// columns (the game keeps only hashes), what each object is and calls its arguments, and Mario's physics.
// The result is a local cache; nothing of Nebula is copied into this repository.
const fs = require('fs'), path = require('path');
const { hash, hex, bcsv } = require('./formats');

const SKIP = /^(third_party|target|\.git|website|installer|node_modules)$/;
function sourceFiles(root, test, out = []) {
  for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
    const file = path.join(root, entry.name);
    if (entry.isDirectory()) { if (!SKIP.test(entry.name)) sourceFiles(file, test, out); }
    else if (test.test(entry.name) && fs.statSync(file).size < 5e6) out.push(file);
  }
  return out;
}

function columnNames(source, wanted) {
  const names = {}, seen = new Set();
  const offer = word => { if (!seen.has(word)) { seen.add(word); const h = hash(word); if (wanted.has(h)) names[hex(h)] ||= word; } };
  for (const file of sourceFiles(source, /\.(cpp|hpp|h|c|rs|md|py|tsv|json|inc)$/)) for (const word of fs.readFileSync(file, 'latin1').match(/[A-Za-z][A-Za-z0-9_]{1,40}/g) || []) offer(word);
  return { names, offer };
}

// Mario's numbers: each field of the table with its count, and Mario's own values from the source.
function physics(source) {
  const root = path.join(source, 'native/petari/src/Game/Player');
  const fields = [...fs.readFileSync(path.join(root, 'MarioConstFields.inc'), 'utf8').matchAll(/\{"(\w+)",[^']*'(\w)', (\d+)\}/g)];
  const text = fs.readFileSync(path.join(root, 'MarioConst.cpp'), 'utf8'), from = text.indexOf('gMarioConstDefault = {');
  const body = text.slice(from, text.indexOf('gMarioConstDefault2 = {', from)), values = {};
  for (const line of body.matchAll(/\/\* (\w+) \*\/ (.+?),?\s*$/gm)) values[line[1]] = (line[2].match(/-?(?:0x[0-9a-fA-F]+|\d+\.?\d*(?:e-?\d+)?)/g) || []).map(Number);
  return fields.flatMap(([, name, kind, count]) => values[name]?.length === Number(count) ? [{ name, whole: kind !== 'f', values: values[name] }] : []);
}

function objects(source, install) {
  const facts = JSON.parse(fs.readFileSync(path.join(install, 'luma/smg_game.luma-placement.json'), 'utf8'));
  const folders = {};
  const include = path.join(source, 'native/petari/include/Game');
  for (const file of sourceFiles(include, /\.hpp$/)) {
    const folder = path.relative(include, file).split(path.sep)[0];
    for (const [, name] of fs.readFileSync(file, 'latin1').matchAll(/^\s*class (\w+)\s*(?::|\{|final)/gm)) folders[name] ||= folder;
  }
  // how each area is made: a box standing on its place, or around it
  const forms = Object.fromEntries([...fs.readFileSync(path.join(source, 'native/petari/src/Game/NameObj/NameObjFactory.cpp'), 'latin1').matchAll(/"(\w+)",\s*create(\w+)<\s*\w+\s*>/g)].map(m => [m[1], m[2]]));
  const args = new Map(Object.entries(facts.placement_args)), out = {};
  for (const { name, class: type } of facts.factory) {
    const named = {};
    for (const read of args.get(type) || []) {
      const field = (read.target || read.local || '').split(/[.>]/).pop().replace(/^m_?(?=[A-Z])/, '');
      if (field) named[read.field] ||= { label: field, type: read.type };
    }
    out[name.toLowerCase()] ||= { name, class: type, folder: folders[type] || '', form: forms[name] || '', args: named };
  }
  return out;
}

const keys = source => fs.readFileSync(path.join(source, 'crates/nebula-import/data/table-keys.tsv'), 'utf8').split(/\r?\n/).slice(1)
  .flatMap(line => { const [pattern, key] = line.split('\t'); return pattern && key ? [[pattern, key.split(',')]] : []; });

// `tables` gives every table of the disc files, to learn which hashes need a name.
function build({ source, install, tables, stageNames }) {
  const wanted = new Set();
  for (const buffer of tables) { try { for (const c of bcsv(buffer).columns) wanted.add(parseInt(c.hash, 16)); } catch (_) { /* not a table */ } }
  const { names, offer } = columnNames(source, wanted);
  stageNames.forEach(offer);  // a scenario table has a column for each of its zones
  return { version: 2, columns: names, unnamed: wanted.size - Object.keys(names).length, keys: keys(source), objects: objects(source, install), physics: physics(source) };
}
module.exports = { build };
