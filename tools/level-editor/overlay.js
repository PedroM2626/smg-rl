'use strict';
// Runs in place of `nebula-import overlay PLAN --output FILE` when the editor starts the game. A planet can take the
// real converter twenty seconds, one after another at every changed level; here each whole object archive of the plan is
// converted once, several at a time, and kept in the library by its contents. The rest of the plan, the stage's tables,
// goes to the real converter, and what the library has is added to its result.
const fs = require('fs'), os = require('os'), path = require('path'), crypto = require('crypto'), { spawn } = require('child_process');
const { addStores } = require('./pak');

const run = (importer, words) => new Promise(done => {
  let said = '';
  const child = spawn(importer, words, { windowsHide: true });
  child.stdout.on('data', d => { said += d; }); child.stderr.on('data', d => { said += d; });
  child.on('error', error => done({ code: 1, said: String(error) }));
  child.on('close', code => done({ code, said }));
});

// A plan is the game's id, the game's store, then a line a change: "/its/path<tab>file", and lines of other words.
function split(text) {
  const lines = text.split(/\r?\n/).filter(Boolean), objects = [], rest = [];
  for (const line of lines) { const match = /^\/ObjectData\/([^/\t]+)\.arc\t([^\t]+)$/i.exec(line); if (match) objects.push({ name: match[1], file: match[2], line }); else rest.push(line); }
  return { head: lines.slice(0, 2), objects, rest };
}

async function overlay(plan, output, { importer, library }) {
  const { head, objects, rest } = split(fs.readFileSync(plan, 'utf8')), stem = output.replace(/\.[^.\\/]*$/, ''), size = fs.statSync(importer).size;
  fs.mkdirSync(library, { recursive: true });
  for (const o of objects) o.at = path.join(library, `${o.name}-${crypto.createHash('sha1').update(`${size} ${head[0]} `).update(fs.readFileSync(o.file)).digest('hex').slice(0, 16)}`);
  const ready = o => fs.existsSync(path.join(o.at, 'object.pak')), queue = objects.filter(o => !ready(o)).sort((a, b) => fs.statSync(b.file).size - fs.statSync(a.file).size), all = queue.length + 1, refused = [];
  let done = 0;
  const step = () => fs.writeFileSync(`${stem}.progress`, `${done++} ${all}\n`);
  const convert = async o => {
    const work = `${o.at}.${process.pid}`;
    fs.mkdirSync(work, { recursive: true });
    fs.writeFileSync(path.join(work, 'plan'), `${[...head, o.line].join('\n')}\n`);
    const { code, said } = await run(importer, ['overlay', path.join(work, 'plan'), '--output', path.join(work, 'object.pak')]);
    if (code === 0) { try { fs.renameSync(work, o.at); } catch (error) { if (!ready(o)) throw error; } } else refused.push([o, said]);
    if (fs.existsSync(work)) fs.rmSync(work, { recursive: true, force: true });
  };
  step();
  await Promise.all(Array.from({ length: Math.max(1, Math.floor(os.cpus().length / 2)) }, async () => { while (queue.length) { await convert(queue.shift()); step(); } }));
  // what the converter refuses goes with the rest, so that the game gives its reason
  const last = `${stem}.rest-plan`;
  fs.writeFileSync(last, `${[...rest, ...refused.map(([o]) => o.line)].join('\n')}\n`);
  const { code, said } = await run(importer, ['overlay', last, '--output', output]);
  fs.rmSync(last, { force: true });
  process.stdout.write(said);
  if (code !== 0) return code;
  const kept = objects.filter(ready);
  addStores(output, kept.map(o => path.join(o.at, 'object.pak')), 'ObjectData');
  // the shaders their materials need, for the game to build
  const sources = `${stem}.sources`, flags = new Set();
  fs.mkdirSync(sources, { recursive: true });
  for (const from of [sources, ...kept.map(o => path.join(o.at, 'object.sources'))]) {
    if (!fs.existsSync(from)) continue;
    for (const name of fs.readdirSync(from)) {
      if (name === 'flags.tsv') for (const line of fs.readFileSync(path.join(from, name), 'utf8').split('\n')) { if (line) flags.add(line); }
      else if (from !== sources && !fs.existsSync(path.join(sources, name))) fs.copyFileSync(path.join(from, name), path.join(sources, name));
    }
  }
  if (flags.size) fs.writeFileSync(path.join(sources, 'flags.tsv'), `${[...flags].join('\n')}\n`);
  fs.rmSync(`${stem}.progress`, { force: true });
  return 0;
}

if (require.main === module) {
  const importer = process.env.LEVEL_EDITOR_IMPORTER, words = process.argv.slice(2);
  (words[0] === 'overlay' && words[2] === '--output' && words.length === 4 ? overlay(words[1], words[3], { importer, library: path.join(process.env.LEVEL_EDITOR_LIBRARY, 'objects') }) : run(importer, words).then(r => { process.stdout.write(r.said); return r.code; }))
    .then(code => { process.exitCode = code; }, error => { console.error(error.stack); process.exitCode = 1; });
}
module.exports = { overlay, split };
