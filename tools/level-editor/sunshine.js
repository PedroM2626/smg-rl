'use strict';
// The Sunshine side: the launcher's own library and level builder, called the way its main process does.
const fs = require('fs'), path = require('path');

class Sunshine {
  constructor({ launcher, disc, cache }) {
    const from = name => require(path.join(launcher, 'src', name));
    this.world = from('world.js'); this.stage = from('world-stage.js'); this.scene = from('scene-bin.js'); this.disc = from('disc.js'); this.pictures = () => from('texture-image.js');
    this.library = new this.world.Library(disc);
    this.cache = cache;
  }
  levels() {
    const { world, library, stage } = this, worlds = [], scenes = {}, all = library.scenes();
    for (const scene of all) {
      const owner = world.worldOf(scene);
      let entry = worlds.find(w => w.id === owner.id);
      if (!entry) worlds.push(entry = { id: owner.id, name: owner.name, scenes: [] });
      entry.scenes.push(scene);
      scenes[scene] = { label: world.sceneLabel(scene), world: owner.id };
    }
    const order = id => { const i = world.WORLDS.findIndex(w => w.id === id); return i < 0 ? world.WORLDS.length : i; };
    worlds.sort((a, b) => order(a.id) - order(b.id));
    return { game: 'sunshine', disc: { gameId: library.gameId }, worlds, scenes, surfaces: world.SURFACES, groundTypes: world.GROUND_TYPES, cameraTypes: world.CAMERA_TYPES, palette: stage.palette(library), paletteGroups: stage.PALETTE_GROUPS,
      prefabs: stage.prefabs(library), worldNames: Object.fromEntries(worlds.map(w => [w.id, w.name])), defaultScene: all.includes('dolpic0') ? 'dolpic0' : all[0] };
  }
  async catalog() {
    const file = path.join(this.cache, `sunshine-${this.library.gameId}-${this.library.stamp}-v${this.world.CATALOG_VERSION}.json`);
    try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch (_) { /* first run */ }
    const catalog = await this.world.buildCatalog(this.library);
    fs.writeFileSync(file, JSON.stringify(catalog));
    return catalog;
  }
  load(scene) { return this.world.loadLevel(this.library, String(scene)); }
  model(ref) { if (String(ref).includes('..') || String(ref).startsWith('modmodel|')) throw new Error('That model is not on your disc.'); return this.library.model(String(ref)); }
  clean(input) {
    const project = this.world.cleanProject(input, this.library.scenes()), stamp = this.library.stageStamp(project.base);
    if (project.stamp && project.stamp !== stamp) throw new Error('This level was made with a different copy of its stage.');
    return { ...project, stamp };
  }
  budget(input, episode) { const p = this.clean(input); return this.world.levelBudget(this.library, { ...p, pieces: this.world.piecesInEpisode(p, Number.isInteger(episode) ? episode : 0) }); }
  textures(base, list) { return this.stage.setUserTextures(this.library, String(base || ''), list); }
  models(base, list) { return this.stage.setUserModels(this.library, String(base || ''), list); }
  retexturable(ref) { const { writePng } = this.pictures(); return this.world.retexturable(this.library, String(ref)).map(({ rgba, ...t }) => ({ ...t, png: writePng(t.width, t.height, rgba).toString('base64') })); }
  stagePlan(project) { const plan = this.world.stagePlan(project || {}); return { room: null, stages: plan.main.map((_, k) => ({ kind: 'episode', episode: k, name: plan.episodes[k]?.name || project.name })) }; }
  // { name, data } of an exported file
  file(input, kind) {
    const project = this.clean(input), { world, library } = this;
    if (kind === 'szs') return { name: `${project.base}.szs`, data: world.buildArchive(library, project).data };
    if (kind === 'scene-bin') return { name: 'scene.bin', data: this.scene.serialize(world.buildScene(library, project).tree) };
    if (kind === 'collision') return { name: 'map.col', data: world.buildCollision(library, project) };
    if (kind === 'model') return { name: 'map.bmd', data: world.buildModel(library, project) || library.files(project.base).get('map/map/map.bmd') };
    throw new Error('Install custom levels and play them from the launcher itself: here, export the stage archive or the level file.');
  }
  // What dolphin.js needs to start an edited stage; the disc's table names one area and episode for each.
  playable(input) {
    const project = this.clean(input), at = this.world.stageStart(this.library, project.base);
    if (!at) throw new Error(`The game's own table of stages does not name ${project.base}: it cannot be started.`);
    const { Disc } = this.disc, disc = new Disc(this.library.rom);
    try {
      const head = disc.read(0x420, 4).readUInt32BE(0), sizes = disc.read(head, 0x100);
      let end = 0x100;
      for (let i = 0; i < 18; i++) end = Math.max(end, sizes.readUInt32BE(i * 4) + sizes.readUInt32BE(144 + i * 4));
      return { disc: this.library.rom, gameId: this.library.gameId, scene: project.base, ...at, dol: disc.read(head, end), data: this.world.buildArchive(this.library, project).data };
    } finally { disc.close(); }
  }
}
module.exports = { Sunshine };
