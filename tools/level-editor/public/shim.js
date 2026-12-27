// The launcher's calls (window.sms), answered by the local server instead of Electron.
(() => {
  const wanted = new URLSearchParams(location.search).get('game') === 'sunshine' ? 'sunshine' : 'galaxy';
  document.documentElement.dataset.game = wanted;
  const ask = async (name, ...args) => {
    const answer = await fetch(`/api/${wanted}/${name}`, { method: 'POST', headers: { 'X-Level-Editor': '1' }, body: JSON.stringify(args) });
    if (!answer.ok) throw new Error(await answer.text());
    return window.smsWire.decode(await answer.arrayBuffer());
  };
  const unavailable = async () => { throw new Error('This is only in the launcher itself.'); };
  const pickFile = () => new Promise((resolve, reject) => {
    const input = Object.assign(document.createElement('input'), { type: 'file', accept: '.json,.smsworld' });
    input.addEventListener('change', async () => { try { resolve(input.files[0] ? await ask('import', JSON.parse(await input.files[0].text())) : null); } catch (error) { reject(error); } });
    input.addEventListener('cancel', () => resolve(null));
    input.click();
  });
  window.sms = {
    ask, game: wanted,
    worldLevels: () => ask('levels'), worldCatalog: () => ask('catalog'), worldLoad: scene => ask('load', scene), worldModel: ref => ask('model', ref),
    worldModMarkers: async () => [], nativeMods: async () => [], worldRelease: async () => {},
    worldSave: project => ask('save', project), worldProjects: () => ask('projects'), worldOpen: file => ask('open', file), worldDelete: file => ask('delete', file),
    worldImport: kind => kind ? unavailable() : pickFile(), worldExport: (project, kind) => ask('export', project, kind), worldBudget: (project, episode) => ask('budget', project, episode),
    worldPlay: async project => { const result = await ask('play', project, window.smsGalaxy.star()); window.smsEditor.flash(result.message); },
    worldTextures: (base, list) => ask('textures', base, list), worldModels: (base, list) => ask('models', base, list), worldModelPieces: async () => [],
    worldRetexturable: ref => ask('retexturable', ref), worldStagePlan: project => ask('stagePlan', project),
    worldTextureImport: unavailable, worldModelImport: unavailable, worldSavePicture: unavailable,
  };
  window.smsOnPage = (_, hooks) => { addEventListener('pagehide', () => hooks.hide?.()); };
  addEventListener('beforeunload', event => { if (window.smsEditor?.dirty) event.preventDefault(); });
  for (const button of document.querySelectorAll('[data-game]')) {
    button.classList.toggle('active', button.dataset.game === wanted);
    button.addEventListener('click', () => { if (button.dataset.game !== wanted) location.search = `?game=${button.dataset.game}`; });
  }
  ask('games').then(ready => { if (!ready.sunshine) { const button = document.querySelector('[data-game="sunshine"]'); button.disabled = true; button.title = 'Set sunshineDisc in .local/level-editor/settings.json to your own disc image first.'; } }).catch(() => {});
})();
