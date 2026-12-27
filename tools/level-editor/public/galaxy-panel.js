// What Galaxy adds to the World editor: an object's properties, the star and Show filters, every game table,
// and Mario's physics. All of it is kept in the level (edits[id].values, tables, physics), so undo covers it.
(() => {
  const $ = id => document.getElementById(id), galaxy = window.sms.game === 'galaxy', plain = window.sms.game !== 'sunshine';  // plain: a game whose levels are places and values of its own objects
  const make = (tag, props = {}, ...children) => { const node = Object.assign(document.createElement(tag), props); node.append(...children); return node; };
  const editor = () => window.smsEditor;
  let star = 0, shownFor = null, starsOf = null;
  const show = { rails: false, areas: false, sounds: false, sky: true };
  const SHOW = [['rails', 'Rail points'], ['areas', 'Areas, cameras and gravity'], ['sounds', 'Sounds and events'], ['sky', 'Sky and background']];

  const kindOf = o => o.table === 'rail' ? 'rails' : /^(areaobjinfo|cameracubeinfo)$/.test(o.table) || o.table === 'planetobjinfo' && !o.model ? 'areas' : /^(soundinfo|demoobjinfo|debugmoveinfo)$/.test(o.table) ? 'sounds' : o.category === 'decorations' && o.fixed ? 'sky' : null;
  function hides(object) {
    if (plain && !galaxy) return Boolean(star && object.stars !== undefined && !(object.stars >> star - 1 & 1));
    if (!galaxy || object.added || !object.table) return false;
    if (kindOf(object) && !show[kindOf(object)]) return true;
    const scenario = star && editor()?.level?.scenarios.find(s => s.number === star);
    if (!scenario || object.layer === 'common') return false;
    const mask = scenario.layers[object.zoneName] ?? 1;
    return !(mask >> (object.layer.charCodeAt(5) - 96) & 1);  // layera is bit 1
  }

  // The turn that stands something on a surface (its up along the normal) with a yaw, as the game's angles.
  function standing(normal, yaw) {
    const up = [normal.x, normal.y, normal.z], size = Math.hypot(...up) || 1, u = up.map(v => v / size), a = yaw * Math.PI / 180;
    const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]], unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
    let ahead = [Math.sin(a), 0, Math.cos(a)];
    if (Math.abs(ahead[0] * u[0] + ahead[2] * u[2]) > 0.999) ahead = [0, 1, 0];
    const x = unit(cross(u, ahead)), z = cross(x, u), deg = v => Math.round(v * 180 / Math.PI * 100) / 100 || 0;
    return [deg(Math.atan2(u[2], z[2])), deg(Math.asin(Math.max(-1, Math.min(1, -x[2])))), deg(Math.atan2(x[1], x[0]))];
  }
  const carried = (object, project) => {
    if (!plain) return {};
    const values = object.added ? object.values : project.edits[object.id]?.values, layer = object.layer;
    return { ...values && { values: { ...values } }, ...galaxy && { ...layer && object.zone === 0 | object.added && { layer }, table: object.table } };
  };

  // One value's input: checks what is typed against the column's type, then hands it over.
  function input(value, { type, min = -Infinity, max = Infinity }, changed, save) {
    const node = make('input', { value: type === 'float' ? String(Math.round(value * 1e4) / 1e4) : String(value), spellcheck: false, className: changed ? 'gx-changed' : '' });
    if (type !== 'text') node.inputMode = 'decimal';
    const before = node.value;
    node.addEventListener('change', () => {
      const next = type === 'text' ? node.value : Number(node.value.replace(',', '.'));
      if (type !== 'text' && (!node.value.trim() || !Number.isFinite(next) || type === 'int' && (!Number.isInteger(next) || next < min || next > max))) { editor().flash(type === 'int' ? `This takes a whole number${Number.isFinite(max) ? ` from ${min} to ${max}` : ''}.` : 'This takes a number.', true); node.value = before; return; }
      save(next);
    });
    node.addEventListener('keydown', event => event.stopPropagation());
    return node;
  }

  // --- Properties of the selected object ---
  const cache = new Map();
  const properties = id => { if (!cache.has(id)) cache.set(id, window.sms.ask('properties', id).catch(error => { cache.delete(id); throw error; })); return cache.get(id); };
  function setProperty(object, name, value, original) {
    editor().change('Property', () => {
      const project = editor().project;
      const own = object.added ? project.added.find(a => a.uid === object.id) : project.edits[object.id] ||= {};
      own.values = { ...own.values, [name]: value };
      if (value === original) delete own.values[name];
      if (!Object.keys(own.values).length) delete own.values;
      if (!object.added && !Object.keys(own).length) delete project.edits[object.id];
    });
  }
  async function renderProperties() {
    const box = $('gx-properties'), object = editor()?.selected;
    if (!object || object.flyIn || object.piece) { box.replaceChildren(); shownFor = null; return; }
    const id = object.added ? object.source.id : object.id, token = shownFor = {};
    let info;
    try { info = await properties(id); } catch (error) { if (shownFor === token) box.replaceChildren(make('p', { className: 'helper', textContent: error.message })); return; }
    if (shownFor !== token || box.contains(document.activeElement) && document.activeElement !== document.body && box.dataset.id === object.id && !box.querySelector('input:focus')) return;
    const values = (object.added ? object.values : editor().project.edits[object.id]?.values) || {};
    const row = column => {
      const now = values[column.name] ?? column.value, title = column.label ? `${column.label}` : column.name.replace(/^Obj_arg/, 'Argument ');
      const label = make('label', { className: 'gx-row', title: `${column.name} (${column.type})${column.value !== now ? `, was ${column.value}` : ''}` }, make('span', { textContent: title }));
      if (column.label) label.firstChild.append(make('small', { textContent: ` ${column.name}` }));
      const field = input(now, column, now !== column.value, next => setProperty(object, column.name, next, column.value));
      field.disabled = column.fixed;
      label.append(field);
      return label;
    };
    const args = info.columns.filter(c => /^Obj_arg/.test(c.name)), others = info.columns.filter(c => !/^Obj_arg/.test(c.name));
    const named = args.filter(c => c.label || (values[c.name] ?? c.value) !== -1), spare = args.filter(c => !named.includes(c));
    const more = (label, list) => { const d = make('details', {}, make('summary', { textContent: `${label} (${list.length})` }), ...list.map(row)); d.open = list.some(c => c.name in values); return list.length ? [d] : []; };
    const wasOpen = [...box.querySelectorAll('details')].map(d => d.open), same = box.dataset.id === object.id;
    box.dataset.id = object.id;
    box.replaceChildren(make('h3', { textContent: 'Properties' }), ...named.map(row), ...more('Switches, links and the rest', others), ...more('Unused arguments', spare));
    if (same) box.querySelectorAll('details').forEach((d, i) => { d.open ||= wasOpen[i]; });
  }

  // --- Star and Show ---
  function renderStars() {
    const level = editor()?.level;
    if (!level || starsOf === level) return;
    starsOf = level;
    star = 0;
    $('gx-star').replaceChildren(new Option(galaxy ? 'Every layer' : 'Every star', '0'), ...level.scenarios.map(s => new Option(`Star ${s.number}${s.name ? ` · ${s.name}` : ''}`, String(s.number))));
    $('gx-star').disabled = !level.scenarios.length;
  }
  $('gx-star').addEventListener('change', event => { star = Number(event.target.value); editor().refresh(); });
  $('gx-show-menu').append(...SHOW.map(([key, label]) => {
    const check = make('input', { type: 'checkbox', checked: show[key] });
    check.addEventListener('change', () => { show[key] = check.checked; editor().refresh(); });
    return make('label', { className: 'world-check' }, check, make('span', { textContent: label }));
  }));
  function inspect() { if (plain) queueMicrotask(() => { renderStars(); renderProperties(); }); }

  // --- Tables and physics ---
  const dialog = $('gx-dialog'), list = $('gx-dialog-list'), main = $('gx-dialog-main'), search = $('gx-dialog-search');
  let onSearch = () => {};
  search.addEventListener('input', () => onSearch(search.value.trim().toLowerCase()));
  search.addEventListener('keydown', event => event.stopPropagation());
  dialog.addEventListener('keydown', event => event.stopPropagation());  // the 3D view's keys
  $('gx-dialog-close').addEventListener('click', () => dialog.close());
  const openDialog = (title, placeholder) => { $('gx-dialog-title').textContent = title; search.value = ''; search.placeholder = placeholder; list.replaceChildren(); main.replaceChildren(make('p', { className: 'helper', textContent: 'Reading the game\'s tables…' })); if (!dialog.open) dialog.showModal(); };
  const store = (field, key, index, value, original) => {
    const all = { ...editor().project[field] }, rows = { ...all[key] };
    if (field === 'tables') { const [row, column] = index, cells = { ...rows[row], [column]: value }; if (value === original) delete cells[column]; if (Object.keys(cells).length) rows[row] = cells; else delete rows[row]; }
    else if (value === original) delete rows[index]; else rows[index] = value;
    if (Object.keys(rows).length) all[key] = rows; else delete all[key];
    editor().change('Table', () => { editor().project[field] = all; });
  };

  async function showTable(entry) {
    main.replaceChildren(make('p', { className: 'helper', textContent: `Reading ${entry.label}…` }));
    const table = await window.sms.ask('table', entry.path), columns = table.columns.filter(c => !c.name.startsWith('#')), hidden = table.columns.length - columns.length;
    const paint = () => {
      const edits = editor().project.tables?.[entry.path] || {}, body = make('tbody');
      const reset = make('button', { className: 'subtle', textContent: 'Undo this table\'s changes', disabled: !Object.keys(edits).length });
      table.rows.slice(0, 500).forEach((row, r) => body.append(make('tr', {}, make('th', { textContent: r }), ...columns.map(c => {
        const now = edits[r]?.[c.name] ?? row[c.name], cell = make('td');
        if (table.key.includes(c.name)) cell.textContent = now;
        else { const field = input(now, c, now !== row[c.name], next => { store('tables', entry.path, [r, c.name], next, row[c.name]); reset.disabled = !editor().project.tables[entry.path]; field.classList.toggle('gx-changed', next !== row[c.name]); }); field.title = `was ${row[c.name]}`; field.size = Math.max(5, Math.min(26, String(now).length + 1)); cell.append(field); }
        return cell;
      }))));
      reset.addEventListener('click', () => { const all = { ...editor().project.tables }; delete all[entry.path]; editor().change('Table', () => { editor().project.tables = all; }); paint(); });
      main.replaceChildren(make('div', { className: 'gx-table-head' }, make('strong', { textContent: entry.path }), reset),
        make('p', { className: 'helper', textContent: `${table.rows.length} rows${table.rows.length > 500 ? ', the first 500 shown' : ''}. Rows are known by ${table.key[0] === '#' ? 'their place' : table.key.join(' and ')}.${hidden ? ` ${hidden} columns with no known name are left as they are.` : ''} Objects themselves are easier to change in the 3D view.` }),
        make('div', { className: 'gx-grid' }, make('table', {}, make('thead', {}, make('tr', {}, make('th', { textContent: '#' }), ...columns.map(c => make('th', { textContent: c.name, title: c.type })))), body)));
    };
    paint();
  }
  $('gx-tables').addEventListener('click', async () => {
    openDialog('Game tables', 'Find a table: camera, light, scenario, kuribo…');
    let tables;
    try { tables = await window.sms.ask('tableList', editor().project.base); } catch (error) { main.replaceChildren(make('p', { textContent: error.message })); return; }
    main.replaceChildren(make('p', { className: 'helper', textContent: 'Pick a table. Its changes are saved in the level and exported with it.' }));
    onSearch = text => {
      const changed = editor().project.tables || {}, found = tables.filter(t => !text || `${t.group} ${t.label} ${t.path}`.toLowerCase().includes(text)), groups = new Map();
      for (const t of found.slice(0, 300)) (groups.get(t.group) || groups.set(t.group, []).get(t.group)).push(t);
      list.replaceChildren(...[...groups].flatMap(([group, items]) => [make('h3', { textContent: group }), ...items.map(t => {
        const button = make('button', { className: `gx-table${changed[t.path] ? ' gx-changed' : ''}`, textContent: t.label, title: t.path });
        button.addEventListener('click', () => { list.querySelector('.active')?.classList.remove('active'); button.classList.add('active'); showTable(t).catch(error => main.replaceChildren(make('p', { textContent: error.message }))); });
        return button;
      })]), ...found.length > 300 ? [make('p', { className: 'helper', textContent: `${found.length - 300} more: search to find them.` })] : []);
    };
    onSearch('');
  });

  const words = name => name.replace(/^m/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2');
  $('gx-physics').addEventListener('click', async () => {
    openDialog('Mario\'s physics', 'Find a number: jump, gravity, speed, spin…');
    let fields;
    try { fields = await window.sms.ask('physics'); } catch (error) { main.replaceChildren(make('p', { textContent: error.message })); return; }
    list.replaceChildren(make('p', { className: 'helper', textContent: 'The numbers the game moves Mario by, under the names its source gives them. A changed one is blue; its own value is in its tip. They hold in every stage while the mod is on. Luigi has his own, which stay as they are.' }));
    onSearch = text => {
      const edits = editor().project.physics || {};
      main.replaceChildren(make('div', { className: 'gx-physics' }, ...fields.filter(f => !text || `${words(f.name)} ${f.name}`.toLowerCase().includes(text)).map(f => make('div', { className: 'gx-row', title: f.name }, make('span', { textContent: words(f.name) }),
        make('div', { className: 'gx-values' }, ...f.values.map((value, i) => { const now = edits[f.name]?.[i] ?? value; const field = input(now, { type: f.whole ? 'int' : 'float' }, now !== value, next => { store('physics', f.name, i, next, value); field.classList.toggle('gx-changed', next !== value); }); field.title = `was ${value}`; field.setAttribute('aria-label', `${words(f.name)} ${i + 1}`); return field; }))))));
    };
    onSearch('');
  });

  window.smsGalaxy = { plain, hides, standing, carried, inspect, star: () => star };
})();
