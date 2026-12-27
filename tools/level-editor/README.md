# Level editor for Super Mario Galaxy and Super Mario Sunshine

One editor for both games, in the browser, on this computer only. Its screen is the World editor of
[sms-launcher](https://github.com/chasem-dev/sms-launcher) (MIT), read from a local checkout. This folder adds
the Galaxy side: it reads the original stages, and turns changes into a mod of table patches for the native port
[Nebula](https://github.com/keepvaibin/nebula). No game file is changed and none is copied into a mod.

Open it with `level-editor.bat`, or `node tools/level-editor/server.js` and http://127.0.0.1:8765.

## What can be changed in Galaxy

| What | Where |
| --- | --- |
| Position, turn and scale of objects, map parts, planets, areas, cameras' cubes, gravity, starts, zones | 3D view and inspector |
| Rail points | 3D view, after Show > Rail points |
| Objects removed, duplicated, or added from the 1,316 kinds the game places | Catalog |
| Every property of an object: arguments (by name where the game's code names them), switches, groups, rails, speeds | Inspector > Properties |
| Stars and their layers, cameras, lights, rails, object settings, collision attributes and cutscene steps | Tables |
| Mario's 495 physics fields (jumps, gravity, speeds) | Mario's physics |

Star shows the layers of one star. Changes can be undone, saved, exported, and played with Play in game, which
starts Nebula in the stage with only this mod on, on a save of its own. When the game's own validator refuses a
level, the editor shows its reason.

## Setting up

Needs Node 22 or later. `.local/level-editor/settings.json` (all paths optional but the first):

```json
{
  "galaxyFiles": "folder with the StageData and ObjectData extracted from your own disc",
  "sunshineDisc": "your own Super Mario Sunshine disc image",
  "launcher": ".local/sms-launcher-src",
  "nebulaSource": ".local/nebula-release-src",
  "nebulaInstall": ".local/nebula-portable/versions/2.0.0",
  "nebulaPak": ".local/nebula-portable/content/game.pak"
}
```

Relative paths are not resolved: give full ones. three.js comes from the launcher's `node_modules`, or from
`.local/level-editor/three/three.module.js`. `build-mod.bat` builds `editor_mod.dll`, the small mod code that Play
and Mario's physics need; levels without either are data only.

Levels, exports, caches and the play folder are all in `.local/level-editor/`. Mods exported there go in Nebula's
mods folder; one that has code must be allowed on Nebula's Mods page.

## Limits

- A zone used by several galaxies changes in all of them.
- Objects are added to the open stage itself, not inside one of its zones.
- Some kinds cannot stand on their own: they need a rail, a map part, a group or another object, and the game may
  close when they are placed without it. The catalog warns about rails and map parts only. Play after adding one.
  In a sample of 94 kinds with neither, added to Good Egg Galaxy, 85 loaded and 9 closed the game: GhostPlayer,
  LavaShellTower, MiniKoopaBattleVs1Galaxy, MiniSandClockGalaxy, MiniEggStarGalaxy, BossKameck2,
  UFOSandObstacleBEffect, Balloonfish and KaninaRed. The other kinds were not tried one by one.
- Placing on the ground uses the stage as it was loaded: planets moved since then are felt after opening it again.
- Planets, map parts and sky are moved with the arrows, not by dragging them, so a click does not shift the ground.
- Models, textures, collision shapes, sounds and new galaxies are not edited. Nor are game texts.
- Luigi's own physics stay as they are.
- 52 table columns whose names are not known are shown nowhere and left as they are.
- Sunshine: the launcher's own library is connected (open, edit, save, export of the stage files), but has **not been
  tested here**, for want of a disc image. Play, custom levels, and imported pictures and models are still only in the launcher.

## How it fits together

`server.js` answers the calls the screen makes (`window.sms.world*` in the launcher, `public/shim.js` here) from
`galaxy.js` or `sunshine.js`. `page.js` takes the launcher's page and makes a dozen named changes to its script as it is
served; a launcher update that changes one of those lines stops with that line's text. `formats.js` reads BCSV tables
and KCL collision. `facts.js` learns names from the Nebula source and install into a local cache. `native/editor_mod.c`
is the mod code. Checked against sms-launcher `7a60e42` and Nebula 2.0.0.

Tests: `node --test tools/level-editor/test/editor.test.js` (made-up stages, no game files).
