# Level editor for Super Mario Galaxy, Sunshine, 64 and 64 DS

One editor for these games, in the browser, on this computer only. Its screen is the World editor of
[sms-launcher](https://github.com/chasem-dev/sms-launcher) (MIT), read from a local checkout. This folder adds
the Galaxy side: it reads the original stages, and turns changes into a mod of table patches for the native port
[Nebula](https://github.com/keepvaibin/nebula). No game file is changed, and a mod of a Galaxy 1 stage holds none.
The other games are played as they are, in an emulator, from your own disc or cartridge. The buttons on top choose the game.

Open it with `level-editor.bat`, or `node tools/level-editor/server.js` and http://127.0.0.1:8765.

## What can be changed in Galaxy

| What | Where |
| --- | --- |
| Position, turn and scale of objects, map parts, planets, areas, cameras' cubes, gravity, starts, zones | 3D view and inspector |
| Rail points | 3D view, after Show > Rail points |
| Objects removed, duplicated, or added from the 1,316 kinds the game places (1,940 with Galaxy 2) | Catalog |
| Every property of an object: arguments (by name where the game's code names them), switches, groups, rails, speeds | Inspector > Properties |
| Stars and their layers, cameras, lights, rails, object settings, collision attributes and cutscene steps | Tables |
| Mario's 495 physics fields (jumps, gravity, speeds) | Mario's physics |

Star shows the layers of one star. Play as chooses Mario or Luigi, in stages of both Galaxy games; Luigi is Galaxy 1's own, with
his model, voice and physics. Changes can be undone, saved, exported, and played with Play in game, which
starts Nebula in the stage with only this mod on, on a save of its own. When the game's own validator refuses a
level, the editor shows its reason.

## Super Mario Galaxy 2

With `galaxy2Files` set, Galaxy 2's 62 galaxies and 210 zones stand in the same list, and its objects in the same
catalog. They are played by Galaxy 1's engine: on Export and Play the stage is written whole in Galaxy 1's form
(as `G2` and its name), with the archives of the objects it brings.

- An object of a class both games have works as in Galaxy 1. One whose class only Galaxy 2 has stands still if it has
  ground, and is left out otherwise: Yoshi and his fruit, for one. The editor's note on an object says which, and Play
  and Export count what was left out.
- Every galaxy opens with its first star's objects (each watched for 8 seconds after its start); other stars, and the
  stage further in, were not tried. Many stars cannot be reached; which can was not checked.
- `editor_mod.dll` makes up for three things Galaxy 1's engine lacks and these stages ask for (flat shadows from a
  table, clip switches without clip areas, objects without their appear switch). Without it some close the game.
- An exported mod of such a stage **holds files of your Galaxy 2 disc: keep it to yourself**.
- Play converts each new model once, several at a time, and keeps it in `library`. The first start of a big stage can
  take a minute; later ones a few seconds.

## Super Mario Sunshine

Play opens the stage in Dolphin: your disc, with the edited stage in place of its own and a start that goes straight to
it, after the logos. The disc is not changed, and Dolphin runs with a folder of its own (your buttons and picture settings
are copied to it once), so your saves and settings are not touched.

## Super Mario 64

The American cartridge, in `.z64` order. Its 45 areas, with their objects, coins, trees and signs, can be changed: place,
direction, the four parameters, and the stars an object is there for. Play starts Mario in the area, on the star chosen
under Star, in Mupen64Plus with a folder and saves of its own. Export > Whole ROM writes a cartridge that starts as usual.

- An object needs its model loaded in the course; the Object library says in which courses that is.
- Things of the course's list of small objects, and those written in its ground, only stand upright.
- With `sm64Source`, a checkout of the game's decompilation, objects have names; without it, numbers. Names are used only
  when they agree with the cartridge. Nothing of it is kept here.

## Super Mario 64 DS

The American cartridge, revision 1. All its 52 stages, test maps and versus maps included: place, direction, parameters,
and the star an object is there for. Models are found by following the game's own code. Play opens the stage in DeSmuME
with Mario, Luigi, Wario or Yoshi, as chosen under Play as.

- An object needs its code loaded in the stage; the Object library says in which stages that is.
- Objects only hold the way they face. Simple ones (coins, trees and such) not even that.
- A stage has room for a certain number of new objects. Tall, Tall Mountain and the last fight with Bowser have none left:
  there, a new object takes the place of a deleted one of the same list. The editor says so when it does not fit.
- Doors, exits and paths are not shown, and stay as they are.

## Several games in one course

Not here: each stage is played by its own game, so stages of different games cannot follow one another.

## Setting up

Needs Node 22 or later. `.local/level-editor/settings.json` (all optional but the disc folders you use):

```json
{
  "galaxyFiles": "folder with the StageData and ObjectData extracted from your own disc",
  "galaxy2Files": "the same two folders of Galaxy 2",
  "library": "folder for converted Galaxy 2 models, .local/level-editor/library",
  "sunshineDisc": "your own Super Mario Sunshine disc image, as an ISO",
  "dolphin": "your Dolphin.exe",
  "dolphinFolder": "Dolphin's own folder, for your buttons: its usual place",
  "sm64Rom": "your own Super Mario 64 (USA), .z64",
  "sm64Source": "a checkout of its decompilation, for names",
  "mupen64plus": "your mupen64plus-ui-console.exe",
  "sm64dsRom": "your own Super Mario 64 DS (USA, Rev 1), .nds",
  "desmume": "your DeSmuME.exe",
  "launcher": ".local/sms-launcher-src",
  "nebulaSource": ".local/nebula-release-src",
  "nebulaInstall": ".local/nebula-portable/versions/2.0.0",
  "nebulaPak": ".local/nebula-portable/content/game.pak"
}
```

Relative paths are not resolved: give full ones. three.js comes from the launcher's `node_modules`, or from
`.local/level-editor/three/three.module.js`. `build-mod.bat` builds `editor_mod.dll`, the small mod code that Play
and Mario's physics need, and `importer.exe`, which lets Play keep converted models; levels without either are data only.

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
- Mario's physics changes Mario's numbers only: Luigi's own stay as they are, also when he plays.
- 52 table columns whose names are not known are shown nowhere and left as they are.
- Sunshine: tested with the European disc as an ISO (a compressed `.rvz` must be converted first, with Dolphin). All 108
  stages were opened in the game with one object moved. Objects added to Bianco Hills were seen in it. Play on discs of
  other regions was not tried. Custom levels, and imported pictures and models, are only in the launcher.
- Super Mario 64: all 45 areas were opened in the game. Objects added, moved and removed were seen in Bob-omb Battlefield.
- Super Mario 64 DS: all 52 stages were opened in the game with an edit; in the two without room, a new object took a
  deleted one's place. Each of the four characters was tried. Objects added and removed were seen in Bob-omb Battlefield.
- For both, an exported ROM was seen to start as usual; its course was not walked to from there. Not every kind of object
  was added to every stage: play after adding one.

## How it fits together

`server.js` answers the calls the screen makes (`window.sms.world*` in the launcher, `public/shim.js` here) from
`galaxy.js`, `sunshine.js`, `sm64.js` or `sm64ds.js`. `page.js` takes the launcher's page and makes a dozen named changes to its script as it is
served; a launcher update that changes one of those lines stops with that line's text. `formats.js` reads BCSV tables
and KCL collision. `facts.js` learns names from the Nebula source and install into a local cache. `native/editor_mod.c`
is the mod code. `galaxy2.js` turns Galaxy 2's stages into Galaxy 1's form; `native/importer.c`, `overlay.js` and `pak.js`
stand before Nebula's converter while Play runs, in a folder of links to the install, which is not changed. Checked against sms-launcher `7a60e42` and Nebula 2.0.0.

`n64.js`, `nds.js` and `bmd.js` read those cartridges' files, and `mesh.js` puts their models in the page's form.
`dolphin.js` and `emulator.js` start the emulators.

Tests: `node --test tools/level-editor/test/editor.test.js tools/level-editor/test/cartridges.test.js` (made-up stages and
cartridges, no game files).
