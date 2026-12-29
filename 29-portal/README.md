# Day 29: Portal

<img src="../videos/29-portal.gif" alt="Portal" width="384">

[Try it live](https://adamwebsite.com/codevember/29-portal/)

Rooms to throw portals round. Call one up, a living blob of jelly that hangs in front of you as you look round, throw it at a wall, its twin at another, and walk through.

## How to play

Press **Q** and click a wall, floor or ceiling to throw a portal. Repeat on another surface to link the pair, then walk through.

- Drag to look, use **WASD** to walk, hold **Shift** to run and press **Space** to jump.
- Use **↑** and **↓** to resize a portal, **E** to peel one off a surface, **X** to close one or **C** to close all.
- On touchscreens, drag to look, use the stick to move and tap **Portal** followed by the surface you want.

This open-source version synthesizes the portal sounds, footsteps and splashes. The website’s music and recordings are omitted.

Run it locally with `npm run dev` from the repo root, then open <http://localhost:3000/29-portal/>.

## Technical overview

### Jelly

- Six metaballs on loose springs merge into its outline, so moving a portal pulls lobes out of it that slosh back.
- Over that, a rim of 128 masses tied by tension carries a knock round as a wave; it never quite stops moving.
- The preview and the throw use the same clear patch of wall. The centre slides away from corners, and the moving rim stays inside the space reserved for it.

### Through

- Each linked portal in view shows its twin's side, drawn from a camera carried through, near plane bent onto the far face.
- Every visible linked portal has a live view. The closest views get more pixels, and the largest can show a second level of portals.
- Going through turns your speed with the pair, so you can drop into a floor portal and fly out of a wall.
- The camera carries its tilt through the opening, then eases back upright while you keep steering.

### Edges

- Eight edges in one shader, picked by a uniform so switching compiles nothing: ember, plasma, pixels, mercury, singularity, aurora, dial and sonar.
- Fine filaments follow the moving outline. Their width tracks the screen pixel size, and the view bends at the inner lip.

### Rooms

- Four rooms of scanned stone, brick and wood, each merged into a handful of draws, with plants, pipes and grime built at load.
- One mirrored camera serves all floor puddles. The raised pool has its own reflection plane. Both show the room and linked views from the reflected eye.
- Reflections and linked cameras share simpler leaves, pipes and stone edges. Moving the camera refreshes the views immediately.
- Footfalls, camera sway and the rise between steps follow one stride cycle. The puddle map adds a splash under wet shoes.
- Ivy, ferns and grass switch between three levels of detail. Close leaves fold along their ribs and fern stems curve out from the crown.

Everyone whose work Codevember builds on is listed in [CREDITS.md](../CREDITS.md).
