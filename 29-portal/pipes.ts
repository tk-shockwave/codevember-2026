import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import * as THREE from "three/webgpu";
import { mulberry32 } from "../shared/engine/random";
import type { RoomName } from "./world";

// Pipework run over the rooms' walls and ceilings since they were built: big iron mains, painted service pipes, copper
// lines in bundles, zinc downpipes in the court. Each run is a path of straight lengths with swept elbows at its
// corners, flanged joints every few metres and either side of each elbow, brackets back to the wall it is fixed to, and
// here and there a valve wheel. Every part carries `aPaint` (0 rusty iron, 1 copper, 2 green paint, 3 zinc grey, 4 oxide
// red paint, 5 white paint), so a room's pipes are one merged mesh in one material. Dressing only: none of it is a box.
// Where water has wept from a joint for years, a stain runs down the wall behind and spreads on the floor below: those
// points come back as `drips` for the room's materials.

type P3 = [number, number, number];
type Run = { pts: P3[]; r: number; paint: number; wall: P3; standoff: number; valves?: number[]; joints?: number };

// A supply main, its return and smaller service lines. Stagger the elbows
// so each line has room for its collars as it turns down the wall.
function bank(axis: 0 | 2, face: number, depth: number, from: number, to: number, height: number, paints: number[]): Run[] {
  const wall: P3 = axis === 0 ? [Math.sign(face), 0, 0] : [0, 0, Math.sign(face)];
  const plane = face - Math.sign(face) * depth;
  const at = (u: number, y: number): P3 => axis === 0 ? [plane, y, u] : [u, y, plane];
  return paints.map((paint, i) => {
    const gap = [0, 0.32, 0.53, 0.69][i];
    const u = to + Math.sign(to - from) * gap;
    return {
      pts: [at(from, height + gap), at(u, height + gap), at(u, -0.04)],
      r: [0.106, 0.069, 0.041, 0.032][i], paint, wall, standoff: depth,
      valves: i === 0 ? [1] : undefined
    };
  });
}

// Straight, ceiling-hung lines between opposing walls.
function overhead(x: number, z: number, roof: number, drop: number, paints: number[]): Run[] {
  return paints.map((paint, i) => {
    const y = roof - drop + i * 0.042;
    const at = z + [0, 0.32, 0.52, 0.67][i];
    return { pts: [[-x, y, at], [x, y, at]], r: [0.112, 0.061, 0.038, 0.031][i], paint, wall: [0, 1, 0], standoff: roof - y };
  });
}

const RUNS: Record<RoomName, Run[]> = {
  hall: [
    // Two returns cross the face of the mezzanine and drop beside the supporting piers.
    ...[1, -1].map((side, i): Run => ({
      pts: [[side * 4, -0.05, -4.13 + i * 0.26], [side * 4, 3.89 + i * 0.33, -4.13 + i * 0.26], [-side * 9.1, 3.89 + i * 0.33, -4.13 + i * 0.26]],
      r: i ? 0.068 : 0.108, paint: i ? 2 : 0, wall: [0, 0, -1], standoff: 0.27 + i * 0.26, valves: [0]
    })),
    ...[0, 1].map((i): Run => ({
      pts: [[-9.05, 3.68 + i * 0.13, -3.62], [9.05, 3.68 + i * 0.13, -3.62]],
      r: 0.034, paint: 1, wall: [0, 0, -1], standoff: 0.78, joints: 6
    })),
    // A rusty main high along the south wall, in front of the pilasters, down the corner into the floor.
    {
      pts: [
        [-9.1, 6.6, 7.42],
        [8.35, 6.6, 7.42],
        [8.35, -0.05, 7.42]
      ],
      r: 0.16,
      paint: 0,
      wall: [0, 0, 1],
      standoff: 0.58,
      valves: [1]
    },
    // A green service pipe down from the ceiling, along the west wall under the mezzanine, into the north wall.
    {
      pts: [
        [-8.5, 8.05, 6.8],
        [-8.5, 3.0, 6.8],
        [-8.5, 3.0, -8.05]
      ],
      r: 0.07,
      paint: 2,
      wall: [-1, 0, 0],
      standoff: 0.5,
      valves: [1]
    },
    // Copper lines in a bundle across the ceiling, on hangers.
    ...[-3.0, -3.11, -3.22].map((z, i) => ({
      pts: [
        [-9.05, 7.12 - i * 0.02, z],
        [9.05, 7.12 - i * 0.02, z]
      ] as P3[],
      r: 0.024,
      paint: 1,
      wall: [0, 1, 0] as P3,
      standoff: 0.88,
      joints: 4
    })),
    // A riser up the north-east corner, through the mezzanine.
    {
      pts: [
        [8.6, -0.05, -7.55],
        [8.6, 8.05, -7.55]
      ],
      r: 0.12,
      paint: 4,
      wall: [0, 0, -1],
      standoff: 0.45
    },
    // A small pipe along the east wall's foot, between the slits.
    {
      pts: [
        [8.85, 0.6, 7.9],
        [8.85, 0.6, -7.9]
      ],
      r: 0.035,
      paint: 0,
      wall: [1, 0, 0],
      standoff: 0.15,
      joints: 5
    },
    ...bank(2, -8, 0.31, -9.06, -5.9, 2.85, [0, 2, 1]),
    ...bank(2, -8, 0.32, 9.06, 5.75, 2.58, [3, 0, 1]),
    ...bank(0, -9, 0.68, 8.06, 3.84, 5.53, [0, 4, 1]),
    ...bank(2, 8, 0.56, 9.05, 5.95, 4.64, [2, 0, 3]),
    ...overhead(9.05, 1.42, 8, 1.08, [0, 2, 1, 1]),
    ...overhead(9.05, -3.87, 8, 1.65, [0, 4, 3]),
  ],
  gallery: [
    // A pair of painted heating risers flanking the partition, just below the beams.
    ...[-3.75, 4.4].map((x, i): Run => ({
      pts: [[x, -0.05, 7.77], [x, 6.25, 7.77], [i ? 10.1 : -10.1, 6.25, 7.77]],
      r: 0.064, paint: 5, wall: [0, 0, 1], standoff: 0.23, valves: [0]
    })),
    { pts: [[-2.2, -0.04, -1.15], [-2.2, 3.14, -1.15], [-2.2, 3.14, -1.4]],
      r: 0.048, paint: 1, wall: [0, 0, -1], standoff: 0.15, valves: [0] },
    // White-painted pipes along the ceiling, between the beams.
    {
      pts: [
        [-10.05, 6.55, -6.9],
        [10.05, 6.55, -6.9]
      ],
      r: 0.05,
      paint: 5,
      wall: [0, 1, 0],
      standoff: 0.45
    },
    {
      pts: [
        [-10.05, 6.62, -7.12],
        [10.05, 6.62, -7.12]
      ],
      r: 0.03,
      paint: 5,
      wall: [0, 1, 0],
      standoff: 0.38
    },
    ...bank(0, -10, 0.28, 8.05, 4.95, 5.24, [5, 3, 1]),
    ...bank(2, -8, 0.24, 10.05, 4.96, 5.61, [5, 1, 1]),
    ...overhead(10.05, -2.54, 7, 0.87, [3, 5, 1]),
    ...overhead(10.05, 5.48, 7, 0.84, [5, 1]),
  ],
  night: [
    // Suspended steam lines between the columns, with feed pipes at the end wall.
    ...[-1, 1].map((side, i): Run => ({
      pts: [[-11.05, 6.3, side * 3.05], [11.05, 6.3, side * 3.05]],
      r: 0.115, paint: i ? 4 : 0, wall: [0, 1, 0], standoff: 3.7
    })),
    { pts: [[-4, -0.05, -6.38], [-4, 5.55, -6.38], [11.05, 5.55, -6.38]],
      r: 0.09, paint: 2, wall: [0, 0, -1], standoff: 0.62, valves: [0] },
    // A big main along the north wall, down the north-east corner into the floor.
    {
      pts: [
        [-11.05, 6.2, -6.62],
        [10.6, 6.2, -6.62],
        [10.6, -0.05, -6.62]
      ],
      r: 0.14,
      paint: 0,
      wall: [0, 0, -1],
      standoff: 0.38,
      valves: [1]
    },
    // Copper pair low along the south wall, up into the stone band.
    ...[6.88, 6.8].map((z, i) => ({
      pts: [
        [-11.05, 2.0 + i * 0.09, z],
        [4.0 - i * 0.09, 2.0 + i * 0.09, z],
        [4.0 - i * 0.09, 7.12, z]
      ] as P3[],
      r: 0.028,
      paint: 1,
      wall: [0, 0, 1] as P3,
      standoff: 0.12 + i * 0.08,
      joints: 5
    })),
    // An oxide-red pipe down the west wall from the roof, with a valve.
    {
      pts: [
        [-10.82, 10.05, -2.4],
        [-10.82, 1.0, -2.4],
        [-10.82, 1.0, 2.0],
        [-10.82, -0.05, 2.0]
      ],
      r: 0.06,
      paint: 4,
      wall: [-1, 0, 0],
      standoff: 0.18,
      valves: [0]
    },
    // Over the slot: a pipe across between two beams.
    {
      pts: [
        [-11.05, 9.3, 1.35],
        [11.05, 9.3, 1.35]
      ],
      r: 0.09,
      paint: 0,
      wall: [0, 1, 0],
      standoff: 0.7
    },
    ...bank(2, -7, 0.26, -11.05, -7.85, 4.32, [0, 1, 2]),
    ...bank(0, 11, 0.33, 7.06, 3.65, 5.22, [0, 4, 1, 1]),
    ...bank(2, 7, 0.45, -11.05, -7.64, 5.44, [2, 0, 1]),
    ...overhead(11.05, -2.56, 10, 0.91, [0, 1, 3]),
    ...overhead(11.05, 4.95, 10, 1.02, [0, 2, 1]),
  ],
  court: [
    ...[-9.8, 8.35].map((x): Run => ({
      pts: [[x, 3.78, -5.42], [x, 0.28, -5.42], [x, 0.28, -5.02]],
      r: 0.073, paint: 3, wall: [0, 0, -1], standoff: 0.18
    })),
    { pts: [[-12.1, 3.15, -5.21], [-3.1, 3.15, -5.21], [-3.1, -0.05, -5.21]],
      r: 0.061, paint: 2, wall: [0, 0, -1], standoff: 0.39, valves: [1] },
    // Zinc downpipes from the cornice, a shoe at the foot.
    ...[-7.5, 1.2].map((x) => ({
      pts: [
        [x, 7.6, 8.88],
        [x, 0.22, 8.88],
        [x, 0.22, 8.55]
      ] as P3[],
      r: 0.05,
      paint: 3,
      wall: [0, 0, 1] as P3,
      standoff: 0.12,
      joints: 3
    })),
    {
      pts: [
        [11.88, 7.6, -1.8],
        [11.88, 0.22, -1.8],
        [11.55, 0.22, -1.8]
      ],
      r: 0.05,
      paint: 3,
      wall: [1, 0, 0],
      standoff: 0.12,
      joints: 3
    },
    // A rusty water pipe along the terrace's face, up to a tap.
    {
      pts: [
        [-4, -0.05, -5.48],
        [-4, 0.5, -5.48],
        [3, 0.5, -5.48],
        [3, 1.05, -5.48],
        [3, 1.05, -5.66]
      ],
      r: 0.035,
      paint: 0,
      wall: [0, 0, -1],
      standoff: 0.12,
      valves: [2]
    },
    ...bank(0, 12, 0.32, 9.05, 2.84, 4.34, [3, 2, 1]),
    ...bank(2, 9, 0.36, -12.06, -5.24, 5.7, [0, 2, 3]),
    ...bank(0, -12, 0.34, 9.05, 4.75, 4.91, [3, 1]),
    ...bank(2, -5.6, 0.24, 12.05, 5.41, 2.16, [2, 1, 1]),
  ]
};

const v = (p: P3) => new THREE.Vector3(...p);

// A tube along points (each with its own frame carried along, so it never twists), uv along it.
function tube(points: THREE.Vector3[], r: number, sides: number) {
  const position: number[] = [];
  const normal: number[] = [];
  const uvs: number[] = [];
  const index: number[] = [];
  const t = new THREE.Vector3();
  const a = new THREE.Vector3(0.31, 0.83, 0.47);
  const b = new THREE.Vector3();
  let along = 0;
  for (let i = 0; i < points.length; i++) {
    if (i > 0) along += points[i].distanceTo(points[i - 1]);
    t.copy(points[Math.min(points.length - 1, i + 1)])
      .sub(points[Math.max(0, i - 1)])
      .normalize();
    a.addScaledVector(t, -a.dot(t));
    if (a.lengthSq() < 1e-6) a.set(t.y, t.z, t.x).cross(t);
    a.normalize();
    b.crossVectors(t, a);
    for (let k = 0; k <= sides; k++) {
      const th = (k / sides) * Math.PI * 2;
      const nx = a.x * Math.cos(th) + b.x * Math.sin(th);
      const ny = a.y * Math.cos(th) + b.y * Math.sin(th);
      const nz = a.z * Math.cos(th) + b.z * Math.sin(th);
      position.push(points[i].x + nx * r, points[i].y + ny * r, points[i].z + nz * r);
      normal.push(nx, ny, nz);
      uvs.push(k / sides, along);
    }
  }
  const ring = sides + 1;
  for (let i = 0; i < points.length - 1; i++)
    for (let k = 0; k < sides; k++) {
      const p = i * ring + k;
      index.push(p, p + 1, p + ring + 1, p, p + ring + 1, p + ring);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(index);
  return g;
}

// A solid placed at `at`, its y along `dir`.
const along = (g: THREE.BufferGeometry, at: THREE.Vector3, dir: THREE.Vector3) => {
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize()));
  g.translate(at.x, at.y, at.z);
  return g;
};

export function buildPipes(room: RoomName, tier: "low" | "medium" | "high" | string) {
  const parts: THREE.BufferGeometry[] = [];
  const tubes: THREE.BufferGeometry[] = [];
  const drips: { wall: THREE.Vector3; floor: THREE.Vector3 }[] = [];
  // Separate from joint placement so a different detail tier or bolt count
  // cannot move the weathering. All parts of one run share its finish.
  const finish = mulberry32(room.charCodeAt(0) * 103 + room.length);
  let offset = 0;
  let age = 0;
  const paint = (g: THREE.BufferGeometry, p: number, batch = parts) => {
    for (const name of Object.keys(g.attributes)) if (!["position", "normal", "uv"].includes(name)) g.deleteAttribute(name);
    const data = new Float32Array(g.getAttribute("position").count * 3);
    for (let i = 0; i < data.length; i += 3) {
      data[i] = p;
      data[i + 1] = offset;
      data[i + 2] = age;
    }
    g.setAttribute("aPaint", new THREE.BufferAttribute(data, 3));
    batch.push(g);
  };
  let seed = room.length * 17 + 3;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  for (const run of RUNS[room]) {
    offset = finish();
    age = finish();
    const sides = run.r > 0.1 ? (tier === "low" ? 10 : 16) : run.r > 0.04 ? 10 : 7;
    const wall = v(run.wall);
    const pts = run.pts.map(v);
    // The path with each corner swept round an elbow.
    const bend = Math.max(run.r * 2.2, 0.08);
    const path: THREE.Vector3[] = [pts[0]];
    const ends: [THREE.Vector3, THREE.Vector3][] = [];
    for (let i = 1; i < pts.length - 1; i++) {
      const into = pts[i]
        .clone()
        .sub(pts[i - 1])
        .normalize();
      const out = pts[i + 1].clone().sub(pts[i]).normalize();
      const c0 = pts[i].clone().addScaledVector(into, -bend);
      const c1 = pts[i].clone().addScaledVector(out, bend);
      ends.push([c0, into], [c1, out]);
      for (let k = 0; k <= 8; k++) {
        const s = k / 8;
        path.push(
          c0
            .clone()
            .multiplyScalar((1 - s) * (1 - s))
            .addScaledVector(pts[i], 2 * s * (1 - s))
            .addScaledVector(c1, s * s)
        );
      }
    }
    path.push(pts[pts.length - 1]);
    // Straight lengths need only their two ends; keep every point the elbows add.
    paint(tube(path, run.r, sides), run.paint);
    // Keep the bends and colour in reflections, omit individual bolts and brackets.
    paint(tube(path, run.r, 6), run.paint, tubes);
    const flange = (at: THREE.Vector3, dir: THREE.Vector3, wide = 1.4) => {
      const g = new THREE.CylinderGeometry(run.r * wide, run.r * wide, 0.03 + run.r * 0.22, sides, 1);
      g.deleteAttribute("uv");
      g.setAttribute("uv", new THREE.Float32BufferAttribute(new Array(g.getAttribute("position").count * 2).fill(0), 2));
      paint(along(g, at, dir), run.paint);
      // Through bolts proud of both flange faces on the heavy mains.
      if (tier !== "low" && wide === 1.4 && run.r >= 0.09) {
        const axis = dir.clone().normalize();
        const u = new THREE.Vector3().crossVectors(axis, wall).normalize();
        const w = new THREE.Vector3().crossVectors(axis, u);
        for (let j = 0; j < 6; j++) {
          const a = j * Math.PI / 3;
          const centre = at.clone().addScaledVector(u, Math.cos(a) * run.r * 1.2).addScaledVector(w, Math.sin(a) * run.r * 1.2);
          const h = run.r * 0.105;
          paint(along(new THREE.CylinderGeometry(h, h, 0.05 + run.r * 0.22, 6), centre, axis), 0);
        }
      }
    };
    // Flanged joints: either side of each elbow, and along each straight length every few metres.
    for (let i = 0; i < pts.length - 1; i++) {
      const dir = pts[i + 1].clone().sub(pts[i]);
      const length = dir.length();
      dir.normalize();
      const n = run.joints ?? Math.max(1, Math.round(length / 2.8));
      for (let k = 1; k < n; k++) {
        const at = pts[i].clone().addScaledVector(dir, (length * k) / n);
        flange(at, dir);
        if (Math.abs(dir.y) < 0.5 && drips.length < 14 && rand() < 0.55) drips.push({ wall: at.clone().addScaledVector(wall, run.standoff), floor: at.clone().setY(0) });
      }
      // Brackets back to the wall every 1.8 m along lengths that run across it.
      if (Math.abs(dir.dot(wall)) < 0.2) {
        const m = Math.max(1, Math.round(length / 1.8));
        for (let k = 0; k < m; k++) {
          const at = pts[i].clone().addScaledVector(dir, (length * (k + 0.5)) / m);
          const depth = run.standoff + 0.03;
          const g = new THREE.BoxGeometry(0.035, depth, run.r * 1.2 + 0.03);
          g.translate(0, depth / 2, 0);
          // Its y out along the wall vector, its x along the pipe.
          const basis = new THREE.Matrix4().makeBasis(dir, wall, new THREE.Vector3().crossVectors(dir, wall).normalize());
          g.applyMatrix4(basis);
          g.translate(at.x, at.y, at.z);
          paint(g, run.paint === 1 ? 0 : run.paint);
          // A strap round the pipe at the bracket.
          flange(at, dir, 1.12);
        }
      }
    }
    for (const [at, dir] of ends) flange(at, dir);
    // Where it goes into a wall, floor or ceiling: a collar.
    flange(pts[0].clone().lerp(pts[1], Math.min(1, 0.06 / pts[0].distanceTo(pts[1]))), pts[1].clone().sub(pts[0]), 1.6);
    const last = pts.length - 1;
    flange(pts[last].clone().lerp(pts[last - 1], Math.min(1, 0.06 / pts[last].distanceTo(pts[last - 1]))), pts[last].clone().sub(pts[last - 1]), 1.6);
    // Valve wheels: a gate on the pipe, a spindle out from the wall, and a wheel with four spokes.
    for (const i of run.valves ?? []) {
      const dir = pts[i + 1].clone().sub(pts[i]).normalize();
      const at = pts[i].clone().lerp(pts[i + 1], 0.5);
      if (pts[i].distanceTo(pts[i + 1]) > 3) at.copy(pts[i]).addScaledVector(dir, 1.2);
      const out = wall.clone().negate();
      const body = new THREE.CylinderGeometry(run.r * 1.35, run.r * 1.35, run.r * 2.6 + 0.04, sides, 1);
      body.setAttribute("uv", new THREE.Float32BufferAttribute(new Array(body.getAttribute("position").count * 2).fill(0), 2));
      paint(along(body, at, dir), 4);
      const stemLength = run.r * 1.6 + 0.12;
      const stem = new THREE.CylinderGeometry(0.012, 0.012, stemLength, 6, 1);
      stem.translate(0, stemLength / 2, 0);
      paint(along(stem, at, out), 0);
      const hub = at.clone().addScaledVector(out, stemLength);
      const wheel = new THREE.TorusGeometry(run.r * 1.2 + 0.07, 0.011, 6, 20);
      wheel.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), out));
      wheel.translate(hub.x, hub.y, hub.z);
      paint(wheel, 4);
      for (let k = 0; k < 2; k++) {
        const spoke = new THREE.CylinderGeometry(0.008, 0.008, (run.r * 1.2 + 0.07) * 2, 5, 1);
        const across = new THREE.Vector3().crossVectors(out, k ? dir : new THREE.Vector3().crossVectors(out, dir)).normalize();
        paint(along(spoke, hub, across), 4);
      }
      if (drips.length < 14) drips.push({ wall: at.clone().addScaledVector(wall, run.standoff), floor: at.clone().setY(0) });
    }
  }
  const merged = parts.length ? mergeGeometries(parts) : null;
  parts.forEach((g) => g.dispose());
  const simple = tubes.length ? mergeGeometries(tubes) : null;
  tubes.forEach((g) => g.dispose());
  return { geometry: merged, simple, drips };
}
