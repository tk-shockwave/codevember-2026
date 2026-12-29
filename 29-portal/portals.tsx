"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three/webgpu";
import { cameraFar, cameraNear, perspectiveDepthToViewZ, screenUV } from "three/tsl";
import { useDispose } from "../shared/engine/dispose";
import { overlayLink, VEIL_LAYER } from "../shared/engine/Post";
import { scenePhase } from "../shared/engine/quality";
import type { QualityTier } from "../shared/engine/types";
import {
  braid,
  BRAID,
  clock,
  edgeColours,
  edgeIndex,
  GHOST_REACH,
  ghostMaterial,
  ghostUniforms,
  makeRimTexture,
  portalMaterial,
  portalUniforms,
  writeBlobs,
  writeRim,
  type PortalUniforms
} from "./look";
import { setMirror, wakes, WATER_LAYER, type Reflections } from "./water";
import { VIEW_LAYER } from "./plants";
import type { Room } from "./world";
import { CARRY_SCALE, extent, HALF, isOpen, makePortal, MAX_PORTALS, partnerOf, REACH, stepPortal, through, type Portal } from "./portal";

// Every portal, their looks, and the views through them: each frame, through each of the few that matter most (open,
// linked, in view, largest on screen), what its partner faces.

export const portals: Portal[] = Array.from({ length: MAX_PORTALS }, (_, i) => makePortal(i));
export const partner = (p: Portal) => portals[partnerOf(p.index)];
export const isLinked = (p: Portal) => isOpen(p) && isOpen(partner(p));

// The main camera sees the portals in the engine's veil pass (VEIL_LAYER), laid over the finished frame, premultiplied,
// after occlusion and bounce light: drawn in the scene pass, even their faint glow wrote over the normals those read, and
// left a dark patch round each portal. Secondary cameras use the stubs, which
// never read a texture being drawn. Stop at the recursion limit by omitting
// linked surfaces, never by painting the unlinked effect over them.
export const STUB_LAYER = 13;
// VIEWS determines resolution only. Every visible opening gets a camera.
const tiny = new THREE.Vector2(4, 4);
const BUDGET = {
  high: { VIEWS: 4, PRIMARY: 1, VIEW_RES: 0.52, DEEP: 2, LIGHTS: 4 },
  medium: { VIEWS: 3, PRIMARY: 0.82, VIEW_RES: 0.48, DEEP: 2, LIGHTS: 4 },
  low: { VIEWS: 2, PRIMARY: 0.62, VIEW_RES: 0.42, DEEP: 1, LIGHTS: 2 }
};
// The views are drawn without the frame's bounce light and occlusion, so the room's sky fill is raised while they are,
// to stand in for the light that bounce would have added.
const VIEW_FILL = 1.8;

function makeTarget() {
  // `samples: 1` is single-sampled like 0, but keys the views' own render context: three shares one (and its render
  // objects) between targets alike in count, format, type, samples, depth and stencil.
  const target = new THREE.RenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: true, samples: 1 });
  // Kept, so a portal can tell how far off what it shows is, and lay the room's air over it.
  target.depthTexture = new THREE.DepthTexture(4, 4);
  return target;
}

export function makeReflections(): Reflections {
  return { floor: makeTarget(), basin: makeTarget() };
}

// Reflect both the world and the camera's local vertical axis. Two flips
// preserve winding, and the floor shader undoes the vertical flip in UVs.
const flipY = new THREE.Matrix4().makeScale(1, -1, 1);
const up = new THREE.Vector3(0, 1, 0);

// What a portal needs of the camera its view was drawn from, to turn depth back into distance.
function setDepthRow(u: PortalUniforms, camera: THREE.PerspectiveCamera) {
  const e = camera.projectionMatrix.elements;
  u.depthRow.value.set(e[2], e[6], e[10], e[14]);
  u.focal.value.set(e[0], e[5]);
}

export const aim = {
  carry: { pos: new THREE.Vector3(), quat: new THREE.Quaternion() },
  ghost: null as null | { pos: THREE.Vector3; quat: THREE.Quaternion; portal: number; size: number }
};

const keptClear = new THREE.Color();
function renderAlone(renderer: THREE.WebGPURenderer, target: THREE.RenderTarget, scene: THREE.Scene, camera: THREE.Camera) {
  const before = renderer.getRenderTarget();
  const face = renderer.getActiveCubeFace();
  const level = renderer.getActiveMipmapLevel();
  const mrt = renderer.getMRT();
  renderer.getClearColor(keptClear);
  const alpha = renderer.getClearAlpha();
  const autoClear = renderer.autoClear;
  try {
    renderer.setMRT(null);
    renderer.setRenderTarget(target);
    renderer.setClearColor(0x000000, 1);
    // Clear on attachment load, without submitting a separate clear pass.
    renderer.autoClear = true;
    renderer.render(scene, camera);
  } finally {
    renderer.setRenderTarget(before, face, level);
    renderer.setMRT(mrt);
    renderer.setClearColor(keptClear, alpha);
    renderer.autoClear = autoClear;
  }
}

function clearTarget(renderer: THREE.WebGPURenderer, target: THREE.RenderTarget, size: THREE.Vector2) {
  if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
  const before = renderer.getRenderTarget();
  const mrt = renderer.getMRT();
  try {
    renderer.setMRT(null);
    renderer.setRenderTarget(target);
    renderer.clear();
  } finally {
    renderer.setRenderTarget(before);
    renderer.setMRT(mrt);
  }
}

// Bends a camera's near plane onto a portal's face (Lengyel's oblique frustum, for a 0 to 1 depth range), so nothing
// between the camera and the far portal (the wall it sits in) gets in the way.
const planeNormal = new THREE.Vector3();
const planePoint = new THREE.Vector3();
const corner = new THREE.Vector4();
const plane = new THREE.Vector4();
const inverse = new THREE.Matrix4();
function oblique(camera: THREE.PerspectiveCamera, normal: THREE.Vector3, point: THREE.Vector3) {
  planeNormal.copy(normal).transformDirection(camera.matrixWorldInverse);
  planePoint.copy(point).applyMatrix4(camera.matrixWorldInverse);
  plane.set(planeNormal.x, planeNormal.y, planeNormal.z, -planeNormal.dot(planePoint));
  if (plane.w > -1e-4) return false;
  const e = camera.projectionMatrix.elements;
  inverse.copy(camera.projectionMatrix).invert();
  corner.set(Math.sign(plane.x), Math.sign(plane.y), 1, 1).applyMatrix4(inverse);
  const a = (e[3] * corner.x + e[7] * corner.y + e[11] * corner.z + e[15] * corner.w) / plane.dot(corner);
  e[2] = plane.x * a;
  e[6] = plane.y * a;
  e[10] = plane.z * a;
  e[14] = plane.w * a;
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  return true;
}

// The part of the screen (0 to 1, top down, as screenUV) a portal's quad covers seen through `viewProjection`, padded for
// the edges that read the view off to one side (Mercury's lip, the heat shimmer): its view is drawn only there. False when
// the quad reaches behind the eye, where the whole frame is drawn.
const cornerAt = new THREE.Vector4();

function screenRect(p: Portal, viewProjection: THREE.Matrix4, out: THREE.Vector4, edge: number) {
  // Only the aperture samples the camera. Mercury also samples along its chrome lip.
  const reach = p.state !== "locked" || edge === 4 ? REACH : 1.65;
  const pad = edge === 4 ? 0.105 : 0.028;
  const hx = HALF.x * reach * extent(p);
  const hy = HALF.y * reach * extent(p);
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let k = 0; k < 4; k++) {
    planePoint
      .set(k & 1 ? hx : -hx, k & 2 ? hy : -hy, 0)
      .applyQuaternion(p.quat)
      .add(p.pos);
    cornerAt.set(planePoint.x, planePoint.y, planePoint.z, 1).applyMatrix4(viewProjection);
    if (cornerAt.w < 0.05) return false;
    const u = (cornerAt.x / cornerAt.w) * 0.5 + 0.5;
    const v = 0.5 - (cornerAt.y / cornerAt.w) * 0.5;
    x0 = Math.min(x0, u);
    x1 = Math.max(x1, u);
    y0 = Math.min(y0, v);
    y1 = Math.max(y1, v);
  }
  x0 = Math.max(0, x0 - pad);
  y0 = Math.max(0, y0 - pad);
  x1 = Math.min(1, x1 + pad);
  y1 = Math.min(1, y1 + pad);
  if (x1 <= x0 || y1 <= y0) return false;
  out.set(x0, y0, x1 - x0, y1 - y0);
  return true;
}

export function Portals({ edge, tier, reflections, room }: { edge: number; tier: QualityTier; reflections: Reflections; room: Room }) {
  const { gl, scene, camera } = useThree();
  const { VIEWS, PRIMARY, VIEW_RES, DEEP, LIGHTS } = BUDGET[tier];
  const parts = useMemo(() => {
    const rimTex = makeRimTexture();
    const targets = Array.from({ length: MAX_PORTALS }, makeTarget);
    const deep = Array.from({ length: MAX_PORTALS }, makeTarget);
    // What a stub reads while it shows only its swirl: never a target being drawn into.
    const blank = makeTarget();
    const quad = new THREE.PlaneGeometry(1, 1);
    const each = portals.map((_, i) => {
      const u = portalUniforms();
      const su = portalUniforms();
      const main = portalMaterial(i, u, rimTex, targets[0]);
      const stub = portalMaterial(i, su, rimTex, blank);
      const mainMesh = new THREE.Mesh(quad, main.material);
      const stubMesh = new THREE.Mesh(quad, stub.material);
      mainMesh.layers.set(VEIL_LAYER);
      stubMesh.layers.set(STUB_LAYER);
      for (const m of [mainMesh, stubMesh]) {
        m.frustumCulled = false;
        m.renderOrder = 10;
      }
      return { u, su, main, stub, mainMesh, stubMesh };
    });
    const lights = Array.from({ length: LIGHTS }, () => new THREE.PointLight(0xffffff, 0, 7, 2));
    const ghostU = ghostUniforms();
    const ghost = new THREE.Mesh(quad, ghostMaterial(ghostU, rimTex));
    ghost.layers.set(VEIL_LAYER);
    ghost.renderOrder = 9;
    const virtual = new THREE.PerspectiveCamera();
    virtual.matrixAutoUpdate = false;
    virtual.matrixWorldAutoUpdate = false;
    virtual.layers.set(0);
    virtual.layers.enable(WATER_LAYER);
    virtual.layers.enable(VIEW_LAYER);
    virtual.layers.enable(STUB_LAYER);
    virtual.userData.portalView = true;
    const virtual2 = virtual.clone();
    virtual2.matrixAutoUpdate = false;
    virtual2.matrixWorldAutoUpdate = false;
    virtual2.layers.disable(STUB_LAYER);
    const mirror = virtual.clone();
    mirror.layers.disable(WATER_LAYER);
    return { mirror, rimTex, targets, deep, blank, quad, each, lights, ghost, ghostU, virtual, virtual2, fills: [] as THREE.HemisphereLight[], warmed: 0 };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- built once, at the tier the visit started on.
  }, []);
  useDispose(
    reflections.floor,
    reflections.basin,
    parts.rimTex,
    parts.quad,
    ...parts.targets,
    ...parts.deep,
    parts.blank,
    ...parts.each.flatMap((e) => [e.mainMesh.material as THREE.Material, e.stubMesh.material as THREE.Material]),
    parts.ghost.material as THREE.Material
  );

  // Hidden behind whatever stands in front, by the scene's depth, once the veil pass has it.
  useEffect(
    () =>
      overlayLink.listen((depth) => {
        const sceneZ = perspectiveDepthToViewZ(depth.sample(screenUV).r, cameraNear, cameraFar);
        for (const e of parts.each) e.main.occlude(sceneZ);
      }),
    [parts]
  );

  useEffect(() => {
    edgeIndex.value = edge;
    braid.value = BRAID[edge] ?? 1;
    parts.each.forEach((e, i) => {
      const [deep, hot] = edgeColours(edge, i);
      e.u.deep.value.copy(deep);
      e.u.hot.value.copy(hot);
      e.su.deep.value.copy(deep);
      e.su.hot.value.copy(hot);
    });
  }, [edge, parts]);

  const tmp = useMemo(
    () => ({
      size: new THREE.Vector2(),
      primarySize: new THREE.Vector2(),
      viewSize: new THREE.Vector2(),
      smallSize: new THREE.Vector2(),
      mirrorSize: new THREE.Vector2(),
      surface: new THREE.Box3(),
      lastView: new THREE.Matrix4(),
      lastProjection: new THREE.Matrix4(),
      lastSize: new THREE.Vector2(),
      lastRoom: null as Room | null,
      lastEdge: -1,
      lastTier: "",
      lastLinks: -1,
      refreshed: -Infinity,
      frustum: new THREE.Frustum(),
      sphere: new THREE.Sphere(),
      project: new THREE.Matrix4(),
      frustum2: new THREE.Frustum(),
      eye2: new THREE.Vector3(),
      at: new THREE.Vector3(),
      deeper: [] as Portal[],
      eye: new THREE.Vector3(),
      screen: new THREE.Vector3(),
      order: [] as { p: Portal; weight: number; seen: boolean }[],
      rect: new THREE.Vector4(),
      viewProjection: new THREE.Matrix4()
    }),
    []
  );

  useFrame((state, raw) => {
    const dt = Math.min(raw, 1 / 20);
    const t = state.clock.elapsedTime;
    clock.value = t;
    for (const p of portals) {
      if (!isOpen(p)) continue;
      stepPortal(p, dt, t, aim.carry);
      writeRim(parts.rimTex, p.index, p.rim);
      writeBlobs(parts.each[p.index].u, p);
      writeBlobs(parts.each[p.index].su, p);
    }
    // Behind the loader, everything a portal can draw is drawn once, so nothing compiles the first time one opens or
    // links: every portal (main and stub) shown, and a view rendered into each target through the stubs. The engine
    // unhides hidden things for its warm frames, but this frame runs after it and would hide them again.
    // After the pipelines are built, Auto should measure a real frame, not
    // all four rooms and every portal at once.
    const warming = scenePhase.current === "warm" && parts.warmed < 3;
    camera.getWorldPosition(tmp.eye);
    gl.getDrawingBufferSize(tmp.size);
    // Spend the pixels on the highest-ranked view. Fixed slots prevent reallocations
    // when two portals trade places. Bound memory on wide and Retina displays.
    const scale = Math.min(1, Math.sqrt(4_000_000 / Math.max(1, tmp.size.x * tmp.size.y)));
    const sizeFor = (target: THREE.RenderTarget) => {
      if (target === parts.blank) return tiny;
      if (target === reflections.floor || target === reflections.basin) return tmp.mirrorSize;
      if (target === parts.targets[0]) return tmp.primarySize;
      return parts.targets.indexOf(target) >= VIEWS || parts.deep.indexOf(target) >= DEEP ? tmp.smallSize : tmp.viewSize;
    };
    tmp.smallSize.copy(tmp.size).multiplyScalar(scale * VIEW_RES * 0.45).round().max(tiny);
    tmp.mirrorSize.copy(tmp.size).multiplyScalar(scale * (tier === "high" ? 0.65 : tier === "medium" ? 0.5 : 0.36)).round().max(tiny);
    tmp.primarySize.copy(tmp.size).multiplyScalar(scale * PRIMARY).round().max(tiny);
    tmp.viewSize.copy(tmp.size).multiplyScalar(scale * VIEW_RES).round().max(tiny);
    tmp.project.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    tmp.frustum.setFromProjectionMatrix(tmp.project, camera.coordinateSystem);

    tmp.order.length = 0;
    portals.forEach((p, i) => {
      const e = parts.each[i];
      const open = (isOpen(p) && p.scale > 0.002) || warming;
      const s = extent(p);
      for (const m of [e.mainMesh, e.stubMesh]) {
        m.visible = open;
        m.position.copy(p.pos);
        m.quaternion.copy(p.quat);
        m.scale.set(HALF.x * 2 * REACH * s, HALF.y * 2 * REACH * s, 1);
      }
      e.u.scale.value = e.su.scale.value = s;
      e.u.fitted.value = e.su.fitted.value = p.state === "locked" ? 1 : 0;
      e.u.energy.value = e.su.energy.value = p.energy;
      e.u.linked.value = 0;
      e.su.linked.value = 0;
      e.stub.setView(parts.blank);
      tmp.screen.copy(p.pos).project(camera);
      e.u.centre.value.set(tmp.screen.x * 0.5 + 0.5, 0.5 - tmp.screen.y * 0.5);
      if (!open || warming) return;
      tmp.sphere.set(p.pos, HALF.y * REACH * s);
      const d = tmp.eye.distanceTo(p.pos);
      const seen = tmp.frustum.intersectsSphere(tmp.sphere) && tmp.at.copy(tmp.eye).sub(p.pos).dot(p.normal) > 0;
      if (isLinked(p)) {
        e.mainMesh.visible = false;
        e.stubMesh.visible = false;
      }
      // Nearer and bigger first, the one in hand above all.
      tmp.order.push({ p, seen, weight: (seen ? 1 : 0.001) * (s / Math.max(d, 0.5)) * (p.state === "carried" ? 4 : 1) });
    });
    tmp.order.sort((a, b) => b.weight - a.weight);

    for (const wake of wakes) wake.value.z = Math.min(1, wake.value.z + dt * 1.6);
    for (let i = 0; i < 2; i++) {
      const p = tmp.order[i]?.p;
      setMirror(i, p, p && parts.each[p.index].u.deep.value);
    }

    // The few lights go to the portals that count most.
    parts.lights.forEach((light, k) => {
      const o = tmp.order[k];
      if (!o) {
        light.intensity = 0;
        return;
      }
      const p = o.p;
      light.color.copy(parts.each[p.index].u.deep.value);
      light.intensity = 6 * Math.min(1, p.scale / CARRY_SCALE) * p.size * (0.8 + 0.2 * p.energy);
      light.distance = 5 + 3 * p.size;
      light.position.copy(p.pos).addScaledVector(p.normal, 0.45 * p.size);
    });

    const g = aim.ghost;
    parts.ghost.visible = !!g || warming;
    if (g) {
      parts.ghost.position.copy(g.pos);
      parts.ghost.quaternion.copy(g.quat);
      parts.ghost.scale.set(HALF.x * GHOST_REACH * g.size, HALF.y * GHOST_REACH * g.size, 1);
      parts.ghostU.colour.value.copy(parts.each[g.portal].u.hot.value);
      parts.ghostU.row.value = g.portal;
      parts.ghostU.scale.value = g.size;
      writeBlobs(parts.ghostU, portals[g.portal]);
    }

    const cam = camera as THREE.PerspectiveCamera;
    for (const view of [parts.virtual, parts.virtual2, parts.mirror]) view.coordinateSystem = cam.coordinateSystem;
    const renderer = gl as unknown as THREE.WebGPURenderer;
    if (parts.fills.length === 0) scene.traverse((o) => (o as THREE.HemisphereLight).isHemisphereLight && parts.fills.push(o as THREE.HemisphereLight));
    // A view is drawn only over the part of the screen its portal covers (`rect`, as screenUV), else the whole target.
    let updated = false;
    const draw = (target: THREE.RenderTarget, v: THREE.Camera, rect: THREE.Vector4 | null = null) => {
      const size = sizeFor(target);
      if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
      target.scissorTest = !!rect;
      if (rect) {
        const x = Math.floor(rect.x * target.width);
        const y = Math.floor(rect.y * target.height);
        target.scissor.set(x, y, Math.ceil((rect.x + rect.z) * target.width) - x, Math.ceil((rect.y + rect.w) * target.height) - y);
      }
      for (const fill of parts.fills) fill.intensity *= VIEW_FILL;
      // The scene is unchanged between views. Only these portal quads can
      // become visible after the first draw, so update their matrices below.
      const auto = scene.matrixWorldAutoUpdate;
      if (updated) scene.matrixWorldAutoUpdate = false;
      try {
        renderAlone(renderer, target, scene, v);
        updated = true;
      } finally {
        scene.matrixWorldAutoUpdate = auto;
        for (const fill of parts.fills) fill.intensity /= VIEW_FILL;
      }
    };
    if (warming) {
      parts.virtual.matrixWorld.copy(cam.matrixWorld);
      parts.virtual.matrixWorldInverse.copy(cam.matrixWorldInverse);
      parts.virtual.projectionMatrix.copy(cam.projectionMatrix);
      parts.virtual.projectionMatrixInverse.copy(cam.projectionMatrixInverse);
      // All view targets share a format. One draw warms their pipelines.
      const all = [...parts.targets, parts.blank, ...parts.deep];
      // First every target cleared at its size, so each has its textures before any material reads it: a material bound
      // to a target not yet made gets a stand-in texture of another kind, a different binding layout, and so a second
      // pipeline once the real one exists (the stubs' did, the first time a pair linked).
      if (parts.warmed === 0) {
        for (const t of [...all, reflections.floor, reflections.basin]) clearTarget(renderer, t, sizeFor(t));
      }
      const target = all[parts.warmed++ % all.length];
      const read = target === parts.deep[0] ? parts.blank : parts.deep[0];
      parts.each.forEach((e) => {
        e.stub.setView(read);
        e.su.linked.value = 1;
      });
      // Everything, not just what this eye sees: a view can look anywhere, and the views draw into targets of their own
      // format, so each thing's pipeline for them must be built now.
      // Hidden things too (the other rooms, once their own warm-up has put them away again).
      const culled: THREE.Object3D[] = [];
      const hidden: THREE.Object3D[] = [];
      scene.traverse((o) => {
        if (o.frustumCulled) {
          o.frustumCulled = false;
          culled.push(o);
        }
        if (!o.visible) {
          o.visible = true;
          hidden.push(o);
        }
      });
      try {
        draw(target, parts.virtual);
      } finally {
        for (const o of culled) o.frustumCulled = true;
        for (const o of hidden) o.visible = false;
      }
      parts.each.forEach((e) => {
        e.stub.setView(parts.blank);
        e.su.linked.value = 0;
      });
      parts.each.forEach((e, i) => {
        e.main.setView(parts.targets[i]);
        e.u.linked.value = 1;
      });
      return;
    }

    // When the eye and links are still, only the slow foliage and light in
    // these textures change. The rim, water ripples and particles stay live.
    let links = 0;
    let moving = false;
    for (const { p } of tmp.order) {
      links |= 1 << p.index;
      if (p.state !== "locked" || Math.abs(p.sizeGoal - p.size) > 0.0001 || Math.abs(p.scale - 1) > 0.001) moving = true;
    }
    const refresh = moving || t - tmp.refreshed >= (links ? 1 / 24 : 1 / 10) ||
      tmp.lastRoom !== room || tmp.lastLinks !== links || tmp.lastEdge !== edge || tmp.lastTier !== tier ||
      !tmp.lastSize.equals(tmp.size) || !tmp.lastView.equals(cam.matrixWorld) || !tmp.lastProjection.equals(cam.projectionMatrix);
    if (refresh) {
      tmp.refreshed = moving ? -Infinity : t;
      tmp.lastRoom = room;
      tmp.lastEdge = edge;
      tmp.lastTier = tier;
      tmp.lastLinks = links;
      tmp.lastSize.copy(tmp.size);
      tmp.lastView.copy(cam.matrixWorld);
      tmp.lastProjection.copy(cam.projectionMatrix);
    }

    // Both mirror and recursion passes borrow the same scratch targets. Draw
    // all their views before binding any of them to visible stubs.
    const withStubs = (eye: THREE.PerspectiveCamera, limit: number, render: () => void, exit?: Portal) => {
      tmp.eye2.setFromMatrixPosition(eye.matrixWorld);
      tmp.viewProjection.multiplyMatrices(eye.projectionMatrix, eye.matrixWorldInverse);
      tmp.frustum2.setFromProjectionMatrix(tmp.viewProjection, cam.coordinateSystem);
      tmp.deeper.length = 0;
      for (const { p } of tmp.order) {
        if (p === exit || !isLinked(p) || tmp.at.copy(tmp.eye2).sub(p.pos).dot(p.normal) <= 0) continue;
        tmp.sphere.set(p.pos, HALF.y * REACH * extent(p));
        if (tmp.frustum2.intersectsSphere(tmp.sphere)) tmp.deeper.push(p);
      }
      tmp.deeper.sort((a, b) => a.pos.distanceToSquared(tmp.eye2) - b.pos.distanceToSquared(tmp.eye2));
      const v = parts.virtual2;
      let used = 0;
      for (const p of tmp.deeper) {
        if (used === limit) break;
        const other = partner(p);
        through(p, other, v.matrixWorld).multiply(eye.matrixWorld);
        v.matrixWorldInverse.copy(v.matrixWorld).invert();
        v.projectionMatrix.copy(cam.projectionMatrix);
        if (!oblique(v, other.normal, other.pos)) continue;
        const rect = screenRect(p, tmp.viewProjection, tmp.rect, edge) ? tmp.rect : null;
        draw(parts.deep[used], v, rect);
        const e = parts.each[p.index];
        setDepthRow(e.su, v);
        tmp.screen.copy(p.pos).applyMatrix4(tmp.viewProjection);
        e.su.centre.value.set(tmp.screen.x * 0.5 + 0.5, 0.5 - tmp.screen.y * 0.5);
        tmp.deeper[used++] = p;
      }
      for (let i = 0; i < used; i++) {
        const e = parts.each[tmp.deeper[i].index];
        e.stub.setView(parts.deep[i]);
        e.su.linked.value = 1;
        e.stubMesh.updateMatrixWorld();
        e.stubMesh.visible = true;
      }
      try {
        render();
      } finally {
        for (let i = 0; i < used; i++) {
          const e = parts.each[tmp.deeper[i].index];
          e.stubMesh.visible = false;
          e.stub.setView(parts.blank);
          e.su.linked.value = 0;
        }
      }
    };

    // One reflected camera per visible horizontal water plane. Clip away
    // geometry below the surface. The portal views inside the reflection must
    // also start at this reflected eye to agree at shallow angles.
    if (refresh) for (const box of room.boxes) {
      if (box.kind !== "floor" && box.kind !== "water") continue;
      const y = box.max.y;
      tmp.surface.set(box.min, box.max);
      tmp.surface.min.y = y;
      if (tmp.eye.y <= y || !tmp.frustum.intersectsBox(tmp.surface)) continue;
      const mirror = parts.mirror;
      mirror.matrixWorld.copy(flipY).multiply(cam.matrixWorld).multiply(flipY);
      mirror.matrixWorld.elements[13] += 2 * y;
      mirror.matrixWorldInverse.copy(mirror.matrixWorld).invert();
      mirror.projectionMatrix.copy(cam.projectionMatrix);
      if (!oblique(mirror, up, tmp.at.set(0, y, 0))) continue;
      const map = box.kind === "floor" ? reflections.floor : reflections.basin;
      withStubs(mirror, MAX_PORTALS, () => draw(map, mirror));
    }

    // Ranking only assigns pixel budgets. Distance never disables a link.
    let used = 0;
    for (const { p, seen } of tmp.order) {
      if (!seen || !isLinked(p)) continue;
      const other = partner(p);
      const target = parts.targets[used];
      const v = parts.virtual;
      through(p, other, v.matrixWorld).multiply(cam.matrixWorld);
      v.matrixWorldInverse.copy(v.matrixWorld).invert();
      v.projectionMatrix.copy(cam.projectionMatrix);
      if (!oblique(v, other.normal, other.pos)) continue;
      const render = () => draw(target, v, screenRect(p, tmp.project, tmp.rect, edge) ? tmp.rect : null);
      if (refresh) {
        if (used === 0) withStubs(v, DEEP, render, other);
        else render();
      }
      const e = parts.each[p.index];
      setDepthRow(e.u, v);
      e.main.setView(target);
      e.u.linked.value = 1;
      e.mainMesh.visible = true;
      used++;
    }
  }, 0.9);

  return (
    <>
      {parts.each.map((e, i) => (
        <group key={i}>
          <primitive object={e.mainMesh} />
          <primitive object={e.stubMesh} />
        </group>
      ))}
      {parts.lights.map((light, i) => (
        <primitive key={`l${i}`} object={light} />
      ))}
      <primitive object={parts.ghost} />
    </>
  );
}
