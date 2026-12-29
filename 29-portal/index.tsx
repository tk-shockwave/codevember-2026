"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import * as THREE from "three/webgpu";
import { cameraTaken } from "../shared/engine/controls";
import { lensShade, lensSplit, rushAmount } from "../shared/engine/Post";
import { dismissPrompt } from "../shared/engine/prompt";
import { useQuality } from "../shared/engine/quality";
import { useSetting, useSettingAction } from "../shared/engine/settings";
import type { DayDefinition } from "../shared/engine/types";
import { Motes, Sparks, sparkBursts, SunShafts } from "./fx";
import { AIR, EDGES } from "./look";
import { CARRY_SCALE, extent, HALF, isOpen, landing, local, partnerOf, poke, quatFrom, resetShape, shiver, SIZES, splat, through, within, type Portal } from "./portal";
import { aim, partner, Portals, portals, makeReflections } from "./portals";
import { Rooms } from "./room";
import { land, makeLoop, portalSound, step, warmSound } from "./sound";
import { isTouch, stick, touchActions, TouchControls, touchState } from "./touch";
import { splash } from "./water";
import { raycast, room, ROOMS, setRoom, type RoomName } from "./world";

// Rooms to throw portals round. Press Q and a portal comes alive in front of you, a blob of loose jelly that never stops
// moving; it hangs there on a loose spring as you look round, sloshing as it's swung. Click a wall, the floor or the
// ceiling and it flies there and splats flat. The next one you call up is its twin; after that, a new pair. Walk through
// one and out of the other, keeping your speed.

const EYE = 1.62;
const RADIUS = 0.3;
const HEIGHT = 1.75;
const WALK = 4.2;
const RUN = 7;
const GRAVITY = 13.5;
const JUMP = 6.6;
const STEP = 0.36;
// A new portal's size: big enough to walk through without ducking.
const START_SIZE = 1.6;
const LOOK = 0.0042;
const LEVEL_TIME = 0.56;
// The view's height in degrees. On a phone held upright that would be a slot side to side, so it opens until it is about
// 56 degrees across, up to 90 high.
const FOV = 70;
const baseFov = (aspect: number) => (aspect >= 1 ? FOV : Math.min(90, Math.max(FOV, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(28)) / aspect)))));

// Which portal is in hand, for the HUD.
const held = {
  value: -1,
  listeners: new Set<() => void>(),
  set(v: number) {
    if (v === this.value) return;
    this.value = v;
    for (const l of this.listeners) l();
  }
};
const useHeld = () =>
  useSyncExternalStore(
    (l) => {
      held.listeners.add(l);
      return () => held.listeners.delete(l);
    },
    () => held.value,
    () => -1
  );

function Scene() {
  const { camera, gl } = useThree();
  // Counts are set by the tier the visit started on, so Auto stepping down never rebuilds them.
  const { tier } = useQuality();
  const startTier = useRef(tier).current;
  const reflections = useMemo(makeReflections, []);
  const edgeName = useSetting<string>("edge");
  const roomName = useSetting<string>("room") as RoomName;
  const surface = useRef<((x: number, z: number) => number) | null>(null);
  const edge = EDGES.find((e) => e.value === edgeName)?.index ?? 0;
  const current = ROOMS.find((r) => r.name === roomName) ?? ROOMS[0];

  const state = useMemo(
    () => ({
      feet: new THREE.Vector3(0, 0, 6.5),
      vel: new THREE.Vector3(),
      yaw: 0,
      pitch: -0.04,
      // Residual camera pose relative to the player's upright controls.
      levelTime: 0,
      tilt: new THREE.Quaternion(),
      eyeOffset: new THREE.Vector3(),
      grounded: true,
      gait: 0.7,
      strideScale: 1,
      sway: 0,
      dip: 0,
      roll: 0,
      keys: new Set<string>(),
      press: null as null | { id: number; x: number; y: number; sx: number; sy: number; look: boolean; button: number },
      kick: 0,
      // How flat out you are running, eased, 0 to 1.
      sprint: 0,
      loops: portals.map(() => makeLoop()),
      lastResize: 0,
      touch: isTouch()
    }),
    []
  );

  useEffect(() => {
    cameraTaken.current = true;
    const cam = camera as THREE.PerspectiveCamera;
    cam.fov = baseFov(cam.aspect);
    cam.near = 0.03;
    cam.far = 300;
    cam.updateProjectionMatrix();
    return () => {
      cameraTaken.current = false;
      cam.near = 0.05;
      cam.updateProjectionMatrix();
    };
  }, [camera]);

  // The lens is shared with the engine: left clear for whatever comes next.
  useEffect(
    () => () => {
      lensSplit.value = lensShade.value = rushAmount.value = 0;
    },
    []
  );

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (warmSound()) window.clearInterval(timer);
    }, 400);
    return () => window.clearInterval(timer);
  }, []);

  // A new room: every portal shut, and you at its door.
  const restart = () => {
    setRoom(current.name);
    state.grounded = true;
    state.levelTime = state.kick = state.sprint = 0;
    state.gait = 0.7;
    state.strideScale = 1;
    state.sway = state.dip = state.roll = 0;
    for (const p of portals) {
      p.state = "off";
      p.scale = 0;
      p.scaleVel = 0;
      p.box = -1;
      p.goal = null;
    }
    state.feet.set(...current.start.feet);
    state.vel.set(0, 0, 0);
    state.yaw = current.start.yaw;
    state.pitch = -0.04;
  };
  useEffect(restart, [current, state]);
  useSettingAction("restart", restart);
  useSettingAction("reset", restart);

  const eye = () => camera.position.clone();
  const forward = () => new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const carried = () => portals.find((p) => p.state === "carried") ?? null;

  const panOf = (p: Portal) => {
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    const to = p.pos.clone().sub(camera.position);
    return to.lengthSq() > 1e-6 ? right.dot(to.normalize()) : 0;
  };

  // The open portal under the crosshair, if one is nearer than the wall.
  const aimed = () => {
    const o = eye();
    const f = forward();
    const wall = raycast(o, f)?.distance ?? Infinity;
    let best: Portal | null = null;
    let bestT = wall + 0.05;
    for (const p of portals) {
      if (!isOpen(p) || p.state === "closing" || p.state === "carried") continue;
      const facing = f.dot(p.normal);
      if (facing > -0.05) continue;
      const t = p.pos.clone().sub(o).dot(p.normal) / facing;
      if (t < 0 || t > bestT) continue;
      const hit = o.clone().addScaledVector(f, t);
      if (!within(p, local(p, hit), 1.15)) continue;
      best = p;
      bestT = t;
    }
    return best;
  };

  const close = (p: Portal) => {
    if (p.state === "off" || p.state === "closing") return;
    p.state = "closing";
    p.goal = null;
    p.box = -1;
    portalSound.close(panOf(p));
  };

  // A new portal: the twin of one waiting for a partner if there is one, else the first of a new pair.
  const summon = () => {
    dismissPrompt();
    if (carried()) {
      shiver(carried()!, 4);
      portalSound.fizzle();
      return;
    }
    const free = portals.filter((p) => p.state === "off");
    const p = free.find((q) => isOpen(partner(q))) ?? free.find((q) => q.index % 2 === 0 && !isOpen(partner(q))) ?? free[0];
    if (!p) {
      portalSound.fizzle();
      return;
    }
    const f = forward();
    p.pos.copy(eye()).addScaledVector(f, 0.9);
    p.vel.copy(f).multiplyScalar(3);
    p.quat.copy(aim.carry.quat);
    p.scale = 0;
    p.scaleVel = 0;
    // A twin takes its partner's size.
    const other = partner(p);
    p.size = p.sizeGoal = isOpen(other) ? other.sizeGoal : START_SIZE;
    resetShape(p);
    p.state = "carried";
    portalSound.summon(0);
  };

  // The portal looked at comes off its wall and back to hand.
  const peel = () => {
    dismissPrompt();
    if (carried()) return;
    const p = aimed();
    if (!p) return;
    p.state = "carried";
    p.goal = null;
    p.box = -1;
    poke(p, Math.PI / 2, 4);
    portalSound.peel(panOf(p));
  };

  const fire = () => {
    const p = carried();
    if (!p) return;
    const f = forward();
    const hit = raycast(eye(), f);
    const spot = hit
      ? landing(
          hit,
          f,
          p.sizeGoal,
          portals.filter((q) => q !== p)
        )
      : null;
    if (!spot) {
      shiver(p, 6);
      portalSound.fizzle();
      return;
    }
    p.goal = spot;
    // Each shot keeps the size fitted to its own destination.
    p.sizeGoal = spot.size;
    p.state = "flying";
    p.flightTime = 0;
    portalSound.throw(panOf(p), hit?.distance ?? 4);
  };

  const resize = (factor: number) => {
    const p = carried() ?? aimed();
    if (!p || p.state === "flying") return;
    const next = Math.min(SIZES.max, Math.max(SIZES.min, p.sizeGoal * factor));
    if (next === p.sizeGoal) {
      shiver(p, 3);
      return;
    }
    // A placed portal grows only if it still fits where it is.
    if (p.state === "locked") {
      const hit = raycast(p.pos.clone().addScaledVector(p.normal, 0.3), p.normal.clone().negate());
      const spot =
        hit &&
        landing(
          hit,
          p.up
            .clone()
            .negate()
            .multiplyScalar(p.normal.y > 0 ? -1 : 1),
          next,
          portals.filter((q) => q !== p)
        );
      if (!spot || spot.size < next - 1e-4) {
        shiver(p, 4);
        portalSound.fizzle();
        return;
      }
      p.pos.copy(spot.pos);
    }
    p.sizeGoal = next;
    const now = performance.now();
    if (now - state.lastResize > 70) {
      portalSound.resize(next, panOf(p));
      state.lastResize = now;
    }
  };

  const clear = () => {
    for (const p of portals) close(p);
  };

  useSettingAction("new", summon);
  useSettingAction("clear", clear);

  // The touch screen's buttons (touch.tsx).
  useEffect(() => {
    touchActions.summon = summon;
    touchActions.fire = fire;
    touchActions.drop = () => {
      const p = carried();
      if (p) close(p);
    };
    touchActions.peel = peel;
    touchActions.shut = () => {
      const p = carried() ?? aimed();
      if (p) close(p);
    };
    touchActions.resize = resize;
    touchActions.jump = (down) => (down ? state.keys.add("Space") : state.keys.delete("Space"));
    return () => {
      touchActions.summon = touchActions.fire = touchActions.drop = touchActions.peel = touchActions.shut = () => {};
      touchActions.resize = touchActions.jump = () => {};
      state.keys.delete("Space");
    };
  });

  // Look by dragging; a click (a press that doesn't move) throws the portal in hand; a right click lets it go.
  useEffect(() => {
    const dom = gl.domElement;
    const down = (event: PointerEvent) => {
      if (state.press) return;
      state.press = { id: event.pointerId, x: event.clientX, y: event.clientY, sx: event.clientX, sy: event.clientY, look: false, button: event.button };
    };
    const move = (event: PointerEvent) => {
      const press = state.press;
      if (!press || press.id !== event.pointerId) return;
      const dx = event.clientX - press.x;
      const dy = event.clientY - press.y;
      press.x = event.clientX;
      press.y = event.clientY;
      if (!press.look && Math.hypot(event.clientX - press.sx, event.clientY - press.sy) > 6) {
        press.look = true;
        dom.setPointerCapture?.(event.pointerId);
      }
      if (press.look) {
        state.yaw -= dx * LOOK;
        state.pitch = Math.max(-1.5, Math.min(1.5, state.pitch - dy * LOOK));
      }
    };
    const up = (event: PointerEvent) => {
      const press = state.press;
      if (!press || press.id !== event.pointerId) return;
      state.press = null;
      if (press.look) return;
      if (press.button === 0) fire();
      else if (press.button === 2) {
        const p = carried();
        if (p) close(p);
      }
    };
    const menu = (event: Event) => event.preventDefault();
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      resize(event.deltaY < 0 ? 1.08 : 1 / 1.08);
    };
    const key = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
      if (event.type === "keydown") {
        state.keys.add(event.code);
        if (event.code === "ArrowUp") resize(1.12);
        if (event.code === "ArrowDown") resize(1 / 1.12);
        if (event.code.startsWith("Arrow")) event.preventDefault();
        if (!event.repeat) {
          if (event.code === "KeyQ") summon();
          if (event.code === "KeyE") peel();
          if (event.code === "KeyC") clear();
          if (event.code === "KeyX" || event.code === "Backspace") {
            const p = carried() ?? aimed();
            if (p) close(p);
          }
          if (event.code === "Escape") {
            const p = carried();
            if (p) close(p);
          }
        }
        if (event.code === "Space") event.preventDefault();
      } else state.keys.delete(event.code);
    };
    const blur = () => state.keys.clear();
    dom.addEventListener("pointerdown", down);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    dom.addEventListener("contextmenu", menu);
    dom.addEventListener("wheel", wheel, { passive: false });
    window.addEventListener("keydown", key);
    window.addEventListener("keyup", key);
    window.addEventListener("blur", blur);
    return () => {
      dom.removeEventListener("pointerdown", down);
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      dom.removeEventListener("contextmenu", menu);
      dom.removeEventListener("wheel", wheel);
      window.removeEventListener("keydown", key);
      window.removeEventListener("keyup", key);
      window.removeEventListener("blur", blur);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the handlers read the memoised state.
  }, [gl, state]);

  // A portal's opening lets you into the box behind it, once its twin is down too.
  const body = useMemo(() => new THREE.Vector3(), []);
  const inPortal = useMemo(() => new THREE.Vector3(), []);
  // Whether the body's middle (in a portal's frame) is over its opening, very generously: anywhere across its width plus
  // the body's own, from a little below its foot to just over its top, or anywhere within its wandering outline. The
  // same test lets the body into the wall and takes it through, so nothing can catch between the two.
  const overOpening = (p: Portal, l: THREE.Vector3) => {
    const hx = HALF.x * extent(p);
    const hy = HALF.y * extent(p);
    if (within(p, l, 1.35)) return true;
    if (Math.abs(p.normal.y) > 0.5) return Math.hypot(l.x / (hx + RADIUS), l.y / (hy + RADIUS)) < 1.1;
    return Math.abs(l.x) < hx * 1.05 + RADIUS && l.y > -hy - 0.7 && l.y < hy + 0.5;
  };
  const passing = (box: number) => {
    const b = room.current.boxes[box];
    for (const p of portals) {
      if (p.state !== "locked" || partner(p).state !== "locked") continue;
      body.copy(state.feet).y += HEIGHT / 2;
      local(p, body, inPortal);
      if (inPortal.z > 1.2 || inPortal.z < -0.6) continue;
      if (!overOpening(p, inPortal)) continue;
      if (p.box === box) return true;
      // Let the player's feet clear skirting at a wall opening. Never ignore
      // the supporting floor when a long frame moves the feet below it.
      if (b.kind === "trim" && Math.abs(p.normal.y) < 0.5 && inPortal.z < 0.9 && b.max.y > state.feet.y + 0.02) return true;
    }
    return false;
  };

  // Moves the body along one axis and puts it back out of anything it ran into.
  const moveAxis = (axis: 0 | 1 | 2, delta: number) => {
    if (delta === 0) return;
    state.feet.setComponent(axis, state.feet.getComponent(axis) + delta);
    const lo = [state.feet.x - RADIUS, state.feet.y, state.feet.z - RADIUS];
    const hi = [state.feet.x + RADIUS, state.feet.y + HEIGHT, state.feet.z + RADIUS];
    const boxes = room.current.boxes;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (hi[0] <= b.min.x || lo[0] >= b.max.x || hi[1] <= b.min.y || lo[1] >= b.max.y || hi[2] <= b.min.z || lo[2] >= b.max.z) continue;
      if (passing(i)) continue;
      // Low things (a kerb, a step, skirting) are stepped up onto, not walked into.
      const rise = b.max.y - state.feet.y;
      if (axis !== 1 && rise > 0 && rise <= STEP) {
        state.feet.y = b.max.y + 1e-4;
        lo[1] = state.feet.y;
        hi[1] = state.feet.y + HEIGHT;
        continue;
      }
      const below = axis === 1 ? 0 : RADIUS;
      const above = axis === 1 ? HEIGHT : RADIUS;
      if (delta > 0) state.feet.setComponent(axis, b.min.getComponent(axis) - above - 1e-4);
      else {
        state.feet.setComponent(axis, b.max.getComponent(axis) + below + 1e-4);
        if (axis === 1) state.grounded = true;
      }
      state.vel.setComponent(axis, 0);
      lo[axis] = state.feet.getComponent(axis) - (axis === 1 ? 0 : RADIUS);
      hi[axis] = state.feet.getComponent(axis) + (axis === 1 ? HEIGHT : RADIUS);
    }
  };

  const tmp = useMemo(
    () => ({
      before: new THREE.Vector3(),
      after: new THREE.Vector3(),
      map: new THREE.Matrix4(),
      rigid: new THREE.Matrix4(),
      turn: new THREE.Matrix3(),
      rotation: new THREE.Quaternion(),
      offset: new THREE.Vector3(),
      euler: new THREE.Euler(0, 0, 0, "YXZ"),
      up: new THREE.Vector3(),
      right: new THREE.Vector3(),
      toCam: new THREE.Vector3()
    }),
    []
  );

  useFrame((_, raw) => {
    const dt = Math.min(raw, 1 / 20);
    const k = state.keys;
    const running = k.has("ShiftLeft") || k.has("ShiftRight");
    const ahead = Math.max(-1, Math.min(1, (k.has("KeyW") ? 1 : 0) - (k.has("KeyS") ? 1 : 0) + stick.y));
    const side = Math.max(-1, Math.min(1, (k.has("KeyD") ? 1 : 0) - (k.has("KeyA") ? 1 : 0) + stick.x));
    if (k.has("ArrowLeft")) state.yaw += dt * 2;
    if (k.has("ArrowRight")) state.yaw -= dt * 2;
    const sin = Math.sin(state.yaw);
    const cos = Math.cos(state.yaw);
    const wish = new THREE.Vector3(-sin * ahead + cos * side, 0, -cos * ahead - sin * side);
    if (wish.lengthSq() > 1) wish.normalize();
    wish.multiplyScalar(running ? RUN : WALK);
    // Full grip on the ground; in the air, only a little, so a fling out of a portal carries.
    const grip = state.grounded ? 1 - Math.exp(-dt * 14) : 1 - Math.exp(-dt * (wish.lengthSq() > 0 ? 1.2 : 0.05));
    state.vel.x += (wish.x - state.vel.x) * grip;
    state.vel.z += (wish.z - state.vel.z) * grip;
    if (state.grounded && k.has("Space")) {
      state.vel.y = JUMP;
      state.grounded = false;
    }
    state.vel.y -= GRAVITY * dt;
    const falling = -state.vel.y;

    // A funnel: walking at a wall portal from a little off to one side steers you in toward its middle, so you can't
    // clip its edge.
    body.copy(state.feet).y += HEIGHT / 2;
    for (const p of portals) {
      if (p.state !== "locked" || partner(p).state !== "locked" || Math.abs(p.normal.y) > 0.5) continue;
      local(p, body, inPortal);
      if (inPortal.z < 0 || inPortal.z > 2.5) continue;
      const hx = HALF.x * extent(p);
      if (Math.abs(inPortal.x) > hx + 1.2 || -state.vel.dot(p.normal) < 0.6) continue;
      const pull = 7 * (1 - inPortal.z / 2.5) * dt;
      state.vel.addScaledVector(p.right, -inPortal.x * pull * (Math.abs(inPortal.x) > hx * 0.4 ? 1 : 0.3));
    }

    tmp.before.copy(state.feet).y += HEIGHT / 2;
    const wasGrounded = state.grounded;
    state.grounded = false;
    moveAxis(0, state.vel.x * dt);
    moveAxis(2, state.vel.z * dt);
    moveAxis(1, state.vel.y * dt);
    // One continuous left/right cycle for the camera and shoes. Count only
    // ground actually covered, after collision and before any portal jump.
    const travelled = Math.hypot(state.feet.x - tmp.before.x, state.feet.z - tmp.before.z);
    const speed = dt > 0 && state.grounded && wasGrounded && wish.lengthSq() > 0 ? travelled / dt : 0;
    const pace = THREE.MathUtils.smoothstep(speed, WALK, RUN);
    const weight = THREE.MathUtils.smoothstep(speed, 0.15, WALK);
    const previous = state.gait;
    if (speed > 0.15) state.gait += travelled / ((2.05 + 0.1 * pace) * state.strideScale);
    const contact = Math.floor(state.gait) !== Math.floor(previous);
    // Slightly uneven strides keep the footfalls and camera on the same beat.
    if (contact) state.strideScale = 0.965 + Math.random() * 0.07;
    state.gait %= 2;
    if (speed <= 0.15) state.gait = state.gait < 1 ? 0.7 : 1.7;
    const landed = state.grounded && !wasGrounded && falling > 4;
    if (landed || contact) {
      const { x, y, z } = state.feet;
      const basin = current.name === "night" && Math.abs(y - 0.4) < 0.01;
      const wet = basin || (y < 0.05 && (surface.current?.(x, z) ?? 0) >= 0.32);
      if (wet) splash(state.feet);
      if (landed) land(Math.min(1.5, falling / 9), wet);
      else step(state.gait < 1 ? 1 : -1, pace, weight, wet);
    }
    // Weight shifts onto the planted foot, then the head rises on push-off.
    // Smooth the displacement itself so stopping and jumping ease to neutral.
    const phase = state.gait * Math.PI;
    const lean = Math.cos(phase - 0.36) * weight;
    const follow = 1 - Math.exp(-dt * 26);
    state.sway += (lean * (0.028 + pace * 0.015) - state.sway) * follow;
    state.roll += (-lean * (0.006 + pace * 0.005) - state.roll) * follow;
    state.dip += (-Math.cos(phase * 2 - 0.32) * weight * (0.016 + pace * 0.018) - state.dip) * follow;
    if (weight === 0 && Math.abs(state.sway) + Math.abs(state.roll) + Math.abs(state.dip) < 0.0001) {
      state.sway = state.dip = state.roll = 0;
    }
    if (state.feet.y < -8) {
      state.levelTime = 0;
      state.feet.set(...room.current.start.feet);
      state.vel.set(0, 0, 0);
    }

    // Apply input even while levelling. A second crossing carries the current
    // partial turn through the next pair instead of resetting the horizon.
    tmp.euler.set(state.pitch, state.yaw, state.roll);
    camera.quaternion.setFromEuler(tmp.euler);
    camera.position.copy(state.feet).y += EYE + state.dip;
    camera.position.x += cos * state.sway;
    camera.position.z -= sin * state.sway;
    if (state.levelTime > 0) {
      state.levelTime = Math.max(0, state.levelTime - dt);
      const amount = THREE.MathUtils.smoothstep(state.levelTime, 0, LEVEL_TIME);
      camera.quaternion.multiply(tmp.rotation.identity().slerp(state.tilt, amount));
      camera.position.addScaledVector(state.eyeOffset, amount);
    }

    // Through a portal: the body's middle crossed its face over the opening (leniently, so walking, running, jumping or
    // falling in all go through).
    tmp.after.copy(state.feet).y += HEIGHT / 2;
    for (const p of portals) {
      if (p.state !== "locked") continue;
      const other = partner(p);
      if (other.state !== "locked") continue;
      const a = local(p, tmp.before);
      const b = local(p, tmp.after);
      if (!(a.z >= 0.04 && b.z < 0.04)) continue;
      const t = (a.z - 0.04) / Math.max(a.z - b.z, 1e-6);
      const at = a.clone().lerp(b, t);
      if (!overOpening(p, at)) continue;
      through(p, other, tmp.map);
      through(p, other, tmp.rigid, false);
      tmp.turn.setFromMatrix4(tmp.rigid);
      const middleOut = tmp.after.clone().applyMatrix4(tmp.map).addScaledVector(other.normal, 0.12);
      state.vel.applyMatrix3(tmp.turn);
      const out = state.vel.dot(other.normal);
      if (out < 2.2) state.vel.addScaledVector(other.normal, 2.2 - out);
      // Match the linked camera exactly at the seam, including roll. Keep
      // the eye on the room side if the body's centre crossed before the head.
      camera.quaternion.premultiply(tmp.rotation.setFromRotationMatrix(tmp.rigid));
      camera.position.applyMatrix4(tmp.map);
      const clearance = tmp.offset.subVectors(camera.position, other.pos).dot(other.normal);
      if (clearance < 0.08) camera.position.addScaledVector(other.normal, 0.08 - clearance);

      const look = tmp.toCam.set(0, 0, -1).applyQuaternion(camera.quaternion);
      const verticalExit = Math.abs(other.normal.y) > 0.5;
      const changingPlane = verticalExit !== (Math.abs(p.normal.y) > 0.5);
      // When looking nearly straight up or down, the projected forward vector
      // can flip 180 degrees. The screen's right axis still has a stable heading.
      if (changingPlane && !verticalExit && Math.abs(look.y) > 0.8) {
        state.yaw = Math.atan2(-other.normal.x, -other.normal.z);
      } else if (Math.abs(look.y) > 0.8) {
        tmp.right.set(1, 0, 0).applyQuaternion(camera.quaternion);
        state.yaw = Math.atan2(-tmp.right.z, tmp.right.x);
      } else {
        state.yaw = Math.atan2(-look.x, -look.z);
      }
      const pitch = Math.asin(THREE.MathUtils.clamp(look.y, -1, 1));
      state.pitch = changingPlane ? THREE.MathUtils.clamp(pitch, -0.28, 0.18) : THREE.MathUtils.clamp(pitch, -1.5, 1.5);
      state.feet.copy(middleOut).y -= HEIGHT / 2;
      if (state.feet.y < room.current.inside.min.y && Math.abs(other.normal.y) < 0.5) state.feet.y = room.current.inside.min.y;
      tmp.euler.set(state.pitch, state.yaw, 0);
      state.tilt.setFromEuler(tmp.euler).invert().multiply(camera.quaternion).normalize();
      state.eyeOffset.subVectors(camera.position, state.feet).y -= EYE;
      // The mapped eye already contains this frame's stride.
      state.sway = state.dip = state.roll = 0;
      state.levelTime = LEVEL_TIME;
      state.grounded = false;
      state.kick = changingPlane ? 0.42 : 1;
      // The jelly shivers as you pass.
      poke(p, Math.atan2(at.y, at.x), 3);
      splat(other, 1.5);
      portalSound.through();
      break;
    }

    state.kick *= Math.exp(-dt * 2.2);
    state.sprint += ((running && wish.lengthSq() > 0 && state.grounded ? 1 : 0) - state.sprint) * (1 - Math.exp(-dt * 4));
    // Through a portal: the view punches wide and the colours tear apart, then settle. Running: wider, the edges streak
    // and darken.
    const kick = state.kick;
    lensSplit.value = Math.pow(kick, 1.5);
    lensShade.value = Math.max(state.sprint * 0.6, kick * 0.9);
    rushAmount.value = state.sprint * 0.45 + kick * 0.7;
    const cam = camera as THREE.PerspectiveCamera;
    const fov = baseFov(cam.aspect) + state.sprint * 11 + kick * 30;
    if (Math.abs(cam.fov - fov) > 0.01) {
      cam.fov += (fov - cam.fov) * (1 - Math.exp(-dt * (kick > 0.3 ? 16 : 6)));
      cam.updateProjectionMatrix();
    }
    camera.updateMatrixWorld();

    // Where a carried portal hangs: ahead (further for a big one), a little low, square to the eye.
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    tmp.up.set(0, 1, 0).applyQuaternion(camera.quaternion);
    tmp.right.set(1, 0, 0).applyQuaternion(camera.quaternion);
    const inHand = carried();
    const hang = 2.3 * Math.max(0.8, inHand ? inHand.size : 1);
    aim.carry.pos.copy(camera.position).addScaledVector(f, hang).addScaledVector(tmp.up, -0.12);
    quatFrom(tmp.right, tmp.up, f.clone().negate(), aim.carry.quat);

    held.set(inHand ? inHand.index : -1);
    if (state.touch) touchState.set(!!inHand, !inHand && !!aimed());
    aim.ghost = null;
    if (inHand) {
      const hit = raycast(camera.position, f);
      const spot = hit
        ? landing(
            hit,
            f,
            inHand.sizeGoal,
            portals.filter((q) => q !== inHand)
          )
        : null;
      if (spot) aim.ghost = { pos: spot.pos, quat: spot.quat, portal: inHand.index, size: spot.size };
    }
    // A fired portal lands.
    for (const p of portals) {
      if (p.state !== "flying" || !p.goal) continue;
      const near = p.pos.distanceTo(p.goal.pos);
      if (near > 0.05 && p.flightTime < 0.8) continue;
      const speed = p.vel.length();
      p.pos.copy(p.goal.pos);
      p.quat.copy(p.goal.quat);
      p.box = p.goal.box;
      p.state = "locked";
      p.goal = null;
      splat(p, 3 + Math.min(speed, 12) * 0.35);
      sparkBursts.push({ portal: p.index, strength: 1 });
      portalSound.land(panOf(p), Math.min(1.3, 0.7 + speed * 0.05));
      if (portals[partnerOf(p.index)].state === "locked") window.setTimeout(() => portalSound.link(), 260);
    }

    // Each portal's own sound: its hum, near or in hand, and the rush as it moves.
    portals.forEach((p, i) => {
      const open = p.state !== "off" && p.state !== "closing";
      tmp.toCam.copy(p.pos).sub(camera.position);
      const d = tmp.toCam.length();
      const near = open ? (p.state === "carried" ? 1 : Math.max(0, 1 - d / 9) ** 2) * Math.min(1, p.scale / CARRY_SCALE) : 0;
      state.loops[i].update(near, p.vel.length(), d > 1e-3 ? tmp.right.dot(tmp.toCam) / d : 0, p.state === "carried");
    });
  });

  return (
    <>
      {/* Not in a Suspense of its own: the loader waits for the rooms, so they are there for the engine's precompile and
          for every warm-up (theirs, and the views through the portals). Arriving late, their shaders for the portal views
          were built the first time a pair linked (eleven pipelines, a second-long freeze). */}
      <Rooms name={current.name} reflections={reflections} surface={surface} />
      <Portals edge={edge} tier={tier} reflections={reflections} room={current} />
      <Sparks edge={edge} />
      <SunShafts room={current} />
      <Motes room={current} count={startTier === "low" ? 600 : 1600} />
    </>
  );
}

function Overlay() {
  const inHand = useHeld();
  return (
    <div className="portal-ui">
      <style>{`
        .portal-ui { position: fixed; inset: 0; pointer-events: none; }
        @media (max-width: 900px), (max-height: 600px) {
          .cv-hud:has(.portal-ui) .cv-prompt { padding: 0; top: max(112px, 19%); bottom: auto; }
          .cv-hud:has(.portal-ui) .cv-prompt i { display: none; }
          .cv-hud:has(.portal-ui) .cv-hint-room { display: none; }
          .cv-hud:has(.portal-ui) .cv-prompt p { font-size: clamp(21px, 4vw, 32px); }
          .cv-hud:has(.portal-ui) .cv-prompt small { max-width: min(84vw, 440px); font-size: 13px; }
        }
        @media (max-height: 440px) {
          .cv-hud:has(.portal-ui) .cv-prompt p, .cv-hud:has(.portal-ui) .cv-title { display: none; }
          .cv-hud:has(.portal-ui) .cv-prompt small { max-width: 82vw; }
        }
        .portal-ui .cross { position: absolute; left: 50%; top: 50%; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; border: 1.5px solid rgba(255,255,255,0.8); box-shadow: 0 0 6px rgba(0,0,0,0.5); transition: transform 0.2s; }
        .portal-ui .cross.held { transform: scale(1.6); }
      `}</style>
      <div className={inHand >= 0 ? "cross held" : "cross"} aria-hidden />
      <TouchControls />
    </div>
  );
}

const day: DayDefinition = {
  camera: { position: [0, EYE, 6.5], target: [0, 1.9, 0], fov: 70 },
  look: {
    background: "#000000",
    exposure: 1.15,
    bloom: 0.55,
    bloomThreshold: 0.75,
    gi: 4,
    ao: 1.35,
    aoRadius: 0.8,
    vignette: 0.5,
    grain: 0.022,
    haze: 0
  },
  // Keep High sharp. Auto can shed full-screen work as well as recursion.
  maxDpr: { high: isTouch() ? 1.25 : 1.5, medium: 1.15, low: 0.9 },
  passes: {
    haze: false,
    rush: "lens",
    overlay: true,
    overlayScale: 0.67,
    veil: true,
    veilScale: 1,
    veilBare: true,
    temporal: false,
    halfBounce: true,
    depthOfField: { air: AIR.amount, airRate: AIR.rate, sharpSky: true }
  },
  settings: {
    restart: { type: "action", label: "Reset room" },
    new: { type: "action", label: isTouch() ? "New portal" : "New portal (Q)" },
    clear: { type: "action", label: isTouch() ? "Close them all" : "Close them all (C)" },
    room: { type: "choice", label: "Room", options: ROOMS.map((r) => ({ value: r.name, label: r.label })), value: "hall" },
    edge: { type: "choice", label: "Edge", options: EDGES.map((e) => ({ value: e.value, label: e.label, swatch: [e.a[0], e.b[0]] })), value: "ember" }
  },
  // (The day is loaded in the browser, so the prompt can say which controls this screen has.)
  prompt: isTouch()
    ? { title: "Throw two portals", detail: "Tap Portal, aim at a wall and tap to throw. Repeat on another wall, then walk through." }
    : { title: "Throw two portals", detail: "Press Q and click a wall. Repeat on another wall, then walk through.", high: true },
  Overlay,
  hint: "Place portals on walls, floors or ceilings. Each pair connects, and you keep your speed as you pass through.",
  hintControls: isTouch()
    ? "Drag to look · stick to walk · Portal to call one up · tap to throw · − + size · Peel · Shut"
    : "Drag to look · WASD to walk · Space to jump · Q new portal · click to throw · ↑ ↓ size · E peel · X shut",
  notes: "Explore four rooms of stone, brick and ivy. Throw a pair of portals and walk, jump or fall through them.",
  overview: [
    {
      title: "Jelly",
      points: [
        "Six metaballs on loose springs merge into its outline, so moving a portal pulls lobes out of it that slosh back.",
        "Over that, a rim of 128 masses tied by tension carries a knock round as a wave; it never quite stops moving.",
        "The preview and the throw use the same clear patch of wall. The centre slides away from corners, and the moving rim stays inside the space reserved for it."
      ]
    },
    {
      title: "Through",
      points: [
        "Each linked portal in view shows its twin's side, drawn from a camera carried through, near plane bent onto the far face.",
        "Every visible linked portal has a live view. The closest views get more pixels, and the largest can show a second level of portals.",
        "Going through turns your speed with the pair, so you can drop into a floor portal and fly out of a wall.",
        "The camera carries its tilt through the opening, then eases back upright while you keep steering."
      ]
    },
    {
      title: "Edges",
      points: [
        "Eight edges in one shader, picked by a uniform so switching compiles nothing: ember, plasma, pixels, mercury, singularity, aurora, dial and sonar.",
        "Fine filaments follow the moving outline. Their width tracks the screen pixel size, and the view bends at the inner lip."
      ]
    },
    {
      title: "Rooms",
      points: [
        "Four rooms of scanned stone, brick and wood, each merged into a handful of draws, with plants, pipes and grime built at load.",
        "One mirrored camera serves all floor puddles. The raised pool has its own reflection plane. Both show the room and linked views from the reflected eye.",
        "Reflections and linked cameras share simpler leaves, pipes and stone edges. Moving the camera refreshes the views immediately.",
        "Footfalls, camera sway and the rise between steps follow one stride cycle. The puddle map adds a splash under wet shoes.",
        "Ivy, ferns and grass switch between three levels of detail. Close leaves fold along their ribs and fern stems curve out from the crown."
      ]
    }
  ],
  Scene
};

export default day;
