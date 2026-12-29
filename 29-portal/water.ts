import * as THREE from "three/webgpu";
import { abs, dot, exp, float, Fn, If, max, step, uniform, uniformArray, vec2, vec3 } from "three/tsl";
import { outlineDistance } from "./look";
import { BLOBS, extent, HALF, type Portal } from "./portal";

// Keep reflective receivers out of the camera drawing their own texture.
export const WATER_LAYER = 15;
export type Reflections = { floor: THREE.RenderTarget; basin: THREE.RenderTarget };

// Two recent impacts, independent of the number of puddles. The shader masks
// the resulting slope by the baked water coverage.
export const wakes = [uniform(new THREE.Vector3(0, 0, 1)), uniform(new THREE.Vector3(0, 0, 1))];
let nextWake = 0;
export function splash(feet: THREE.Vector3) {
  if (feet.y > 0.45) return;
  wakes[nextWake].value.set(feet.x, feet.z, 0);
  nextWake ^= 1;
}

// Reflect the luminous lips analytically. Sampling the portal render targets
// here would create a feedback loop when the floor is seen through a portal.
const mirrors = Array.from({ length: 2 }, () => ({
  blobs: uniformArray(Array.from({ length: BLOBS }, () => new THREE.Vector4()), "vec4"),
  centre: uniform(new THREE.Vector3()),
  normal: uniform(new THREE.Vector3()),
  right: uniform(new THREE.Vector3()),
  up: uniform(new THREE.Vector3()),
  colour: uniform(new THREE.Color(0))
}));

export function setMirror(i: number, p: Portal | undefined, colour?: THREE.Color) {
  const m = mirrors[i];
  if (!p || !colour) {
    m.normal.value.setScalar(0);
    return;
  }
  const size = Math.max(0.1, extent(p));
  for (let j = 0; j < BLOBS; j++) (m.blobs.array[j] as THREE.Vector4).set(p.blobs[3 * j], p.blobs[3 * j + 1], p.blobs[3 * j + 2], 0);
  m.centre.value.copy(p.pos);
  m.normal.value.copy(p.normal);
  m.right.value.copy(p.right).divideScalar(HALF.x * size);
  m.up.value.copy(p.up).divideScalar(HALF.y * size);
  m.colour.value.copy(colour);
}

export function reflectedRims(p: THREE.Node<"vec3">, ray: THREE.Node<"vec3">, far: THREE.Node<"float">) {
  return Fn(() => {
    const light = vec3(0).toVar();
    for (const m of mirrors) {
      const offset = p.sub(m.centre);
      const facing = dot(ray, m.normal).negate();
      const distance = dot(offset, m.normal).div(max(0.001, facing));
      const visible = step(0.01, facing).mul(step(0.01, distance)).mul(step(distance, far.add(0.05)));
      const hit = ray.mul(distance.clamp(0, 50)).add(offset);
      const q = vec2(dot(hit, m.right), dot(hit, m.up));
      // Only reconstruct the six moving lobes near a reflected portal. The
      // water softens the smaller spring oscillations around this outline.
      If(visible.greaterThan(0).and(dot(q, q).lessThan(5)), () => {
        const d = abs(outlineDistance(q, m.blobs, float(1), float(1)));
        light.addAssign(m.colour.mul(exp(d.mul(-17)).mul(4).add(exp(d.mul(-5)).mul(0.55))));
      });
    }
    return light;
  })();
}
