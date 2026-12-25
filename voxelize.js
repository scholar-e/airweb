// Triangle soup -> solid cells. Tolerates overlapping parts, inner surfaces, flipped normals and open sheets.
// pos: Float32Array of xyz triples (9 per triangle) in grid units; cell i spans [i, i+1).
// Returns the padded bounding box `lo`/`size`, a Uint8Array `solid` over it (x fastest), the frontal area in cells,
// and `walls`: two words per cell, non-zero where air touches the model. Word 0 has a bit for each of the 18 lattice
// links that hit the model and the distance to the real surface in its top 14 bits (1/4096 cell);
// word 1 is the surface normal as three signed bytes, then a flag for cells near a sharp edge or corner.
import { DIRS } from './lattice.js'

const REACH = 2, EDGE_REACH = 1.3 // cells
const JITTER = [1.71e-4, 2.33e-4, 3.07e-4] // keeps cell centres off exact mesh edges

export function voxelize(pos) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < pos.length; i++) {
    const a = i % 3
    if (pos[i] < min[a]) min[a] = pos[i]
    if (pos[i] > max[a]) max[a] = pos[i]
  }
  const lo = min.map(v => Math.floor(v) - 1)
  const size = max.map((v, a) => Math.floor(v) + 2 - lo[a])
  const stride = [1, size[0], size[0] * size[1]]
  const n = stride[2] * size[2]
  const shell = new Uint8Array(n), votes = new Uint8Array(n)

  for (let a = 0; a < 3; a++) {
    const b = (a + 1) % 3, c = (a + 2) % 3
    const ob = lo[b] + 0.5 + JITTER[b], oc = lo[c] + 0.5 + JITTER[c]
    const wind = new Int16Array(n)
    for (let t = 0; t < pos.length; t += 9) {
      const pa = pos[t + a], qa = pos[t + 3 + a], ra = pos[t + 6 + a]
      const pb = pos[t + b] - ob, qb = pos[t + 3 + b] - ob, rb = pos[t + 6 + b] - ob
      const pc = pos[t + c] - oc, qc = pos[t + 3 + c] - oc, rc = pos[t + 6 + c] - oc
      const area = (qb - pb) * (rc - pc) - (rb - pb) * (qc - pc)
      if (!area) continue
      const b1 = Math.floor(Math.max(pb, qb, rb)), c1 = Math.floor(Math.max(pc, qc, rc))
      for (let k = Math.ceil(Math.min(pc, qc, rc)); k <= c1; k++) {
        for (let j = Math.ceil(Math.min(pb, qb, rb)); j <= b1; j++) {
          const u = ((qb - j) * (rc - k) - (rb - j) * (qc - k)) / area
          const v = ((rb - j) * (pc - k) - (pb - j) * (rc - k)) / area
          const w = 1 - u - v
          if (u < 0 || v < 0 || w < 0) continue
          const hit = u * pa + v * qa + w * ra - lo[a]
          const col = j * stride[b] + k * stride[c]
          shell[col + Math.floor(hit) * stride[a]] = 1
          wind[col + Math.ceil(hit - 0.5) * stride[a]] += Math.sign(area)
        }
      }
    }
    for (let i = 0; i < n; i++) {
      if (Math.floor(i / stride[a]) % size[a]) wind[i] += wind[i - stride[a]]
      if (wind[i]) votes[i]++
    }
  }

  // Flood the outside through non-shell cells; the shell is watertight for 6-connected steps.
  const outside = new Uint8Array(n), stack = [0]
  outside[0] = 1 // the box is padded by one cell, so its corner and whole border are air
  while (stack.length) {
    const i = stack.pop()
    for (let a = 0; a < 3; a++) {
      const p = Math.floor(i / stride[a]) % size[a]
      for (const d of [-1, 1]) {
        const m = i + d * stride[a]
        if (p + d < 0 || p + d >= size[a] || outside[m] || shell[m]) continue
        outside[m] = 1
        stack.push(m)
      }
    }
  }

  // Shell cells are solid if their centre is inside, if they are buried, or if they belong to a sheet thinner than a cell.
  const beside = (set, i) => stride.some(s => set[i - s] || set[i + s])
  const solid = new Uint8Array(n)
  for (let i = 0; i < n; i++) solid[i] = shell[i] ? +(votes[i] >= 2 || !beside(outside, i)) : +!outside[i]
  const thin = []
  for (let i = 0; i < n; i++) {
    if (shell[i] && !solid[i] && !beside(solid, i)) thin.push(i)
  }
  for (const i of thin) solid[i] = 1

  let area = 0
  for (let r = 0; r < n; r += size[0]) if (solid.subarray(r, r + size[0]).includes(1)) area++
  return { lo, size, solid, area, walls: findWalls(pos, lo, size, stride, solid) }
}

function findWalls(pos, lo, size, stride, solid) {
  const n = solid.length, links = new Uint32Array(n)
  const steps = DIRS.flatMap(d => [d, d.map(v => -v)]).map(d => d[0] * stride[0] + d[1] * stride[1] + d[2] * stride[2])
  // Solid cells never lie in the padding, so index offsets from them stay inside the box.
  for (let i = 0; i < n; i++) if (solid[i]) steps.forEach((s, k) => { if (!solid[i - s]) links[i - s] |= 1 << k })

  const best = new Float32Array(n).fill(REACH), normal = new Float32Array(n * 3), stuck = new Uint8Array(n)
  const q = [0, 0, 0], face = [0, 0, 0], from = [0, 0, 0], to = [0, 0, 0]
  // Calls visit(cell, distance, x, y, z) for wall cells closer to a triangle than limit[cell], which never exceeds
  // reach and may shrink on the way; x, y, z is the unit vector from the triangle to the cell.
  const near = (reach, limit, visit) => {
    for (let t = 0; t < pos.length; t += 9) {
      faceNormal(pos, t, face)
      // Bounding sphere: rules out most cells far more cheaply than the exact distance.
      const cx = (pos[t] + pos[t + 3] + pos[t + 6]) / 3, cy = (pos[t + 1] + pos[t + 4] + pos[t + 7]) / 3, cz = (pos[t + 2] + pos[t + 5] + pos[t + 8]) / 3
      let r = 0
      for (let k = t; k < t + 9; k += 3) r = Math.max(r, (pos[k] - cx) ** 2 + (pos[k + 1] - cy) ** 2 + (pos[k + 2] - cz) ** 2)
      r = Math.sqrt(r) + 1e-3 // rounding
      for (let a = 0; a < 3; a++) {
        const u = pos[t + a] - lo[a] - 0.5, v = pos[t + 3 + a] - lo[a] - 0.5, w = pos[t + 6 + a] - lo[a] - 0.5
        from[a] = Math.max(0, Math.ceil(Math.min(u, v, w) - reach))
        to[a] = Math.min(size[a] - 1, Math.floor(Math.max(u, v, w) + reach))
      }
      for (let z = from[2]; z <= to[2]; z++) for (let y = from[1]; y <= to[1]; y++) for (let x = from[0]; x <= to[0]; x++) {
        const i = x + y * stride[1] + z * stride[2]
        if (!links[i]) continue
        const px = x + lo[0] + 0.5, py = y + lo[1] + 0.5, pz = z + lo[2] + 0.5
        if ((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 >= (r + limit[i]) ** 2) continue
        closest(pos, t, px, py, pz, q)
        const dx = px - q[0], dy = py - q[1], dz = pz - q[2], d = Math.sqrt(dx * dx + dy * dy + dz * dz)
        if (d >= limit[i]) continue
        if (d < 0.01) visit(i, d, face[0], face[1], face[2]) // on the surface itself the direction to it is meaningless
        else visit(i, d, dx / d, dy / d, dz / d)
      }
    }
  }
  near(REACH, best, (i, d, x, y, z) => {
    best[i] = d
    normal[i * 3] = x; normal[i * 3 + 1] = y; normal[i * 3 + 2] = z
  })
  // Where the surface turns by more than 45 degrees within reach (an edge, a corner, a part too thin for the grid), or
  // where a second wall faces the first, air must not slip: that is where it separates, and slip has no clear direction.
  const open = new Float32Array(n).fill(EDGE_REACH)
  near(EDGE_REACH, open, (i, d, x, y, z) => {
    const turn = Math.abs(face[0] * normal[i * 3] + face[1] * normal[i * 3 + 1] + face[2] * normal[i * 3 + 2])
    if (turn < 0.7 || x * normal[i * 3] + y * normal[i * 3 + 1] + z * normal[i * 3 + 2] < -0.7) { stuck[i] = 1; open[i] = 0 }
  })
  const walls = new Uint32Array(n * 2), snorm = v => Math.round(v * 127) & 255
  for (let i = 0; i < n; i++) {
    if (!links[i]) continue
    // The normal must point away from the blocked links, whichever way the triangle was wound.
    const toWall = [0, 0, 0]
    DIRS.forEach((d, k) => d.forEach((v, a) => { toWall[a] += v * ((links[i] >> 2 * k & 1) - (links[i] >> 2 * k + 1 & 1)) }))
    if (toWall[0] * normal[i * 3] + toWall[1] * normal[i * 3 + 1] + toWall[2] * normal[i * 3 + 2] > 0) {
      for (let a = 0; a < 3; a++) normal[i * 3 + a] *= -1
    }
    walls[i * 2] = links[i] | Math.round((best[i] < REACH ? best[i] : 3.9) * 4096) << 18
    walls[i * 2 + 1] = snorm(normal[i * 3]) | snorm(normal[i * 3 + 1]) << 8 | snorm(normal[i * 3 + 2]) << 16 | stuck[i] << 24
  }
  return walls
}

function faceNormal(pos, t, out) {
  const ux = pos[t + 3] - pos[t], uy = pos[t + 4] - pos[t + 1], uz = pos[t + 5] - pos[t + 2]
  const vx = pos[t + 6] - pos[t], vy = pos[t + 7] - pos[t + 1], vz = pos[t + 8] - pos[t + 2]
  const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx, l = Math.hypot(x, y, z) || 1
  out[0] = x / l; out[1] = y / l; out[2] = z / l
}

// Closest point to p on the triangle at pos[t] (Ericson, Real-Time Collision Detection, 5.1.5).
function closest(pos, t, px, py, pz, out) {
  const ax = pos[t], ay = pos[t + 1], az = pos[t + 2]
  const ux = pos[t + 3] - ax, uy = pos[t + 4] - ay, uz = pos[t + 5] - az
  const vx = pos[t + 6] - ax, vy = pos[t + 7] - ay, vz = pos[t + 8] - az
  const set = (v, w) => { out[0] = ax + ux * v + vx * w; out[1] = ay + uy * v + vy * w; out[2] = az + uz * v + vz * w }
  const d1 = ux * (px - ax) + uy * (py - ay) + uz * (pz - az), d2 = vx * (px - ax) + vy * (py - ay) + vz * (pz - az)
  if (d1 <= 0 && d2 <= 0) return set(0, 0)
  const uu = ux * ux + uy * uy + uz * uz, uv = ux * vx + uy * vy + uz * vz, vv = vx * vx + vy * vy + vz * vz
  const d3 = d1 - uu, d4 = d2 - uv, d5 = d1 - uv, d6 = d2 - vv
  if (d3 >= 0 && d4 <= d3) return set(1, 0)
  const vc = d1 * d4 - d3 * d2
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return set(d1 / (d1 - d3), 0)
  if (d6 >= 0 && d5 <= d6) return set(0, 1)
  const vb = d5 * d2 - d1 * d6
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return set(0, d2 / (d2 - d6))
  const va = d3 * d6 - d5 * d4
  if (va <= 0 && d4 >= d3 && d5 >= d6) { const w = (d4 - d3) / (d4 - d3 + d5 - d6); return set(1 - w, w) }
  const sum = va + vb + vc
  set(vb / sum, vc / sum)
}
