// bun test
import { test, expect } from 'bun:test'
import { voxelize } from './voxelize.js'

function box(x0, y0, z0, x1, y1, z1, flip = false) {
  const v = i => [i & 1 ? x1 : x0, i & 2 ? y1 : y0, i & 4 ? z1 : z0]
  const quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]
  return quads.flatMap(([a, b, c, d]) => flip ? [a, c, b, a, d, c] : [a, b, c, a, c, d]).flatMap(v)
}
const run = p => { const r = voxelize(new Float32Array(p)); return { ...r, count: r.solid.reduce((a, b) => a + b, 0) } }

test('closed box fills exactly', () => {
  const r = run(box(5, 5, 5, 15, 11, 13))
  expect(r.count).toBe(10 * 6 * 8)
  expect(r.area).toBe(6 * 8)
})
test('inside-out box is the same', () => expect(run(box(5, 5, 5, 15, 11, 13, true)).count).toBe(480))
test('overlapping parts and inner surfaces stay solid', () => {
  expect(run([...box(5, 5, 5, 15, 11, 13), ...box(10, 5, 5, 20, 11, 13), ...box(7, 7, 7, 9, 9, 9, true)]).count).toBe(15 * 6 * 8)
})
test('zero-thickness sheet becomes a one-cell wall', () => {
  const r = run([5.3, 5, 5, 5.3, 11, 5, 5.3, 11, 13, 5.3, 5, 5, 5.3, 11, 13, 5.3, 5, 13])
  expect(r.count).toBe(6 * 8)
})
test('open container is not filled', () => {
  expect(run(box(5, 5, 5, 25, 25, 25).slice(18)).count).toBeLessThan(20 ** 3 / 2) // -x face removed
})
test('wall data points from the true surface to the cell', () => {
  const r = run(box(5.3, 5, 5, 15, 11, 13)) // -x face at 5.3: cell 5 is solid (centre 5.5), cell 4 is 0.8 away
  const at = (x, y, z) => x - r.lo[0] + r.size[0] * (y - r.lo[1] + r.size[1] * (z - r.lo[2]))
  const [w, n] = r.walls.subarray(at(4, 8, 8) * 2)
  expect((w >>> 18) / 4096).toBeCloseTo(0.8, 3)
  expect(n).toBe(129) // (-1, 0, 0) as signed bytes
  expect(w & 1).toBe(1) // the +x link hits
  expect(w & 2).toBe(0) // the -x link does not
  expect(r.walls[at(3, 8, 8) * 2]).toBe(0)
})
test('a face lying exactly on cell centres still gets an outward normal', () => {
  for (const flip of [false, true]) {
    const r = run(box(5.5, 5, 5, 15.5, 11, 13, flip))
    for (let i = 0; i < r.solid.length; i++) {
      const [w, n] = r.walls.subarray(i * 2)
      if (w & 1 && !(w & 2)) expect(n << 24 >> 24).toBeLessThan(0) // wall ahead in +x: normal points to -x
      if (w & 2 && !(w & 1)) expect(n << 24 >> 24).toBeGreaterThan(0)
    }
  }
})
test('cells near edges and corners are marked, open faces are not', () => {
  const r = run([...box(5.3, 5.3, 5.3, 35.3, 15.3, 25.3), ...box(20.3, 15.3, 5.3, 35.3, 30.3, 25.3)]) // a step
  const marked = (x, y, z) => r.walls[(x - r.lo[0] + r.size[0] * (y - r.lo[1] + r.size[1] * (z - r.lo[2]))) * 2 + 1] >>> 24
  expect(marked(12, 15, 15)).toBe(0) // middle of the tread
  expect(marked(5, 15, 15)).toBe(1) // its outer edge
  expect(marked(19, 15, 15)).toBe(1) // where it meets the riser
})
