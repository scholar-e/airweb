// bun test
import { test, expect } from 'bun:test'
import { steady } from './average.js'

const flat = [[0.6, 0.004], [0.6, 0.002], [0.601, 0.001], [0.6, 0.003]]
test('needs four lengths of air', () => expect(steady(flat.slice(1))).toBe(false))
test('small lift is judged against drag, not against itself', () => expect(steady(flat)).toBe(true))
test('drifting drag or lift is not steady', () => {
  expect(steady([[0.60, 0], [0.61, 0], [0.62, 0], [0.63, 0]])).toBe(false)
  expect(steady([[0.6, 0.30], [0.6, 0.32], [0.6, 0.33], [0.6, 0.34]])).toBe(false)
})
test('an early swing is forgotten', () => expect(steady([[0.9, 0.5], ...flat])).toBe(true))
