// marks: running averages [drag, lift], one per tunnel length of air. Steady when neither has moved by more than 1 % of
// the larger of the two over the last three lengths.
export function steady(marks) {
  if (marks.length < 4) return false
  const recent = marks.slice(-4), size = Math.max(...marks.at(-1).map(Math.abs))
  return [0, 1].every(a => {
    const v = recent.map(m => m[a])
    return Math.max(...v) - Math.min(...v) <= 0.01 * size
  })
}
