// Poses the current model and voxelizes it off the page's thread, so turning a large model never blocks drawing.
import { voxelize } from './voxelize.js'

let model
onmessage = ({ data }) => {
  if (data.positions) return void (model = data.positions)
  const m = data.matrix, pos = new Float32Array(model.length) // column-major 4x4: model space to grid cells
  for (let i = 0; i < pos.length; i += 3) {
    const x = model[i], y = model[i + 1], z = model[i + 2]
    for (let a = 0; a < 3; a++) pos[i + a] = m[a] * x + m[4 + a] * y + m[8 + a] * z + m[12 + a]
  }
  const vox = voxelize(pos)
  postMessage(vox, [vox.solid.buffer, vox.walls.buffer])
}
