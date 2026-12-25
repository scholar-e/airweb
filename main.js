import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { Sim, U, BYTES_PER_CELL } from './sim.js'
import { steady } from './average.js'
import { Renderer } from './render.js'
import { loadFile, samples } from './models.js'

const AIR = { density: 1.225, viscosity: 1.48e-5 }
const GRIDS = { Draft: [128, 64, 64], Standard: [192, 96, 96], High: [320, 160, 160], Ultra: [512, 256, 256] }
const RENDER = {
  Low: { scale: 0.6, raySteps: 60, streaks: 15000 },
  Medium: { scale: 1, raySteps: 140, streaks: 50000 },
  High: { scale: 1.5, raySteps: 400, streaks: 150000 },
}
const GPU_MS = { settle: 30, play: 12, turn: 8 } // time budget per frame; steps per frame adapt to it. Turning anything comes first.
const PLAY_FRAMES = 60 // once settled, wind takes at least this many frames to pass the model, so it can be followed

const $ = id => document.getElementById(id)
const num = id => $(id).valueAsNumber || 0
let errorUntil = 0
function say(text, error = false) {
  if (!error && performance.now() < errorUntil) return // progress must not wipe an error before it is read
  errorUntil = error ? performance.now() + 10000 : 0
  $('message').textContent = text
  $('message').className = error ? 'error' : ''
}

// placed: the model as drawn. tested: the model as the air feels it, null until the first voxels for it arrive.
let device, sim, renderer, model, placed, tested, paused = false, failed = false
let stepsPerFrame = 4, lastMs = 0, lastBudget = GPU_MS.settle, sums, rate = 0
let viewTurned = -Infinity, modelTurned = -Infinity // when, for GPU_MS.turn

const canvas = $('view')
const camera = new THREE.PerspectiveCamera(35, 1, 1, 10000)
camera.coordinateSystem = THREE.WebGPUCoordinateSystem
const controls = new OrbitControls(camera, canvas)
controls.enableDamping = true
controls.addEventListener('change', () => { viewTurned = performance.now() })

function fail(text) { // the first error is the cause, later ones only follow from it
  if (!failed) say(text, true)
  failed = true
}

async function start() {
  if (!navigator.gpu) return fail('This browser has no WebGPU. Use a current Chrome, Edge, Safari or Firefox; the page must be served over https or localhost.')
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) return fail('WebGPU found no usable graphics card. Check that hardware acceleration is on in the browser settings.')
  const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits
  device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } })
  device.lost.then(({ message }) => fail(`The graphics card stopped responding. Reload the page and pick a lower simulation quality. ${message}`))
  device.addEventListener('uncapturederror', e => { console.error(e.error); fail(`Graphics error: ${e.error.message}`) })

  for (const [name, d] of Object.entries(GRIDS)) {
    const cells = d[0] * d[1] * d[2], bytes = cells * BYTES_PER_CELL
    const option = new Option(`${name} (${(cells / 1e6).toFixed(1)}M)`, name)
    option.disabled = bytes > Math.min(maxBufferSize, maxStorageBufferBindingSize)
    $('grid').add(option)
  }
  $('grid').value = 'Standard'
  renderer = new Renderer(device, canvas)
  renderer.streakCount = RENDER[$('render').value].streaks
  await makeSim()
  if (model) showModel()
  else useModel(samples.ahmed(), 'Car', true)
  requestAnimationFrame(frame)
}

async function makeSim() {
  const old = sim
  sim = tested = null
  old?.destroy()
  device.pushErrorScope('out-of-memory')
  const next = new Sim(device, GRIDS[$('grid').value])
  renderer.setSim(next)
  if (await device.popErrorScope()) {
    next.destroy()
    if ($('grid').value === 'Draft') return fail('Not enough graphics memory. Close other tabs or apps and reload.')
    $('grid').value = 'Draft'
    await makeSim()
    return say('Not enough graphics memory for that quality, so the simulation is back on Draft.', true)
  }
  sim = next
  stepsPerFrame = 4
}

function useModel(next, name, ground) {
  model = next
  $('name').textContent = `${name}, ${(model.positions.length / 9).toLocaleString()} triangles.${model.guessed ? ' This format has no units: check the longest side.' : ''}`
  $('length').value = +model.longest.toPrecision(4)
  setAngle('pitch', 0)
  setAngle('yaw', model.yaw)
  setAngle('roll', model.roll)
  $('ground').checked = ground
  worker.postMessage({ positions: model.positions })
  if (sim) showModel() // otherwise the grid is being rebuilt and will pick the model up
}

function setAngle(id, degrees) {
  $(id).value = $(id).previousElementSibling.value = degrees
}

function showModel() {
  tested = placed = null
  renderer.setMesh(model)
  renderer.resetStreaks(renderer.streakCount)
  place()
  resetCamera()
}

// Voxelizing happens in a worker, one job at a time. While one runs only the newest request is kept.
const worker = new Worker(new URL('./voxelize.worker.js', import.meta.url), { type: 'module' })
let running, waiting
worker.onerror = e => { console.error(e); fail(`The model could not be prepared. ${e.message ?? ''}`) }
worker.onmessage = ({ data: vox }) => {
  const job = running
  running = null
  if (job.sim === sim && job.model === model) {
    const fresh = !tested
    sim.setSolid(vox)
    sim.setRoad(job.road)
    if (fresh) sim.steps = 0 // turning keeps the air: it adapts from where it was
    tested = { ...job.pose, area: vox.area }
    setAir()
  }
  if (waiting) voxelizeNext(waiting)
}
function voxelizeNext(job) {
  waiting = null
  running = job
  worker.postMessage({ matrix: job.pose.matrix.elements })
}

// Rotates and scales the model into the grid. The view follows at once, the air as soon as the new voxels are ready.
function place() {
  if (!sim || !model) return
  const [NX, NY, NZ] = sim.dims, rad = Math.PI / 180, road = $('ground').checked
  const turn = new THREE.Matrix4().makeRotationZ(-num('pitch') * rad)
    .multiply(new THREE.Matrix4().makeRotationY(num('yaw') * rad))
    .multiply(new THREE.Matrix4().makeRotationX(num('roll') * rad))
  const p = model.positions, m = turn.elements, lo = [0, 0, 0], hi = [0, 0, 0]
  for (let a = 0; a < 3; a++) {
    const x = m[a], y = m[4 + a], z = m[8 + a]
    let min = Infinity, max = -Infinity
    for (let i = 0; i < p.length; i += 3) {
      const q = x * p[i] + y * p[i + 1] + z * p[i + 2]
      if (q < min) min = q
      if (q > max) max = q
    }
    lo[a] = min
    hi[a] = max
  }
  // Leave room for the wake and keep the blocked share of the cross-section under 7 %.
  const e = new THREE.Vector3(...hi).sub(new THREE.Vector3(...lo)).clampScalar(1e-9, Infinity)
  const scale = Math.min(0.35 * NX / e.x, 0.5 * NY / e.y, 0.5 * NZ / e.z, Math.sqrt(0.07 * NY * NZ / (e.y * e.z)))
  const min = new THREE.Vector3(0.2 * NX, road ? 0 : (NY - e.y * scale) / 2, (NZ - e.z * scale) / 2)
  const size = e.clone().multiplyScalar(scale), center = min.clone().addScaledVector(size, 0.5)
  const matrix = new THREE.Matrix4().makeTranslation(min.x - lo[0] * scale, min.y - lo[1] * scale, min.z - lo[2] * scale)
    .multiply(turn).scale(new THREE.Vector3(scale, scale, scale))
  const pad = 0.3 * Math.max(size.y, size.z)
  const clampTo = (x, hi) => Math.min(Math.max(x, 2), hi - 2)
  if (placed) { // the size in the tunnel depends on the angle: keep the model still on screen and let the tunnel move
    for (const v of [controls.target, camera.position]) v.sub(placed.center).multiplyScalar(scale / placed.scale).add(center)
  }
  placed = {
    matrix, scale, center, radius: size.length() / 2,
    cells: model.extent * scale,
    seed: {
      lo: [0, clampTo(min.y - pad, NY), clampTo(min.z - pad, NZ)],
      hi: [0, clampTo(min.y + size.y + pad, NY), clampTo(min.z + size.z + pad, NZ)],
    },
  }
  const job = { sim, model, road, pose: placed }
  if (running) waiting = job
  else voxelizeNext(job)
}

function setAir() {
  if (!sim || !tested) return
  const re = Math.max(num('speed'), 0.01) * Math.max(num('length'), 0.001) / AIR.viscosity
  sim.setViscosity(U * tested.cells / re)
  $('re').textContent = re.toExponential(1).replace('e+', 'e')
  sums = { n: 0, x: 0, y: 0, marks: [], start: sim.steps, from: sim.steps + 1.5 * sim.dims[0] / U }
}

function resetCamera() {
  const [NX, NY] = sim.dims
  controls.target.copy(placed.center).add(new THREE.Vector3(NX * 0.13, 0, 0))
  camera.position.copy(controls.target).add(new THREE.Vector3(-NX * 0.42, NY * 0.5, NX * 0.72))
}

function report([x, y]) {
  const q = 0.5 * U * U * tested.area
  const through = sim.dims[0] / U
  if (sim.steps > sums.from) { sums.n++; sums.x += x / q; sums.y += y / q }
  const cd = sums.n ? sums.x / sums.n : x / q, cl = sums.n ? sums.y / sums.n : y / q
  const cell = Math.max(num('length'), 0.001) / tested.cells
  const area = tested.area * cell * cell
  const newtons = c => {
    const f = c * 0.5 * AIR.density * num('speed') ** 2 * area
    return `${Math.abs(f) >= 100 ? f.toFixed(0) : f.toPrecision(3)} N`
  }
  $('cd').textContent = cd.toFixed(3)
  $('cl').textContent = cl.toFixed(3)
  $('drag').textContent = newtons(cd)
  $('lift').textContent = newtons(cl)
  $('area').textContent = `${area.toPrecision(3)} m²`
  $('rate').textContent = rate >= 1000 ? `${(rate / 1000).toFixed(1)} billion` : `${rate.toFixed(0)} million`
  const passes = (sim.steps - sums.from) / through, settling = (sim.steps - sums.start) / (sums.from - sums.start)
  if (passes >= sums.marks.length + 1) sums.marks.push([cd, cl])
  if (paused || failed) return
  say(passes < 0 ? `Flow settling, ${Math.round(100 * settling)} %` : `Averaged over ${passes.toFixed(1)} tunnel lengths of air`)
}

let busy = false, lastDrawn = 0
async function frame() {
  if (failed) return
  requestAnimationFrame(frame)
  if (busy || !sim || !placed) return
  busy = true
  try {
    const quality = RENDER[$('render').value]
    const ratio = Math.min(devicePixelRatio, 2) * quality.scale
    const limit = device.limits.maxTextureDimension2D
    canvas.width = Math.min(limit, Math.max(1, Math.round(canvas.clientWidth * ratio)))
    canvas.height = Math.min(limit, Math.max(1, Math.round(canvas.clientHeight * ratio)))
    camera.aspect = canvas.width / canvas.height
    camera.updateProjectionMatrix()
    // The view glides to a stop in about 0.2 s. Damping is per update, so it has to follow the frame rate.
    const drawn = performance.now()
    controls.dampingFactor = 1 - Math.exp((lastDrawn - drawn) / 50)
    lastDrawn = drawn
    controls.update()
    camera.updateMatrixWorld()

    const current = sim, settled = tested && sim.steps > sums.from
    const now = performance.now(), viewTurning = now - viewTurned < 250, modelTurning = now - modelTurned < 250
    const budget = viewTurning || modelTurning ? GPU_MS.turn : settled ? GPU_MS.play : GPU_MS.settle
    stepsPerFrame = Math.max(2, stepsPerFrame * Math.min(1, budget / lastBudget)) // a drag must not start with slow frames
    lastBudget = budget
    // Where even two steps would make the view stutter, the air waits until it has been turned.
    const most = 2 * Math.round(stepsPerFrame / 2)
    const resting = tested && $('rest').checked && steady(sums.marks)
    const hold = paused || resting || !tested || (viewTurning && most === 2 && lastMs > 2 * budget)
    // Resting, smoke drifts through the last solved air as fast as it does while playing.
    const drift = resting && !paused ? tested.cells / PLAY_FRAMES : 0
    const steps = hold ? 0 : settled ? Math.min(most, 2 * Math.ceil(tested.cells / U / PLAY_FRAMES / 2)) : most
    const encoder = device.createCommandEncoder()
    if (steps) current.encode(encoder, steps)
    renderer.encode(encoder, camera, {
      show: Object.fromEntries(['streaks', 'vortices', 'pressure', 'slice'].map(k => [k, $(k).checked])),
      sliceZ: num('sliceZ'), raySteps: quality.raySteps, pose: placed, cells: steps * U || drift, solved: steps > 0, road: $('ground').checked,
    })
    const t = performance.now()
    device.queue.submit([encoder.finish()])
    const force = steps ? current.readForce() : null
    force?.catch(() => {}) // handled where it is awaited below, but it can fail before that
    await device.queue.onSubmittedWorkDone()
    if (drift && !paused) {
      say(`Average is steady over ${sums.marks.length} tunnel lengths of air. Solver resting.`)
      $('rate').textContent = 'Resting'
    }
    if (!steps) return
    const ms = Math.max(performance.now() - t, 0.5)
    lastMs = ms
    const [X, Y, Z] = current.dims
    if (steps === most) rate += (X * Y * Z * steps / ms / 1000 - rate) * 0.1 // idle time would dilute it
    // Kept unrounded: 2 * 1.3 would round back to 2 and never grow.
    if (steps === most || ms > budget) stepsPerFrame = Math.min(200, Math.max(2, Math.min(stepsPerFrame, steps + 1) * Math.min(1.3, Math.max(0.7, budget / ms))))
    const f = await force
    if (f && current === sim && tested) report(f)
  } catch (e) {
    // Switching quality destroys buffers a frame may still be reading; anything else is real.
    if (e.name !== 'AbortError') { console.error(e); fail(e.message) }
  } finally { busy = false }
}

async function open(file) {
  if (!file || failed) return
  errorUntil = 0
  say(`Reading ${file.name}…`)
  try { useModel(await loadFile(file), file.name, false) } catch (e) { console.error(e); say(`Could not open ${file.name}. ${e.message}`, true) }
}

$('open').onclick = () => $('file').click()
$('file').onchange = e => { open(e.target.files[0]); e.target.value = '' }
const stage = $('stage')
addEventListener('dragover', e => { e.preventDefault(); stage.classList.add('drop') })
addEventListener('dragleave', e => { if (!e.relatedTarget) stage.classList.remove('drop') })
addEventListener('drop', e => { e.preventDefault(); stage.classList.remove('drop'); open(e.dataTransfer.files[0]) })
for (const b of document.querySelectorAll('[data-sample]')) {
  b.onclick = () => useModel(samples[b.dataset.sample](), b.textContent, b.dataset.sample === 'ahmed')
}
for (const id of ['pitch', 'yaw', 'roll']) {
  const turnTo = e => {
    if (e.target.value === '') return // halfway through typing
    for (const other of [$(id), $(id).previousElementSibling]) if (other !== e.target) other.value = e.target.value
    modelTurned = performance.now()
    place()
  }
  $(id).oninput = $(id).previousElementSibling.oninput = turnTo
}
$('ground').onchange = () => { // the model jumps to another height, away from its old wake
  tested = null
  renderer?.resetStreaks(renderer.streakCount)
  place()
}
$('restart').onclick = () => {
  if (!tested) return
  sim.steps = 0
  renderer.resetStreaks(renderer.streakCount)
  setAir()
}
for (const id of ['speed', 'length']) $(id).onchange = setAir
$('grid').onchange = async () => {
  $('grid').disabled = true
  await makeSim()
  $('grid').disabled = false
  if (sim && model) showModel()
}
$('render').onchange = () => renderer?.resetStreaks(RENDER[$('render').value].streaks)
$('pause').onclick = () => {
  paused = !paused
  $('pause').textContent = paused ? 'Resume' : 'Pause'
  if (paused) say('Paused')
}

start().catch(e => { console.error(e); fail(e.message) })
