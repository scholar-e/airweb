// D3Q19 lattice Boltzmann on WebGPU: regularised collision, Smagorinsky LES, 38 bytes per cell.
//
// Memory: one copy of the populations, streamed in place (Esoteric Pull, Lehmann 2022), stored as 16-bit floats.
// Two halves share a u32, which would normally race. Cell x is therefore paired with cell x + NX/2: that pairing
// survives every periodic lattice shift, so each word is read and written by exactly one invocation, and both
// cells are computed together as the lanes of a vec2f. Needs no optional GPU features.
import { DIRS } from './lattice.js'

export const U = 0.1 // inflow speed, cells per step
export const BYTES_PER_CELL = 38
const BALANCE = 32 // steps between corrections of the air the walls leak
const SPONGE = 0.12 // last fraction of the tunnel with raised viscosity, so vortices do not reflect off the outlet

const each = f => DIRS.map((d, k) => f(k, d)).join('\n')
const signed = (d, v) => d ? `${d > 0 ? '+' : '-'}${v}` : ''
const add = terms => terms.filter(Boolean).map(t => /^[+-]/.test(t) ? t : '+' + t).join('').replace(/^\+/, '') // WGSL has no unary plus
const sum = f => add(DIRS.map((d, k) => f(k, d)))

const wgsl = ([NX, NY, NZ]) => /* wgsl */`
const H = ${NX / 2}u; const NY = ${NY}u; const NZ = ${NZ}u; const NP = ${NX / 2 * NY * NZ}u;
const S = 32768.0; // populations are stored as (f - weight) * S to use the f16 range
const ONE = vec2f(1);
override ODD: bool = false;
override MEASURE: bool = false;
struct Params { lo: vec4i, size: vec4i, tau: f32, road: u32, links: f32 }
// lo, size: box covered by walls. links: total weight of all blocked links.
struct Wall { force: array<atomic<i32>, 3>, mass: atomic<i32>, bleed: f32 }
@group(0) @binding(0) var<storage, read_write> f: array<u32>;
@group(0) @binding(1) var<storage, read> solid: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> wall_: Wall;
@group(0) @binding(4) var macro_: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<storage, read> walls: array<vec2u>; // see voxelize.js

fn wallAt(id: vec3u) -> vec2u {
  let r = vec3i(id) - params.lo.xyz;
  if (any(r < vec3i(0)) || any(r >= params.size.xyz)) { return vec2u(0); }
  return walls[r.x + params.size.x * (r.y + params.size.y * r.z)];
}

fn isSolid(p: u32) -> vec2<bool> {
  let bits = solid[p >> 4u] >> ((p & 15u) * 2u);
  return vec2<bool>((bits & 1u) != 0u, (bits & 2u) != 0u);
}
fn fetch(i: u32) -> vec2f { return unpack2x16float(f[i]) / S; }
fn save(i: u32, v: vec2f) { f[i] = pack2x16float(clamp(v * S, vec2f(-65000), vec2f(65000))); }

struct Cell { p: u32, wrap: bool, b: array<u32, 9> }
fn locate(id: vec3u) -> Cell {
  var c: Cell;
  c.wrap = id.x == H - 1u;
  let x0 = id.x; let x1 = select(id.x + 1u, 0u, c.wrap);
  let y0 = id.y * H; let y1 = select(id.y + 1u, 0u, id.y == NY - 1u) * H; let ym = select(id.y - 1u, NY - 1u, id.y == 0u) * H;
  let z0 = id.z * H * NY; let z1 = select(id.z + 1u, 0u, id.z == NZ - 1u) * H * NY; let zm = select(id.z - 1u, NZ - 1u, id.z == 0u) * H * NY;
  c.p = x0 + y0 + z0;
  ${each((k, d) => `c.b[${k}] = x${d[0]} + y${d[1] < 0 ? 'm' : d[1]} + z${d[2] < 0 ? 'm' : d[2]} + select(${1 + 2 * k}u, ${2 + 2 * k}u, ODD) * NP;`)}
  return c;
}
// Crossing the middle of the tunnel swaps the two lanes.
fn lanes(v: vec2f, swap: bool) -> vec2f { return select(v, v.yx, swap); }

struct Pops { r: vec2f, p: array<vec2f, 9>, m: array<vec2f, 9> }
fn load(c: Cell) -> Pops {
  var q: Pops;
  q.r = fetch(c.p);
  ${each((k, d) => `q.p[${k}] = fetch(c.p + select(${2 + 2 * k}u, ${1 + 2 * k}u, ODD) * NP); q.m[${k}] = lanes(fetch(c.b[${k}]), ${d[0] ? 'c.wrap' : 'false'});`)}
  return q;
}
fn store(c: Cell, q: Pops) {
  save(c.p, q.r);
  ${each((k, d) => `save(c.b[${k}], lanes(q.p[${k}], ${d[0] ? 'c.wrap' : 'false'})); save(c.p + select(${2 + 2 * k}u, ${1 + 2 * k}u, ODD) * NP, q.m[${k}]);`)}
}
struct Moments { d: vec2f, x: vec2f, y: vec2f, z: vec2f } // density - 1, momentum
fn moments(q: Pops) -> Moments {
  var o: Moments;
  o.d = q.r + ${sum(k => `q.p[${k}]+q.m[${k}]`)};
  ${['x', 'y', 'z'].map((n, a) => `o.${n} = ${sum((k, d) => signed(d[a], `(q.p[${k}]-q.m[${k}])`))};`).join('\n')}
  return o;
}
struct Stress { xx: vec2f, yy: vec2f, zz: vec2f, xy: vec2f, xz: vec2f, yz: vec2f }
// Recursive regularisation: equilibrium plus k times the non-equilibrium stress, both expanded to the third-order
// Hermite terms D3Q19 can carry. Stopping at second order lets 3-cell shear waves grow out of nothing at high Re.
fn compose(d: vec2f, x: vec2f, y: vec2f, z: vec2f, s: Stress, k: vec2f) -> Pops {
  var q: Pops;
  let rho = ONE + d;
  let base = d - 1.5 * rho * (x * x + y * y + z * z) - 1.5 * k * (s.xx + s.yy + s.zz);
  q.r = base / 3.0;
  ${['xy', 'xz', 'yx', 'yz', 'zx', 'zy'].map(([a, b]) => // third moment <a b b>
    `let ${a + b + b} = 9.0 * (rho * ${a} * ${b} * ${b} + k * (2.0 * ${b} * s.${[a, b].sort().join('')} + ${a} * s.${b + b}));`).join('\n')}
  ${each((k, d) => {
    const w = k < 3 ? '1.0 / 18.0' : '1.0 / 36.0'
    const ax = ['x', 'y', 'z'].filter((_, a) => d[a])
    const third = ax.length > 1
      ? add(ax.map((a, i) => signed(d['xyz'.indexOf(a)], a + ax[1 - i] + ax[1 - i])))
      : `(${['x', 'y', 'z'].filter(b => b !== ax[0]).map(b => '-' + ax[0] + b + b).join('')})`
    const cross = ax.length > 1 ? `${d.includes(-1) ? '-' : '+'} 2.0 * s.${ax.join('')}` : ''
    return `{ let cu = ${add(d.map((v, a) => signed(v, 'xyz'[a])))};
      let even = base + 4.5 * (rho * cu * cu + k * (${ax.map(a => `s.${a}${a}`).join('+')} ${cross}));
      let odd = 3.0 * rho * cu + ${third};
      q.p[${k}] = ${w} * (even + odd); q.m[${k}] = ${w} * (even - odd); }`
  })}
  return q;
}

@compute @workgroup_size(32, 2, 1) fn init(@builtin(global_invocation_id) id: vec3u) {
  let c = locate(id);
  let air = select(ONE, vec2f(0), isSolid(c.p));
  store(c, compose(vec2f(0), ${U} * air, vec2f(0), vec2f(0), Stress(), vec2f(0)));
}

@compute @workgroup_size(32, 2, 1) fn step(@builtin(global_invocation_id) id: vec3u) {
  let c = locate(id);
  let wall = isSolid(c.p);
  if (all(wall)) { return; }
  var q = load(c);
  let road = params.road != 0u && id.y == 0u;
  if (road) { // rolling road: bounce-back off a floor moving with the wind
    ${each((k, d) => d[1] ? (([to, from]) => `q.${to}[${k}] = q.${from}[${k}] ${signed(d[0] * d[1], (U * 6 / 36).toFixed(6))};`)(d[1] > 0 ? ['p', 'm'] : ['m', 'p']) : '')}
  }
  let m = moments(q);
  var d = m.d;
  let inv = ONE / (ONE + d);
  let lim = vec2f(0.4);
  var x = clamp(m.x * inv, -lim, lim); var y = clamp(m.y * inv, -lim, lim); var z = clamp(m.z * inv, -lim, lim);
  let rho = ONE + d;
  var s: Stress;
  ${[0, 1, 2].map(a => { const n = 'xyz'[a]; return `s.${n}${n} = ${sum((k, e) => e[a] && `q.p[${k}]+q.m[${k}]`)} - d / 3.0 - rho * ${n} * ${n};` }).join('\n')}
  ${[[0, 1], [0, 2], [1, 2]].map(([a, b]) => `s.${'xyz'[a]}${'xyz'[b]} = ${sum((k, e) => e[a] && e[b] && signed(e[a] * e[b], `(q.p[${k}]+q.m[${k}])`))} - rho * ${'xyz'[a]} * ${'xyz'[b]};`).join('\n')}
  let mag = sqrt(s.xx * s.xx + s.yy * s.yy + s.zz * s.zz + 2.0 * (s.xy * s.xy + s.xz * s.xz + s.yz * s.yz));
  let gx = vec2f(f32(id.x), f32(id.x + H)) / ${NX - 1}.0;
  let sponge = max(vec2f(0), (gx - ${1 - SPONGE}) / ${SPONGE});
  let tau0 = params.tau + 0.3 * sponge * sponge;
  let tau = 0.5 * (tau0 + sqrt(tau0 * tau0 + 0.7642 * mag * inv)); // Smagorinsky, constant 0.173
  var k = ONE - ONE / tau;

  // Open tunnel: wind enters at x = 0; the other faces hold ambient pressure and let air pass either way.
  let side = (id.y == 0u && !road) || id.y == NY - 1u || id.z == 0u || id.z == NZ - 1u;
  let inlet = vec2<bool>(id.x == 0u, false);
  let face = vec2<bool>(side || id.x == 0u, side || id.x == H - 1u);
  d = select(d, vec2f(0), face);
  k = select(k, vec2f(0), face);
  x = select(x, vec2f(${U}), inlet); y = select(y, vec2f(0), inlet); z = select(z, vec2f(0), inlet);

  var o = compose(d, x, y, z, s, k);
  let w0 = wallAt(id); let w1 = wallAt(id + vec3u(H, 0, 0));
  if ((w0.x | w1.x) != 0u) {
    // Plain bounce-back means no slip at the voxel staircase. Give each blocked link the velocity the air has where
    // the link is cut instead: linear between the cell and the real surface, where the air slips at a speed chosen
    // so that a mixing-length layer carries the Werner-Wengle wall stress. Resolved flow (y+ < 11.8) gets no slip
    // back. The solver's own eddy viscosity must stay out of this: it reacts to the slip and the pair oscillates.
    let links = vec2u(w0.x, w1.x);
    let dist = max(vec2f(links >> vec2u(18u)) / 4096.0, vec2f(0.25));
    let n0 = unpack4x8snorm(w0.y); let n1 = unpack4x8snorm(w1.y);
    let nx = vec2f(n0.x, n1.x); let ny = vec2f(n0.y, n1.y); let nz = vec2f(n0.z, n1.z);
    let un = x * nx + y * ny + z * nz;
    let tx = x - un * nx; let ty = y - un * ny; let tz = z - un * nz;
    let ut = sqrt(tx * tx + ty * ty + tz * tz) + 1e-9;
    let nu = (params.tau - 0.5) / 3.0;
    let turbulent = pow(ut / 8.3 * pow(nu / dist, vec2f(1.0 / 7.0)), vec2f(7.0 / 4.0));
    let laminar = nu * ut / dist;
    let stress = select(laminar, turbulent, laminar * dist * dist > vec2f(139.5 * nu * nu));
    let slip = select(vec2f(0), clamp(ONE - stress * dist / ((nu + 0.41 * sqrt(stress) * dist) * ut), vec2f(0), ONE), stress > laminar);
    // In a tight pocket slip feeds itself and drove jets of 6 times the wind. Air passing a body rarely exceeds twice the
    // wind, so fade slip out from 1.7 to 2.2 times. (Limiting total pressure instead reacts to sound waves and adds noise.)
    let speed2 = (x * x + y * y + z * z) * ${1 / U ** 2};
    let grip = clamp((5.0 - speed2) / 2.0, vec2f(0), ONE);
    let stuck = vec2<bool>(w0.y >= 0x1000000u, w1.y >= 0x1000000u);
    var F = vec3f(0);
    var taken = 0.0;
    ${each((k, d) => [1, -1].map(sg => {
      const c = d.map(v => v * sg), [out, back] = sg > 0 ? ['p', 'm'] : ['m', 'p']
      const dot = v => add(c.map((e, a) => signed(e, v[a])))
      return `{ let hit = vec2f((links >> vec2u(${2 * k + (sg < 0)}u)) & vec2u(1u));
      let share = clamp(ONE + 0.5 * (${dot(['nx', 'ny', 'nz'])}) / dist, -ONE, ONE);
      let along = select(mix(slip, ONE, share), vec2f(0), stuck) * grip * (${dot(['tx', 'ty', 'tz'])});
      if (MEASURE) { F += vec3f(${c.join(', ')}) * dot(hit, o.${out}[${k}] + q.${back}[${k}]); }
      let change = hit * (rho * along - wall_.bleed) * ${k < 3 ? '6.0 / 18.0' : '6.0 / 36.0'};
      o.${out}[${k}] -= change; taken += dot(change, ONE); }`
    }).join('\n'))}
    atomicAdd(&wall_.mass, i32(round(taken * 65536.0)));
    if (MEASURE) {
      let v = vec3i(round(F * ${2 ** 20}.0));
      atomicAdd(&wall_.force[0], v.x); atomicAdd(&wall_.force[1], v.y); atomicAdd(&wall_.force[2], v.z);
    }
  }
  // A solid lane writes back what it read, which is exactly bounce-back for its neighbours.
  o.r = select(o.r, q.r, wall);
  ${each(k => `o.p[${k}] = select(o.p[${k}], q.m[${k}], wall); o.m[${k}] = select(o.m[${k}], q.p[${k}], wall);`)}
  store(c, o);
}

// Slip along a voxel staircase adds or removes a little air overall. Spread the opposite over the whole surface.
@compute @workgroup_size(1) fn balance() {
  wall_.bleed += 0.5 * f32(atomicExchange(&wall_.mass, 0)) / (65536.0 * ${BALANCE}.0 * params.links);
}

// Velocity / inflow speed in rgb, pressure coefficient in a.
@compute @workgroup_size(32, 2, 1) fn publish(@builtin(global_invocation_id) id: vec3u) {
  let c = locate(id);
  let air = select(ONE, vec2f(0), isSolid(c.p));
  let m = moments(load(c));
  let v = air / (ONE + m.d) / ${U};
  let cp = air * m.d * ${2 / 3 / U ** 2};
  textureStore(macro_, id, vec4f(m.x.x * v.x, m.y.x * v.x, m.z.x * v.x, cp.x));
  textureStore(macro_, id + vec3u(H, 0, 0), vec4f(m.x.y * v.y, m.y.y * v.y, m.z.y * v.y, cp.y));
}
`

export class Sim {
  constructor(device, dims) {
    const [NX, NY, NZ] = dims
    this.device = device
    this.dims = dims
    this.steps = 0
    const B = GPUBufferUsage, cells = NX * NY * NZ
    const buffer = (size, usage) => device.createBuffer({ size, usage })
    this.f = buffer(cells * BYTES_PER_CELL, B.STORAGE)
    this.mask = buffer(cells / 8, B.STORAGE | B.COPY_DST)
    this.params = buffer(48, B.UNIFORM | B.COPY_DST)
    this.force = buffer(32, B.STORAGE | B.COPY_SRC | B.COPY_DST)
    this.staging = buffer(16, B.MAP_READ | B.COPY_DST)
    this.macro = device.createTexture({
      size: dims, dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    })

    const C = GPUShaderStage.COMPUTE
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'storage' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'uniform' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
        { binding: 4, visibility: C, storageTexture: { format: 'rgba16float', viewDimension: '3d' } },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
      ],
    })
    const module = device.createShaderModule({ code: wgsl(dims) })
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] })
    const pair = (entryPoint, constants) => [0, 1].map(ODD => device.createComputePipeline({
      layout: pipelineLayout, compute: { module, entryPoint, constants: { ODD, ...constants } },
    }))
    this.pipes = { init: pair('init'), step: pair('step'), measure: pair('step', { MEASURE: 1 }), publish: pair('publish'), balance: pair('balance') }
  }

  // vox: result of voxelize(), fully inside the grid. The air carries on around the new shape; set steps to 0 for fresh air.
  setSolid({ lo, size, solid, walls }) {
    const [NX, NY, NZ] = this.dims, H = NX / 2
    const bits = new Uint32Array(NX * NY * NZ / 32)
    let i = 0
    for (let z = lo[2]; z < lo[2] + size[2]; z++) for (let y = lo[1]; y < lo[1] + size[1]; y++) for (let x = lo[0]; x < lo[0] + size[0]; x++) {
      if (!solid[i++]) continue
      const p = x % H + H * (y + NY * z)
      bits[p >> 4] |= 1 << ((p & 15) * 2 + (x >= H))
    }
    this.device.queue.writeBuffer(this.mask, 0, bits)
    this.device.queue.writeBuffer(this.params, 0, new Int32Array([...lo, 0, ...size, 0]))
    let links = 0
    for (let i = 0; i < walls.length; i += 2) if (walls[i]) for (let k = 0; k < 18; k++) if (walls[i] >> k & 1) links += k < 6 ? 6 / 18 : 6 / 36
    this.device.queue.writeBuffer(this.params, 40, new Float32Array([links || 1]))
    this.walls?.destroy()
    this.walls = this.device.createBuffer({ size: walls.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
    this.device.queue.writeBuffer(this.walls, 0, walls)
    const resources = [this.f, this.mask, this.params, this.force, null, this.walls].map(buffer => ({ buffer }))
    resources[4] = this.macro.createView()
    this.group = this.device.createBindGroup({ layout: this.layout, entries: resources.map((resource, binding) => ({ binding, resource })) })
  }

  setViscosity(nu) { this.device.queue.writeBuffer(this.params, 32, new Float32Array([3 * nu + 0.5])) }

  setRoad(on) { this.device.queue.writeBuffer(this.params, 36, new Uint32Array([+on])) }

  // Advances n >= 2 steps. The force is summed over the last two, one of each parity.
  encode(encoder, n) {
    const [NX, NY, NZ] = this.dims
    encoder.clearBuffer(this.force, 0, this.steps ? 12 : 32)
    const pass = encoder.beginComputePass()
    pass.setBindGroup(0, this.group)
    const run = (name, odd, groups = [NX / 64, NY / 2, NZ]) => {
      pass.setPipeline(this.pipes[name][odd])
      pass.dispatchWorkgroups(...groups)
    }
    if (!this.steps) run('init', 1)
    for (let i = 0; i < n; i++) {
      run(i < n - 2 ? 'step' : 'measure', this.steps++ & 1)
      if (this.steps % BALANCE === 0) run('balance', 0, [1])
    }
    run('publish', this.steps & 1)
    pass.end()
    this.reading = this.staging.mapState === 'unmapped'
    if (this.reading) encoder.copyBufferToBuffer(this.force, 0, this.staging, 0, 16)
  }

  // Call after submit. Force on the model in lattice units, or null while an earlier read is pending.
  async readForce() {
    if (!this.reading) return null
    await this.staging.mapAsync(GPUMapMode.READ)
    const v = Array.from(new Int32Array(this.staging.getMappedRange(), 0, 3), n => n / 2 ** 21)
    this.staging.unmap()
    return v
  }

  destroy() { for (const r of [this.f, this.mask, this.params, this.force, this.staging, this.macro, this.walls]) r?.destroy() }
}
