// Draws the model, floor, streaks and slice with 4x anti-aliasing, then ray-marches the vortex volume over them.
// The model is uploaded once and posed by a matrix, so turning it costs nothing here.
const common = /* wgsl */`
struct View { vp: mat4x4f, inv: mat4x4f, model: mat4x4f, light: mat4x4f, eye: vec4f, dims: vec4f, seedLo: vec4f, seedHi: vec4f, opt: vec4f }
// eye.w: aspect ratio. dims.w: model length in cells. seedLo.w: distance the road has rolled. seedHi.w: canvas height.
// opt: surface pressure on, slice z (0..1), ray steps, cells advected this frame. light: grid to shadow map.
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var flow: texture_3d<f32>;
@group(0) @binding(2) var smp: sampler;
const SUN = vec3f(-.3522, .8805, .3170);
const BACK = vec3f(.055, .067, .082);
fn sample(p: vec3f) -> vec4f { return textureSampleLevel(flow, smp, p / view.dims.xyz, 0); }
const END = .78; // smoke and vortices are drawn up to this share of the tunnel, fading out on the way
fn trail(p: vec3f) -> f32 { return 1 - smoothstep(END - .2, END, p.x / view.dims.x); }
fn ramp(t: f32, a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> vec3f {
  let s = clamp(t, 0, 1) * 3;
  return mix(mix(mix(a, b, clamp(s, 0, 1)), c, clamp(s - 1, 0, 1)), d, clamp(s - 2, 0, 1));
}
// Speed 0..1.5 of the wind; the same stops are used by the legend in index.html.
fn speedColor(v: f32) -> vec3f { return ramp(v / 1.5, vec3f(.16,.20,.45), vec3f(.13,.55,.62), vec3f(.62,.82,.45), vec3f(1,.93,.62)); }
fn pressureColor(cp: f32) -> vec3f {
  let t = clamp(cp, -1, 1);
  return select(mix(vec3f(.86,.87,.88), vec3f(.16,.38,.75), -t), mix(vec3f(.86,.87,.88), vec3f(.80,.22,.16), t), t > 0);
}
`
const scene = common + /* wgsl */`
struct Out { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) n: vec3f, @location(2) c: vec4f }

@group(0) @binding(4) var shadow: texture_depth_2d;
@group(0) @binding(5) var closer: sampler_comparison;
// Share of sunlight reaching p: 16 taps on a spiral give a soft edge.
fn sunlit(p: vec3f, spread: f32) -> f32 {
  let l = view.light * vec4f(p, 1);
  var sum = 0.0;
  for (var i = 0; i < 16; i++) {
    let a = f32(i) * 2.39996; let r = sqrt((f32(i) + .5) / 16) * spread;
    sum += textureSampleCompareLevel(shadow, closer, l.xy * vec2f(.5, -.5) + .5 + r * vec2f(cos(a), sin(a)), min(l.z, 1) - .004);
  }
  return sum / 16;
}

@vertex fn shadowV(@location(0) p: vec3f) -> @builtin(position) vec4f { return view.light * view.model * vec4f(p, 1); }
@vertex fn meshV(@location(0) p: vec3f, @location(1) n: vec3f) -> Out {
  let w = view.model * vec4f(p, 1);
  return Out(view.vp * w, w.xyz, (view.model * vec4f(n, 0)).xyz, vec4f());
}
@fragment fn meshF(i: Out) -> @location(0) vec4f {
  let toEye = normalize(view.eye.xyz - i.world);
  var n = normalize(i.n + vec3f(1e-9));
  n = select(n, -n, dot(n, toEye) < 0);
  let base = pow(select(vec3f(.70,.72,.75), pressureColor(sample(i.world + n * 1.5).a), view.opt.x > 0), vec3f(2.2));
  let sun = max(dot(n, SUN), 0) * sunlit(i.world + n * .6, .004);
  let sky = mix(vec3f(.17,.16,.15), vec3f(.36,.39,.43), n.y * .5 + .5);
  let half = max(dot(n, normalize(SUN + toEye)), 0);
  let rim = pow(1 - max(dot(n, toEye), 0), 5);
  let up = reflect(-toEye, n).y * .5 + .5;
  var c = base * (sky + vec3f(1, .96, .9) * .62 * sun + .16 * max(dot(n, toEye), 0));
  c += .12 * pow(half, 60) * sun + (.02 + .3 * rim) * mix(vec3f(.05), vec3f(.55,.62,.7), smoothstep(.45, .75, up));
  return vec4f(pow(c, vec3f(1 / 2.2)), 1);
}

@vertex fn floorV(@builtin(vertex_index) v: u32) -> Out {
  let p = (vec3f(f32(v & 1), 0, f32(v >> 1)) * 3 - vec3f(1, 0, 1)) * view.dims.xyz;
  return Out(view.vp * vec4f(p, 1), p, vec3f(), vec4f());
}
fn grid(p: vec2f, width: f32) -> f32 { // anti-aliased lines at whole numbers, fading to their average when too fine
  let w = fwidth(p); let d = abs(fract(p - .5) - .5);
  let line = clamp((width - d) / max(w, vec2f(1e-5)) + .5, vec2f(0), vec2f(1)) * min(vec2f(1), width * 2 / w + .15);
  return max(line.x, line.y);
}
@fragment fn floorF(i: Out) -> @location(0) vec4f {
  let g = view.dims.y / 8;
  let q = (i.world.xz - vec2f(view.seedLo.w, 0)) / g;
  let lines = max(grid(q, .008) * .5, grid(q / 4, .004));
  let edge = abs(i.world.xz / view.dims.xz - .5);
  let fade = (1 - smoothstep(.5, 1.4, edge.x)) * (1 - smoothstep(.5, 1.5, edge.y));
  let lit = mix(.30, 1, sunlit(i.world, .012));
  return vec4f(mix(BACK, vec3f(.125,.145,.17) * lit + vec3f(.13,.15,.17) * lines * lit, fade), 1);
}

@vertex fn lineV(@location(0) p: vec3f) -> Out { return Out(view.vp * vec4f(p, 1), p, vec3f(), vec4f(.55, .62, .7, .22)); }
@fragment fn flatF(i: Out) -> @location(0) vec4f { return i.c; }

@vertex fn sliceV(@builtin(vertex_index) v: u32) -> Out {
  let uv = vec2f(f32(v & 1), f32(v >> 1));
  let p = vec3f(uv, view.opt.y) * view.dims.xyz;
  return Out(view.vp * vec4f(p, 1), p, vec3f(), vec4f());
}
@fragment fn sliceF(i: Out) -> @location(0) vec4f { return vec4f(speedColor(length(sample(i.world).xyz)), .9); }

struct Particle { pos: vec4f, vel: vec4f }
@group(0) @binding(3) var<storage, read> dust: array<Particle>;
@vertex fn dustV(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> Out {
  let d = dust[n];
  let a = view.vp * vec4f(d.pos.xyz, 1);
  let b = view.vp * vec4f(d.pos.xyz - d.vel.xyz * view.dims.w * .07, 1);
  let end = f32(v & 1); let side = f32(v >> 1) * 2 - 1;
  let aspect = view.eye.w;
  let dir = normalize((a.xy / a.w - b.xy / b.w) * vec2f(aspect, 1) + vec2f(1e-6, 0));
  var c = mix(b, a, end);
  // As wide as a real filament, but never under 1.5 pixels: thinner ones fade instead of breaking up.
  let real = view.dims.w * .0028 / c.w; let least = 1.5 / view.seedHi.w;
  c = vec4f(c.xy + vec2f(-dir.y / aspect, dir.x) * side * max(real, least) * c.w, c.zw);
  let alpha = end * .45 * d.pos.w * trail(d.pos.xyz) * clamp(real / least, .35, 1);
  return Out(c, d.pos.xyz, vec3f(side, 0, 0), vec4f(speedColor(length(d.vel.xyz)), alpha));
}
@fragment fn dustF(i: Out) -> @location(0) vec4f { // shaded as a round thread
  let round = 1 - i.n.x * i.n.x;
  return vec4f(i.c.rgb * (.62 + .45 * round), i.c.a * smoothstep(0, .6, round));
}
`
const advect = common + /* wgsl */`
struct Particle { pos: vec4f, vel: vec4f }
@group(0) @binding(3) var<storage, read_write> dust: array<Particle>;
fn hash(v: vec3u) -> vec3f { // pcg3d
  var x = v * 1664525u + 1013904223u;
  x.x += x.y * x.z; x.y += x.z * x.x; x.z += x.x * x.y;
  x ^= x >> vec3u(16u);
  x.x += x.y * x.z; x.y += x.z * x.x; x.z += x.x * x.y;
  return vec3f(x >> vec3u(8u)) / 16777216.0;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&dust)) { return; }
  var d = dust[id.x];
  let dt = view.opt.w;
  let mid = sample(d.pos.xyz + sample(d.pos.xyz).xyz * dt * .5).xyz;
  d.pos = vec4f(d.pos.xyz + mid * dt, min(1, d.pos.w + .05));
  d.vel = vec4f(mid, d.vel.w + 1);
  let fresh = d.vel.w <= 1; // buffers start zeroed
  let out = any(d.pos.xyz < vec3f(1)) || any(d.pos.xyz > view.dims.xyz * vec3f(END, 1, 1) - 1);
  if (fresh || out || (dt > 0 && dot(mid, mid) < 1e-4)) {
    let r = hash(vec3u(id.x, bitcast<u32>(d.pos.x + d.pos.y), u32(d.vel.w)));
    // Released from a rake of fixed nozzles, so streaks line up into smoke filaments.
    let nozzle = (floor(r.yz * 16) + .5) / 16;
    let x = 1.5 + r.x * select(dt, view.dims.x * END - 3, fresh); // spread over the frame, or releases bunch up
    d.pos = vec4f(x, mix(view.seedLo.yz, view.seedHi.yz, nozzle), 0);
    d.vel = vec4f(1, 0, 0, 1);
  }
  dust[id.x] = d;
}
`
// Vortex strength (Q-criterion) and speed per cell, so a ray needs one lookup per step instead of seven.
const derive = common + /* wgsl */`
@group(0) @binding(6) var detail: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec3i(id); let top = vec3i(view.dims.xyz) - 1;
  let here = textureLoad(flow, p, 0);
  var d: array<vec3f, 3>;
  var wall = all(here == vec4f(0));
  for (var a = 0; a < 3; a++) {
    var e = vec3i(0); e[a] = 1;
    let u = textureLoad(flow, min(p + e, top), 0); let v = textureLoad(flow, max(p - e, vec3i(0)), 0);
    wall = wall || all(u == vec4f(0)) || all(v == vec4f(0)); // solid cells hold exact zeros
    d[a] = u.xyz - v.xyz;
  }
  // In model lengths and wind speeds: positive where rotation beats shear, i.e. in vortices. The jump to a wall is neither.
  let q = -view.dims.w * view.dims.w * .25 * (.5 * (d[0].x * d[0].x + d[1].y * d[1].y + d[2].z * d[2].z) + d[1].x * d[0].y + d[2].x * d[0].z + d[2].y * d[1].z);
  textureStore(detail, p, vec4f(select(clamp(q, -200, 400), 0, wall), length(here.xyz), 0, 0));
}
`
const volume = common + /* wgsl */`
@group(0) @binding(6) var detail: texture_3d<f32>;
@group(0) @binding(7) var depth: texture_depth_multisampled_2d;
@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
  return vec4f(f32(v & 1) * 4 - 1, f32(v >> 1) * 4 - 1, 0, 1);
}
fn unproject(ndc: vec3f) -> vec3f { let h = view.inv * vec4f(ndc, 1); return h.xyz / h.w; }
fn vortex(p: vec3f) -> vec2f { return textureSampleLevel(detail, smp, p / view.dims.xyz, 0).xy; }
@fragment fn fs(@builtin(position) px: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(depth));
  let ndc = vec2f(px.x / size.x * 2 - 1, 1 - px.y / size.y * 2);
  let end = unproject(vec3f(ndc, textureLoad(depth, vec2i(px.xy), 0)));
  let eye = view.eye.xyz;
  let dir = normalize(end - eye);
  let a = (vec3f(2) - eye) / dir; let b = (view.dims.xyz * vec3f(END, 1, 1) - 2 - eye) / dir;
  let lo = min(a, b); let hi = max(a, b);
  let t0 = max(max(lo.x, max(lo.y, lo.z)), 0);
  let t1 = min(min(hi.x, min(hi.y, hi.z)), distance(end, eye));
  if (t1 <= t0) { discard; }
  let dt = max((t1 - t0) / view.opt.z, .5);
  var t = t0 + dt * fract(52.9829189 * fract(dot(px.xy, vec2f(.06711056, .00583715))));
  var acc = vec4f();
  while (t < t1 && acc.a < .97) {
    let p = eye + dir * t;
    let s = vortex(p);
    if (s.x > 8) {
      let alpha = 1 - exp(-smoothstep(8, 90, s.x) * trail(p) * dt * 20 / view.dims.w);
      let out = -vec3f(vortex(p + vec3f(1,0,0)).x - vortex(p - vec3f(1,0,0)).x,
                       vortex(p + vec3f(0,1,0)).x - vortex(p - vec3f(0,1,0)).x,
                       vortex(p + vec3f(0,0,1)).x - vortex(p - vec3f(0,0,1)).x);
      let n = out / (length(out) + 1e-3);
      let light = .58 + .42 * dot(n, SUN) + .22 * pow(max(dot(n, normalize(SUN - dir)), 0), 24);
      acc += vec4f(speedColor(s.y) * light, 1) * alpha * (1 - acc.a);
    }
    t += dt;
  }
  return acc;
}
`

const over = { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }
const premultiplied = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }

const SAMPLES = 4, SHADOW = 2048

export class Renderer {
  constructor(device, canvas) {
    this.device = device
    this.canvas = canvas
    this.rolled = 0
    this.context = canvas.getContext('webgpu')
    this.format = navigator.gpu.getPreferredCanvasFormat()
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' })
    this.view = device.createBuffer({ size: 336, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.shadow = device.createTexture({
      size: [SHADOW, SHADOW], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }).createView()
    // Indexed by binding number, the same in every shader. Layouts are 'auto', so each pipeline lists the ones it uses.
    this.resources = [
      { buffer: this.view }, null, device.createSampler({ magFilter: 'linear', minFilter: 'linear' }), null,
      this.shadow, device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' }), null, null,
    ]
    const shader = code => device.createShaderModule({ code })
    const sceneModule = shader(scene)
    const pipe = (vs, fs, slots, topology, stride, depthWriteEnabled) => ({
      slots,
      pipeline: device.createRenderPipeline({
        layout: 'auto',
        vertex: {
          module: sceneModule, entryPoint: vs,
          buffers: stride ? [{ arrayStride: stride, attributes: (vs === 'meshV' ? [0, 12] : [0]).map((offset, shaderLocation) => ({ offset, shaderLocation, format: 'float32x3' })) }] : [],
        },
        fragment: fs ? { module: sceneModule, entryPoint: fs, targets: [{ format: this.format, blend: { color: over, alpha: over } }] } : undefined,
        primitive: { topology },
        multisample: { count: fs ? SAMPLES : 1 },
        depthStencil: { format: 'depth32float', depthWriteEnabled, depthCompare: 'less' },
      }),
    })
    this.caster = pipe('shadowV', null, [0], 'triangle-list', 24, true)
    this.mesh = pipe('meshV', 'meshF', [0, 1, 2, 4, 5], 'triangle-list', 24, true)
    this.floor = pipe('floorV', 'floorF', [0, 4, 5], 'triangle-strip', 0, true)
    this.lines = pipe('lineV', 'flatF', [0], 'line-list', 12, false)
    this.slice = pipe('sliceV', 'sliceF', [0, 1, 2], 'triangle-strip', 0, true)
    this.streaks = pipe('dustV', 'dustF', [0, 3], 'triangle-strip', 0, false)
    const volumeModule = shader(volume)
    this.volume = {
      slots: [0, 2, 6, 7],
      pipeline: device.createRenderPipeline({
        layout: 'auto', vertex: { module: volumeModule },
        fragment: { module: volumeModule, targets: [{ format: this.format, blend: { color: premultiplied, alpha: premultiplied } }] },
      }),
    }
    const compute = (code, slots) => ({ slots, pipeline: device.createComputePipeline({ layout: 'auto', compute: { module: shader(code) } }) })
    this.advect = compute(advect, [0, 1, 2, 3])
    this.derive = compute(derive, [0, 1, 6])
  }

  vertexBuffer(old, data) {
    old?.destroy()
    const b = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST })
    this.device.queue.writeBuffer(b, 0, data)
    return b
  }

  setMesh({ positions, normals }) {
    const v = new Float32Array(positions.length * 2)
    for (let i = 0; i < positions.length; i += 3) for (let a = 0; a < 3; a++) {
      v[i * 2 + a] = positions[i + a]
      v[i * 2 + 3 + a] = normals[i + a]
    }
    this.meshBuffer = this.vertexBuffer(this.meshBuffer, v)
    this.meshCount = positions.length / 3
  }

  setSim(sim) {
    this.sim = sim
    this.resources[1] = sim.macro.createView()
    this.detail?.destroy()
    this.detail = this.device.createTexture({
      size: sim.dims, dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    })
    this.resources[6] = this.detail.createView()
    this.stale = true
    const [X, Y, Z] = sim.dims, v = []
    for (const y of [0, Y]) v.push(0, y, 0, X, y, 0, 0, y, Z, X, y, Z, 0, y, 0, 0, y, Z, X, y, 0, X, y, Z)
    for (const x of [0, X]) for (const z of [0, Z]) v.push(x, 0, z, x, Y, z)
    this.lineBuffer = this.vertexBuffer(this.lineBuffer, new Float32Array(v))
    this.lineCount = v.length / 3
    this.resetStreaks(this.streakCount)
  }

  resetStreaks(count) {
    this.streakCount = count
    this.dust?.destroy()
    this.dust = this.device.createBuffer({ size: count * 32, usage: GPUBufferUsage.STORAGE })
    this.resources[3] = { buffer: this.dust }
  }

  // Drawing surfaces the size of the canvas.
  resize() {
    const { canvas, device } = this
    if (this.depth?.width === canvas.width && this.depth.height === canvas.height) return
    this.depth?.destroy()
    this.color?.destroy()
    const texture = (format, usage) => device.createTexture({ size: [canvas.width, canvas.height], format, sampleCount: SAMPLES, usage })
    this.depth = texture('depth32float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING)
    this.color = texture(this.format, GPUTextureUsage.RENDER_ATTACHMENT)
    this.resources[7] = this.depth.createView()
  }

  // show: { streaks, vortices, pressure, slice }. cells: distance the wind travelled this frame.
  // solved: the air changed since the last frame.
  // pose: { matrix: model space to grid, center, radius, cells: model length, seed }, all in grid units.
  encode(encoder, camera, { show, sliceZ, raySteps, pose, cells, solved, road }) {
    this.resize()
    if (road) this.rolled = (this.rolled + cells) % (this.sim.dims[1] / 2) // the floor pattern repeats at this distance
    const vp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse)
    this.device.queue.writeBuffer(this.view, 0, new Float32Array([
      ...vp.elements, ...vp.clone().invert().elements, ...pose.matrix.elements, ...sunView(pose),
      ...camera.position, this.canvas.width / this.canvas.height,
      ...this.sim.dims, pose.cells, ...pose.seed.lo, this.rolled, ...pose.seed.hi, this.canvas.height,
      +show.pressure, sliceZ, raySteps, cells,
    ]))

    const use = (pass, { pipeline, slots }) => {
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0), entries: slots.map(binding => ({ binding, resource: this.resources[binding] })),
      }))
    }
    const draw = (pass, pipe, vertices, instances, buffer) => {
      use(pass, pipe)
      if (buffer) pass.setVertexBuffer(0, buffer)
      pass.draw(vertices, instances)
    }

    if (solved) this.stale = true
    const compute = encoder.beginComputePass()
    if (show.streaks) {
      use(compute, this.advect)
      compute.dispatchWorkgroups(Math.ceil(this.streakCount / 64))
    }
    if (show.vortices && this.stale) {
      use(compute, this.derive)
      compute.dispatchWorkgroups(...this.sim.dims.map(n => n / 4))
      this.stale = false
    }
    compute.end()

    const depthOnly = view => ({ view, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 })
    const sun = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: depthOnly(this.shadow) })
    draw(sun, this.caster, this.meshCount, 1, this.meshBuffer)
    sun.end()

    const target = this.context.getCurrentTexture().createView()
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.color.createView(), resolveTarget: target, loadOp: 'clear', storeOp: 'discard', clearValue: [.055, .067, .082, 1] }],
      depthStencilAttachment: depthOnly(this.resources[7]),
    })
    draw(pass, this.mesh, this.meshCount, 1, this.meshBuffer)
    if (camera.position.y > 0) draw(pass, this.floor, 4, 1) // from below it would hide the model
    draw(pass, this.lines, this.lineCount, 1, this.lineBuffer)
    if (show.slice) draw(pass, this.slice, 4, 1)
    if (show.streaks) draw(pass, this.streaks, 4, this.streakCount)
    pass.end()
    if (show.vortices) {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }] })
      draw(pass, this.volume, 3, 1)
      pass.end()
    }
  }
}

// Orthographic view from the sun (SUN in the shaders), just wide enough for the model at any angle. Column-major.
function sunView({ center, radius: r }) {
  const s = [-.3522, .8805, .3170], l = Math.hypot(s[0], s[2])
  const x = [s[2] / l, 0, -s[0] / l], y = [s[1] * x[2], s[2] * x[0] - s[0] * x[2], -s[1] * x[0]]
  const at = v => v[0] * center.x + v[1] * center.y + v[2] * center.z
  return [0, 1, 2].flatMap(a => [x[a] / r, y[a] / r, -s[a] / r / 2, 0]).concat(-at(x) / r, -at(y) / r, at(s) / r / 2 + .5, 1)
}
