// Loads files and built-in samples into { positions, normals, extent, longest, yaw, roll, guessed }: a centred triangle soup,
// Y up, with the angles that point its nose into the wind (which blows towards +X). `extent` is the
// longest side in file units, `longest` in metres. `guessed`: the file had no units.
import * as THREE from 'three'

const loaders = {
  async stl(data) {
    const { STLLoader } = await import('three/addons/loaders/STLLoader.js')
    return new THREE.Mesh(new STLLoader().parse(data))
  },
  async ply(data) {
    const { PLYLoader } = await import('three/addons/loaders/PLYLoader.js')
    return new THREE.Mesh(new PLYLoader().parse(data))
  },
  async obj(data) {
    const { OBJLoader } = await import('three/addons/loaders/OBJLoader.js')
    return new OBJLoader().parse(new TextDecoder().decode(data))
  },
  async glb(data) {
    const [{ GLTFLoader }, { DRACOLoader }, { MeshoptDecoder }] = await Promise.all([
      import('three/addons/loaders/GLTFLoader.js'),
      import('three/addons/loaders/DRACOLoader.js'),
      import('three/addons/libs/meshopt_decoder.module.js'),
    ])
    const draco = new DRACOLoader().setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/libs/draco/gltf/')
    try {
      return (await new GLTFLoader().setDRACOLoader(draco).setMeshoptDecoder(MeshoptDecoder).parseAsync(data, '')).scene
    } finally { draco.dispose() }
  },
}
loaders.gltf = loaders.glb

export async function loadFile(file) {
  const type = file.name.split('.').pop().toLowerCase()
  if (!Object.hasOwn(loaders, type)) throw new Error(`.${type} files are not supported. Use GLB, OBJ, STL or PLY.`)
  const model = flatten(await loaders[type](await file.arrayBuffer()))
  // glTF is Y up, facing +Z, in metres. The others carry no units or axes: assume Z up for scans and CAD, mm if large.
  if (loaders[type] === loaders.glb) model.yaw = -90
  else {
    if (type !== 'obj') model.roll = -90
    if (model.longest > 50) model.longest /= 1000
    model.guessed = true
  }
  return model
}

export function flatten(root) {
  root.updateMatrixWorld(true)
  const parts = []
  let total = 0
  root.traverse(o => {
    if (!o.isMesh || !o.geometry.attributes.position) return
    let g = o.geometry.clone().applyMatrix4(o.matrixWorld)
    if (!g.attributes.normal) g.computeVertexNormals()
    if (g.index) g = g.toNonIndexed()
    parts.push(g.attributes)
    total += Math.floor(g.attributes.position.count / 3) * 9
  })
  if (!total) throw new Error('This file contains no triangles.')
  const positions = new Float32Array(total), normals = new Float32Array(total)
  const box = new THREE.Box3(), v = new THREE.Vector3()
  let at = 0
  for (const { position, normal } of parts) {
    for (let i = 0; i < Math.floor(position.count / 3) * 3; i++, at += 3) {
      box.expandByPoint(v.fromBufferAttribute(position, i))
      v.toArray(positions, at)
      v.fromBufferAttribute(normal, i).toArray(normals, at)
    }
  }
  const size = box.getSize(v), longest = Math.max(size.x, size.y, size.z)
  if (!(longest > 0 && longest < Infinity)) throw new Error('This model has no usable size; its coordinates may be damaged.')
  const c = box.getCenter(new THREE.Vector3()).toArray()
  for (let i = 0; i < total; i++) positions[i] -= c[i % 3]
  return { positions, normals, extent: longest, longest, yaw: 0, roll: 0 }
}

const extrude = (shape, depth) => new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 24 }))

export const samples = {
  sphere: () => flatten(new THREE.Mesh(new THREE.SphereGeometry(0.5, 96, 64))),
  // Ahmed reference body with the 25 degree slant: all four front edges rounded, standing on four posts.
  ahmed() {
    const L = 1.044, H = 0.288, W = 0.389, R = 0.1, slant = 0.222, tilt = 25 * Math.PI / 180
    const rings = [...Array(13).keys()].map(i => {
      const a = i / 12 * Math.PI / 2, inset = R * (1 - Math.sin(a))
      return [R * (1 - Math.cos(a)), inset, H - inset, inset, W - inset]
    })
    rings.push([L - slant * Math.cos(tilt), 0, H, 0, W], [L, 0, H - slant * Math.sin(tilt), 0, W])
    const corners = rings.map(([x, y0, y1, z0, z1]) => [[x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0]])
    const quad = (a, b, c, d) => [a, b, c, a, c, d]
    const tris = corners.slice(1).flatMap((ring, i) => ring.flatMap((p, k) => {
      const n = (k + 1) % 4, prev = corners[i]
      return quad(p, ring[n], prev[n], prev[k])
    }))
    tris.push(...quad(...corners[0]), ...quad(...corners.at(-1).toReversed()))
    const body = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(tris.flat(), 3))
    const root = new THREE.Group().add(new THREE.Mesh(body))
    for (const x of [0.2, 0.67]) for (const z of [0.031, 0.358]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.06, 16))
      post.position.set(x, -0.02, z)
      root.add(post)
    }
    return flatten(root)
  },
  // NACA 0015, square planform.
  wing() {
    const half = [...Array(41).keys()].map(i => {
      const x = (1 - Math.cos(i / 40 * Math.PI)) / 2
      return [x, 0.75 * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)]
    })
    const outline = [...half, ...half.slice(1, -1).reverse().map(([x, y]) => [x, -y])]
    return flatten(extrude(new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y))), 1))
  },
}
