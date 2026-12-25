# Airweb

A 3D wind tunnel that runs entirely in the browser on WebGPU. Drop in a GLB, OBJ, STL or PLY model and air flows around it.

**Live: https://scholar-e.github.io/airweb/**

    python3 -m http.server 8000     # any static server works; there is no build step
    # open http://localhost:8000, or /validate.html to test the solver on your graphics card
    bun test                        # model-to-grid conversion and averaging

Needs a browser with WebGPU and, on first load, access to jsdelivr for three.js (file loaders and camera only).
A single-file `.gltf` works; one with separate `.bin` files does not, so export GLB.

## How it works

| File | Job |
|---|---|
| `models.js` | Load files and samples into a triangle list, pointed into the wind |
| `voxelize.js` | Triangles to solid cells, plus true wall distance and normal for each cell touching the model |
| `voxelize.worker.js` | Runs that off the page's thread |
| `sim.js` | The flow solver (WGSL compute) |
| `render.js` | Lit model with surface pressure and shadows, floor, smoke streaks, slice, ray-marched vortices |
| `average.js` | Decides when drag and lift have stopped changing |
| `main.js` | Interface, frame loop, force averaging |

**Solver.** Lattice Boltzmann, D3Q19: each cell only talks to its neighbours, which suits a GPU. Third-order recursive
regularised collision, Smagorinsky turbulence model (0.173), Werner-Wengle wall law. The second-order version of the
collision is simpler but unstable here: 3-cell waves grew to 20 % of the wind speed in empty air.

**Compression.** 38 bytes per cell for the flow state instead of the usual 152:

- One copy of the state, updated in place (Esoteric Pull).
- 16-bit storage with 32-bit arithmetic, storing only the deviation from still air.
- Chromium on Linux/NVIDIA does not offer `shader-f16`, and packing two 16-bit values into a word normally races with
  in-place updates. Pairing cell x with cell x + NX/2 removes the race, because that pairing survives every shift by one
  cell. So this works on any WebGPU device.

Drawing adds a further 16 bytes per cell: velocity and pressure, and vortex strength worked out once per frame so that a
ray needs one lookup per step instead of seven.

**Turning.** The model is drawn at its new angle at once; only a matrix changes. A worker converts it to cells, always
taking the newest angle, and the air keeps flowing and adapts instead of starting over. Averaging does start over. The
sample car's air follows within a few hundredths of a second, a 359,000-triangle car's in 0.4 s (Standard) to 0.7 s (Ultra).
While the view or the model turns, the solver gets 8 ms per frame instead of up to 30, so settling slows for that moment.

**Resting.** With "Rest once the average is steady" ticked, the solver stops when the running drag and lift have moved
by less than 1 % over three tunnel lengths of air. Smoke keeps drifting through that last, frozen air; vortices stand still.

**Walls.** Treating the voxel staircase as the surface gave the Ahmed car body about four times its real drag. Each wall
cell therefore knows its true distance and normal, and slips at the speed the wall law asks for. Near sharp edges and
corners there is no slip, because that is where air separates. Slip also fades out above 1.7 times the wind speed:
in tight pockets of detailed models it fed itself and drove jets of 6 times the wind. The small amount of air this adds or removes is measured
and spread back over the surface.

**Any mesh.** Overlapping parts, inner surfaces, flipped normals and zero-thickness sheets are handled. Openings larger
than a cell stay open.

## Accuracy

`validate.html`, High grid (8.2M cells):

| Case | Result | Reference |
|---|---|---|
| Sphere, Re 100, drag | 1.12 | 1.09 |
| Sphere, Re 1,000,000, drag | 0.08 | 0.1 to 0.2 |
| Cube, drag | 1.27 | 1.05 |
| Ahmed body 25°, drag | 0.58 | 0.29 |
| Ahmed body 25°, lift | 0.41 | 0.35 |
| Square wing at 8°, lift | 0.19 | 0.21 (lifting-line theory) |

Use it to see flow and to compare variants of one shape, **not for absolute drag**:

- Car-like bodies come out at up to twice their real drag. Detailed cars are no better.
- The model blocks up to 7 % of the tunnel, which raises drag. No correction is applied.
- The boundary layer is assumed turbulent once it is unresolved, so a smooth ball at medium speed (real drag about 0.47)
  reads too low.
- Thin wings show too much drag. Parts thinner than a cell become one cell thick.
- Coefficients use the frontal area, for wings too.
- Air is incompressible: results mean nothing near or above about 100 m/s.

## Why there is no AI model in it

Published aerodynamic networks (Transolver, GeoTransolver, DoMINO) are trained on car datasets such as DrivAerML. They
do not cover arbitrary imported shapes, and they give no warning when they are wrong. One reported full-resolution volume
prediction takes about 475 s on a data-centre GPU. This solver settles a new shape in about a second at Standard on an RTX 5090.

The use that would keep results physical is a **warm start**: a small network guesses the settled flow and the solver
corrects it. A published car study halved the settling time this way. It is worth building if Ultra (about a minute to
settle) or weak laptops matter. Training data can come from this solver, and `init` in `sim.js` is where the guess goes in.

## Sources

- In-place streaming: [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92). 16-bit storage: [Lehmann et al. 2022](https://epub.uni-bayreuth.de/id/eprint/6559/1/EN11981.pdf). Written from the papers; no FluidX3D code is used (its licence is non-commercial).
- Wall functions for lattice Boltzmann: [arXiv 2009.04352](https://arxiv.org/pdf/2009.04352)
- Network accuracy and speed: [GLOBE, arXiv 2511.15856](https://arxiv.org/pdf/2511.15856); transfer between car datasets: [arXiv 2611.24843](https://arxiv.org/pdf/2611.24843)
- Warm starts: [arXiv 2503.15766](https://arxiv.org/html/2503.15766v3)
- Closest existing browser tunnel: [windkanal](https://github.com/fbw159/windkanal), which reports 0.50 for the Ahmed body
