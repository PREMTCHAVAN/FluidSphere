# FluidSphere

Interactive fluid simulation wrapped around a real-time 3-D sphere.  
Move your hand in front of the webcam — the fluid follows your fingers across the sphere surface.

## Project structure

```
FluidSphere/
├── main.py              ← entry point, game loop
├── fluid_sim.py         ← Jos Stam stable fluid solver (Numba JIT)
├── hand_tracking.py     ← MediaPipe hand tracker with low-pass smoothing
├── sphere_renderer.py   ← moderngl OpenGL sphere with UV-mapped fluid texture
├── sphere_math.py       ← perspective/view/model matrices + finger→UV mapping
└── requirements.txt
```

## Install

```bash
pip install -r requirements.txt
```

> Requires Python 3.10+, a CUDA-capable or CPU Numba, and a webcam.

## Run

```bash
python main.py
# or specify a camera index
python main.py --camera 1
```

## Controls

| Key / gesture | Action |
|---|---|
| Move hand | Inject fluid + rotate sphere |
| Pinch fingers | Density burst + scale sphere |
| `C` | Cycle colour map (hot → ocean → plasma → inferno → viridis) |
| `R` | Reset / clear fluid |
| `Q` or `ESC` | Quit |

## How it works

### Fluid solver (`fluid_sim.py`)
Jos Stam's *Stable Fluids* on a 96×96 grid.  
Each step: **diffuse → project → advect** velocity fields, then **diffuse → advect** density.  
All inner loops are JIT-compiled with Numba for real-time performance.

### Hand tracking (`hand_tracking.py`)
MediaPipe Hands extracts 21 landmarks per frame.  
Index fingertip + thumb tip → pinch distance → pinch strength [0, 1].  
Positions are smoothed with a first-order IIR (low-pass) filter; velocity is derived from smoothed positions.

### Sphere renderer (`sphere_renderer.py`)
A UV sphere mesh (64×64 stacks/slices) rendered with `moderngl` (OpenGL 3.3 core).  
The fluid density grid is uploaded every frame as a 256×256 RGBA texture and mapped onto the sphere.  
Lighting: ambient + Lambertian diffuse + rim light + Blinn-Phong specular.

### Finger → sphere UV mapping (`sphere_math.py`)
Screen pixel → normalised device coordinate → ray cast onto unit sphere → inverse rotation by current yaw/pitch → spherical → UV.  
This means fluid is always injected at the correct surface point regardless of sphere orientation.
