# 🌀 Mandelbrot Visualizer

An interactive, real-time Mandelbrot set explorer written in Python. Zoom deep into the fractal with your mouse, pan around, switch color palettes and save high-resolution images.

Built during **Hackathon #32 in Aalborg**.

![Mandelbrot overview, Seahorse Valley and a deep zoom](images/preview_strip.png)

## ✨ Features

- **Zoom to cursor & drag to pan** – smooth, intuitive navigation
- **Multi-core rendering with Numba** – the escape-time loop is JIT-compiled to native code and parallelised across all CPU cores (`@njit(parallel=True)` + `prange`). Falls back to vectorised NumPy if Numba isn't installed
- **Low-res preview while interacting** – renders at half resolution while you drag/zoom, then a full-quality frame when you stop, so the UI stays responsive
- **Adaptive iteration count** – automatically raises the iteration limit as you zoom in, so detail doesn't disappear at deep zoom levels
- **Smooth (continuous) coloring** – uses normalised iteration count to remove color banding
- **Histogram equalisation** – optional contrast boost for richer colors
- **Multiple palettes** with gentle palette animation when idle
- **Presets** for famous regions (Seahorse Valley, Elephant Valley, Triple Spiral)
- **Export to PNG** with a single key press
- On-screen HUD with zoom level, iterations and render time

## 🚀 Getting started

```bash
git clone https://github.com/ReyHey/Hackathon-Projects.git
cd Hackathon-Projects/MandelBrotVisualizer
pip install -r requirements.txt
python OptimizedVersion.py
```

> `mandelbrot.py` is the first version written at the hackathon. `OptimizedVersion.py` is the improved, faster version and the one you should run.

## 🎮 Controls

| Input | Action |
|---|---|
| Mouse wheel | Zoom in/out towards the cursor |
| Left-drag | Pan |
| `[` / `]` | Decrease / increase iterations |
| `A` | Toggle adaptive iterations |
| `H` | Toggle smooth coloring |
| `C` | Cycle color palettes |
| `E` | Toggle histogram equalisation |
| `1` `2` `3` | Jump to presets |
| `S` | Save current view as PNG |
| `Q` / `Esc` | Quit |

## 🧠 How it works

For every pixel, the corresponding complex number *c* is iterated through

$$z_{n+1} = z_n^2 + c, \quad z_0 = 0$$

If |*z*| stays ≤ 2 for the maximum number of iterations, the point is considered part of the set (black). Otherwise, the pixel is colored by how quickly it escaped. Smooth coloring uses

$$\mu = n + 1 - \log_2(\log|z_n|)$$

to get a continuous value instead of whole integers, which removes the visible color bands.

## ⚡ Version 1 → Optimized version

| | `mandelbrot.py` (v1) | `OptimizedVersion.py` |
|---|---|---|
| Compute | NumPy | Numba JIT, multi-core (NumPy fallback) |
| Default iterations | 128 | 512, adaptive up to 2000 |
| Interaction | Full re-render | Low-res preview + full render on release |
| Coloring | Basic palettes | Smooth coloring, histogram EQ, animated palettes |
| Extras | – | Presets, adaptive detail |

## 🛠 Tech stack

Python · NumPy · Numba · Pygame

## 📄 License

MIT – see [LICENSE](../LICENSE).
