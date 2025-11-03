"""
Mandelbrot Mini-Explorer (single file, fast & pretty)

Controls
- Mouse wheel: zoom to cursor
- Left-drag: pan (grab-and-move)
- [ / ]: decrease / increase iterations
- A: toggle adaptive iterations
- H: toggle smooth coloring
- C: cycle palettes
- E: toggle histogram equalization
- S: save PNG
- 1/2/3: jump to nice presets
- Q / Esc: quit
"""

import math
import time
from datetime import datetime

import numpy as np
import pygame as pyg

# =========================================================
# Attempt to use Numba (multi-core native speed). Falls back to NumPy.
# =========================================================
USE_NUMBA = False
try:
    from numba import njit, prange
    USE_NUMBA = True
except Exception:
    USE_NUMBA = False

# ===================== Config =====================
WIN_W, WIN_H = 1024, 768
INIT_CENTER = (-0.75, 0.0)
INIT_SCALE = 3.0
INIT_MAXITER = 512

ZOOM_IN = 0.8
ZOOM_OUT = 1.0 / ZOOM_IN

# During interaction render a lower-res preview for snappy UX
PREVIEW_SCALE = 0.5
PREVIEW_WHILE_DRAG = True
PREVIEW_WHILE_WHEEL = True
PREVIEW_COOLDOWN_MS = 160

# Quality toggles
ADAPTIVE_ON = True
ADAPT_MIN = 80
ADAPT_MAX = 2000
SMOOTH_ON = True
HIST_EQ_ON = False  # can toggle with E

# Palette animation (gentle color drift when idle)
ANIMATE_PALETTE = True
ANIM_SPEED = 0.003  # smaller = slower

# ===================== State =====================
state = {
    "width": WIN_W,
    "height": WIN_H,
    "centerX": INIT_CENTER[0],
    "centerY": INIT_CENTER[1],
    "scale":   INIT_SCALE,
    "maxIter": INIT_MAXITER,

    "paletteMode": 0,   # 0..3
    "paletteShift": 0.0,

    "smooth":   SMOOTH_ON,
    "adaptive": ADAPTIVE_ON,

    "isDragging": False,
    "lastMouseX": 0,
    "lastMouseY": 0,

    "needsRedraw": True,
    "surface": None,
    "lastRenderMs": 0.0,
    "lastInteractionMs": 0,
    "inPreview": False,
}

# ===================== Pygame Init =====================
pyg.init()
screen = pyg.display.set_mode((state["width"], state["height"]))
pyg.display.set_caption("Mandelbrot — Numba" if USE_NUMBA else "Mandelbrot — NumPy")
clock = pyg.time.Clock()
font = pyg.font.SysFont("consolas", 14) or pyg.font.SysFont(None, 14)
BG = (0, 0, 0)

# ===================== Mapping Helpers =====================
def screen_to_complex(px, py, st):
    aspect = st["height"] / st["width"]
    x_min = st["centerX"] - st["scale"] / 2.0
    y_min = st["centerY"] - (st["scale"] * aspect) / 2.0
    cx = x_min + (px / st["width"]) * st["scale"]
    cy = y_min + (py / st["height"]) * (st["scale"] * aspect)
    return cx, cy

def pixel_delta_to_complex(dx, dy, st):
    aspect = st["height"] / st["width"]
    dcx = (dx / st["width"]) * st["scale"]
    dcy = (dy / st["height"]) * (st["scale"] * aspect)
    return dcx, dcy

def adaptive_iters(st):
    if not st["adaptive"]:
        return st["maxIter"]
    k = 120.0
    s = st["scale"]
    val = ADAPT_MIN
    if s > 0:
        try:
            val = ADAPT_MIN + k * max(0.0, math.log10(3.0 / s))
        except ValueError:
            val = ADAPT_MIN
    return int(max(ADAPT_MIN, min(ADAPT_MAX, val)))

# ===================== Palettes (4 modes) =====================
def palette_array(vals, max_iter, mode=0, shift=0.0):
    t = (vals / max_iter + shift) % 1.0

    if mode == 0:  # polynomial ramps
        r = (9*(1-t)*t**3)*255.0
        g = (15*(1-t)**2*t**2)*255.0
        b = (8.5*(1-t)**3*t)*255.0

    elif mode == 1:  # smooth sine rainbow
        r = 127.5*(1 + np.sin(2*np.pi*t))
        g = 127.5*(1 + np.sin(2*np.pi*(t + 1/3)))
        b = 127.5*(1 + np.sin(2*np.pi*(t + 2/3)))

    elif mode == 2:  # fire
        r = np.clip(255.0 * (t*1.2), 0, 255)
        g = np.clip(255.0 * (t**1.5), 0, 255)
        b = np.clip(255.0 * (t**3.0)*0.8, 0, 255)

    elif mode == 3:  # ocean
        r = (t**2.2)*40.0
        g = (t**1.2)*160.0
        b = np.clip(80.0 + 220.0*t, 0, 255)

    else:  # grayscale (fallback)
        v = (t*255.0)
        r = g = b = v

    return np.dstack([r, g, b]).astype(np.uint8)

# ===================== Histogram Equalization =====================
def hist_equalize(vals, max_iter):
    """Simple histogram equalization over non-zero (escaped) values."""
    v = np.clip(vals, 0, max_iter)
    mask = v > 0
    if not np.any(mask):
        return v
    flat = v[mask].ravel()
    hist, edges = np.histogram(flat, bins=512, range=(0, max_iter))
    cdf = np.cumsum(hist).astype(np.float64)
    cdf /= cdf[-1]
    idx = np.clip(((flat / max_iter) * (len(edges)-2)).astype(int), 0, len(edges)-2)
    mapped = cdf[idx] * max_iter
    out = v.copy()
    out[mask] = mapped
    return out

# ===================== Mandelbrot (Numba) =====================
if USE_NUMBA:
    @njit(parallel=True, fastmath=True)
    def mandelbrot_numba(W, H, cx, cy, scale, max_iter, smooth):
        aspect = H / W
        x_min, x_max = cx - scale/2.0, cx + scale/2.0
        y_min, y_max = cy - (scale*aspect)/2.0, cy + (scale*aspect)/2.0

        it = np.zeros((H, W), np.int32)
        zx_arr = np.zeros((H, W), np.float64)
        zy_arr = np.zeros((H, W), np.float64)

        for y in prange(H):
            cyv = y_min + (y / (H - 1)) * (y_max - y_min) if H > 1 else (y_min + y_max) * 0.5
            for x in range(W):
                cxv = x_min + (x / (W - 1)) * (x_max - x_min) if W > 1 else (x_min + x_max) * 0.5
                zx = 0.0
                zy = 0.0
                i = 0
                while zx*zx + zy*zy <= 4.0 and i < max_iter:
                    zx2 = zx*zx - zy*zy + cxv
                    zy  = 2.0*zx*zy + cyv
                    zx  = zx2
                    i += 1
                it[y, x] = i
                zx_arr[y, x] = zx
                zy_arr[y, x] = zy

        if not smooth:
            return it.astype(np.float32)

        vals = it.astype(np.float64)
        for y in prange(H):
            for x in range(W):
                i = it[y, x]
                if i < max_iter:
                    r = math.hypot(zx_arr[y, x], zy_arr[y, x])
                    if r < 1e-12: r = 1e-12
                    log_r = math.log(r)
                    if log_r < 1e-12: log_r = 1e-12
                    loglog = math.log2(log_r)  # Numba supports log2(x)
                    mu = i + 1.0 - loglog
                    vals[y, x] = mu
                else:
                    vals[y, x] = 0.0
        return vals.astype(np.float32)

# ===================== Mandelbrot (NumPy Vectorized) =====================
def mandelbrot_numpy(W, H, cx, cy, scale, max_iter, smooth):
    aspect = H / W
    x_min, x_max = cx - scale/2, cx + scale/2
    y_min, y_max = cy - (scale*aspect)/2, cy + (scale*aspect)/2

    xs = np.linspace(x_min, x_max, W, dtype=np.float32)
    ys = np.linspace(y_min, y_max, H, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    Cx, Cy = X, Y
    Zx = np.zeros_like(Cx)
    Zy = np.zeros_like(Cy)
    it = np.zeros(Cx.shape, dtype=np.int32)
    alive = np.ones(Cx.shape, dtype=bool)

    for k in range(max_iter):
        zx2 = Zx[alive] * Zx[alive]
        zy2 = Zy[alive] * Zy[alive]
        zxy = Zx[alive] * Zy[alive]

        Zx_new = zx2 - zy2 + Cx[alive]
        Zy_new = 2.0 * zxy + Cy[alive]
        Zx[alive], Zy[alive] = Zx_new, Zy_new

        mag2 = Zx[alive]*Zx[alive] + Zy[alive]*Zy[alive]
        escaped = mag2 > 4.0
        if escaped.any():
            idx = np.where(alive)
            it[idx[0][escaped], idx[1][escaped]] = k
            alive[idx[0][escaped], idx[1][escaped]] = False
        if not alive.any():
            break

    it[alive] = max_iter

    if not smooth:
        return it.astype(np.float32)

    R = np.sqrt(Zx*Zx + Zy*Zy)
    vals = it.astype(np.float32)
    mask = it < max_iter
    with np.errstate(divide='ignore', invalid='ignore'):
        vals[mask] = vals[mask] + 1.0 - np.log2(np.clip(np.log(np.clip(R[mask], 1e-12, None)), 1e-12, None))
    vals[~mask] = 0.0
    return vals

# ===================== Render Wrapper =====================
def render(st, preview=False):
    t0 = time.perf_counter()

    # Resolution (preview or full)
    if preview:
        W = max(1, int(st["width"] * PREVIEW_SCALE))
        H = max(1, int(st["height"] * PREVIEW_SCALE))
    else:
        W, H = st["width"], st["height"]

    # Iterations (adaptive or fixed)
    max_iter = adaptive_iters(st)

    # Compute field
    if USE_NUMBA:
        vals = mandelbrot_numba(W, H, st["centerX"], st["centerY"], st["scale"], max_iter, st["smooth"])
    else:
        vals = mandelbrot_numpy(W, H, st["centerX"], st["centerY"], st["scale"], max_iter, st["smooth"])

    # Optional histogram equalization for richer contrast
    if HIST_EQ_ON:
        vals = hist_equalize(vals, max_iter)

    # Colorize
    img = palette_array(vals, max_iter, st["paletteMode"], st["paletteShift"])

    # Create surface — IMPORTANT: keep coordinates aligned (no rot90)
    # Pygame expects (W,H,3); our img is (H,W,3) → transpose axes
    surf = pyg.surfarray.make_surface(np.transpose(img, (1, 0, 2)))

    # Upscale preview to window size
    if preview and (W != st["width"] or H != st["height"]):
        surf = pyg.transform.smoothscale(surf, (st["width"], st["height"]))

    st["surface"] = surf
    st["lastRenderMs"] = (time.perf_counter() - t0) * 1000.0
    st["needsRedraw"] = False
    st["inPreview"] = preview

# ===================== HUD =====================
def draw_hud(st):
    cx = st["centerX"]; cy = st["centerY"]
    sc = st["scale"]; it = adaptive_iters(st)
    ms = st["lastRenderMs"]
    mode = "Numba" if USE_NUMBA else "NumPy"
    flags = []
    if st["smooth"]: flags.append("smooth")
    if st["adaptive"]: flags.append("adaptive")
    if st["inPreview"]: flags.append("preview")
    if HIST_EQ_ON: flags.append("histEQ")
    s = f"{mode}  center=({cx:.6f},{cy:.6f})  scale={sc:.6g}  iter~{it}  render={ms:.0f}ms  [{' '.join(flags) if flags else '-'}]"
    hud = font.render(s, True, (240, 240, 240))
    screen.blit(hud, (8, 8))

# ===================== Save =====================
def save_png(st):
    if st["surface"] is None:
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"mandelbrot_{ts}.png"
    pyg.image.save(st["surface"], name)
    print(f"Saved {name}")

# ===================== Presets ===================== DOES NOT WORK ATM
PRESETS = {
    "1": (-0.7436438870371587, 0.13182590420531198, 0.0030),  # Seahorse Valley
    "2": (-0.7435, 0.1314, 0.01),                              # Elephant Valley
    "3": (-0.088, 0.654, 0.004),                               # Triple Spiral
}

# ===================== Main Loop =====================
def main():
    global HIST_EQ_ON

    # Warm up Numba to compile once
    if USE_NUMBA:
        _ = mandelbrot_numba(64, 64, state["centerX"], state["centerY"], state["scale"], 64, state["smooth"])

    running = True
    render(state, preview=False)

    while running:
        for e in pyg.event.get():
            if e.type == pyg.QUIT:
                running = False

            elif e.type == pyg.KEYDOWN:
                if e.key in (pyg.K_ESCAPE, pyg.K_q):
                    running = False
                elif e.key == pyg.K_LEFTBRACKET:     # [
                    state["maxIter"] = max(50, state["maxIter"] - 50); state["needsRedraw"] = True
                elif e.key == pyg.K_RIGHTBRACKET:    # ]
                    state["maxIter"] = min(4000, state["maxIter"] + 50); state["needsRedraw"] = True
                elif e.key == pyg.K_c:
                    state["paletteMode"] = (state["paletteMode"] + 1) % 4
                    state["needsRedraw"] = True
                elif e.key == pyg.K_s:
                    save_png(state)
                elif e.key == pyg.K_h:
                    state["smooth"] = not state["smooth"]; state["needsRedraw"] = True
                elif e.key == pyg.K_a:
                    state["adaptive"] = not state["adaptive"]; state["needsRedraw"] = True
                elif e.key == pyg.K_e:
                    HIST_EQ_ON = not HIST_EQ_ON; state["needsRedraw"] = True
                elif e.unicode in PRESETS:
                    cx, cy, sc = PRESETS[e.unicode]
                    state["centerX"], state["centerY"], state["scale"] = cx, cy, sc
                    state["needsRedraw"] = True

            elif e.type == pyg.MOUSEBUTTONDOWN:
                if e.button == 1:
                    state["isDragging"] = True
                    state["lastMouseX"], state["lastMouseY"] = e.pos
                    state["lastInteractionMs"] = pyg.time.get_ticks()
                    state["needsRedraw"] = True
                elif e.button in (4, 5):  # legacy wheel events
                    mx, my = e.pos
                    cx, cy = screen_to_complex(mx, my, state)
                    factor = ZOOM_IN if e.button == 4 else ZOOM_OUT
                    state["scale"] *= factor
                    state["centerX"] = cx + (state["centerX"] - cx) * factor
                    state["centerY"] = cy + (state["centerY"] - cy) * factor
                    state["lastInteractionMs"] = pyg.time.get_ticks()
                    state["needsRedraw"] = True

            elif e.type == pyg.MOUSEBUTTONUP:
                if e.button == 1:
                    state["isDragging"] = False
                    state["lastInteractionMs"] = pyg.time.get_ticks()
                    state["needsRedraw"] = True

            elif e.type == pyg.MOUSEMOTION and state["isDragging"]:
                x0, y0 = state["lastMouseX"], state["lastMouseY"]
                x1, y1 = e.pos
                dx, dy = x1 - x0, y1 - y0
                state["lastMouseX"], state["lastMouseY"] = x1, y1
                dcx, dcy = pixel_delta_to_complex(dx, dy, state)
                # Grab-and-move (drag right => view moves right)
                state["centerX"] -= dcx
                state["centerY"] -= dcy
                state["lastInteractionMs"] = pyg.time.get_ticks()
                state["needsRedraw"] = True

            elif e.type == pyg.MOUSEWHEEL:
                mx, my = pyg.mouse.get_pos()
                cx, cy = screen_to_complex(mx, my, state)
                factor = ZOOM_IN if e.y > 0 else ZOOM_OUT
                state["scale"] *= factor
                state["centerX"] = cx + (state["centerX"] - cx) * factor
                state["centerY"] = cy + (state["centerY"] - cy) * factor
                state["lastInteractionMs"] = pyg.time.get_ticks()
                state["needsRedraw"] = True

        # Choose preview vs full-res render
        preview = False
        now = pyg.time.get_ticks()
        if state["needsRedraw"]:
            if PREVIEW_WHILE_DRAG and state["isDragging"]:
                preview = True
            elif PREVIEW_WHILE_WHEEL and (now - state["lastInteractionMs"] < PREVIEW_COOLDOWN_MS):
                preview = True
            render(state, preview=preview)

        # Palette animation (idle)
        if ANIMATE_PALETTE and not state["isDragging"]:
            state["paletteShift"] = (state["paletteShift"] + ANIM_SPEED) % 1.0
            state["needsRedraw"] = True

        # Draw
        screen.fill(BG)
        if state["surface"]:
            screen.blit(state["surface"], (0, 0))
        draw_hud(state)
        pyg.display.flip()
        clock.tick(60)

    pyg.quit()

if __name__ == "__main__":
    # Optional: compile Numba small kernel before open window
    if USE_NUMBA:
        _ = mandelbrot_numba(32, 32, state["centerX"], state["centerY"], state["scale"], 32, state["smooth"])
    main()
