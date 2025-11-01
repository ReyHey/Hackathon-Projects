import numpy as np
import pygame as pyg
import time
from datetime import datetime
import math
import os

# =========================================
# Mandelbrot Mini-Explorer (single file)
# Controls:
#   Wheel  : zoom to cursor
#   Drag   : pan
#   [ / ]  : dec / inc iterations
#   C      : cycle palette
#   S      : save PNG
#   Q / Esc: quit
# =========================================

# ---------- Config ----------
cWidth, cHeight = 1024, 768
center_X, center_Y = -0.75, 0.0
scale = 3.0
max_Iter = 128

# Zoom factors
ZOOM_IN = 0.8
ZOOM_OUT = 1.0 / 0.8

# Flags / options
smoothColorsF = False
paletteMode = 0
paletteShift = 0.0  # use as a float phase
fpsCounterF = True

# UI / HUD
fontSize = 14
bg_color = (0, 0, 0)

# ---------- App State ----------
state = {
    "width": cWidth,
    "height": cHeight,
    "centerX": center_X,
    "centerY": center_Y,
    "scale": scale,
    "maxIter": max_Iter,
    "paletteMode": paletteMode,
    "paletteShift": paletteShift,
    "smooth": smoothColorsF,
    "needsRedraw": True,
    "isDragging": False,
    "lastMouseX": 0,
    "lastMouseY": 0,
    "surface": None,
    "lastRenderMs": 0.0,
}

# ---------- Init Pygame ----------
pyg.init()
screen = pyg.display.set_mode((state["width"], state["height"]))
pyg.display.set_caption("Mandelbrot Mini-Explorer")
clock = pyg.time.Clock()
font = pyg.font.SysFont("consolas", fontSize) or pyg.font.SysFont(None, fontSize)

# ---------- Helpers: mapping ----------
def screen_to_complex(px, py, st):
    """Map pixel (px, py) to complex plane (cx, cy)."""
    aspect = st["height"] / st["width"]
    x_min = st["centerX"] - st["scale"] / 2.0
    y_min = st["centerY"] - (st["scale"] * aspect) / 2.0
    cx = x_min + (px / st["width"]) * st["scale"]
    cy = y_min + (py / st["height"]) * (st["scale"] * aspect)
    return cx, cy

def pixel_delta_to_complex(dx, dy, st):
    """Convert pixel delta to complex delta under current view."""
    aspect = st["height"] / st["width"]
    dcx = (dx / st["width"]) * st["scale"]
    dcy = (dy / st["height"]) * (st["scale"] * aspect)
    return dcx, dcy

# ---------- Coloring ----------
def color_from_t(t, mode=0, shift=0.0):
    """
    t in [0,1). Return (r,g,b).
    Simple continuous palettes; extend/cycle via `shift`.
    """
    u = (t + shift) % 1.0
    if mode == 0:
        # polynomial ramps
        r = int(255 * (9 * (1-u) * (u**3)))
        g = int(255 * (15 * ((1-u)**2) * (u**2)))
        b = int(255 * (8.5 * ((1-u)**3) * u))
        return (r, g, b)
    elif mode == 1:
        # sine palette
        return (
            int(127.5 * (1 + math.sin(2*math.pi*(u)))),
            int(127.5 * (1 + math.sin(2*math.pi*(u + 1/3)))),
            int(127.5 * (1 + math.sin(2*math.pi*(u + 2/3)))),
        )
    else:
        v = int(255 * u)
        return (v, v, v)

# ---------- Render ----------
def palette_array(vals, max_iter, mode=0, shift=0.0):
    """Vectorized palette: vals is float array in [0, max_iter]. Returns HxWx3 uint8."""
    t = (vals / max_iter + shift) % 1.0
    if mode == 0:
        r = (9*(1-t)*t**3)*255.0
        g = (15*(1-t)**2*t**2)*255.0
        b = (8.5*(1-t)**3*t)*255.0
    else:
        # sine palette
        r = 127.5*(1 + np.sin(2*np.pi*(t)))
        g = 127.5*(1 + np.sin(2*np.pi*(t + 1/3)))
        b = 127.5*(1 + np.sin(2*np.pi*(t + 2/3)))
    img = np.dstack([r, g, b]).astype(np.uint8)
    return img

def render(st, preview_scale=1.0):
    t0 = time.perf_counter()
    W = max(1, int(st["width"] * preview_scale))
    H = max(1, int(st["height"] * preview_scale))
    max_iter = st["maxIter"]
    smooth = st["smooth"]

    aspect = H / W
    x_min = st["centerX"] - st["scale"] / 2.0
    x_max = st["centerX"] + st["scale"] / 2.0
    y_min = st["centerY"] - (st["scale"] * aspect) / 2.0
    y_max = st["centerY"] + (st["scale"] * aspect) / 2.0

    xs = np.linspace(x_min, x_max, W, dtype=np.float64)
    ys = np.linspace(y_min, y_max, H, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j*Y
    Z = np.zeros_like(C)
    it = np.zeros(C.shape, dtype=np.int32)
    mask = np.ones(C.shape, dtype=bool)

    for k in range(max_iter):
        # z = z^2 + c for points not yet escaped
        Z[mask] = Z[mask]*Z[mask] + C[mask]
        escaped = np.greater(np.abs(Z), 2.0, where=mask)
        newly = escaped & mask
        it[newly] = k
        mask &= ~escaped
        if not mask.any():
            break

    # inside set pixels get max_iter
    it[mask] = max_iter

    if smooth:
        # smooth value: mu = i + 1 - log2(log2(|z|))
        R = np.abs(Z)
        with np.errstate(divide='ignore', invalid='ignore'):
            mu = it.astype(np.float64)
            escaped_any = it < max_iter
            mu[escaped_any] = mu[escaped_any] + 1.0 - np.log2(np.log2(np.clip(R[escaped_any], 1e-12, None)))
        vals = np.where(it == max_iter, 0.0, mu)
    else:
        vals = it.astype(np.float64)

    img = palette_array(vals, max_iter, st["paletteMode"], st["paletteShift"])

    surf = pyg.surfarray.make_surface(np.rot90(img))
    if preview_scale != 1.0:
        surf = pyg.transform.smoothscale(surf, (st["width"], st["height"]))
    st["surface"] = surf
    st["lastRenderMs"] = (time.perf_counter() - t0) * 1000.0
    st["needsRedraw"] = False

# ---------- HUD ----------
def draw_hud(st):
    cx = st["centerX"]; cy = st["centerY"]
    sc = st["scale"]; it = st["maxIter"]
    ms = st["lastRenderMs"]
    text = f"center=({cx:.6f}, {cy:.6f})  scale={sc:.6g}  iter={it}  render={ms:.0f} ms"
    surf = font.render(text, True, (240, 240, 240))
    screen.blit(surf, (8, 8))

# ---------- Save ----------
def save_png(st):
    if st["surface"] is None:
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"mandelbrot_{ts}.png"
    pyg.image.save(st["surface"], name)
    print(f"Saved {name}")

# ---------- Main Loop ----------
def main():
    running = True
    render(state)  # initial frame

    while running:
        for e in pyg.event.get():
            if e.type == pyg.QUIT:
                running = False

            elif e.type == pyg.KEYDOWN:
                if e.key == pyg.K_ESCAPE or e.key == pyg.K_q:
                    running = False
                elif e.key == pyg.K_LEFTBRACKET:   # [
                    state["maxIter"] = max(50, state["maxIter"] - 50); state["needsRedraw"] = True
                elif e.key == pyg.K_RIGHTBRACKET:  # ]
                    state["maxIter"] = min(3000, state["maxIter"] + 50); state["needsRedraw"] = True
                elif e.key == pyg.K_c:
                    state["paletteMode"] = (state["paletteMode"] + 1) % 2
                    state["paletteShift"] = (state["paletteShift"] + 0.07) % 1.0
                    state["needsRedraw"] = True
                elif e.key == pyg.K_s:
                    save_png(state)

            elif e.type == pyg.MOUSEBUTTONDOWN:
                if e.button == 1:
                    state["isDragging"] = True
                    state["lastMouseX"], state["lastMouseY"] = e.pos

                # Fallback for old pygame wheel events (4/5)
                elif e.button in (4, 5):
                    mx, my = e.pos
                    cx, cy = screen_to_complex(mx, my, state)
                    factor = ZOOM_IN if e.button == 4 else ZOOM_OUT
                    state["scale"] *= factor
                    state["centerX"] = cx + (state["centerX"] - cx) * factor
                    state["centerY"] = cy + (state["centerY"] - cy) * factor
                    state["needsRedraw"] = True

            elif e.type == pyg.MOUSEBUTTONUP:
                if e.button == 1:
                    state["isDragging"] = False

            elif e.type == pyg.MOUSEMOTION and state["isDragging"]:
                x0, y0 = state["lastMouseX"], state["lastMouseY"]
                x1, y1 = e.pos
                dx, dy = x1 - x0, y1 - y0
                state["lastMouseX"], state["lastMouseY"] = x1, y1
                dcx, dcy = pixel_delta_to_complex(dx, dy, state)
                state["centerX"] -= dcx
                state["centerY"] -= dcy
                state["needsRedraw"] = True

            elif e.type == pyg.MOUSEWHEEL:
                mx, my = pyg.mouse.get_pos()
                cx, cy = screen_to_complex(mx, my, state)
                factor = ZOOM_IN if e.y > 0 else ZOOM_OUT
                state["scale"] *= factor
                state["centerX"] = cx + (state["centerX"] - cx) * factor
                state["centerY"] = cy + (state["centerY"] - cy) * factor
                state["needsRedraw"] = True

        if state["needsRedraw"]:
            render(state)

        screen.fill(bg_color)
        if state["surface"]:
            screen.blit(state["surface"], (0, 0))
        draw_hud(state)

        pyg.display.flip()
        clock.tick(60)

    pyg.quit()

if __name__ == "__main__":
    main()
