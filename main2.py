from tkinter import *
import pyautogui
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patheffects as pe
from matplotlib.widgets import Slider

after_id = None
running = True
_ANIM = None

def complex_list(data):
    return [complex(p[0], p[1]) for p in data]

def dot_product_normalised(l, expo, n):
    s = 0j
    w = 1+0j
    for i in range(n):
        s += l[i] * w
        w *= expo
    return s / n

def run_fourier(data):
    z = complex_list(data)
    n = len(z)
    W = np.exp(-2j * np.pi / n)
    return [dot_product_normalised(z, W**k, n) for k in range(n)]

def signed_terms(freqs):
    N = len(freqs)
    ks = [k if k <= N//2 else k - N for k in range(N)]
    terms = list(zip(ks, freqs))
    terms.sort(key=lambda kv: (kv[0] != 0, -abs(kv[1])))
    return terms

def epicycle_positions(terms, t):
    c = 0+0j
    centers = []
    tips = []
    for k, Xk in terms:
        tip = c + Xk * np.exp(1j * 2*np.pi * k * t)
        centers.append(c); tips.append(tip)
        c = tip
    return np.array(centers), np.array(tips), c

def dedupe_consecutive(pts):
    out = []
    prev = None
    for p in pts:
        if p != prev:
            out.append(p)
            prev = p
    return out

def close_loop_pts(pts):
    if not pts: return pts
    return pts if pts[0] == pts[-1] else pts + [pts[0]]

def resample_equal_arclen(pts, M):
    P = np.asarray(pts, float)
    if len(P) < 2:
        return P.tolist()
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    if L == 0:
        return P[:1].repeat(M, axis=0).tolist()
    t = np.linspace(0, L, M, endpoint=False)
    x = np.interp(t, s, P[:,0])
    y = np.interp(t, s, P[:,1])
    return np.c_[x, y].tolist()

def show_epicycles_from_coeffs(freqs, target=None, fps=15, cycles=1, trail_len=1200, top_terms=None):
    terms_all = signed_terms(freqs)  # DC first, then by amplitude
    if top_terms is not None and top_terms < len(terms_all):
        dc = [kv for kv in terms_all if kv[0] == 0]
        rest = [kv for kv in terms_all if kv[0] != 0][:max(0, top_terms - len(dc))]
        terms_all = dc + rest

    radii_all = np.abs([X for _, X in terms_all])

    # --- Figure & axes (space for slider) ---
    fig, ax = plt.subplots(figsize=(7,7))
    fig.subplots_adjust(bottom=0.15)
    fig.patch.set_facecolor('black'); ax.set_facecolor('black')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_aspect('equal', adjustable='box')

    # Optional faint target
    if target is not None and len(target):
        Tgt = np.asarray(target, float)
        ax.plot(Tgt[:,0], Tgt[:,1], '.', ms=2, color='#FFD700', alpha=0.15, zorder=1)

    # Limits
    if target is not None and len(target):
        xmin, xmax = Tgt[:,0].min(), Tgt[:,0].max()
        ymin, ymax = Tgt[:,1].min(), Tgt[:,1].max()
        pad = 0.08 * max(xmax-xmin, ymax-ymin, 1.0)
        ax.set_xlim(xmin-pad, xmax+pad); ax.set_ylim(ymin-pad, ymax+pad)
    else:
        total_R = radii_all.sum() if len(radii_all) else 1.0
        pad = 0.1 * total_R
        ax.set_xlim(-total_R - pad, total_R + pad)
        ax.set_ylim(-total_R - pad, total_R + pad)

    ax.invert_yaxis()  # flip top/bottom

    # Artists (pre-create for all terms)
    arms = [ax.plot([], [], lw=1, color='#DDDDDD', zorder=3)[0] for _ in terms_all]
    circles = [ax.plot([], [], lw=0.6, color='#999999', alpha=0.35, zorder=2)[0] for _ in terms_all]
    trace_dim, = ax.plot([], [], lw=1.2, color='#FFD700', alpha=0.30, zorder=4)
    trace_head, = ax.plot([], [], lw=2.4, color='#FFD700', alpha=1.0, zorder=5)
    tip = ax.scatter([], [], s=40, color='#FFD700', zorder=6)
    glow = [pe.Stroke(linewidth=6, foreground='#FFD700', alpha=0.25), pe.Normal()]
    trace_head.set_path_effects(glow)

    # Circle template
    theta = np.linspace(0, 2*np.pi, 64)
    unit_circle = np.column_stack([np.cos(theta), np.sin(theta)])

    # Animation time steps aligned to samples
    N = len(freqs)
    Tframes = cycles * N
    ts = (np.arange(Tframes) % N) / N

    # Trail buffer
    trail = np.zeros((0,2))
    HEAD_WIN = 80  # how many recent points form the bright head

    # --- Slider to pick number of arrows m ---
    ax_m = fig.add_axes([0.15, 0.05, 0.7, 0.04], facecolor='black')
    m_slider = Slider(ax=ax_m, label='Arrows', valmin=1, valmax=len(terms_all),
                      valinit=min(2, len(terms_all)), valstep=1, color='#FFD700')
    for spine in ax_m.spines.values(): spine.set_color('#AAAAAA')
    ax_m.tick_params(colors='#AAAAAA')
    m_slider.label.set_color('#FFD700'); m_slider.valtext.set_color('#FFD700')

    # Slider state: clear only the DIM trail when m changes
    state = {'m': int(m_slider.val), 'reset_dim': False}

    def set_active_m(val):
        state['m'] = int(val)
        state['reset_dim'] = True  # request clearing the dim trail on next frame
    m_slider.on_changed(set_active_m)

    # Keyboard +/- to adjust m
    def on_key(event):
        if event.key in ['+', 'equal'] and state['m'] < len(terms_all):
            m_slider.set_val(state['m'] + 1)
        elif event.key in ['-', 'minus'] and state['m'] > 1:
            m_slider.set_val(state['m'] - 1)
    fig.canvas.mpl_connect('key_press_event', on_key)

    def init():
        trace_dim.set_data([], [])
        trace_head.set_data([], [])
        tip.set_offsets([[0,0]])
        for a, c in zip(arms, circles):
            a.set_data([], []); c.set_data([], [])
        return arms + circles + [trace_dim, trace_head, tip]

    def update(i):
        nonlocal trail
        t = ts[i]
        m = state['m']
        terms = terms_all[:m]
        radii = radii_all[:m]

        # Clear only the dim trail (keep bright head) when the slider changed
        if state['reset_dim']:
            if len(trail) > 0:
                trail = trail = np.zeros((0,2))
            trace_dim.set_data([], [])
            state['reset_dim'] = False

        # Compute centers/tips for active terms only
        c = 0+0j
        centers = []
        tips = []
        for k, Xk in terms:
            tip_cplx = c + Xk * np.exp(1j * 2*np.pi * k * t)
            centers.append(c); tips.append(tip_cplx)
            c = tip_cplx

        C = np.array(centers).view(float).reshape(-1,2) if centers else np.zeros((0,2))
        P = np.array(tips).view(float).reshape(-1,2) if tips else np.zeros((0,2))

        # Update only the first m arms/circles; hide the rest
        for j in range(len(terms_all)):
            if j < m:
                cxy, pxy, r = C[j], P[j], radii[j]
                arms[j].set_data([cxy[0], pxy[0]], [cxy[1], pxy[1]])
                circ = cxy + r * unit_circle
                circles[j].set_data(circ[:,0], circ[:,1])
            else:
                arms[j].set_data([], [])
                circles[j].set_data([], [])

        # Trail and tip
        fxy = np.array([c.real, c.imag]) if m > 0 else np.array([0.0, 0.0])
        trail = np.vstack([trail, fxy[None,:]])
        if len(trail) > trail_len: trail = trail[-trail_len:]
        trace_dim.set_data(trail[:,0], trail[:,1])

        head = trail[-min(HEAD_WIN, len(trail)):]
        trace_head.set_data(head[:,0], head[:,1])

        tip.set_offsets([fxy])
        pulse = 40 + 25 * (0.5*(1 + np.sin(2*np.pi*(i/30.0))))
        tip.set_sizes([pulse])

        return arms + circles + [trace_dim, trace_head, tip]

    ani = FuncAnimation(fig, update, init_func=init, frames=Tframes, interval=1000/fps, blit=False)
    plt.show()
    return ani

def pointeur():
    global after_id
    if running and condition:
        global x, y
        x, y = xycan[0] + (pyautogui.position()[0]-xyscr[0]), xycan[1] + (pyautogui.position()[1]-xyscr[1])
        if mode == "pencil":
            place(size)
        if mode == "eraser":
            enleve(size)
    if running:
        after_id = root.after(1, pointeur)

def place(size):
    if 0 < x - x % size + size < 801 and 0 < y - y % size + size < 801 and draw[y // size][x // size] == 0:
        draw[y // size][x // size] = canvas.create_rectangle(
            (x - x % size, y - y % size),
            (x - x % size + size, y - y % size + size),
            fill="white", outline="white"
        )
        data.append((x // size, y // size))

def enleve(size):
    if 0 < x - x % size + size < 801 and 0 < y - y % size + size < 801 and draw[y // size][x // size] != 0:
        canvas.delete(draw[y // size][x // size])
        draw[y // size][x // size] = 0
        t = (x // size, y // size)
        if t in data:
            data.remove(t)

def beg(event):
    global xycan, condition, xyscr
    xycan, condition, xyscr = [event.x, event.y], True, pyautogui.position()

def end(event):
    global condition
    condition = False

def pencil():
    global mode
    bg2.configure(bg="white")
    bg1.configure(bg="green")
    mode = "pencil"

def eraser():
    global mode
    bg2.configure(bg="green")
    bg1.configure(bg="white")
    mode = "eraser"

def on_return(event):
    global running, after_id, _ANIM
    title = text.get("1.0", "end-1c")
    fname = title if title else str(len(os.listdir()))
    clean = dedupe_consecutive(data)
    clean = close_loop_pts(clean)
    clean = resample_equal_arclen(clean, M=len(clean))
    np.save(fname, clean)
    freqs = run_fourier(clean)
    running = False
    if after_id is not None:
        try:
            root.after_cancel(after_id)
        except Exception:
            pass
    root.destroy()
    _ANIM = show_epicycles_from_coeffs(freqs, target=np.asarray(clean), top_terms=300)

size = 16

if len(sys.argv) > 1:
    loaded = np.load(sys.argv[1], allow_pickle=True)
    data = loaded.tolist() if hasattr(loaded, "tolist") else loaded
    clean = dedupe_consecutive(data)
    clean = close_loop_pts(clean)
    clean = resample_equal_arclen(clean, M=len(clean))
    freqs = run_fourier(clean)
    _ANIM = show_epicycles_from_coeffs(freqs, target=np.asarray(clean), top_terms=300)
    sys.exit(0)

data = []
draw = [[0 for _ in range(800//size)] for _ in range(800//size)]
root = Tk()
canvas = Canvas(root, background="black", width=800, height=910)
for i in range(0, 801, size):
    canvas.create_line((0, i), (800, i), fill='grey25', width=1)
    canvas.create_line((i, 0), (i, 800), fill='grey25', width=1)
canvas.pack()
canvas.focus_set()

condition = False
mode = "pencil"
pointeur()

bg1 = LabelFrame(root, bd=6, bg="green")
bg1.place(x=250, y=812)
icon1 = PhotoImage(file='pencil.png')
Button(bg1, height=25, width=25, image=icon1, command=pencil).pack()

bg2 = LabelFrame(root, bd=6, bg="white")
bg2.place(x=250, y=857)
icon2 = PhotoImage(file='eraser.png')
Button(bg2, height=25, width=25, image=icon2, command=eraser).pack()

textf = LabelFrame(root, bg="white")
textf.place(x=320, y=850)
text = Text(textf, height=1, width=30)
text.pack()
text.bind("<Return>", on_return)

canvas.bind("<Button-1>", beg)
canvas.bind("<ButtonRelease-1>", end)

root.mainloop()
