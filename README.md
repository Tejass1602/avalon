# Avalon

> A real-time, 5-mode computer vision hand-tracking art piece exploring the intersection of gravitational physics, bleach-bypass cinema aesthetics, and bare-metal OpenCV/NumPy performance.

![Avalon](docs/preview.gif)

## Concept & Artistic Philosophy

Avalon is not a "hand tracking demo." It is a **real-time cinematic instrument** where the body becomes a gravitational agent, warping light, fracturing space, and conjuring phantom echoes through the mathematics of general relativity, fracture mechanics, and optical physics—all rendered in the stark, desaturated palette of bleach-bypass 35mm film.

**Aesthetic pillars:**
- **Bleach-bypass grading**: ~75% desaturation, crushed shadows (S-curve toe), rolled highlights (shoulder), cold ash tint, heavy optical vignette
- **Halation bloom**: 2-pass downsampled Gaussian bloom mimicking 35mm film halation—white-hot cores and crimson edges bleed organically
- **Live film grain**: Vectorized procedural grain at 35mm resolution
- **2.39:1 Cinemascope letterbox**: True cinematic framing with HUD tucked in the margins
- **Minimalist HUD**: 1px hairline monospace text in bone-white/crimson—zero gamer brackets

**Color palette (BGR):**
| Role | Color | Hex |
|------|-------|-----|
| Bone White | (245, 245, 245) | #F5F5F5 |
| Blood Crimson | (30, 30, 180) | #B41E1E |
| Burnt Ember | (20, 80, 160) | #A05014 |
| Charcoal | (25, 25, 25) | #191919 |
| Silver | (180, 180, 180) | #B4B4B4 |
| Ash | (60, 60, 60) | #3C3C3C |

---

## System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Webcam     │────►│ MediaPipe    │────►│ One-Euro Filter  │
│  (BGR)      │     │ Hands (RGB)  │     │ + Velocity Est.  │
└─────────────┘     └──────────────┘     └────────┬─────────┘
                                                   │
                    ┌──────────────────────────────┘
                    ▼
           ┌──────────────────┐     ┌──────────────────┐
           │ Gesture State    │────►│ Mode Engine      │
           │ Machine          │     │ (5 Modes)        │
           │ (Hysteresis)     │     └────────┬─────────┘
           └──────────────────┘              │
                    │                        ▼
                    │               ┌──────────────────┐
                    │               │ Cinema Renderer  │
                    └──────────────►│ • Bleach-Bypass  │
                                    │ • Halation Bloom │
                                    │ • Film Grain     │
                                    │ • Letterbox      │
                                    │ • HUD            │
                                    └────────┬─────────┘
                                             │
                                             ▼
                                      ┌─────────────┐
                                      │ Display     │
                                      │ (2.39:1)    │
                                      └─────────────┘
```

**Data flow:**
1. **Camera** → BGR frame (1280×720 @ 60 FPS target)
2. **MediaPipe Hands** → 21 landmarks × 2 hands, normalized [0,1] + depth
3. **Coordinate transform** → Screen px (X mirrored for selfie view)
4. **One-Euro filter** per landmark → smoothed positions + velocity (px/s)
5. **Gesture state machine** (hysteresis) → `OPEN_PALM`, `CLOSED_FIST`, `PINCH`, `PEACE_SIGN`
6. **Mode engine** → Physics simulation per mode (particles, fields, geometry)
7. **Cinema Renderer** → Graded frame + VFX layer + bloom + grain + letterbox + HUD

---

## Deep-Dive: Mode 1 — Singularity (Gravitational Lensing)

### Physics: Schwarzschild Lensing

The gravitational deflection angle for a light ray passing a point mass in the weak-field limit:

$$\alpha = \frac{4GM}{c^2 b} = \frac{2R_s}{b}$$

where $R_s = \frac{2GM}{c^2}$ is the Schwarzschild radius and $b$ is the impact parameter.

For a **radial deflection** in the image plane (small angles), the displacement from the unlensed position $\vec{r}_{in}$ to the lensed position $\vec{r}_{out}$ is:

$$\Delta \vec{r} = \vec{r}_{out} - \vec{r}_{in} \approx \frac{R_s^2}{r_{in}} \hat{r}$$

Inverting for `cv2.remap` (which maps **output → input** coordinates):

Given output radius $r_{out}$, solve for input radius $r_{in}$:
$$r_{out} = r_{in} + \frac{R_s^2}{r_{in}} \quad \Rightarrow \quad r_{in}^2 - r_{out} r_{in} + R_s^2 = 0$$

$$r_{in} = \frac{r_{out} - \sqrt{r_{out}^2 - 4R_s^2}}{2} \quad \text{(outer solution)}$$

For $r_{out} \le 2R_s$ (inside photon sphere), the discriminant is negative—we clamp to the event horizon $r_{in} = R_s$.

The **photon ring** at $r = 1.5 R_s$ is rendered as a razor-thin bone-white ring with a burnt-ember halation fade.

### Ash Particle Orbitals

Particles orbit with centripetal gravity + drag:
$$\vec{a} = -\frac{GM}{r^2}\hat{r} - \gamma \vec{v}$$

where $\gamma = 1 - \text{ORBIT\_DRAG} \approx 0.005$ per frame. Initial tangential velocity set to $0.7 \times v_{keplerian}$ for stable, decaying orbits.

### Controls

| Input | Action |
|-------|--------|
| `CLOSED_FIST` | Anchor singularity to palm center (spring-damper) |
| Two-hand distance | Scale $R_s$ (Schwarzschild radius) |
| Release fist while moving fast | Slingshot with imparted velocity |
| `1` key | Select Mode 1 |
| `PEACE_SIGN` hold 1.5s | Cycle to next mode |

---

## Deep-Dive: Mode 2 — Fracture (Impact Frame & Duality)

### State Machine

```
SEPARATE → IMPACT (0.2s) → FUSED → COOLDOWN → SEPARATE
```

**SEPARATE**: Left hand (`Left` handedness) generates a **gravity well** — bone-white/silver particles pulled inward by inverse-square force. Right hand (`Right` handedness) emits a **shockwave field** — blood-crimson particles pushed outward by inverse-square repulsion, plus expanding rings.

**IMPACT**: Triggered when normalized palm-to-palm distance $d_{norm} < 0.08$ (≈8% of frame diagonal). A **psychological impact frame** lasts 0.2s:
- Full-frame high-contrast negative/invert flash (monochrome)
- Horizontal chromatic aberration: R/G/B channels split by $\pm 14$ px, decaying linearly to 0 over 0.2s

**FUSED**: Unstable core forms at midpoint between palms. Lasts 3s (`FUSED_CORE_LIFE`):
- White-hot core (30px) with crimson fringe (50px) and outer glow (80px)
- **Procedural lightning filaments** between corresponding fingertips (thumb↔thumb, index↔index, etc.) using **midpoint displacement** (recursive subdivision):
  - Start with line segment $[P_{start}, P_{end}]$
  - Recursively insert midpoints with perpendicular jitter $\sim \mathcal{U}(-J, J) \cdot 2^{-depth}$
  - $J = 12$ px (`LIGHTNING_JITTER`), depth = 8 (`LIGHTNING_SEGMENTS`)
  - Regenerated every frame for crackling effect

**COOLDOWN**: 1s grace period before returning to SEPARATE.

### Controls (Mode 2)

| Input | Action |
|-------|--------|
| Left `CLOSED_FIST` / `OPEN_PALM` | Gravity well center (palm) |
| Right `CLOSED_FIST` / `OPEN_PALM` | Shockwave center (palm) |
| Two hands close (< threshold) | Trigger IMPACT → FUSED |
| Hands separate | Return to SEPARATE after COOLDOWN |
| `2` key | Select Mode 2 |

---

## Deep-Dive: Mode 3 — Phantom Echo (Memory Afterimage)

### Ghost Ring Buffer

A fixed-length ring buffer (`ECHO_BUFFER_LEN = 14` frames) stores downsampled (1/4 resolution) **foreground silhouettes** computed per frame:

1. **Frame differencing**: $|I_t - B_t| > \tau_{diff}$ where $B_t$ is a slow background model ($B_{t+1} = (1-\alpha)B_t + \alpha I_t$, $\alpha=0.01$)
2. **Hand mask**: Convex hull of 21 landmarks, dilated with 15px elliptical kernel
3. **Silhouette**: $S_t = \max(\text{diff}, \text{hand\_mask})$ → downscaled to 320×180
4. **Motion mask**: High-velocity landmarks ($v > 100$ px/s) splatted as discs, downscaled

### Haunting Trails (Echo Compositing)

Each buffer frame $i$ (age $a = N-1-i$) contributes to VFX layer with exponential decay:

$$\alpha_i = \alpha_{decay}^a, \quad \alpha_{decay} = 0.85$$

$$\text{VFX} = \sum_i \alpha_i \cdot \text{upsample}(S_i) \otimes \text{charcoal} + \alpha_i \cdot \text{edges}(\text{upsample}(M_i)) \otimes \text{crimson}$$

where $M_i$ = motion mask, $\text{edges}(\cdot)$ = Canny edge detection, $\otimes$ = color multiplication.

### Ash Ribbons (Fingertip Trails)

Per-fingertip history (15 frames) rendered as **calligraphic tapered ribbons**:

- Width $\propto 1 + \min(v, 500)/500$
- Alpha $\propto e^{-3 \cdot \text{age}}$
- Color: charcoal → crimson when $v > 300$ px/s (`ECHO_CRIMSON_VEL_THRESH`)
- High-velocity tips emit **ash particles** (charcoal, slow fall, drag)

### Controls (Mode 3)

| Input | Action |
|-------|--------|
| Any hand movement | Generates echoes automatically |
| Fast fingertip motion ($v > 300$ px/s) | Crimson edge outlines + ash emission |
| `3` key | Select Mode 3 |

---

## Deep-Dive: Mode 4 — Astrolabe (3D Celestial Reticle)

### 3D Palm Orientation

From MediaPipe's 21 3D landmarks (normalized $[0,1]$ with depth $z$), compute the **palm normal** $\vec{n}$ via cross product of two vectors spanning the palm plane:

$$\vec{v}_1 = \text{index\_mcp} - \text{wrist}, \quad \vec{v}_2 = \text{pinky\_mcp} - \text{wrist}$$
$$\vec{n} = \frac{\vec{v}_1 \times \vec{v}_2}{\|\vec{v}_1 \times \vec{v}_2\|}$$

The normal is oriented toward the camera (negative $z$ in MediaPipe coordinates). This gives a true 3D orientation that updates in real-time as the hand rotates.

### Perspective Projection

A virtual pinhole camera projects 3D points to 2D screen space:

$$\begin{bmatrix} u \\ v \end{bmatrix} = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \end{bmatrix} \begin{bmatrix} X/Z \\ Y/Z \\ 1 \end{bmatrix}$$

where $f = 1.2 \times \text{width}$ (focal length), $(c_x, c_y) = (\text{width}/2, \text{height}/2)$. MediaPipe coordinates $(x,y,z) \in [0,1]$ are shifted to camera space: $X = (x-0.5)W, Y = (y-0.5)H, Z = -z \cdot W$.

### Counter-Rotating Rings

$N$ rings ($N=5$) at radii $r_k = R \cdot (0.4 + 0.6 \cdot k/(N-1))$ rotate at speeds $\omega_k = \omega_0 \cdot (1 + 0.15k) \cdot (-1)^k$ (alternating directions). Each ring is a polygon of 36 vertices generated in the palm's local frame:

$$\vec{p}_i = \vec{c} + r (\vec{u} \cos\theta_i + \vec{v} \sin\theta_i), \quad \theta_i = \frac{2\pi i}{36} + \phi_k$$

where $\{\vec{u}, \vec{v}, \vec{n}\}$ is an orthonormal basis, $\phi_k$ is the ring's phase offset. Vertices are projected via the perspective matrix and connected with `cv2.LINE_AA`.

### Geometric Chords & Degree Markings

- **Star polygon** $\{12/5\}$: 12 vertices on a circle, connect each to the 5th next.
- **Degree ticks**: 36 radial lines (every 10°) at $0.85R \to 0.95R$.
- **Central crosshair**: Fixed at projected palm center.

### Two-Hand Expansion

Normalized palm distance $d_{norm} = \|\vec{p}_L - \vec{p}_R\| / \sqrt{W^2+H^2}$ maps to scale:
$$S = \text{lerp}(d_{norm}, [0.08, 0.5], [0.5, 3.0])$$
Target radius $R_{target} = R_{base} \cdot S$, smoothed with exponential interpolation. During expansion, **ember sparks** emitted tangentially at ring edge with velocity $\vec{v}_{tan} = \dot{R} \cdot \hat{\theta}$.

### Controls (Mode 4)

| Input | Action |
|-------|--------|
| Hand rotation | Tilts/foreshortens astrolabe in 3D |
| Two-hand distance | Expands/contracts central reticle |
| Fast expansion | Sheds tangential ember sparks |
| `4` key | Select Mode 4 |

---

## Deep-Dive: Mode 5 — Ash Filament (Ash Field & Exposed Filaments)

### Persistent Density Buffer (1/4 Resolution)

A float32 buffer $D \in \mathbb{R}^{H/4 \times W/4}$ stores **smoke/ash density**. Each frame:

1. **Velocity splatting**: Hand landmark velocities $\vec{v}_i$ added to buffer velocity field $\vec{V}$ via Gaussian splats ($\sigma=2$ px).
2. **Diffusion**: Gaussian blur $D \leftarrow G_\sigma * D$ ($\sigma = 5$ px kernel).
3. **Buoyancy advection**: Upward shift $D_{y-shift} = D[y+\Delta y, x]$, $\Delta y = v_{buoy} \cdot dt \cdot 0.25$ ($v_{buoy}=30$ px/s).
4. **Decay**: $D \leftarrow 0.95 \cdot D$ (exponential dissipation).

Hand palms add local density: $D[\text{palm}] \leftarrow D[\text{palm}] + 0.3$.

Upsampled to full resolution for compositing:
$$\text{VFX}_{smoke} = D_{up} \otimes \text{charcoal}, \quad \text{VFX}_{ember} = \mathbb{1}_{D_{up}>0.4} \otimes \text{crimson}$$

### Midpoint Displacement Filaments

When two hands detected, pair corresponding fingertips (thumb↔thumb, index↔index, etc.). For each pair $(\vec{p}_0, \vec{p}_1)$, generate a **cracking filament** via recursive midpoint displacement:

1. Start with segment $[\vec{p}_0, \vec{p}_1]$.
2. Recursively (depth $d=6$): for each segment $[\vec{a}, \vec{b}]$, insert midpoint $\vec{m} = (\vec{a}+\vec{b})/2 + \vec{j}$ where $\vec{j} \perp (\vec{b}-\vec{a})$, $\|\vec{j}\| \sim \mathcal{U}(-J, J) \cdot 2^{-d}$, $J \approx 12$ px.
3. Regenerate every frame for live "crackling" effect.

**Halation rendering**: Draw filament twice — wide dim crimson halo (radius 3px) + thin bright bone-white core (1px), both additive.

### Controls (Mode 5)

| Input | Action |
|-------|--------|
| Hand movement | Stirs ash field (velocity splats) |
| Two hands | Filaments between paired fingertips |
| Palms close | Denser smoke at center |
| `5` key | Select Mode 5 |

---

## Cross-Platform Setup Guide

### Arch / EndeavourOS

```bash
# System dependencies
sudo pacman -S python opencv v4l-utils libglvnd

# Virtual environment (bash/zsh)
python -m venv .venv
source .venv/bin/activate

# Virtual environment (fish)
python -m venv .venv
source .venv/bin/activate.fish

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt

# Webcam permissions
sudo usermod -aG video $USER
# Log out/in or: newgrp video
```

### Ubuntu / Debian

```bash
# System dependencies
sudo apt update
sudo apt install -y python3 python3-venv python3-opencv libgl1 libglib2.0-0 v4l-utils

# Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt

# Webcam permissions
sudo usermod -aG video $USER
# Log out/in
```

### Fedora

```bash
# System dependencies
sudo dnf install -y python3 python3-devel opencv mesa-libGL v4l-utils

# Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt

# Webcam permissions
sudo usermod -aG video $USER
# Log out/in
```

### Windows 10/11

> **Note:** MediaPipe wheels require Python 3.10–3.11. Python 3.12+ may fail.

```powershell
# Install Python 3.11 from python.org or winget
winget install Python.Python.3.11

# Virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt

# Webcam: OpenCV uses DirectShow backend (CAP_DSHOW) automatically
# If camera index 0 fails, try 1, 2, or use:
# python -c "import cv2; [print(i) for i in range(5) if cv2.VideoCapture(i, cv2.CAP_DSHOW).isOpened()]"
```

---

## Controls & Configuration

### Keyboard

| Key | Action |
|-----|--------|
| `1`–`5` | Switch mode |
| `q` / `ESC` | Quit |

### Gesture

| Gesture | Action |
|---------|--------|
| `PEACE_SIGN` hold 1.5s | Cycle to next mode (with impact flash) |
| `CLOSED_FIST` | Mode 1: Anchor singularity |
| Two `OPEN_PALM` | Mode 1: Scale $R_s$ by palm distance |
| Two hands close | Mode 2: Trigger IMPACT → FUSED |
| Fast hand motion | Mode 3: Crimson echoes + ash ribbons |
| Hand rotation | Mode 4: Tilt/foreshorten 3D astrolabe |
| Two-hand pull | Mode 4: Expand central reticle |
| Hand movement | Mode 5: Stir ash field |
| Two hands | Mode 5: Filaments between fingertips |

### Tuning `config.py`

| Parameter | Effect | Typical Range |
|-----------|--------|---------------|
| `SMOOTHING_ALPHA` | Landmark smoothing (lower = smoother) | 0.2–0.5 |
| `ONE_EURO_BETA` | Speed sensitivity | 0.005–0.02 |
| `DESATURATE_FACTOR` | Bleach-bypass intensity | 0.6–0.9 |
| `BLOOM_THRESHOLD` | Highlight extraction point | 0.8–0.95 |
| `BLOOM_GAIN` | Bloom intensity | 1.0–3.0 |
| `GRAIN_INTENSITY` | Film grain strength | 0.01–0.05 |
| `SINGULARITY_BASE_RS` | Default black hole size (px) | 80–200 |

### Common Fixes

| Issue | Fix |
|-------|-----|
| Camera index mismatch | Change `CAMERA_INDEX` in `config.py` |
| Wayland/OpenCV window issues | `export QT_QPA_PLATFORM=xcb` or use `cv2.WINDOW_GUI_NORMAL` |
| Low FPS | Reduce `FRAME_WIDTH`/`FRAME_HEIGHT`, increase `GRAIN_SIZE` |
| MediaPipe not detecting | Increase `MIN_DETECTION_CONFIDENCE`, improve lighting |
| Gesture flicker | Adjust hysteresis thresholds (`*_ENTER_THRESH` vs `*_EXIT_THRESH`) |

---

## Development Roadmap

| Day | Milestone | Modes |
|-----|-----------|-------|
| 1 | Core pipeline, Cinema Renderer, Mode 1 (Singularity) | ✓ Singularity |
| 2 | Mode 2 (Fracture), Mode 3 (Phantom Echo), Gesture switcher | ✓ Fracture, ✓ Phantom Echo |
| 3 | Mode 4 (Astrolabe), Mode 5 (Ash Filament), Full polish | ✓ Astrolabe, ✓ Ash Filament |

---

## License

MIT — See [LICENSE](LICENSE) for details.

---

*Built with OpenCV, MediaPipe, NumPy — zero GPU dependencies, pure CPU vectorized performance.*