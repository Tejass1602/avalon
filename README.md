# Avalon

Real-time, 5-mode computer vision hand-tracking art piece using OpenCV, MediaPipe, and NumPy. CPU-only, ~30–60 FPS target.

![Avalon](docs/preview.gif)

## Concept

Avalon applies gravitational physics, fracture mechanics, and optical simulation to live hand tracking, rendered with a bleach-bypass 35mm film look: desaturated charcoal and silver, crushed blacks, bone-white highlights, blood-crimson accents, and burnt ember tones. No neon, no gamified UI.

**Aesthetic:**
- Bleach-bypass grade: ~75% desaturation, S-curve shadow crush, highlight roll-off, cold tint, heavy vignette
- 2-pass downsampled Gaussian bloom (halation)
- Live procedural film grain
- 2.39:1 Cinemascope letterbox
- 1px hairline HUD in letterbox margins (mode, FPS, minimal telemetry)

**Color palette (BGR):**

| Role | BGR | Hex |
|------|-----|-----|
| Bone White | (245, 245, 245) | #F5F5F5 |
| Blood Crimson | (30, 30, 180) | #B41E1E |
| Burnt Ember | (20, 80, 160) | #A05014 |
| Charcoal | (25, 25, 25) | #191919 |
| Silver | (180, 180, 180) | #B4B4B4 |
| Ash | (60, 60, 60) | #3C3C3C |

---

## System Architecture

```
Webcam (BGR)
    │
    ▼
MediaPipe Hands (RGB, normalized [0,1] + depth)
    │
    ▼
One-Euro filter per landmark → smoothed positions + velocity (px/s)
    │
    ▼
Gesture state machine (hysteresis) → OPEN_PALM, CLOSED_FIST, PINCH, PEACE_SIGN
    │
    ▼
Mode engine (5 modes) → physics simulation
    │
    ▼
Cinema Renderer → grade + VFX + bloom + grain + letterbox + HUD
    │
    ▼
Display (2.39:1)
```

**Data flow:**
1. Camera → 1280×720 BGR @ 60 FPS target
2. MediaPipe → 21 landmarks × 2 hands, normalized [0,1] + depth
3. Coordinate transform → screen px (X mirrored for selfie view)
4. One-Euro filter → smoothed positions + velocity (px/s)
5. Gesture state machine → discrete gestures with hysteresis
6. Mode engine → per-mode physics (particles, fields, geometry)
7. Cinema Renderer → graded frame + VFX layer + bloom + grain + letterbox + HUD

---

## Mode 1 — Singularity (Gravitational Lensing)

### Physics

Weak-field Schwarzschild deflection:

$$\alpha = \frac{4GM}{c^2 b} = \frac{2R_s}{b}$$

Radial displacement in image plane:

$$\Delta r \approx \frac{R_s^2}{r_{in}}$`

`cv2.remap` requires inverse mapping (output → input):

$$r_{out} = r_{in} + \frac{R_s^2}{r_{in}} \Rightarrow r_{in}^2 - r_{out} r_{in} + R_s^2 = 0$$

$$r_{in} = \frac{r_{out} - \sqrt{r_{out}^2 - 4R_s^2}}{2} \quad \text{(outer solution)}$$

For $r_{out} \le 2R_s$, clamp to $r_{in} = R_s$ (event horizon).

Photon ring at $r = 1.5 R_s$ rendered as 2px bone-white ring with burnt-ember halation fade.

### Ash Orbitals

Centripetal gravity + drag:

$$\vec{a} = -\frac{GM}{r^2}\hat{r} - \gamma \vec{v}, \quad \gamma = 1 - \text{ORBIT\_DRAG} \approx 0.005/\text{frame}$$

Initial tangential velocity: $0.7 \times v_{keplerian}$ for decaying orbits.

### Controls

| Input | Action |
|-------|--------|
| `CLOSED_FIST` | Anchor singularity to palm (spring-damper) |
| Two-hand distance | Scale $R_s$ |
| Release fist while moving fast | Slingshot with imparted velocity |
| `1` key | Select Mode 1 |
| `PEACE_SIGN` hold 1.5s | Cycle to next mode |

---

## Mode 2 — Fracture (Impact Frame & Duality)

### State Machine

```
SEPARATE → IMPACT (0.2s) → FUSED → COOLDOWN → SEPARATE
```

**SEPARATE**: Left hand = gravity well (bone-white/silver, inverse-square pull). Right hand = shockwave (blood-crimson, inverse-square push + expanding rings).

**IMPACT**: Triggered when normalized palm distance $d_{norm} < 0.08$. 0.2s full-frame negative/invert flash + horizontal chromatic split $\pm 14$ px decaying to 0.

**FUSED**: Unstable core at midpoint (3s). White-hot core (30px) + crimson fringe (50px) + outer glow (80px). Midpoint-displacement lightning between paired fingertips (depth 8, jitter 12px, regenerated per frame).

**COOLDOWN**: 1s grace period.

### Controls

| Input | Action |
|-------|--------|
| Left hand | Gravity well center |
| Right hand | Shockwave center |
| Two hands close | Trigger IMPACT → FUSED |
| Hands separate | Return to SEPARATE after COOLDOWN |
| `2` key | Select Mode 2 |

---

## Mode 3 — Phantom Echo (Memory Afterimage)

### Ghost Ring Buffer

Fixed-length deque (14 frames) at 1/4 resolution storing foreground silhouettes per frame:

1. Frame difference: $|I_t - B_t| > \tau_{diff}$, background model $B_{t+1} = (1-\alpha)B_t + \alpha I_t$, $\alpha=0.01$
2. Hand mask: convex hull of 21 landmarks, dilated 15px elliptical kernel
3. Silhouette: $S_t = \max(\text{diff}, \text{hand\_mask})$ → 320×180
4. Motion mask: landmarks with $v > 100$ px/s splatted as discs, downscaled

### Echo Compositing

Frame $i$ (age $a = N-1-i$) contributes with exponential decay:

$$\alpha_i = \alpha_{decay}^a, \quad \alpha_{decay} = 0.85$$

$$\text{VFX} = \sum_i \alpha_i \cdot \text{upsample}(S_i) \otimes \text{charcoal} + \alpha_i \cdot \text{edges}(\text{upsample}(M_i)) \otimes \text{crimson}$$

$M_i$ = motion mask, edges = Canny detection.

### Fingertip Trails

15-frame history per fingertip → tapered ribbons:

- Width $\propto 1 + \min(v, 500)/500$
- Alpha $\propto e^{-3 \cdot \text{age}}$
- Color: charcoal → crimson when $v > 300$ px/s
- High-velocity tips emit ash particles (charcoal, slow fall, drag)

### Controls

| Input | Action |
|-------|--------|
| Any hand movement | Generates echoes |
| Fast fingertip motion ($v > 300$ px/s) | Crimson edges + ash emission |
| `3` key | Select Mode 3 |

---

## Mode 4 — Astrolabe (3D Celestial Reticle)

### 3D Palm Orientation

From MediaPipe 3D landmarks (normalized $[0,1]$ + depth), palm normal via cross product:

$$\vec{v}_1 = \text{index\_mcp} - \text{wrist}, \quad \vec{v}_2 = \text{pinky\_mcp} - \text{wrist}$$
$$\vec{n} = \frac{\vec{v}_1 \times \vec{v}_2}{\|\vec{v}_1 \times \vec{v}_2\|}$$

Normal oriented toward camera (negative $z$ in MediaPipe).

### Perspective Projection

Pinhole model:

$$\begin{bmatrix} u \\ v \end{bmatrix} = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \end{bmatrix} \begin{bmatrix} X/Z \\ Y/Z \\ 1 \end{bmatrix}$$

$f = 1.2 \times \text{width}$, $(c_x, c_y) = (\text{width}/2, \text{height}/2)$. Camera space: $X = (x-0.5)W, Y = (y-0.5)H, Z = -z \cdot W$.

### Counter-Rotating Rings

5 rings at radii $r_k = R \cdot (0.4 + 0.6 \cdot k/4)$, speeds $\omega_k = \omega_0 \cdot (1 + 0.15k) \cdot (-1)^k$. Vertices in palm frame:

$$\vec{p}_i = \vec{c} + r (\vec{u} \cos\theta_i + \vec{v} \sin\theta_i), \quad \theta_i = \frac{2\pi i}{36} + \phi_k$$

$\{\vec{u}, \vec{v}, \vec{n}\}$ orthonormal basis. Projected and connected with `cv2.LINE_AA`.

### Geometry

- Star polygon $\{12/5\}$: 12 vertices, connect each to 5th next
- Degree ticks: 36 radial lines (10° steps) at $0.85R \to 0.95R$
- Central crosshair at projected palm center

### Two-Hand Expansion

Normalized palm distance $d_{norm} = \|\vec{p}_L - \vec{p}_R\| / \sqrt{W^2+H^2}$:

$$S = \text{lerp}(d_{norm}, [0.08, 0.5], [0.5, 3.0])$$

Target radius $R_{target} = R_{base} \cdot S$, exponential interpolation. Ember sparks emitted tangentially during expansion: $\vec{v}_{tan} = \dot{R} \cdot \hat{\theta}$.

### Controls

| Input | Action |
|-------|--------|
| Hand rotation | Tilts/foreshortens reticle in 3D |
| Two-hand distance | Expands/contracts central reticle |
| Fast expansion | Sheds tangential ember sparks |
| `4` key | Select Mode 4 |

---

## Mode 5 — Ash Filament (Ash Field & Exposed Filaments)

### Persistent Density Buffer (1/4 Resolution)

Float32 buffer $D \in \mathbb{R}^{H/4 \times W/4}$, updated per frame:

1. **Velocity splatting**: landmark velocities $\vec{v}_i$ → buffer velocity field via Gaussian splats ($\sigma=2$ px)
2. **Diffusion**: Gaussian blur $D \leftarrow G_\sigma * D$ ($\sigma = 5$ px)
3. **Buoyancy**: upward shift $\Delta y = v_{buoy} \cdot dt \cdot 0.25$ ($v_{buoy}=30$ px/s)
4. **Decay**: $D \leftarrow 0.95 \cdot D$

Palms add density: $D[\text{palm}] \leftarrow D[\text{palm}] + 0.3$.

Upsampled for compositing:

$$\text{VFX}_{smoke} = D_{up} \otimes \text{charcoal}, \quad \text{VFX}_{ember} = \mathbb{1}_{D_{up}>0.4} \otimes \text{crimson}$$

### Midpoint Displacement Filaments

Two hands → pair corresponding fingertips (thumb↔thumb, index↔index, etc.). For each pair $(\vec{p}_0, \vec{p}_1)$:

1. Start segment $[\vec{p}_0, \vec{p}_1]$
2. Recursively (depth 6): insert midpoint $\vec{m} = (\vec{a}+\vec{b})/2 + \vec{j}$, $\vec{j} \perp (\vec{b}-\vec{a})$, $\|\vec{j}\| \sim \mathcal{U}(-J, J) \cdot 2^{-d}$, $J \approx 12$ px
3. Regenerate every frame for crackling effect

Halation: wide dim crimson halo (3px) + thin bright bone-white core (1px), both additive.

### Controls

| Input | Action |
|-------|--------|
| Hand movement | Stirs ash field (velocity splats) |
| Two hands | Filaments between paired fingertips |
| Palms close | Denser smoke at center |
| `5` key | Select Mode 5 |

---

## Cross-Platform Setup

### Arch / EndeavourOS

```bash
sudo pacman -S python opencv v4l-utils libglvnd
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
sudo usermod -aG video $USER
# log out/in
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-opencv libgl1 libglib2.0-0 v4l-utils
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
sudo usermod -aG video $USER
# log out/in
```

### Fedora

```bash
sudo dnf install -y python3 python3-devel opencv mesa-libGL v4l-utils
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
sudo usermod -aG video $USER
# log out/in
```

### Windows 10/11

> MediaPipe wheels require Python 3.10–3.11.

```powershell
winget install Python.Python.3.11
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
# OpenCV uses CAP_DSHOW automatically
# If camera index 0 fails, try 1, 2, or:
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
| `PEACE_SIGN` hold 1.5s | Cycle to next mode (impact flash) |
| `CLOSED_FIST` | Mode 1: anchor singularity |
| Two `OPEN_PALM` | Mode 1: scale $R_s$ |
| Two hands close | Mode 2: trigger IMPACT |
| Fast hand motion | Mode 3: crimson echoes |
| Hand rotation | Mode 4: tilt reticle |
| Two-hand pull | Mode 4: expand reticle |
| Hand movement | Mode 5: stir ash |
| Two hands | Mode 5: filaments |

### Tuning `config.py`

| Parameter | Effect | Range |
|-----------|--------|-------|
| `SMOOTHING_ALPHA` | Landmark smoothing (lower = smoother) | 0.2–0.5 |
| `ONE_EURO_BETA` | Speed sensitivity | 0.005–0.02 |
| `DESATURATE_FACTOR` | Bleach-bypass intensity | 0.6–0.9 |
| `BLOOM_THRESHOLD` | Highlight extraction | 0.8–0.95 |
| `BLOOM_GAIN` | Bloom intensity | 1.0–3.0 |
| `GRAIN_INTENSITY` | Film grain strength | 0.01–0.05 |
| `SINGULARITY_BASE_RS` | Default black hole size (px) | 80–200 |

### Common Fixes

| Issue | Fix |
|-------|-----|
| Camera index mismatch | Change `CAMERA_INDEX` in `config.py` |
| Wayland/OpenCV window issues | `export QT_QPA_PLATFORM=xcb` or `cv2.WINDOW_GUI_NORMAL` |
| Low FPS | Reduce `FRAME_WIDTH`/`FRAME_HEIGHT`, increase `GRAIN_SIZE` |
| MediaPipe not detecting | Increase `MIN_DETECTION_CONFIDENCE`, improve lighting |
| Gesture flicker | Adjust hysteresis thresholds (`*_ENTER_THRESH` vs `*_EXIT_THRESH`) |

---

## Development Roadmap

| Day | Milestone | Modes |
|-----|-----------|-------|
| 1 | Core pipeline, Cinema Renderer, Mode 1 | ✓ Singularity |
| 2 | Mode 2, Mode 3, gesture switcher | ✓ Fracture, ✓ Phantom Echo |
| 3 | Mode 4, Mode 5, polish | ✓ Astrolabe, ✓ Ash Filament |

---

## License

MIT — see [LICENSE](LICENSE).

---

Built with OpenCV, MediaPipe, NumPy — zero GPU dependencies, pure CPU vectorized performance.