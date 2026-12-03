"""
Configuration constants for the Avalon hand-tracking art piece.

All tunable parameters with physical/visual rationale. Units: pixels, seconds, normalized [0,1].
"""

# ──────────────────────────────────────────────────────────────
# Camera / Pipeline
# ──────────────────────────────────────────────────────────────
CAMERA_INDEX = 0                    # /dev/videoX index; change if multiple cameras
FRAME_WIDTH = 1280                  # Capture width (px); higher = more detail, lower FPS
FRAME_HEIGHT = 720                  # Capture height (px); 16:9 aspect for 2.39:1 letterbox
TARGET_FPS = 60                     # Target loop rate; dt clamped for physics stability

# ──────────────────────────────────────────────────────────────
# MediaPipe Hands
# ──────────────────────────────────────────────────────────────
MAX_NUM_HANDS = 2                   # Max simultaneous hands; 2 enables dual-hand modes
MIN_DETECTION_CONFIDENCE = 0.6      # Lower = more detections, more false positives
MIN_TRACKING_CONFIDENCE = 0.6       # Lower = smoother tracking, more drift

# ──────────────────────────────────────────────────────────────
# Landmark Smoothing (One-Euro / EMA hybrid)
# ──────────────────────────────────────────────────────────────
SMOOTHING_ALPHA = 0.35              # EMA factor for position; lower = smoother, more lag
VELOCITY_ALPHA = 0.25               # EMA factor for velocity (px/s); lower = smoother vectors
ONE_EURO_MIN_CUTOFF = 1.0           # Minimum cutoff frequency (Hz) for dynamic smoothing
ONE_EURO_BETA = 0.007               # Speed sensitivity; higher = more responsive to fast motion
ONE_EURO_D_CUTOFF = 1.0             # Derivative cutoff for velocity estimation

# ──────────────────────────────────────────────────────────────
# Gesture State Machine (Hysteresis-backed)
# ──────────────────────────────────────────────────────────────
# Pinch: distance between thumb_tip (4) and index_tip (8) normalized by hand scale
PINCH_ENTER_THRESH = 0.045          # Enter pinch when tip distance < this * hand_scale
PINCH_EXIT_THRESH = 0.065           # Exit pinch when tip distance > this * hand_scale (hysteresis)

# Fist: mean distance of fingertips (8,12,16,20) to palm center (0)
FIST_ENTER_THRESH = 0.35            # Enter fist when mean fingertip distance < this * hand_scale
FIST_EXIT_THRESH = 0.45             # Exit fist when mean fingertip distance > this * hand_scale

# Peace sign: index/middle extended, ring/pinky folded
PEACE_ENTER_THRESH = 0.55           # Enter when index/middle extended AND ring/pinky folded
PEACE_EXIT_THRESH = 0.45            # Exit with hysteresis

# Open palm: all fingertips extended beyond threshold
OPEN_ENTER_THRESH = 0.55            # Enter when all 4 fingertips extended
OPEN_EXIT_THRESH = 0.45             # Exit with hysteresis

# Two-hand interaction
PALM_COLLISION_THRESH = 0.08        # Normalized distance for palm-to-palm collision trigger
TWO_HAND_SCALE_MIN = 0.5            # Min scale factor from two-hand distance
TWO_HAND_SCALE_MAX = 3.0            # Max scale factor from two-hand distance

# Gesture hold for mode switching
PEACE_HOLD_DURATION = 1.5           # Seconds holding PEACE_SIGN to cycle mode

# ──────────────────────────────────────────────────────────────
# Cinema Renderer — Bleach-Bypass Grade
# ──────────────────────────────────────────────────────────────
DESATURATE_FACTOR = 0.75            # 0.0 = full color, 1.0 = pure luminance; 0.75 = bleach-bypass
SHADOW_CRUSH = 0.15                 # S-curve toe: lifts blacks to crushed charcoal
HIGHLIGHT_ROLL = 0.85               # S-curve shoulder: rolls off highlights to silver
COLD_TINT_STRENGTH = 0.08           # Blue/cyan push in shadows (0-1); ash/cinematic feel
VIGNETTE_STRENGTH = 0.45            # Radial falloff intensity (0-1); heavy optical vignette
VIGNETTE_EXPONENT = 2.2             # Falloff curve; 2.2 ≈ physical lens cosine^4

# ──────────────────────────────────────────────────────────────
# Cinema Renderer — Halation Bloom (2-pass downsampled Gaussian)
# ──────────────────────────────────────────────────────────────
BLOOM_THRESHOLD = 0.88              # Luminance threshold (0-1) for bloom extraction
BLOOM_GAIN = 1.8                    # Multiplier on extracted highlights
BLOOM_KNEE = 0.15                   # Soft knee width for threshold transition
BLOOM_RADIUS_1 = 8                  # First pass blur radius (px) at 1/4 res (reduced for perf)
BLOOM_RADIUS_2 = 16                 # Second pass blur radius (px) at 1/8 res (reduced for perf)
BLOOM_COMPOSITE_GAIN = 0.6          # Final add-weight onto graded frame

# ──────────────────────────────────────────────────────────────
# Cinema Renderer — Film Grain
# ──────────────────────────────────────────────────────────────
GRAIN_INTENSITY = 0.025             # Std dev of Gaussian noise (0-1); subtle 35mm texture
GRAIN_SIZE = 1                      # 1 = per-pixel, 2 = 2x2 blocks (faster, coarser)

# ──────────────────────────────────────────────────────────────
# Cinema Renderer — Letterbox / HUD
# ──────────────────────────────────────────────────────────────
LETTERBOX_RATIO = 2.39 / 1.0        # Cinemascope 2.39:1; black bars top/bottom
HUD_FONT_SCALE = 0.35               # Tiny monospace text scale
HUD_LINE_THICKNESS = 1              # 1px hairline for all HUD elements

# ──────────────────────────────────────────────────────────────
# Color Palette (BGR for OpenCV)
# ──────────────────────────────────────────────────────────────
COLOR_BONE_WHITE = (245, 245, 245)      # Stark highlight / photon ring
COLOR_BLOOD_CRIMSON = (30, 30, 180)     # Spider-lily red (BGR)
COLOR_BURNT_EMBER = (20, 80, 160)       # Amber/orange ember glow
COLOR_CHARCOAL = (25, 25, 25)           # Deep crushed black
COLOR_SILVER = (180, 180, 180)          # Desaturated midtone
COLOR_ASH = (60, 60, 60)                # Drifting ash particle

# ──────────────────────────────────────────────────────────────
# Physics / Particle Constants
# ──────────────────────────────────────────────────────────────
PARTICLE_DRAG = 0.98                  # Per-frame velocity multiplier; 0.98 ≈ air drag
GRAVITY_ACCEL = 400.0                 # Downward acceleration (px/s^2) for ash drift
ORBIT_GRAVITY = 1200.0                # Central gravity for orbiting particles (px/s^2)
ORBIT_DRAG = 0.995                  # Orbital drag; near-conservation for stable rings
MIN_PARTICLE_LIFE = 0.5               # Minimum particle lifetime (s)
MAX_PARTICLE_LIFE = 3.0               # Maximum particle lifetime (s)

# ──────────────────────────────────────────────────────────────
# Mode-Specific Constants
# ──────────────────────────────────────────────────────────────
# Singularity (Mode 1)
SINGULARITY_BASE_RS = 120             # Base Schwarzschild radius (px) at scale=1.0
SINGULARITY_MIN_RS = 40               # Minimum radius clamp
SINGULARITY_MAX_RS = 400              # Maximum radius clamp
PHOTON_RING_WIDTH = 2                 # Photon ring thickness (px)
PHOTON_RING_FADE = 0.15               # Exponential fade from ring outward
ASH_PARTICLE_COUNT = 100              # Number of orbiting ash/ember particles

# Fracture (Mode 2)
IMPACT_FLASH_DURATION = 0.2           # Psychological impact frame duration (s)
CHROMATIC_SPLIT_MAX = 14              # Max horizontal RGB split (px) at impact
FUSED_CORE_LIFE = 3.0                 # Fused state duration before cooldown (s)
LIGHTNING_SEGMENTS = 8                # Midpoint displacement recursion depth
LIGHTNING_JITTER = 12                 # Perpendicular jitter (px) for crackle

# Phantom Echo (Mode 3)
ECHO_BUFFER_LEN = 14                  # Ring buffer frames for silhouettes
ECHO_ALPHA_DECAY = 0.85               # Per-frame alpha multiplier for echoes
ECHO_CRIMSON_VEL_THRESH = 300         # Velocity (px/s) for crimson edge outline
FINGERTIP_TRAIL_LEN = 15              # Frames of fingertip history for ribbons

# Astrolabe (Mode 4)
ASTROLABE_BASE_RADIUS = 180           # Base radius (px) at scale=1.0
ASTROLABE_RING_COUNT = 5              # Number of counter-rotating rings
ASTROLABE_TICK_COUNT = 36             # Degree markings per ring
ASTROLABE_ROT_SPEED = 0.15            # Base rotation speed (rad/s)
ASTROLABE_EXPAND_SPEED = 200          # Expansion rate (px/s) when palms pull

# Ash Filament (Mode 5)
ASH_BUFFER_SCALE = 0.25               # 1/4 resolution for density buffer
ASH_DIFFUSION = 0.95                  # Per-frame density decay (buoyancy + blur)
ASH_BUOYANCY = 30.0                   # Upward advection velocity (px/s)
ASH_BLUR_KERNEL = 5                   # Gaussian blur kernel for diffusion
FILAMENT_RECURSION = 6                # Midpoint displacement depth
FILAMENT_HALATION = 3                 # Crimson halo radius around filaments