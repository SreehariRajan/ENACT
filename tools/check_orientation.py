import numpy as np
from scipy.spatial.transform import Rotation as R

# ── Check YOUR keyframe convention ────────────────────────────────────
kf = np.load("outputs/demo/trial/motion/keyframes_blender/keyframe_01_frame000.npz",
             allow_pickle=True)
go = np.array(kf["global_orient"]).reshape(3)
tr = np.array(kf["transl"]).reshape(3)

rot   = R.from_rotvec(go)
up    = rot.apply([0, 1, 0])   # where does body "up" point in world?
fwd   = rot.apply([0, 0, 1])   # where does body "forward" point?

print("=== YOUR KEYFRAME ===")
print(f"transl          : {tr}")
print(f"root_orient aa  : {go}")
print(f"body 'up' [0,1,0] rotated → world : {up.round(3)}")
print(f"body 'fwd' [0,0,1] rotated → world: {fwd.round(3)}")
print()
# INTERPRET:
# If Y-up world: up should be close to [0,1,0]  fwd close to [0,0,1] or [-1,0,0] etc
# If Z-up world: up should be close to [0,0,1]

# ── Check KIMODO AMASS output convention ──────────────────────────────
kim = np.load("outputs/demo/trial/motion/kimodo_output_amass.npz",
              allow_pickle=True)
go_k = np.array(kim["root_orient"][0]).reshape(3)
tr_k = np.array(kim["trans"][0])

rot_k = R.from_rotvec(go_k)
up_k  = rot_k.apply([0, 1, 0])
fwd_k = rot_k.apply([0, 0, 1])

print("=== KIMODO AMASS OUTPUT ===")
print(f"trans[0]        : {tr_k}")
print(f"root_orient[0]  : {go_k}")
print(f"body 'up' world : {up_k.round(3)}")
print(f"body 'fwd' world: {fwd_k.round(3)}")
print()
# For a standing person in Y-up: up ≈ [0,1,0], fwd ≈ [x, 0, z]
# For a standing person in Z-up: up ≈ [0,0,1], fwd ≈ [x, y, 0]

# ── Quick decision table ──────────────────────────────────────────────
print("=== DIAGNOSIS ===")
for label, (up_v, tr_v) in [("YOUR KF", (up, tr)), ("KIMODO", (up_k, tr_k))]:
    if abs(up_v[1]) > 0.7:
        conv = "Y-up  (no correction needed)"
    elif abs(up_v[2]) > 0.7:
        conv = "Z-up  (needs R_x(-90) correction)"
    else:
        conv = f"UNKNOWN — up vector is {up_v.round(3)}"
    
    height_axis = "Y" if abs(tr_v[1]) > abs(tr_v[2]) else "Z"
    print(f"{label:12s}: {conv}")
    print(f"             height stored in {height_axis} axis  trans={tr_v.round(3)}")