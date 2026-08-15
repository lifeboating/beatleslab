"""Spawn / plant joint poses for stand-track recovery resets."""

from __future__ import annotations

# Belly-down pitched recovery (record_recovery_pose @ pitch≈+86° / +1.4986 rad).
FALLEN_ROOT_PITCH = 1.4986
FALLEN_ROOT_Z = 0.2059

# Flat belly on the ground for StandTrack: pitch=0 (chassis bottom horizontal on floor).
# Do NOT use ±90° — that puts a vertical face (nose/tail) on the ground.
# Legs: start FK-safe (no knee-prop); after spawn they may fall freely under physics.
FLAT_BELLY_ROOT_PITCH = 0.0
FLAT_BELLY_ROOT_Z = 0.10

# Curriculum stage-1 (fixed): legs behind chassis, knees tucked UP (not planted on the floor).
# Larger |Knee| folds the shank up so the knee joint is not lying flat on the ground;
# wheels sit higher aft. (Knee link height is mostly set by Hip≈0; tuck reduces scrape.)
FLAT_BELLY_BACK_LEG_JOINT_POS: dict[str, float] = {
    "HipR": -0.02,
    "KneeR": 2.70,
    "HipL": 0.02,
    "KneeL": -2.70,
}

# FRONT-folded fallback (thighs over the nose). Used when random FRONT sampling fails.
FLAT_BELLY_SAFE_LEG_JOINT_POS: dict[str, float] = {
    "HipR": -2.80,
    "KneeR": 1.00,
    "HipL": 2.80,
    "KneeL": -1.00,
}

# Wheels planted, ready to lever.
PLANT_ROOT_PITCH = 1.32
PLANT_ROOT_Z = 0.23

# Belly on mat @ pitch≈86°, legs forward before sweep.
RECOVERY_FALLEN_JOINT_POS: dict[str, float] = {
    "HipR": 0.32,
    "KneeR": 1.23,
    "HipL": -0.40,
    "KneeL": -1.15,
}

RECOVERY_HEAD_DOWN_LEGS_UP_JOINT_POS = RECOVERY_FALLEN_JOINT_POS

# Supine emergency brace (multi-skill spawn diversity).
RECOVERY_SUPINE_LEGS_UP_JOINT_POS: dict[str, float] = {
    "HipR": -2.18,
    "KneeR": 1.23,
    "HipL": 2.10,
    "KneeL": -1.15,
}

RECOVERY_PLANT_JOINT_POS: dict[str, float] = {
    "HipR": -1.08,
    "KneeR": 1.23,
    "HipL": 1.00,
    "KneeL": -1.15,
}

# Working stand on wheeled_arm.usd — chosen from Isaac show_stand_pose (user-preferred).
# At root_z≈0.40: wheel body z≈0.09 (on ground), wheel_x≈0, pitch≈0.
RECOVERY_CROUCH_JOINT_POS: dict[str, float] = {
    "HipR": -0.48,
    "KneeR": 0.42,
    "HipL": 0.48,
    "KneeL": -0.42,
}

# Alias: default stand == crouch for all track/reset/asset uses.
DEFAULT_STAND_JOINT_POS: dict[str, float] = dict(RECOVERY_CROUCH_JOINT_POS)
DEFAULT_STAND_ROOT_HEIGHT = 0.40

# Tucked-up arm during recovery (keeps forearms off the mat).
RECOVERY_ARM_JOINT_POS: dict[str, float] = {
    "Arm1": -0.15,
    "Arm2": 0.35,
    "Arm3": 0.1,
    "Arm4": 0.0,
    "ArmR": 0.0,
    "Claw": 0.0,
}
