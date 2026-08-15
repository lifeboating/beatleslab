conda activate beatleslab
cd ~/Projects/beatleslab

# Flat arm walk
python scripts/rsl_rl/train.py --task Beatles-Arm-Flat --headless
python scripts/rsl_rl/play.py --task Beatles-Arm-Flat-Play

# Multi-terrain walk
# python scripts/rsl_rl/train.py --task Beatles-Arm-Rough --headless
# python scripts/rsl_rl/play.py --task Beatles-Arm-Rough-Play

# Stand-track recovery (belly → crouch stand)
# python scripts/rsl_rl/train.py --task Beatles-Arm-Recovery-StandTrack --headless
# python scripts/rsl_rl/play.py --task Beatles-Arm-Recovery-StandTrack-Play

# Stairs with N3PO (does NOT replace PPO tasks above)
# python scripts/rsl_rl/train_n3po_stairs.py --task Beatles-Arm-Stairs --headless
# python scripts/rsl_rl/play_n3po_stairs.py --task Beatles-Arm-Stairs-Play --checkpoint logs/n3po/.../model_*.pt
