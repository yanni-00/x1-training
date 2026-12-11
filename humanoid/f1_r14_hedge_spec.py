"""Owner-authorized A/B hedges against T203; no torch or Isaac Gym imports."""

from humanoid.f1_stage1_r14_safe_spec import PARENT_SHA256, PARENT_ITERATION

TOTAL_UPDATES = 2500
A_SEGMENT_ENDS = (1500, 2500)
TRACKS = {
    'A': {'recipe': 'stage1_r14_midlag_100hz', 'task': 'f1_walk_stage1',
          'experiment_name': 'f1_walk_stage1_r14_midlag_100hz',
          'goal_revision': 'F1-WALK-100HZ-v8-A-midlag',
          'action_ms': [5, 25], 'feedback_ms': [0, 25], 'tau_s': 0.005,
          'forward_acceptance_vx_min': 0.25},
    'B': {'recipe': 'stage2_r14_nominal_mild_100hz', 'task': 'f1_walk_stage2',
          'experiment_name': 'f1_walk_stage2_r14_nominal_mild_100hz',
          'goal_revision': 'F1-WALK-100HZ-v8-B-nominal-mild',
          'action_ms': [5, 40], 'feedback_ms': [0, 40], 'tau_s': 0.007},
}
