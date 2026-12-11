"""Server single-variable control for GM T218 Stage 2: only delay bounds change."""
from humanoid.f1_stage2_from_t218_spec import (
    ACCEPTANCE, DELIVERY_TAU_S, ITERATIONS, MONITOR_EVERY_UPDATES, MONITOR_THRESHOLDS,
    PARENT_CUMULATIVE_ITERATIONS, PARENT_ITERATION, PARENT_SHA256, TASK,
)

RECIPE = 'stage2_from_t218_lag25_100hz'
EXPERIMENT_NAME = 'f1_walk_stage2_from_t218_lag25_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v9-t218-s2-lag25'
ACTION_DELAY_MS = (5, 25)
FEEDBACK_DELAY_MS = (0, 25)
