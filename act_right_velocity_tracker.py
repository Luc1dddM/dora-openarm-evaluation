"""Conservative target tracker for one physical OpenArm arm.

ACT may request poses far from measured feedback. Instead of issuing those
positions in one shot, move the *commanded reference* toward the latest ACT
target with per-joint speed and acceleration limits. Reject non-finite targets,
lost tracking, stale driver feedback or impossible joint bounds. No hardware IO
is performed by this module.
"""
import numpy as np

# Deliberately conservative initial rate limits for the real robot.
MAX_SPEED_RAD_S = np.array([0.10]*7+[0.08], dtype=np.float64)
MAX_ACCEL_RAD_S2 = np.array([0.30]*7+[0.24], dtype=np.float64)
MAX_FOLLOWING_ERROR = np.array([1]*7+[2], dtype=np.float64)
SOFT_JOINT_MARGIN = np.array([0.025]*7+[0.015], dtype=np.float64)
MAX_TIMESTEP_S = 0.05
MIN_TIMESTEP_S = 0.010


class TrackingError(ValueError):
    pass


def check_following_error(reference, feedback, reason):
    error = np.abs(reference - feedback)
    joint = int(np.argmax(error / MAX_FOLLOWING_ERROR))
    if error[joint] > MAX_FOLLOWING_ERROR[joint]:
        name = f"joint {joint + 1}" if joint < 7 else "gripper"
        raise TrackingError(
            f"{reason} ({name}, reference {reference[joint]:.4f} rad, "
            f"feedback {feedback[joint]:.4f} rad, error {error[joint]:.4f} rad, "
            f"limit {MAX_FOLLOWING_ERROR[joint]:.3f} rad)"
        )


class ActVelocityTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_command = None
        self.previous_velocity = np.zeros(8, dtype=np.float64)
        self.previous_time = None
        self.latest_desired = None

    def next(self, desired, feedback, joint_limits, now, *, initial_reference=None):
        desired = np.asarray(desired, dtype=np.float64)
        feedback = np.asarray(feedback, dtype=np.float64)
        limits = np.asarray(joint_limits, dtype=np.float64)
        if desired.shape != (8,) or feedback.shape != (8,) or limits.shape != (8,2):
            raise TrackingError("ACT tracker shape error")
        if not np.isfinite(desired).all() or not np.isfinite(feedback).all():
            raise TrackingError("ACT returned NaN/Inf or invalid joint feedback")
        if not np.isfinite(limits).all():
            raise TrackingError("Invalid joint limits")
        lo = limits[:,0]+SOFT_JOINT_MARGIN
        hi = limits[:,1]-SOFT_JOINT_MARGIN
        if np.any(lo >= hi):
            raise TrackingError("Joint limits do not permit padded range")
        if np.any(feedback < limits[:,0]) or np.any(feedback > limits[:,1]):
            raise TrackingError("Actual joint position outside joint limits")
        if np.any(desired < limits[:,0]-0.08) or np.any(desired > limits[:,1]+0.08):
            raise TrackingError("ACT target grossly outside mechanical joint limits")
        # Keep the *commanded* reference inside verified joint limits even
        # when ACT predicts slightly out-of-distribution targets.
        self.latest_desired = np.clip(desired, lo, hi)

        if self.previous_command is None:
            reference = feedback
            if initial_reference is not None:
                reference = np.asarray(initial_reference, dtype=np.float64)
                if reference.shape != (8,) or not np.isfinite(reference).all():
                    raise TrackingError("Invalid startup hold reference")
                if np.any(reference < lo) or np.any(reference > hi):
                    raise TrackingError("Startup hold reference outside padded joint limits")
                check_following_error(reference, feedback, "Startup hold reference too far from feedback")
            self.previous_command = reference.copy()
            self.previous_time = float(now)
            return None  # Seed without sending a new position command.

        if not np.isfinite(now) or now < self.previous_time:
            raise TrackingError("Invalid control clock")
        elapsed = float(now-self.previous_time)
        if elapsed < MIN_TIMESTEP_S:
            return None
        check_following_error(
            self.previous_command, feedback, "Arm not tracking the velocity-limited reference"
        )

        # Never catch up missed control ticks by sending a large command.
        dt = min(elapsed, MAX_TIMESTEP_S)
        delta = self.latest_desired - self.previous_command
        # Keep velocity within the remaining distance, avoiding overshoot.
        candidate_velocity = np.clip(delta/dt, -MAX_SPEED_RAD_S, MAX_SPEED_RAD_S)
        allowed_dv = MAX_ACCEL_RAD_S2 * dt
        candidate_velocity = self.previous_velocity + np.clip(
            candidate_velocity-self.previous_velocity, -allowed_dv, allowed_dv
        )
        candidate_velocity = np.clip(candidate_velocity, -MAX_SPEED_RAD_S, MAX_SPEED_RAD_S)
        step = candidate_velocity*dt
        # If the velocity still points away after a sudden target reversal,
        # decelerate without an instantaneous sign flip; cap overshoot only
        # when moving toward the target.
        moving_toward = step * delta >= 0.0
        step = np.where(
            moving_toward,
            np.sign(step)*np.minimum(np.abs(step),np.abs(delta)),
            step,
        )
        new_command = np.clip(self.previous_command+step,lo,hi)
        if not np.isfinite(new_command).all():
            raise TrackingError("Non-finite velocity-limited command")
        check_following_error(new_command, feedback, "Velocity-limited command too far from real feedback")
        self.previous_velocity = (new_command-self.previous_command)/dt
        self.previous_command = new_command.copy()
        self.previous_time = float(now)
        return new_command.astype(np.float32)


# Keep the right-only controller's original import available.
RightActVelocityTracker = ActVelocityTracker
