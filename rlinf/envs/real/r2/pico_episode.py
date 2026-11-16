# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode control for an R2 station driven by PICO controllers.

Arm motion reuses the YAM PICO episode state machine: menu buttons and the
R/X keys start, discard, and successfully end a take. This wrapper also maps
the controller thumbsticks onto the R2 chassis velocity before each command
is sent, and by default lets each arm follow its own controller, so a
controller set down on the desk holds only its own arm.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from rlinf.envs.real.yam.pico_episode import YamPicoEpisode, YamPicoEpisodeConfig
from rlinf.robotics.parts.teleop.pico import HoldEach, PicoJoint

#: Seconds between reminders while the arms wait for the record button.
_WAIT_REMINDER_S = 10.0


def _deadzone_curve(value: float, deadzone: float = 0.15) -> float:
    """Square a stick axis after removing a deadzone, keeping its sign."""
    magnitude = abs(float(value))
    if magnitude <= deadzone:
        return 0.0
    scaled = min(1.0, (magnitude - deadzone) / max(1e-6, 1.0 - deadzone))
    return float(np.copysign(scaled * scaled, value))


@dataclass
class R2PicoEpisodeConfig(YamPicoEpisodeConfig):
    """R2 recording buttons plus the chassis speed limits."""

    base_max_vx: float = 0.25
    """Forward speed, in m/s, at a full left-stick push."""

    base_max_vy: float = 0.20
    """Strafe speed, in m/s, at a full left-stick deflection."""

    base_max_wz: float = 0.45
    """Yaw rate, in rad/s, at a full right-stick deflection."""

    independent_arms: bool = True
    """Let each arm follow its own controller.

    A controller that is asleep, untracked, or set down then holds only its
    own arm and neither blocks nor aborts a take while the other controller
    still streams. Any other fault still holds both arms and aborts the take.
    """

    progress_log_s: float = 2.0
    """Seconds between progress lines while a take records; 0 turns them off.

    Waiting for the record button, starting, saving, and discarding a take
    are always logged.
    """

    def __post_init__(self) -> None:
        try:
            super().__post_init__()
        except (TypeError, ValueError) as exc:
            raise type(exc)(str(exc).replace("yam_episode", "r2_episode")) from None
        for name in ("base_max_vx", "base_max_vy", "base_max_wz", "progress_log_s"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"r2_episode.{name} must be finite and non-negative, but got {value}."
                )
            setattr(self, name, value)
        if not isinstance(self.independent_arms, bool):
            raise TypeError(
                "r2_episode.independent_arms must be a bool, but got "
                f"{self.independent_arms!r}."
            )


class R2PicoEpisode(YamPicoEpisode):
    """Record R2 episodes from PICO buttons and drive the chassis from the sticks."""

    def __init__(
        self,
        env: Any,
        config: R2PicoEpisodeConfig | Mapping[str, Any] | None = None,
        *,
        keyboard: Any | None = None,
    ) -> None:
        parsed = (
            config
            if isinstance(config, R2PicoEpisodeConfig)
            else R2PicoEpisodeConfig(**dict(config or {}))
        )
        super().__init__(env, parsed, keyboard=keyboard)
        self._base_vel = np.zeros(3, dtype=np.float32)
        self.env.unwrapped.attach_base_velocity(self._current_base_velocity)
        if parsed.independent_arms:
            device = self._device()
            arms = [
                entry
                for entry in device.group.entries
                if isinstance(entry.device, PicoJoint)
            ]
            device.interlock = HoldEach(arms) if len(arms) > 1 else None
        self._takes_started = 0
        self._take_started_s: Optional[float] = None
        self._take_frames = 0
        self._last_progress_s = 0.0
        self._waiting_since: Optional[float] = None
        self._teleop_sides: tuple[str, ...] = ()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Reset, telling the operator when the arms wait for the record button."""
        if self.config.wait_for_record_button and not bool(
            (options or {}).get("skip_wait_for_start", False)
        ):
            self._log_waiting()
            self._waiting_since = time.monotonic()
            self._last_progress_s = self._waiting_since
        return super().reset(seed=seed, options=options)

    def _log_waiting(self) -> None:
        self._logger.info(
            "R2 PICO ready: press %s to start take %d, %s to discard it.",
            self.config.record_button,
            self._takes_started + 1,
            self.config.discard_button,
        )

    def _decorate(
        self, info: dict[str, Any], event: Optional[str], record_reset: bool
    ) -> dict[str, Any]:
        info = super()._decorate(info, event, record_reset)
        self._report_progress(info, event)
        return info

    def _report_progress(self, info: Mapping[str, Any], event: Optional[str]) -> None:
        """Log take boundaries, and the length of the take while it records."""
        self._report_teleop_ready()
        now = time.monotonic()
        if event == "start":
            self._waiting_since = None
            self._takes_started += 1
            self._take_started_s = now
            self._take_frames = 0
            self._last_progress_s = now
            self._logger.info(
                "R2 PICO take %d recording: press %s again to save, %s to discard.",
                self._takes_started,
                self.config.record_button,
                self.config.discard_button,
            )
            return
        if self._take_started_s is None:
            if (
                self._waiting_since is not None
                and now - self._last_progress_s >= _WAIT_REMINDER_S
            ):
                self._last_progress_s = now
                self._log_waiting()
            return
        self._take_frames += 1
        elapsed = now - self._take_started_s
        if event == "end_success":
            self._logger.info(
                "R2 PICO take %d saved: %.1f s, %d frames.",
                self._takes_started,
                elapsed,
                self._take_frames,
            )
            self._take_started_s = None
        elif event == "abort" or not self._recording:
            fault = info.get("pico_fault")
            reason = f"fault {fault}" if fault else "discarded by operator"
            if not fault and not info.get("episode_discarded", False):
                reason = "episode ended"
            self._logger.warning(
                "R2 PICO take %d dropped after %.1f s, %d frames: %s.",
                self._takes_started,
                elapsed,
                self._take_frames,
                reason,
            )
            self._take_started_s = None
            # A dropped take waits for the record button without a reset.
            self._waiting_since = now
            self._last_progress_s = now
            self._log_waiting()
        elif (
            self.config.progress_log_s > 0
            and now - self._last_progress_s >= self.config.progress_log_s
        ):
            self._last_progress_s = now
            arms = ", ".join(
                f"{side} {'active' if info.get(side) else 'idle'}"
                for side in ("left", "right")
            )
            self._logger.info(
                "R2 PICO take %d recording: %.1f s, %d frames (%.1f Hz), %s.",
                self._takes_started,
                elapsed,
                self._take_frames,
                self._take_frames / max(elapsed, 1e-6),
                arms,
            )

    def _report_teleop_ready(self) -> None:
        """Log when the set of controllers that can drive an arm changes."""
        sides = []
        for controller in self._controllers():
            device = getattr(controller, "_device", None)
            reading = getattr(device, "last_reading", None) or {}
            if (
                reading.get("ready", False)
                and reading.get("calibrated", False)
                and not reading.get("invalid_pose", False)
            ):
                sides.append(str(reading.get("hand", "?")))
        sides = tuple(sorted(sides))
        if sides == self._teleop_sides:
            return
        lost = sorted(set(self._teleop_sides) - set(sides))
        self._teleop_sides = sides
        if sides:
            self._logger.info(
                "R2 PICO teleop ready (%s): squeeze a side grip to move its arm, "
                "trigger or X/Y/A/B for its gripper, sticks drive the chassis.",
                ", ".join(sides),
            )
        if lost:
            self._logger.warning(
                "R2 PICO teleop lost (%s): wake the controller and keep it in "
                "view of the headset.",
                ", ".join(lost),
            )

    def _fault(self) -> Optional[str]:
        """Return the fault that holds both arms and ends a take, or ``None``.

        With independent arms, an unavailable controller only holds its own
        arm while another controller still streams. Once every controller is
        unavailable, the first one's fault stands, so a lost stream still
        aborts the take.
        """
        faults = [c.fault for c in self._controllers() if c.fault is not None]
        if not faults:
            return None
        if not self.config.independent_arms:
            return faults[0]
        shared = [f for f in faults if not f.endswith(":unavailable")]
        if shared:
            return shared[0]
        return faults[0] if len(faults) == len(self._controllers()) else None

    def _abort_control(self) -> None:
        """Hold the arms and stop the chassis after a control-path failure."""
        try:
            self._hold_until_released("control_error")
        except Exception:  # pragma: no cover - hardware failure path
            self._logger.exception("R2 PICO control-error latch failed")
        self.env.unwrapped.emergency_hold()

    def close(self) -> None:
        """Stop the chassis, then close the keyboard and the robot."""
        try:
            self.env.unwrapped.emergency_hold()
        except Exception:  # pragma: no cover - cleanup path
            self._logger.exception("R2 PICO failed to hold the robot while closing")
        super().close()

    def _current_base_velocity(self) -> np.ndarray:
        """Return the smoothed chassis command from the latest controller sticks."""
        readings = []
        for controller in self._controllers():
            # Reuse the reading teleoperation just took. A second get_reading()
            # would consume the gripper trigger edge before the arm sees it.
            device = getattr(controller, "_device", None)
            reading = (
                getattr(device, "last_reading", None) if device is not None else None
            )
            if reading:
                readings.append(reading)
        self._base_vel = _thumbstick_base_velocity(
            readings,
            self._base_vel,
            max_vx=self.config.base_max_vx,
            max_vy=self.config.base_max_vy,
            max_wz=self.config.base_max_wz,
        )
        return self._base_vel


def _thumbstick_base_velocity(
    readings: list[Mapping[str, Any]],
    prev_vel: np.ndarray,
    *,
    max_vx: float,
    max_vy: float,
    max_wz: float,
) -> np.ndarray:
    """Map the left stick to translation and the right stick to yaw."""
    lx, ly = 0.0, 0.0
    rx, ry = 0.0, 0.0
    for reading in readings:
        if not reading.get("ready", False):
            continue
        axis = reading.get("axis", (0.0, 0.0))
        if axis is None or len(axis) < 2:
            continue
        hand = str(reading.get("hand", "")).lower()
        if hand == "left":
            lx, ly = _deadzone_curve(axis[0]), _deadzone_curve(axis[1])
        elif hand == "right":
            rx, ry = _deadzone_curve(axis[0]), _deadzone_curve(axis[1])
    vx = (ly if abs(ly) > 1e-4 else ry) * max_vx
    vy = -lx * max_vy
    wz = -rx * max_wz
    target = np.array([vx, vy, wz], dtype=np.float32)
    smoothed = 0.4 * np.asarray(prev_vel, dtype=np.float32) + 0.6 * target
    smoothed[np.abs(smoothed) < 1e-3] = 0.0
    return smoothed
