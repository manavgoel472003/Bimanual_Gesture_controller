"""Robotic arm control handle, directly based on the motorbridge SDK.

Supports multi-vendor motors (Damiao / MyActuator / RobStride),
imports all parameters via a `yaml` configuration file, provides MIT / POS_VEL / VEL
three control modes, enable/disable, zero-point calibration, and multi-threaded
high-frequency control.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Dict

import numpy as np
import yaml

from motorbridge import Controller, Mode, CallError
from ..kinematics.robot_model import load_robot_model

JOINT_LIMIT_SAFETY_SCALE = 0.85


# ------------------------------------------------------------------
# Configuration loading
# ------------------------------------------------------------------

@dataclass
class JointCfg:
    name: str
    motor_id: int
    feedback_id: int
    model: str
    vendor: str = "damiao"
    kp: float = 0.0
    kd: float = 0.0
    vel_kp: float = 0.0
    vel_ki: float = 0.0
    pos_kp: float = 0.0
    pos_ki: float = 0.0
    vlim: float = 0.0


def load_cfg(path: str) -> dict:
    with open(Path(path), "r") as f:
        data = yaml.safe_load(f)

    joints = []
    for j in data.get("joints", []):
        mc = j.get("MIT", {})
        pc = j.get("POS_VEL", {})
        joints.append(JointCfg(
            name=j["name"],
            motor_id=int(j["motor_id"]),
            feedback_id=int(j["feedback_id"]),
            model=str(j.get("model", "4340P")),
            vendor=str(j.get("vendor", "damiao")).lower(),
            kp=float(mc.get("kp", 0.0)),
            kd=float(mc.get("kd", 0.0)),
            vel_kp=float(pc.get("vel_kp", 0.0)),
            vel_ki=float(pc.get("vel_ki", 0.0)),
            pos_kp=float(pc.get("pos_kp", 0.0)),
            pos_ki=float(pc.get("pos_ki", 0.0)),
            vlim=float(pc.get("vlim", 2.0)),
        ))

    return {
        "name": data.get("name", "reBotArm"),
        "channel": data.get("channel", "/dev/ttyACM0"),
        "rate": float(data.get("rate", 500.0)),
        "joints": joints,
    }


# ------------------------------------------------------------------
# RobotArm
# ------------------------------------------------------------------

class RobotArm:
    """Robotic arm control handle, directly holding motorbridge.Controller, grouped by vendor.

    Strictly follows the motorbridge official example usage:
        - Controller lifecycle is always managed with a with statement
        - ensure_mode / enable_all / send_* and other operations are all wrapped in try-except
        - All CallError exceptions print a message and continue without interrupting the flow
    """

    def __init__(self, cfg_path: Optional[str] = None) -> None:
        if cfg_path is None:
            cfg_path = Path(__file__).parent.parent.parent / "config" / "arm.yaml"
        cfg = load_cfg(str(cfg_path))

        self._name = cfg["name"]
        self._channel = cfg["channel"]
        self._rate = cfg["rate"]
        self._joints: List[JointCfg] = cfg["joints"]
        self._mode = "mit"

        # Group controllers by vendor; motors on the same channel and vendor share one Controller
        # vendor -> Controller (held externally, not opened/closed here)
        self._ctrl_map: Dict[str, Controller] = {}
        # name -> motor handle
        self._motor_map: Dict[str, any] = {}

        self._running = False
        self._ctrl_thread: Optional[threading.Thread] = None
        self._ctrl_fn: Optional[Callable] = None

        # Runtime parameters (populated by mode_mit / mode_pos_vel)
        self._mit_kp: Optional[np.ndarray] = None
        self._mit_kd: Optional[np.ndarray] = None
        self._pv_vlim: Optional[np.ndarray] = None
        self._pos_min, self._pos_max = self._load_joint_position_limits()

        self._setup_motors()

    def _load_joint_position_limits(self) -> tuple[np.ndarray, np.ndarray]:
        mins = np.full(len(self._joints), -np.inf, dtype=np.float64)
        maxs = np.full(len(self._joints), np.inf, dtype=np.float64)
        try:
            model = load_robot_model()
            ordered_limits: list[tuple[float, float]] = []
            for joint in model.joints[1:]:
                if joint.idx_q < 0 or joint.nq <= 0:
                    continue
                idx_q = joint.idx_q
                ordered_limits.append((
                    float(model.lowerPositionLimit[idx_q]),
                    float(model.upperPositionLimit[idx_q]),
                ))
            for index, (lo, hi) in enumerate(ordered_limits[: len(self._joints)]):
                if np.isfinite(lo) and np.isfinite(hi):
                    # Scale limits inward, but keep 0 reachable when it lies within
                    # the joint's nominal range. This is important because many
                    # workflows (e.g. safe_home) assume q=0 is always attainable.
                    if lo <= 0.0 <= hi:
                        mins[index] = lo * JOINT_LIMIT_SAFETY_SCALE
                        maxs[index] = hi * JOINT_LIMIT_SAFETY_SCALE
                    else:
                        center = 0.5 * (lo + hi)
                        half_span = 0.5 * (hi - lo) * JOINT_LIMIT_SAFETY_SCALE
                        mins[index] = center - half_span
                        maxs[index] = center + half_span
                else:
                    mins[index] = lo
                    maxs[index] = hi
        except Exception as exc:
            print(f"[RobotArm] joint-limit load failed: {exc}")
        return mins, maxs

    def _clamp_joint_positions(self, pos: np.ndarray) -> np.ndarray:
        clipped = np.asarray(pos, dtype=np.float64).reshape(-1).copy()
        finite_min = np.isfinite(self._pos_min)
        finite_max = np.isfinite(self._pos_max)
        clipped[finite_min] = np.maximum(clipped[finite_min], self._pos_min[finite_min])
        clipped[finite_max] = np.minimum(clipped[finite_max], self._pos_max[finite_max])
        return clipped

    # ------------------------------------------------------------------
    # Internal: motor initialization
    # ------------------------------------------------------------------

    def _make_controller(self, vendor: str) -> Controller:
        """Create a Controller based on channel type, consistent with the motorbridge official example."""
        if self._channel.startswith("/dev/tty"):
            return Controller.from_dm_serial(self._channel, 921600)
        return Controller(self._channel)

    def _setup_motors(self) -> None:
        for jc in self._joints:
            vendor = jc.vendor
            if vendor not in self._ctrl_map:
                self._ctrl_map[vendor] = self._make_controller(vendor)

            ctrl = self._ctrl_map[vendor]

            if vendor == "damiao":
                mot = ctrl.add_damiao_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "myactuator":
                mot = ctrl.add_myactuator_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "robstride":
                mot = ctrl.add_robstride_motor(jc.motor_id, jc.feedback_id, jc.model)
            else:
                raise ValueError(f"Unsupported vendor: {vendor}")

            self._motor_map[jc.name] = mot

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_joints(self) -> int:
        return len(self._joints)

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self._joints]

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def control_loop_active(self) -> bool:
        t = getattr(self, "_ctrl_thread", None)
        return t is not None and t.is_alive()

    @property
    def controller(self) -> "Controller | None":
        """Return the shared motorbridge Controller for the primary vendor (damiao).

        Pass this to Gripper(shared_controller=arm.controller) so both arm and
        gripper run on the same /dev/ttyACM0 connection instead of each opening
        the port independently.
        """
        return self._ctrl_map.get("damiao") or next(iter(self._ctrl_map.values()), None)

    # ------------------------------------------------------------------
    # Connect / Disconnect
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Reserved extension point; the Controller connection is already established in __init__."""
        pass

    def disconnect(self) -> None:
        """Safely shut down all controllers: stop loop -> disable -> wait -> close.

        Allow sufficient time before shutdown/close for the motor firmware to complete
        the disable sequence.
        """
        self.stop_control_loop()
        self.disable()
        time.sleep(0.5)   # Wait for motor firmware to complete the disable command
        for ctrl in self._ctrl_map.values():
            ctrl.shutdown()
            time.sleep(0.1)   # Brief wait before closing each controller
            ctrl.close()
        self._ctrl_map.clear()
        self._motor_map.clear()

    def reconnect(self,
                init_delay: float = 1.0,
                post_setup_delay: float = 0.5) -> None:
        """Re-initialize all controllers and motors.

        Used to recover after an unexpected connection loss. Closes existing
        connections before rebuilding.

        Args:
            init_delay: Time (seconds) to wait for firmware initialization after controller creation.
            post_setup_delay: Time (seconds) to wait for bus stabilization after all motors are registered.
        """
        self.disconnect()
        time.sleep(init_delay)

        for vendor in self._ctrl_map.keys():
            ctrl = self._make_controller(vendor)
            self._ctrl_map[vendor] = ctrl

        self._motor_map.clear()
        for jc in self._joints:
            vendor = jc.vendor
            ctrl = self._ctrl_map[vendor]
            if vendor == "damiao":
                mot = ctrl.add_damiao_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "myactuator":
                mot = ctrl.add_myactuator_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "robstride":
                mot = ctrl.add_robstride_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "hightorque":
                mot = ctrl.add_hightorque_motor(jc.motor_id, jc.feedback_id, jc.model)
            else:
                raise ValueError(f"Unsupported vendor: {vendor}")
            self._motor_map[jc.name] = mot
            time.sleep(0.05)

        time.sleep(post_setup_delay)
        print("[reconnect] Controllers and motors have been re-initialized")

    # ------------------------------------------------------------------
    # Enable / Disable
    # ------------------------------------------------------------------

    def enable(self, vendor: Optional[str] = None,
                delay_per_motor: float = 0.05,
                retries: int = 10,
                poll_interval: float = 0.1) -> None:
        """Enable all motors with per-motor delay and retry until the motor responds.

        Args:
            vendor: Specify vendor; None means all vendors.
            delay_per_motor: Time (seconds) to wait after enabling each motor.
            retries: Maximum retry attempts per motor.
            poll_interval: Interval (seconds) between retries.
        """
        if vendor is not None:
            vendors = [vendor]
        else:
            vendors = list(self._ctrl_map.keys())

        for v in vendors:
            try:
                self._ctrl_map[v].enable_all()
            except CallError as e:
                print(f"[enable/{v}] Failed to call enable_all(): {e}")
            time.sleep(delay_per_motor)

        if retries <= 0:
            return

        enabled: Dict[str, bool] = {jc.name: False for jc in self._joints}
        failed: List[str] = []

        for attempt in range(retries):
            self._request_and_poll()
            all_done = True
            for jc in self._joints:
                if enabled[jc.name]:
                    continue
                try:
                    st = self._motor_map[jc.name].get_state()
                    if st is not None and st.status_code == 1:
                        enabled[jc.name] = True
                    else:
                        all_done = False
                except Exception:
                    all_done = False
            if all_done:
                break
            time.sleep(poll_interval)

        for jc in self._joints:
            if not enabled[jc.name]:
                try:
                    st = self._motor_map[jc.name].get_state()
                    status = st.status_code if st is not None else None
                except Exception:
                    status = None
                print(f"[enable] {jc.name} failed to enable (retried {retries} times): "
                      f"status_code={status}")
                failed.append(jc.name)

        if failed:
            print(f"[enable] Motors not ready: {failed}")

    def disable(self, vendor: Optional[str] = None,
                delay_per_motor: float = 0.05,
                retries: int = 10,
                poll_interval: float = 0.1) -> None:
        """Disable all motors with per-motor delay to ensure commands are received.

        Note: If the control loop is running, it will be stopped first (via stop_control_loop)
        to avoid contention between MIT commands and the disable command on the CAN bus.

        Args:
            vendor: Specify vendor; None means all vendors.
            delay_per_motor: Time (seconds) to wait after disabling each motor.
            retries: Maximum retry attempts per motor.
            poll_interval: Interval (seconds) between retries.
        """
        t = getattr(self, "_ctrl_thread", None)
        if t is not None and t.is_alive():
            self.stop_control_loop()
        vendors = [vendor] if vendor is not None else list(self._ctrl_map.keys())

        for v in vendors:
            try:
                self._ctrl_map[v].disable_all()
            except CallError as e:
                print(f"[disable/{v}] Failed to call disable_all(): {e}")
            time.sleep(delay_per_motor)

        if retries <= 0:
            return

        disabled: Dict[str, bool] = {jc.name: False for jc in self._joints}

        for attempt in range(retries):
            self._request_and_poll()
            all_disabled = True
            for jc in self._joints:
                if disabled[jc.name]:
                    continue
                try:
                    st = self._motor_map[jc.name].get_state()
                    if st is not None and st.status_code == 0:
                        disabled[jc.name] = True
                    else:
                        all_disabled = False
                except Exception:
                    all_disabled = False
            if all_disabled:
                break
            time.sleep(poll_interval)

        failed: List[str] = []
        for jc in self._joints:
            if disabled[jc.name]:
                continue
            try:
                st = self._motor_map[jc.name].get_state()
                status = st.status_code if st is not None else None
            except Exception as e:
                status = None
                exc_info = str(e)
            else:
                exc_info = None
            print(f"[disable] {jc.name} failed to disable (retried {retries} times): "
                  f"status_code={status}, vendor={jc.vendor}"
                  + (f", error={exc_info}" if exc_info else ""))
            failed.append(jc.name)

        if failed:
            print(f"[disable] Motors still in enabled state: {failed}")

    # ------------------------------------------------------------------
    # Zero-point calibration
    # ------------------------------------------------------------------

    def set_zero(self,
                poll_max: int = 200,
                poll_interval: float = 0.05,
                set_zero_delay: float = 0.1) -> None:
        """Set the current position of all joints as the zero point (disable first, stay disabled after).

        Args:
            poll_max: Maximum number of feedback poll attempts waiting for motor status_code==0.
            poll_interval: Interval (seconds) between polls.
            set_zero_delay: Wait time (seconds) after zeroing each motor.
        """
        self.disable()
        time.sleep(0.3)

        for jc in self._joints:
            mot = self._motor_map[jc.name]
            ctrl = None
            for v, ctrl in self._ctrl_map.items():
                if v == jc.vendor:
                    break

            ready = False
            for _ in range(poll_max):
                self._request_and_poll()
                try:
                    st = mot.get_state()
                    if st is not None and st.status_code == 0:
                        ready = True
                except Exception:
                    pass
                if ready:
                    break
                time.sleep(poll_interval)

            if not ready:
                print(f"[set_zero] {jc.name}: Timed out waiting for ready state, skipping")
                time.sleep(set_zero_delay)
                continue

            try:
                mot.set_zero_position()
                print(f"[set_zero] {jc.name}: OK")
            except CallError as e:
                print(f"[set_zero] {jc.name}: {e}")
            time.sleep(set_zero_delay)

    def set_zero_single(self, name: str,
                        poll_max: int = 200,
                        poll_interval: float = 0.05) -> bool:
        """Set the current position of a single joint as the zero point (disable first, stay disabled after).

        Args:
            name: Joint name.
            poll_max: Maximum number of feedback poll attempts.
            poll_interval: Interval (seconds) between polls.

        Returns:
            True if zero-point was successfully set, False otherwise.
        """
        if name not in self._motor_map:
            raise KeyError(f"Unknown joint: {name}")

        self.disable()
        time.sleep(0.3)

        jc = next(j for j in self._joints if j.name == name)
        mot = self._motor_map[name]
        ctrl = self._ctrl_map.get(jc.vendor)

        if ctrl is not None:
            for _ in range(poll_max):
                self._request_and_poll()
                try:
                    st = mot.get_state()
                    if st is not None and st.status_code == 0:
                        break
                except Exception:
                    pass
                time.sleep(poll_interval)

        try:
            mot.set_zero_position()
            return True
        except CallError as e:
            print(f"[set_zero] {name}: {e}")
            return False

    # ------------------------------------------------------------------
    # State reading
    # ------------------------------------------------------------------

    def _poll_all(self, dt: float = 0.0) -> None:
        """Poll feedback data from all controllers (read only, does not actively send requests).

        Feedback data should be requested synchronously during mit() or other send commands
        to avoid bus contention.
        """
        for ctrl in self._ctrl_map.values():
            try:
                ctrl.poll_feedback_once()
            except Exception:
                pass

    def _ctrl_to_motors(self) -> Dict[any, List[any]]:
        """Return a {Controller: [Motor, ...]} lookup table for iterating all motors under each controller."""
        m: Dict[any, List[any]] = {}
        for jc in self._joints:
            ctrl = self._ctrl_map[jc.vendor]
            mot = self._motor_map[jc.name]
            m.setdefault(ctrl, []).append(mot)
        return m

    def _request_and_poll(self) -> None:
        """Actively request and poll feedback from all controllers (for use outside the control loop)."""
        for ctrl, motors in self._ctrl_to_motors().items():
            for mot in motors:
                try:
                    mot.request_feedback()
                except Exception:
                    pass
            try:
                ctrl.poll_feedback_once()
            except Exception:
                pass

    def get_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read the current state of all joints (position, velocity, torque).

        Note: When used inside the control loop, feedback is already requested via mit(),
              so this only polls and reads. When called standalone (no control loop),
              it actively requests feedback.
        """
        self._poll_all()
        pos, vel, torq = [], [], []
        for jc in self._joints:
            st = self._motor_map[jc.name].get_state()
            if st is not None:
                pos.append(st.pos)
                vel.append(st.vel)
                torq.append(st.torq)
            else:
                pos.append(0.0)
                vel.append(0.0)
                torq.append(0.0)
        return (
            np.array(pos, dtype=np.float64),
            np.array(vel, dtype=np.float64),
            np.array(torq, dtype=np.float64),
        )

    def get_positions(self, request: bool = False) -> np.ndarray:
        """Read the current position of all joints.

        Args:
            request: Whether to actively request feedback. Defaults to False when the
                     control loop is running, because mit() already requests feedback.
                     Set to True for standalone calls.
        """
        if request:
            self._request_and_poll()
        else:
            self._poll_all()
        pos = []
        for jc in self._joints:
            st = self._motor_map[jc.name].get_state()
            pos.append(st.pos if st is not None else 0.0)
        return np.array(pos, dtype=np.float64)

    def get_velocities(self, request: bool = False) -> np.ndarray:
        """Read the current velocity of all joints.

        Args:
            request: Whether to actively request feedback.
        """
        if request:
            self._request_and_poll()
        else:
            self._poll_all()
        vel = []
        for jc in self._joints:
            st = self._motor_map[jc.name].get_state()
            vel.append(st.vel if st is not None else 0.0)
        return np.array(vel, dtype=np.float64)

    def get_torques(self, request: bool = False) -> np.ndarray:
        """Read the current torque of all joints.

        Args:
            request: Whether to actively request feedback.
        """
        if request:
            self._request_and_poll()
        else:
            self._poll_all()
        torq = []
        for jc in self._joints:
            st = self._motor_map[jc.name].get_state()
            torq.append(st.torq if st is not None else 0.0)
        return np.array(torq, dtype=np.float64)

    # ------------------------------------------------------------------
    # Mode switching (official style: try-except ensure_mode, skip failed motors)
    # ------------------------------------------------------------------

    def _ensure_mode(self, name: str, mot: any, mode: Mode,
                     timeout_ms: int = 1000) -> bool:
        """Call ensure_mode on a single motor; print a message on failure without raising an exception."""
        try:
            mot.ensure_mode(mode, timeout_ms)
            return True
        except CallError as e:
            print(f"[ensure_mode/{name}] Skipping: {e}")
            return False

    def mode_mit(self, kp: Optional[np.ndarray] = None,
                 kd: Optional[np.ndarray] = None,
                 stabilize_delay: float = 0.2) -> bool:
        """Switch to MIT mode. Returns True if all motors switched successfully.

        Args:
            stabilize_delay: Time (seconds) to wait for stabilization after all motors have switched.
        """
        self._mode = "mit"
        if kp is None:
            kp = np.array([j.kp for j in self._joints], dtype=np.float64)
        if kd is None:
            kd = np.array([j.kd for j in self._joints], dtype=np.float64)
        self._mit_kp = np.asarray(kp, dtype=np.float64)
        self._mit_kd = np.asarray(kd, dtype=np.float64)

        ok = True
        for jc in self._joints:
            if not self._ensure_mode(jc.name, self._motor_map[jc.name],
                                      Mode.MIT, 1000):
                ok = False
            time.sleep(0.05)
        time.sleep(stabilize_delay)
        return ok

    def mode_pos_vel(self, vlim: Optional[np.ndarray] = None,
                     stabilize_delay: float = 0.2) -> bool:
        """Switch to POS_VEL mode (position + velocity PI loops). Returns True if all motors switched successfully.

        Args:
            stabilize_delay: Time (seconds) to wait for stabilization after all motors have switched.
        """
        self._mode = "pos_vel"
        if vlim is None:
            vlim = np.array([j.vlim for j in self._joints], dtype=np.float64)
        self._pv_vlim = np.asarray(vlim, dtype=np.float64)

        ok = True
        for jc in self._joints:
            m = self._motor_map[jc.name]
            try:
                m.write_register_f32(25, jc.vel_kp)   # KP_ASR  — velocity loop Kp
                m.write_register_f32(26, jc.vel_ki)   # KI_ASR  — velocity loop Ki
                m.write_register_f32(27, jc.pos_kp)   # KP_APR  — position loop Kp
                m.write_register_f32(28, jc.pos_ki)   # KI_APR  — position loop Ki
                time.sleep(0.02)
            except Exception as e:
                print(f"[mode_pos_vel/{jc.name}] Failed to write PI parameters: {e}")
            if not self._ensure_mode(jc.name, m, Mode.POS_VEL, 1000):
                ok = False
            time.sleep(0.05)
        time.sleep(stabilize_delay)
        return ok

    def mode_vel(self, stabilize_delay: float = 0.2) -> bool:
        """Switch to pure velocity mode.

        Args:
            stabilize_delay: Time (seconds) to wait for stabilization after all motors have switched.
        """
        self._mode = "vel"
        ok = True
        for jc in self._joints:
            if not self._ensure_mode(jc.name, self._motor_map[jc.name],
                                      Mode.VEL, 1000):
                ok = False
            time.sleep(0.05)
        time.sleep(stabilize_delay)
        return ok

    # ------------------------------------------------------------------
    # MIT control
    # ------------------------------------------------------------------

    def mit(self, pos: np.ndarray,
            vel: Optional[np.ndarray] = None,
            kp: Optional[np.ndarray] = None,
            kd: Optional[np.ndarray] = None,
            tau: Optional[np.ndarray] = None,
            request_feedback: bool = True) -> None:
        """Send MIT control commands and optionally request motor feedback.

        Args:
            request_feedback: Whether to request feedback after sending control commands.
                              Set to True for use in the control loop so the main thread
                              can read the latest state directly, avoiding bus contention delays.
        """
        n = self.num_joints
        pos = np.asarray(pos, dtype=np.float64).reshape(-1)
        if vel is None:
            vel = np.zeros(n)
        if tau is None:
            tau = np.zeros(n)
        if kp is None:
            kp = getattr(self, "_mit_kp",
                         np.array([j.kp for j in self._joints], dtype=np.float64))
        if kd is None:
            kd = getattr(self, "_mit_kd",
                         np.array([j.kd for j in self._joints], dtype=np.float64))
        pos = self._clamp_joint_positions(pos)

        for i, jc in enumerate(self._joints):
            try:
                self._motor_map[jc.name].send_mit(
                    float(pos[i]), float(vel[i]),
                    float(kp[i]), float(kd[i]), float(tau[i]),
                )
            except CallError:
                pass

        if request_feedback:
            for ctrl, motors in self._ctrl_to_motors().items():
                for mot in motors:
                    try:
                        mot.request_feedback()
                    except Exception:
                        pass
                try:
                    ctrl.poll_feedback_once()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # POS_VEL control
    # ------------------------------------------------------------------

    def pos_vel(self, pos: np.ndarray,
                vlim: Optional[np.ndarray] = None) -> None:
        pos = self._clamp_joint_positions(pos)
        if vlim is None:
            vlim = getattr(self, "_pv_vlim",
                           np.array([j.vlim for j in self._joints], dtype=np.float64))
        for i, jc in enumerate(self._joints):
            try:
                self._motor_map[jc.name].send_pos_vel(
                    float(pos[i]), float(vlim[i]),
                )
            except CallError:
                pass

    # ------------------------------------------------------------------
    # Pure velocity control
    # ------------------------------------------------------------------

    def set_vel(self, vel: np.ndarray) -> None:
        vel = np.asarray(vel, dtype=np.float64).reshape(-1)
        for i, jc in enumerate(self._joints):
            try:
                self._motor_map[jc.name].send_vel(float(vel[i]))
            except CallError:
                pass

    # ------------------------------------------------------------------
    # Emergency stop
    # ------------------------------------------------------------------

    def estop(self) -> None:
        self.disable()

    # ------------------------------------------------------------------
    # Multi-threaded control loop
    # ------------------------------------------------------------------

    def start_control_loop(
        self,
        control_fn: Callable[["RobotArm", float], None],
        rate: Optional[float] = None,
    ) -> None:
        if self.control_loop_active:
            raise RuntimeError("Control loop is already running, call stop_control_loop() first")
        self._running = True
        self._ctrl_rate = rate if rate is not None else self._rate
        self._ctrl_fn = control_fn
        self._ctrl_thread = threading.Thread(
            target=self._control_loop_impl,
            name="robotarm-control-loop",
            daemon=True,
        )
        self._ctrl_thread.start()

    def _control_loop_impl(self) -> None:
        dt = 1.0 / self._ctrl_rate
        while self._running:
            t0 = time.perf_counter()
            try:
                self._ctrl_fn(self, dt)
            except Exception:
                if self._running:
                    raise
            elapsed = time.perf_counter() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def stop_control_loop(self) -> None:
        self._running = False
        t = getattr(self, "_ctrl_thread", None)
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
            if t.is_alive():
                try:
                    t._stop()
                except Exception:
                    pass
        time.sleep(0.05)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "RobotArm":
        return self

    def __exit__(self, *args) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        return (f"RobotArm({self._name!r}, joints={self.num_joints}, "
                f"mode={self._mode}, rate={self._ctrl_rate}Hz)")
