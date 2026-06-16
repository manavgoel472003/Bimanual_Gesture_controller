"""Gripper control handle, directly based on the motorbridge SDK.

Supports enable, disable, zero-point calibration, MIT/POS_VEL/VEL control modes,
and state feedback.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

from motorbridge import Controller, Mode, CallError


@dataclass
class GripperCfg:
    name: str
    motor_id: int
    feedback_id: int
    model: str
    vendor: str = "damiao"
    kp: float = 18.0
    kd: float = 2.0
    vel_kp: float = 0.0008
    vel_ki: float = 0.002
    pos_kp: float = 50.0
    pos_ki: float = 1.0
    vlim: float = 3.0
    pos_min: float = -1.0
    pos_max: float = 1.0


def load_cfg(path: str) -> dict:
    with open(Path(path), "r") as f:
        data = yaml.safe_load(f)

    gc = data.get("gripper", [{}])[0]
    mc = gc.get("MIT", {})
    pc = gc.get("POS_VEL", {})
    return {
        "channel": data.get("channel", "/dev/ttyACM0"),
        "gripper": GripperCfg(
            name=gc["name"],
            motor_id=int(gc["motor_id"]),
            feedback_id=int(gc["feedback_id"]),
            model=str(gc.get("model", "4310")),
            vendor=str(gc.get("vendor", "damiao")).lower(),
            kp=float(mc.get("kp", 18.0)),
            kd=float(mc.get("kd", 2.0)),
            vel_kp=float(pc.get("vel_kp", 0.0008)),
            vel_ki=float(pc.get("vel_ki", 0.002)),
            pos_kp=float(pc.get("pos_kp", 50.0)),
            pos_ki=float(pc.get("pos_ki", 1.0)),
            vlim=float(pc.get("vlim", 3.0)),
            pos_min=float(gc.get("pos_min", -1.0)),
            pos_max=float(gc.get("pos_max", 1.0)),
        ),
    }


class Gripper:
    """Gripper control handle, directly holding a motorbridge.Controller."""

    def __init__(self, cfg_path: Optional[str] = None,
                 shared_controller: Optional[object] = None) -> None:
        """
        Args:
            cfg_path: Path to gripper YAML config. Defaults to config/gripper.yaml.
            shared_controller: An already-open motorbridge Controller (e.g. from
                RobotArm.controller).  When provided the gripper motor is simply
                registered on that bus and the port is NOT opened a second time.
                The caller is responsible for closing the shared controller.
        """
        if cfg_path is None:
            cfg_path = Path(__file__).parent.parent.parent / "config" / "gripper.yaml"
        cfg = load_cfg(str(cfg_path))

        self._channel = cfg["channel"]
        self._cfg = cfg["gripper"]
        self._mode = "mit"
        self._mit_kp = self._cfg.kp
        self._mit_kd = self._cfg.kd

        # If a shared controller is provided we do NOT own the connection.
        self._owns_ctrl: bool = shared_controller is None
        self._ctrl: Optional[Controller] = shared_controller  # type: ignore[assignment]
        self._mot = None
        self._safe_pos_min, self._safe_pos_max = self._hard_pos_limits()
        self._setup_motor()

        self._loop_thread: Optional[threading.Thread] = None
        self._loop_running = False
        self._loop_stop = threading.Event()
        self._rate = 100.0
        self._last_fault_t = 0.0

    def _hard_pos_limits(self) -> tuple[float, float]:
        lo = min(self._cfg.pos_min, self._cfg.pos_max)
        hi = max(self._cfg.pos_min, self._cfg.pos_max)
        return float(lo), float(hi)

    def _handle_fault(self) -> None:
        try:
            st = self._mot.get_state()
        except Exception:
            return
        if st is None:
            return
        if getattr(st, "status_code", None) != 12:
            return
        now = time.monotonic()
        if now - self._last_fault_t < 0.5:
            return
        self._last_fault_t = now
        try:
            self._mot.clear_error()
            time.sleep(0.05)
        except Exception:
            pass

    def _make_controller(self) -> Controller:
        if self._channel.startswith("/dev/tty"):
            return Controller.from_dm_serial(self._channel, 921600)
        return Controller(self._channel)

    def _setup_motor(self) -> None:
        # Open our own port only when no shared controller was supplied.
        if self._ctrl is None:
            self._ctrl = self._make_controller()
        vendor = self._cfg.vendor
        if vendor == "damiao":
            self._mot = self._ctrl.add_damiao_motor(
                self._cfg.motor_id, self._cfg.feedback_id, self._cfg.model)
        elif vendor == "myactuator":
            self._mot = self._ctrl.add_myactuator_motor(
                self._cfg.motor_id, self._cfg.feedback_id, self._cfg.model)
        elif vendor == "robstride":
            self._mot = self._ctrl.add_robstride_motor(
                self._cfg.motor_id, self._cfg.feedback_id, self._cfg.model)
        else:
            raise ValueError(f"Unsupported vendor: {vendor}")

    @property
    def mode(self) -> str:
        return self._mode

    def connect(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Enable / Disable
    # ------------------------------------------------------------------

    def enable(self, retries: int = 10, poll_interval: float = 0.1) -> bool:
        try:
            self._ctrl.enable_all()
        except CallError as e:
            print(f"[enable] Failed to call enable_all(): {e}")
            return False

        for _ in range(retries):
            self._poll()
            try:
                st = self._mot.get_state()
                if st is not None and st.status_code == 1:
                    return True
            except Exception:
                pass
            time.sleep(poll_interval)

        try:
            st = self._mot.get_state()
            print(f"[enable] Enable failed: status_code={st.status_code if st else None}")
        except Exception:
            print("[enable] Enable failed")
        return False

    def disable(self, retries: int = 10, poll_interval: float = 0.1) -> bool:
        self.stop_control_loop()
        try:
            self._ctrl.disable_all()
        except CallError as e:
            print(f"[disable] Failed to call disable_all(): {e}")
            return False

        for _ in range(retries):
            self._poll()
            try:
                st = self._mot.get_state()
                if st is not None and st.status_code == 0:
                    return True
            except Exception:
                pass
            time.sleep(poll_interval)

        try:
            st = self._mot.get_state()
            print(f"[disable] Disable failed: status_code={st.status_code if st else None}")
        except Exception:
            print("[disable] Disable failed")
        return False

    # ------------------------------------------------------------------
    # Zero-point calibration
    # ------------------------------------------------------------------

    def set_zero(self, poll_max: int = 200, poll_interval: float = 0.05) -> bool:
        self.disable()
        time.sleep(0.3)

        ready = False
        for _ in range(poll_max):
            self._poll()
            try:
                st = self._mot.get_state()
                if st is not None and st.status_code == 0:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(poll_interval)

        if not ready:
            print("[set_zero] Timed out waiting for ready state")
            return False

        try:
            self._mot.set_zero_position()
            print("[set_zero] OK")
            return True
        except CallError as e:
            print(f"[set_zero] {e}")
            return False

    # ------------------------------------------------------------------
    # Feedback request and polling (separated request / poll, consistent with arm.py)
    # ------------------------------------------------------------------

    def _request(self) -> None:
        """Actively send a feedback request to the motor."""
        try:
            self._mot.request_feedback()
        except Exception:
            pass

    def _poll(self) -> None:
        """Poll the bus and write motor responses into the local cache."""
        try:
            self._ctrl.poll_feedback_once()
        except Exception:
            pass

    def _request_and_poll(self) -> None:
        """Request feedback and poll the bus (call _poll once more after this to make data ready)."""
        self._request()
        self._poll()

    def get_state(self, request: bool = True) -> tuple[float, float, float]:
        """Return (position, velocity, torque).

        Args:
            request: Whether to actively request feedback. False when inside the control
                     loop (control commands already request feedback); True for standalone calls.
        """
        if request:
            self._request_and_poll()
        self._poll()
        try:
            st = self._mot.get_state()
            if st is not None:
                return (st.pos, st.vel, st.torq)
        except Exception:
            pass
        return (0.0, 0.0, 0.0)

    def get_position(self, request: bool = True) -> float:
        pos, _, _ = self.get_state(request=request)
        return pos

    def get_velocity(self, request: bool = True) -> float:
        _, vel, _ = self.get_state(request=request)
        return vel

    def get_torque(self, request: bool = True) -> float:
        _, _, torq = self.get_state(request=request)
        return torq

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------

    def _ensure_mode(self, mode: Mode, timeout_ms: int = 1000) -> bool:
        try:
            self._mot.ensure_mode(mode, timeout_ms)
            return True
        except CallError as e:
            print(f"[ensure_mode] {e}")
            return False

    def mode_mit(self, kp: Optional[float] = None,
                 kd: Optional[float] = None,
                 stabilize_delay: float = 0.2) -> bool:
        self._mode = "mit"
        if kp is not None:
            self._mit_kp = kp
        if kd is not None:
            self._mit_kd = kd
        ok = self._ensure_mode(Mode.MIT)
        time.sleep(stabilize_delay)
        return ok

    def mode_pos_vel(self, stabilize_delay: float = 0.2) -> bool:
        self._mode = "pos_vel"
        try:
            self._mot.write_register_f32(25, self._cfg.vel_kp)
            self._mot.write_register_f32(26, self._cfg.vel_ki)
            self._mot.write_register_f32(27, self._cfg.pos_kp)
            self._mot.write_register_f32(28, self._cfg.pos_ki)
            time.sleep(0.02)
        except Exception as e:
            print(f"[mode_pos_vel] Failed to write PI parameters: {e}")
        ok = self._ensure_mode(Mode.POS_VEL)
        time.sleep(stabilize_delay)
        return ok

    def mode_vel(self, stabilize_delay: float = 0.2) -> bool:
        self._mode = "vel"
        ok = self._ensure_mode(Mode.VEL)
        time.sleep(stabilize_delay)
        return ok

    # ------------------------------------------------------------------
    # Control commands (for use in the control loop callback)
    # ------------------------------------------------------------------

    def mit(self, pos: float, vel: float = 0.0,
            kp: Optional[float] = None,
            kd: Optional[float] = None,
            tau: float = 0.0) -> None:
        pos = float(np.clip(pos, self._safe_pos_min, self._safe_pos_max))
        if kp is None:
            kp = self._mit_kp
        if kd is None:
            kd = self._mit_kd
        try:
            self._mot.send_mit(float(pos), float(vel), float(kp), float(kd), float(tau))
        except CallError:
            pass
        self._request()
        self._poll()
        self._handle_fault()

    def pos_vel(self, pos: float, vlim: Optional[float] = None) -> None:
        if vlim is None:
            vlim = self._cfg.vlim
        pos = float(np.clip(pos, self._safe_pos_min, self._safe_pos_max))
        try:
            self._mot.send_pos_vel(pos, float(vlim))
        except CallError:
            pass
        self._request()
        self._poll()
        self._handle_fault()

    def set_vel(self, vel: float) -> None:
        vel = float(vel)
        pos, _, _ = self.get_state(request=False)
        if pos <= self._safe_pos_min and vel < 0.0:
            vel = 0.0
        elif pos >= self._safe_pos_max and vel > 0.0:
            vel = 0.0
        try:
            self._mot.send_vel(vel)
        except CallError:
            pass
        self._request()
        self._poll()

    # ------------------------------------------------------------------
    # Multi-threaded control loop
    # ------------------------------------------------------------------

    def start_control_loop(
        self,
        controller: Callable[["Gripper", float], None],
        rate: float = 100.0,
    ) -> None:
        """Start the background control loop.

        Args:
            controller: Callback function with signature f(gripper, dt); calls gripper.mit/pos_vel/set_vel inside the loop.
            rate: Control frequency (Hz).
        """
        if self._loop_running:
            print("[start_control_loop] Already running, stopping first")
            self.stop_control_loop()
            time.sleep(0.3)

        self._rate = rate
        dt = 1.0 / rate
        self._loop_running = True
        self._loop_stop.clear()

        def loop():
            last = time.perf_counter()
            while not self._loop_stop.is_set():
                now = time.perf_counter()
                elapsed = now - last
                if elapsed >= dt:
                    last += dt
                    controller(self, elapsed)
                else:
                    time.sleep(1e-4)

        self._loop_thread = threading.Thread(target=loop, daemon=True)
        self._loop_thread.start()

    def stop_control_loop(self) -> None:
        """Stop the background control loop."""
        if not self._loop_running:
            return
        self._loop_stop.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=1.0)
            self._loop_thread = None
        self._loop_running = False

    # ------------------------------------------------------------------
    # Connect / Disconnect
    # ------------------------------------------------------------------

    def disconnect(self) -> None:
        self.stop_control_loop()
        self.disable()
        time.sleep(0.5)
        # Only close the controller when we opened it ourselves.
        # If a shared_controller was passed in, the owner (RobotArm) closes it.
        if self._owns_ctrl and self._ctrl is not None:
            self._ctrl.shutdown()
            self._ctrl.close()
            self._ctrl = None

    def __enter__(self) -> "Gripper":
        return self

    def __exit__(self, *args) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        return f"Gripper({self._cfg.name!r}, mode={self._mode})"
