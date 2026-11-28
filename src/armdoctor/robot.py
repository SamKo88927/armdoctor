"""Which robot: a MuJoCo model plus the joint, actuator and tool names armdoctor needs.

A robot is named by
  * a bundled armdoctor robot (`roarm_m3`),
  * an mjguard preset (`ur5e`, `panda`, ...; Menagerie models are fetched by `robot_descriptions`),
  * a TOML file in mjguard's config schema, optionally with an `[armdoctor.plant]` table, or
  * a bare MJCF file (`.xml`): arm joints = hinge joints driven by position-like actuators, floor = first plane geom.

The safety envelope always comes from mjguard (`Guard`), so the self-test is checked by the same code that guards
motions.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as _mujoco
import numpy as np
from mjguard import config as mjconfig
from mjguard.guard import Guard
from mjguard.model import ArmModel
from numpy.typing import NDArray

mj: Any = _mujoco
Vec = NDArray[np.float64]
BUNDLED = Path(__file__).parent / "robots"


@dataclass(frozen=True)
class PlantSettings:
    """How armdoctor's synthetic plant differs from the nominal model. The detector never reads it; the self-test
    designer reads `force_scale` to cap dwell holding torques (it encodes how many servos drive a joint).

    gravcomp      False: the plant's actuators carry gravity (body gravcomp off). None: keep the model's setting.
    force_scale   multiply the actuator force limits (e.g. two servos drive one joint).
    friction_frac nominal dry friction, as a fraction of the actuator force limit, for joints whose model has none.
    """

    gravcomp: bool | None = False
    force_scale: float = 1.0
    friction_frac: float = 0.01


@dataclass
class Robot:
    config: mjconfig.RobotConfig
    plant: PlantSettings = field(default_factory=PlantSettings)

    def __post_init__(self) -> None:
        self.arm = ArmModel(self.config)
        self.guard = Guard(self.config, self.arm)
        m = self.arm.m
        if not self.config.actuators:
            raise mjconfig.ConfigError("armdoctor needs one position actuator per arm joint (arm.actuators)")
        for name, a, jid in zip(self.config.joints, self.arm.actuator_ids, self.arm.joint_ids, strict=True):
            if int(m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT) or int(m.actuator_trnid[a, 0]) != jid:
                raise mjconfig.ConfigError(f"actuator for {name!r} must drive that joint directly")
            kp = float(m.actuator_gainprm[a, 0])
            if kp <= 0 or abs(float(m.actuator_biasprm[a, 1]) + kp) > 1e-9 * max(1.0, kp):
                raise mjconfig.ConfigError(f"actuator for {name!r} must be a position servo (bias = -kp * q)")

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def joints(self) -> tuple[str, ...]:
        return self.config.joints

    @property
    def n(self) -> int:
        return len(self.config.joints)

    @property
    def mjcf(self) -> Path:
        return self.config.mjcf

    def load_model(self) -> Any:
        """A fresh MjModel of the nominal robot (no obstacles, contacts left on)."""
        return mj.MjModel.from_xml_path(str(self.config.mjcf))

    def home(self) -> Vec:
        return self.arm.home.copy()

    def vertical_joints(self) -> list[bool]:
        """Hinge joints whose axis is vertical at home: gravity never loads them."""
        d = self.arm.d
        self.arm.set(self.arm.home)
        return [bool(self.arm.hinge[i] and abs(float(d.xaxis[j][2])) > 0.999) for i, j in enumerate(self.arm.joint_ids)]


def _plant_settings(data: dict[str, Any]) -> PlantSettings:
    raw = data.get("armdoctor", {}).get("plant", {})
    return PlantSettings(**raw)


def from_mjcf(path: Path) -> Robot:
    """Guess a config from a bare MJCF: hinge joints driven by position servos, in actuator order."""
    m = mj.MjModel.from_xml_path(str(path))
    joints: list[str] = []
    actuators: list[str] = []
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT):
            continue
        j = int(m.actuator_trnid[a, 0])
        if int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_HINGE) or float(m.actuator_gainprm[a, 0]) <= 0:
            continue
        joints.append(mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j))
        actuators.append(mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a))
    planes = [g for g in range(m.ngeom) if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE)]
    if not joints or not planes:
        raise mjconfig.ConfigError(f"{path.name}: need named position actuators on hinge joints and a floor plane")
    floor = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, planes[0])
    if not floor:
        raise mjconfig.ConfigError(f"{path.name}: the floor plane needs a name")
    last_body = int(m.jnt_bodyid[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joints[-1])])
    cfg = mjconfig.RobotConfig(
        name=path.stem,
        mjcf=path.resolve(),
        joints=tuple(joints),
        floor_geom=floor,
        tcp_body=mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, last_body),
        keyframe=mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) if m.nkey else None,
        actuators=tuple(actuators),
    )
    return Robot(cfg)


def load(spec: str | Path) -> Robot:
    """Resolve a robot name or file (see module docstring)."""
    path = Path(spec)
    if path.suffix == ".xml" and path.exists():
        return from_mjcf(path)
    if not path.exists():
        bundled = BUNDLED / f"{path.name.removesuffix('.toml')}.toml"
        if bundled.exists():
            path = bundled
    if path.exists():
        with path.open("rb") as f:
            data = tomllib.load(f)
        return Robot(mjconfig.from_dict(data, path.parent), _plant_settings(data))
    return Robot(mjconfig.load(str(spec)))  # mjguard preset


def available() -> list[str]:
    return sorted({p.stem for p in BUNDLED.glob("*.toml")} | set(mjconfig.presets()))
