"""Ball catch, toss, wall-rebound, and juggle task options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class ThrowConfig:
    cup_x: float = opt(-0.05, "goals in catch/toss/wall: palm-up home x position, m", bitwise=True)
    cup_z: float = opt(0.30, "goals in catch/toss/wall: palm-up home z height above table, m", bitwise=True)
    catch_xy: float = opt(0.09, "goals=catch: ball spawn horizontal offset range around palm, m", min=0.0, bitwise=True)
    catch_z_lo: float = opt(0.25, "goals=catch: lowest ball spawn height above palm, m", min=0.05, bitwise=True)
    catch_z_hi: float = opt(0.55, "goals=catch: highest ball spawn height above palm, m", min=0.05, bitwise=True)
    catch_vz_lo: float = opt(-2.2, "goals=catch: fastest initial downward ball velocity, m/s", bitwise=True)
    catch_vz_hi: float = opt(-0.4, "goals=catch: slowest initial downward ball velocity, m/s", bitwise=True)
    catch_vxy: float = opt(0.25, "goals=catch: max horizontal initial ball velocity, m/s", min=0.0, bitwise=True)
    toss_h_lo: float = opt(0.18, "goals=toss: minimum target apex height above release, m", min=0.05, bitwise=True)
    toss_h_hi: float = opt(0.35, "goals=toss: maximum target apex height above release, m", min=0.05, bitwise=True)
    wall_x: float = opt(0.30, "goals=wall: x coordinate of the vertical rebound wall front face, m", bitwise=True)
    wall_e: float = opt(0.75, "goals=wall: restitution of ball-wall bounce", min=0.1, max=0.98, bitwise=True)
    wall_tc: float = opt(0.012, "goals=wall: contact time constant of ball-wall bounce, s", min=0.004, bitwise=True)
    wall_reach_max: float = opt(0.12, "goals=wall: max forward palm travel during throw (anti-carry), m", min=0.02, bitwise=True)
    w_launch: float = opt(2.0, "goals in toss/wall: launch & flight shaping weight", min=0.0, bitwise=True)
    w_catch: float = opt(15.0, "goals in catch/toss/wall: one-time catch/cycle completion bonus", min=0.0, bitwise=True)
    w_calm: float = opt(2.0, "goals in catch/toss/wall: low-speed cushioning reward inside cup", min=0.0, bitwise=True)
    w_up: float = opt(0.5, "goals in catch/toss/wall: palm-up orientation alignment weight", min=0.0, bitwise=True)
    w_wrap: float = opt(1.0, "goals in catch/toss/wall: fingertip wrap reward when ball enters cup", min=0.0, bitwise=True)
