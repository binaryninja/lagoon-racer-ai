"""
Fused Blackwell (sm_120) CUDA physics + observation wrapper drop-in compatible with LagoonSim.
Replaces ~600 eager PyTorch kernel launches per step with 2 native CUDA kernel launches.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch

from sim_torch import (
    CourseData,
    OBS_DIM,
    PRIV_DIM,
    RIVAL_LANES,
    RIVAL_SKILL_MAP,
    RIVAL_TYPES,
    wrap_angle,
)

LIB_PATH = Path(__file__).resolve().parent / "liblagoon_cuda.so"
_LIB: Optional[ctypes.CDLL] = None


class CoursePtrsC(ctypes.Structure):
    _fields_ = [
        ("HM", ctypes.c_void_p),
        ("NEAR", ctypes.c_void_p),
        ("Tx", ctypes.c_void_p),
        ("Ty", ctypes.c_void_p),
        ("Tw", ctypes.c_void_p),
        ("Ttx", ctypes.c_void_p),
        ("Tty", ctypes.c_void_p),
        ("Qx", ctypes.c_void_p),
        ("Qy", ctypes.c_void_p),
        ("VT", ctypes.c_void_p),
        ("cut_from", ctypes.c_void_p),
        ("cut_to", ctypes.c_void_p),
        ("cut_len", ctypes.c_void_p),
        ("cut_maxH", ctypes.c_void_p),
        ("cut_entry_x", ctypes.c_void_p),
        ("cut_entry_y", ctypes.c_void_p),
        ("cut_exit_x", ctypes.c_void_p),
        ("cut_exit_y", ctypes.c_void_p),
        ("cut_mid_x", ctypes.c_void_p),
        ("cut_mid_y", ctypes.c_void_p),
        ("cut_pts_x", ctypes.c_void_p),
        ("cut_pts_y", ctypes.c_void_p),
        ("buoy_x", ctypes.c_void_p),
        ("buoy_y", ctypes.c_void_p),
        ("boat_v", ctypes.c_void_p),
        ("boat_a", ctypes.c_void_p),
        ("boat_turn", ctypes.c_void_p),
        ("boat_grip", ctypes.c_void_p),
        ("radar_dx", ctypes.c_void_p),
        ("radar_dy", ctypes.c_void_p),
        ("la_offsets", ctypes.c_void_p),
        ("LEN", ctypes.c_float),
        ("DS", ctypes.c_float),
        ("num_buoys", ctypes.c_int32),
        ("max_cut_pts", ctypes.c_int32),
    ]


class SimPtrsC(ctypes.Structure):
    _fields_ = [
        ("time", ctypes.c_void_p),
        ("tide", ctypes.c_void_p),
        ("target_tide_override", ctypes.c_void_p),
        ("lead_lap", ctypes.c_void_p),
        ("pace", ctypes.c_void_p),
        ("rng_state", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("a", ctypes.c_void_p),
        ("vx", ctypes.c_void_p),
        ("vy", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("prog", ctypes.c_void_p),
        ("lap_at", ctypes.c_void_p),
        ("best_lap", ctypes.c_void_p),
        ("fin", ctypes.c_void_p),
        ("fuel", ctypes.c_void_p),
        ("slip", ctypes.c_void_p),
        ("f_speed", ctypes.c_void_p),
        ("l_speed", ctypes.c_void_p),
        ("dep", ctypes.c_void_p),
        ("stuck", ctypes.c_void_p),
        ("lost", ctypes.c_void_p),
        ("ghost", ctypes.c_void_p),
        ("skill", ctypes.c_void_p),
        ("lane", ctypes.c_void_p),
        ("burst", ctypes.c_void_p),
        ("prev_st", ctypes.c_void_p),
        ("prev_th", ctypes.c_void_p),
        ("prev_bo", ctypes.c_void_p),
        ("lap", ctypes.c_void_p),
        ("rank", ctypes.c_void_p),
        ("boat_type", ctypes.c_void_p),
        ("cut", ctypes.c_void_p),
        ("cut_i", ctypes.c_void_p),
        ("saw", ctypes.c_void_p),
        ("total_rescues", ctypes.c_void_p),
        ("total_buoy_hits", ctypes.c_void_p),
        ("total_ground_ticks", ctypes.c_void_p),
        ("boosting", ctypes.c_void_p),
        ("is_ai", ctypes.c_void_p),
        ("is_me", ctypes.c_void_p),
        ("in_cut_flags", ctypes.c_void_p),
        ("buoy_ox", ctypes.c_void_p),
        ("buoy_oy", ctypes.c_void_p),
        ("buoy_vx", ctypes.c_void_p),
        ("buoy_vy", ctypes.c_void_p),
        ("buoy_hit", ctypes.c_void_p),
    ]


class StepOutPtrsC(ctypes.Structure):
    _fields_ = [
        ("delta_prog", ctypes.c_void_p),
        ("grounded", ctypes.c_void_p),
        ("ground_impact", ctypes.c_void_p),
        ("rescued", ctypes.c_void_p),
        ("lap_done", ctypes.c_void_p),
        ("buoy_hits", ctypes.c_void_p),
        ("boat_col_impact", ctypes.c_void_p),
        ("wet_cut_crossed", ctypes.c_void_p),
        ("just_finished", ctypes.c_void_p),
    ]


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.launch_lagoon_step.argtypes = [
            CoursePtrsC, SimPtrsC, StepOutPtrsC,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_lagoon_obs.argtypes = [
            CoursePtrsC, SimPtrsC,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


class LagoonCudaSim:
    """
    Drop-in GPU-fused replacement for LagoonSim backed by liblagoon_cuda.so.
    Supports arbitrary frame_skip (e.g., 2 for 60 Hz, 6 for 20 Hz) at ~100x higher speed.
    """

    def __init__(
        self,
        course: CourseData,
        num_envs: int,
        num_boats: int = 6,
        frame_skip: int = 2,
        device: Optional[torch.device | str] = None,
    ):
        assert num_boats in (1, 6)
        self.c = course
        self.B = num_envs
        self.K = num_boats
        self.frame_skip = frame_skip
        self.no_finish = False
        self.device = torch.device(device) if device is not None else course.device
        assert self.device.type == "cuda", "LagoonCudaSim requires CUDA device"
        self.dtype = torch.float32
        self.player_slot = 0 if num_boats == 1 else 4
        self._lib = _get_lib()

        # Prepare int32 static course tables for CUDA struct
        self._near_i32 = course.NEAR_flat.to(torch.int32).contiguous()
        self._cut_from_i32 = course.cut_from.to(torch.int32).contiguous()
        self._cut_to_i32 = course.cut_to.to(torch.int32).contiguous()
        self._cut_len_i32 = course.cut_len.to(torch.int32).contiguous()
        self._la_off_i32 = course.lookahead_offsets.to(torch.int32).contiguous()
        self._cut_pts_x = course.cut_pts_x.to(torch.float32).contiguous()
        self._cut_pts_y = course.cut_pts_y.to(torch.float32).contiguous()

        self._course_ptrs = CoursePtrsC(
            HM=course.HM_flat.data_ptr(),
            NEAR=self._near_i32.data_ptr(),
            Tx=course.Tx.data_ptr(),
            Ty=course.Ty.data_ptr(),
            Tw=course.Tw.data_ptr(),
            Ttx=course.Ttx.data_ptr(),
            Tty=course.Tty.data_ptr(),
            Qx=course.Qx.data_ptr(),
            Qy=course.Qy.data_ptr(),
            VT=course.VT.data_ptr(),
            cut_from=self._cut_from_i32.data_ptr(),
            cut_to=self._cut_to_i32.data_ptr(),
            cut_len=self._cut_len_i32.data_ptr(),
            cut_maxH=course.cut_maxH.data_ptr(),
            cut_entry_x=course.cut_entry_x.data_ptr(),
            cut_entry_y=course.cut_entry_y.data_ptr(),
            cut_exit_x=course.cut_exit_x.data_ptr(),
            cut_exit_y=course.cut_exit_y.data_ptr(),
            cut_mid_x=course.cut_mid_x.data_ptr(),
            cut_mid_y=course.cut_mid_y.data_ptr(),
            cut_pts_x=self._cut_pts_x.data_ptr(),
            cut_pts_y=self._cut_pts_y.data_ptr(),
            buoy_x=course.buoy_x.data_ptr(),
            buoy_y=course.buoy_y.data_ptr(),
            boat_v=course.boat_v.data_ptr(),
            boat_a=course.boat_a.data_ptr(),
            boat_turn=course.boat_turn.data_ptr(),
            boat_grip=course.boat_grip.data_ptr(),
            radar_dx=course.radar_dx.data_ptr(),
            radar_dy=course.radar_dy.data_ptr(),
            la_offsets=self._la_off_i32.data_ptr(),
            LEN=float(course.LEN),
            DS=float(course.DS),
            num_buoys=int(course.num_buoys),
            max_cut_pts=int(self._cut_pts_x.shape[1]),
        )

        B, K, dev = self.B, self.K, self.device
        # Race-level tensors [B]
        self.time = torch.zeros(B, dtype=torch.float32, device=dev)
        self.tide = torch.full((B,), float(course.TIDES[0].item()), dtype=torch.float32, device=dev)
        self.target_tide_override = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
        self.lead_lap = torch.zeros(B, dtype=torch.int32, device=dev)
        self.pace = torch.full((B,), 2, dtype=torch.int32, device=dev)
        self.rng_state = torch.randint(1, 2**31 - 1, (B,), dtype=torch.int32, device=dev)

        # Boat-level float32 [B, K]
        self.x = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.y = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.a = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.vx = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.vy = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.w = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.prog = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.lap_at = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.best_lap = torch.full((B, K), 999.0, dtype=torch.float32, device=dev)
        self.fin = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.fuel = torch.full((B, K), 0.35, dtype=torch.float32, device=dev)
        self.slip = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.f_speed = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.l_speed = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.dep = torch.full((B, K), 0.9, dtype=torch.float32, device=dev)
        self.stuck = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.lost = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.ghost = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.skill = torch.ones((B, K), dtype=torch.float32, device=dev)
        self.lane = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.burst = torch.full((B, K), 5.0, dtype=torch.float32, device=dev)
        self.prev_st = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.prev_th = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self.prev_bo = torch.zeros((B, K), dtype=torch.float32, device=dev)

        # Boat-level int32 [B, K]
        self.lap = torch.zeros((B, K), dtype=torch.int32, device=dev)
        self.rank = torch.arange(1, K + 1, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, K).contiguous()
        self.boat_type = torch.ones((B, K), dtype=torch.int32, device=dev)
        self.cut = torch.full((B, K), -1, dtype=torch.int32, device=dev)
        self.cut_i = torch.zeros((B, K), dtype=torch.int32, device=dev)
        self.saw = torch.full((B, K), -1, dtype=torch.int32, device=dev)
        self.total_rescues = torch.zeros((B, K), dtype=torch.int32, device=dev)
        self.total_buoy_hits = torch.zeros((B, K), dtype=torch.int32, device=dev)
        self.total_ground_ticks = torch.zeros((B, K), dtype=torch.int32, device=dev)

        # Boat-level bool/uint8
        self.boosting = torch.zeros((B, K), dtype=torch.bool, device=dev)
        self.is_ai = torch.zeros((B, K), dtype=torch.bool, device=dev)
        self.is_me = torch.zeros((B, K), dtype=torch.bool, device=dev)
        self.in_cut_flags = torch.zeros((B, K, 3, 3), dtype=torch.bool, device=dev)

        # Buoys [B, M]
        M = course.num_buoys
        self.buoy_ox = torch.zeros((B, M), dtype=torch.float32, device=dev)
        self.buoy_oy = torch.zeros((B, M), dtype=torch.float32, device=dev)
        self.buoy_vx = torch.zeros((B, M), dtype=torch.float32, device=dev)
        self.buoy_vy = torch.zeros((B, M), dtype=torch.float32, device=dev)
        self.buoy_hit = torch.zeros((B, M), dtype=torch.float32, device=dev)

        # Preallocated step output buffers (zero allocations per step!)
        self._out_dp = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_grd = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_gimp = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_resc = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_lap = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_buoy = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_bcol = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_wet = torch.zeros((B, K), dtype=torch.float32, device=dev)
        self._out_jfin = torch.zeros((B, K), dtype=torch.bool, device=dev)

        self._sim_ptrs = SimPtrsC(
            time=self.time.data_ptr(), tide=self.tide.data_ptr(),
            target_tide_override=self.target_tide_override.data_ptr(),
            lead_lap=self.lead_lap.data_ptr(), pace=self.pace.data_ptr(),
            rng_state=self.rng_state.data_ptr(),
            x=self.x.data_ptr(), y=self.y.data_ptr(), a=self.a.data_ptr(),
            vx=self.vx.data_ptr(), vy=self.vy.data_ptr(), w=self.w.data_ptr(),
            prog=self.prog.data_ptr(), lap_at=self.lap_at.data_ptr(), best_lap=self.best_lap.data_ptr(),
            fin=self.fin.data_ptr(), fuel=self.fuel.data_ptr(),
            slip=self.slip.data_ptr(), f_speed=self.f_speed.data_ptr(), l_speed=self.l_speed.data_ptr(),
            dep=self.dep.data_ptr(), stuck=self.stuck.data_ptr(), lost=self.lost.data_ptr(),
            ghost=self.ghost.data_ptr(), skill=self.skill.data_ptr(), lane=self.lane.data_ptr(),
            burst=self.burst.data_ptr(), prev_st=self.prev_st.data_ptr(),
            prev_th=self.prev_th.data_ptr(), prev_bo=self.prev_bo.data_ptr(),
            lap=self.lap.data_ptr(), rank=self.rank.data_ptr(), boat_type=self.boat_type.data_ptr(),
            cut=self.cut.data_ptr(), cut_i=self.cut_i.data_ptr(), saw=self.saw.data_ptr(),
            total_rescues=self.total_rescues.data_ptr(), total_buoy_hits=self.total_buoy_hits.data_ptr(),
            total_ground_ticks=self.total_ground_ticks.data_ptr(),
            boosting=self.boosting.data_ptr(), is_ai=self.is_ai.data_ptr(), is_me=self.is_me.data_ptr(),
            in_cut_flags=self.in_cut_flags.data_ptr(),
            buoy_ox=self.buoy_ox.data_ptr(), buoy_oy=self.buoy_oy.data_ptr(),
            buoy_vx=self.buoy_vx.data_ptr(), buoy_vy=self.buoy_vy.data_ptr(),
            buoy_hit=self.buoy_hit.data_ptr(),
        )
        self._out_ptrs = StepOutPtrsC(
            delta_prog=self._out_dp.data_ptr(), grounded=self._out_grd.data_ptr(),
            ground_impact=self._out_gimp.data_ptr(), rescued=self._out_resc.data_ptr(),
            lap_done=self._out_lap.data_ptr(), buoy_hits=self._out_buoy.data_ptr(),
            boat_col_impact=self._out_bcol.data_ptr(), wet_cut_crossed=self._out_wet.data_ptr(),
            just_finished=self._out_jfin.data_ptr(),
        )

        # Cached slot tensors & obs output buffers keyed by tuple(slots)
        self._obs_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _place_masked(self, env_ids: torch.Tensor, s: torch.Tensor, o: torch.Tensor):
        c = self.c
        fi = s / c.DS
        i0_raw = torch.floor(fi)
        t = fi - i0_raw
        i0 = torch.remainder(i0_raw.long(), c.N)
        i1 = torch.remainder(i0 + 1, c.N)
        px, py = c.Tx[i0], c.Ty[i0]
        qx, qy = c.Tx[i1], c.Ty[i1]
        ptx, pty = c.Ttx[i0], c.Tty[i0]
        self.x[env_ids] = px + (qx - px) * t - pty * o
        self.y[env_ids] = py + (qy - py) * t + ptx * o
        self.a[env_ids] = torch.atan2(pty, ptx)
        self.vx[env_ids] = 0.0
        self.vy[env_ids] = 0.0
        self.w[env_ids] = 0.0

    def _update_rank_all(self):
        if self.K == 1:
            self.rank.fill_(1)
            return
        score = torch.where(self.fin > 0.0, 1e9 - self.fin.to(torch.float64), self.prog.to(torch.float64))
        order = torch.argsort(score, dim=1, descending=True)
        ranks = torch.arange(1, self.K + 1, dtype=torch.int32, device=self.device).unsqueeze(0).expand(self.B, self.K)
        self.rank.scatter_(1, order, ranks)

    @torch.no_grad()
    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        *,
        boat_types: Optional[torch.Tensor] = None,
        paces: Optional[torch.Tensor] = None,
        random_spawn: bool = False,
        random_tide: bool = False,
        cut_spawn_prob: float = 0.0,
        all_rl_fair: bool = False,
        skill_jitter: float = 0.0,
        deterministic_burst: bool = False,
    ):
        if env_ids is None:
            env_ids = torch.arange(self.B, dtype=torch.long, device=self.device)
        M = env_ids.numel()
        if M == 0:
            return
        dev = self.device
        c = self.c

        self.time[env_ids] = 0.0
        self.lead_lap[env_ids] = 0
        self.target_tide_override[env_ids] = -1.0

        p = torch.full((M,), 2, dtype=torch.long, device=dev) if paces is None else paces.to(dev).long()
        self.pace[env_ids] = p.to(torch.int32)

        bt_player = torch.ones((M,), dtype=torch.long, device=dev) if boat_types is None else boat_types.to(dev).long()

        if self.K == 1:
            self.boat_type[env_ids, 0] = bt_player.to(torch.int32)
            self.is_ai[env_ids, 0] = False
            self.is_me[env_ids, 0] = True
            self.skill[env_ids, 0] = 1.0
            self.lane[env_ids, 0] = 0.0
            s_init = c.grid_s[4].expand(M, 1).clone()
            o_init = c.grid_o[4].expand(M, 1).clone()
        else:
            bt = torch.empty((M, 6), dtype=torch.int32, device=dev)
            bt[:, 0] = RIVAL_TYPES[0]; bt[:, 1] = RIVAL_TYPES[1]; bt[:, 2] = RIVAL_TYPES[2]
            bt[:, 3] = RIVAL_TYPES[3]; bt[:, 4] = bt_player.to(torch.int32); bt[:, 5] = RIVAL_TYPES[4]
            self.boat_type[env_ids] = bt

            if all_rl_fair:
                self.boat_type[env_ids] = torch.randint(0, 3, (M, 6), dtype=torch.int32, device=dev)
                self.boat_type[env_ids, 4] = bt_player.to(torch.int32)
                self.is_ai[env_ids] = False
                self.is_me[env_ids] = False
                self.is_me[env_ids, 4] = True
                self.skill[env_ids] = 1.0
                self.lane[env_ids] = 0.0
            else:
                self.is_ai[env_ids] = True
                self.is_ai[env_ids, 4] = False
                self.is_me[env_ids] = False
                self.is_me[env_ids, 4] = True
                ps = c.pace_skills[p]
                sk = torch.ones((M, 6), dtype=torch.float32, device=dev)
                sk[:, 0] = ps[:, RIVAL_SKILL_MAP[0]]; sk[:, 1] = ps[:, RIVAL_SKILL_MAP[1]]
                sk[:, 2] = ps[:, RIVAL_SKILL_MAP[2]]; sk[:, 3] = ps[:, RIVAL_SKILL_MAP[3]]
                sk[:, 5] = ps[:, RIVAL_SKILL_MAP[4]]
                if skill_jitter > 0.0:
                    jitter = 1.0 + (torch.rand((M, 6), device=dev) * 2.0 - 1.0) * skill_jitter
                    jitter[:, 4] = 1.0
                    sk = sk * jitter
                self.skill[env_ids] = sk

                lanes = torch.tensor(
                    [RIVAL_LANES[0], RIVAL_LANES[1], RIVAL_LANES[2], RIVAL_LANES[3], 0.0, RIVAL_LANES[4]],
                    dtype=torch.float32, device=dev,
                ).unsqueeze(0).expand(M, 6)
                if skill_jitter > 0.0:
                    lanes = lanes + (torch.rand((M, 6), device=dev) * 2.0 - 1.0) * 12.0
                    lanes[:, 4] = 0.0
                self.lane[env_ids] = lanes

            s_init = c.grid_s.unsqueeze(0).expand(M, 6).clone()
            o_init = c.grid_o.unsqueeze(0).expand(M, 6).clone()

        if random_spawn:
            s_rand = torch.rand((M, self.K), device=dev) * c.LEN
            is_cut_spawn = torch.zeros((M, self.K), dtype=torch.bool, device=dev)
            q_cut = torch.zeros((M, self.K), dtype=torch.long, device=dev)
            if cut_spawn_prob > 0.0:
                is_cut_spawn = torch.rand((M, self.K), device=dev) < cut_spawn_prob
                q_cut = torch.randint(0, c.num_cuts, (M, self.K), device=dev)
                lead_in = 4.0 + torch.rand((M, self.K), device=dev) * 18.0
                s_cut = torch.remainder(c.cut_from[q_cut].float() - lead_in, float(c.N)) * c.DS
                s_rand = torch.where(is_cut_spawn, s_cut, s_rand)

            idx = torch.remainder(torch.floor(s_rand / c.DS).long(), c.N)
            w_local = c.Tw[idx]
            o_rand = (torch.rand((M, self.K), device=dev) * 2.0 - 1.0) * 0.55 * w_local
            self._place_masked(env_ids, s_rand, o_rand)

            base_a = wrap_angle(self.a[env_ids] + (torch.rand((M, self.K), device=dev) * 2.0 - 1.0) * 0.30)
            if cut_spawn_prob > 0.0:
                aim_cut = is_cut_spawn & (torch.rand((M, self.K), device=dev) < 0.35)
                ex = c.cut_entry_x[q_cut] - self.x[env_ids]
                ey = c.cut_entry_y[q_cut] - self.y[env_ids]
                da_cut = wrap_angle(torch.atan2(ey, ex) - base_a)
                base_a = torch.where(aim_cut, wrap_angle(base_a + torch.clamp(da_cut, -0.6, 0.6)), base_a)
            self.a[env_ids] = base_a

            spd = torch.where(
                is_cut_spawn,
                320.0 + torch.rand((M, self.K), device=dev) * 180.0,
                torch.rand((M, self.K), device=dev) * 420.0,
            )
            self.vx[env_ids] = torch.cos(self.a[env_ids]) * spd
            self.vy[env_ids] = torch.sin(self.a[env_ids]) * spd
            self.prog[env_ids] = s_rand
            self.fuel[env_ids] = torch.where(
                is_cut_spawn,
                0.35 + torch.rand((M, self.K), device=dev) * 0.65,
                torch.rand((M, self.K), device=dev),
            )
        else:
            self._place_masked(env_ids, s_init, o_init)
            self.prog[env_ids] = s_init
            self.fuel[env_ids] = 0.35

        if random_tide:
            u = torch.rand((M,), device=dev)
            t_val = torch.where(
                u < 0.30, torch.full((M,), 0.34, device=dev),
                torch.where(
                    u < 0.65, torch.full((M,), 0.17, device=dev),
                    torch.where(u < 0.90, torch.zeros((M,), device=dev), torch.rand((M,), device=dev) * 0.34),
                ),
            )
            self.tide[env_ids] = t_val
            self.target_tide_override[env_ids] = t_val
            init_lap = torch.where(t_val > 0.25, 0, torch.where(t_val > 0.08, 1, 2)).to(torch.int32).unsqueeze(1).expand(M, self.K)
            self.lap[env_ids] = init_lap
            if random_spawn:
                self.prog[env_ids] = self.prog[env_ids] + init_lap.float() * c.LEN
        else:
            self.tide[env_ids] = float(c.TIDES[0].item())
            self.lap[env_ids] = 0

        self.lap_at[env_ids] = 0.0
        self.best_lap[env_ids] = 999.0
        self.fin[env_ids] = 0.0
        self.slip[env_ids] = 0.0
        self.f_speed[env_ids] = 0.0
        self.l_speed[env_ids] = 0.0
        self.dep[env_ids] = self.tide[env_ids].unsqueeze(1) - c.h_at(self.x[env_ids], self.y[env_ids])
        self.boosting[env_ids] = False
        self.stuck[env_ids] = 0.0
        self.lost[env_ids] = 0.0
        self.ghost[env_ids] = 0.0
        self.cut[env_ids] = -1
        self.cut_i[env_ids] = 0
        self.saw[env_ids] = -1
        if deterministic_burst:
            self.burst[env_ids] = (3.0 + torch.arange(self.K, dtype=torch.float32, device=dev) * 0.5).unsqueeze(0)
        else:
            self.burst[env_ids] = 3.0 + torch.rand((M, self.K), device=dev) * 4.0

        self.prev_st[env_ids] = 0.0
        self.prev_th[env_ids] = 0.0
        self.prev_bo[env_ids] = 0.0

        self.buoy_ox[env_ids] = 0.0
        self.buoy_oy[env_ids] = 0.0
        self.buoy_vx[env_ids] = 0.0
        self.buoy_vy[env_ids] = 0.0
        self.buoy_hit[env_ids] = 0.0

        self.in_cut_flags[env_ids] = False
        self.total_rescues[env_ids] = 0
        self.total_buoy_hits[env_ids] = 0
        self.total_ground_ticks[env_ids] = 0
        self._update_rank_all()

    @torch.no_grad()
    def step(
        self,
        rl_st: torch.Tensor,
        rl_th: torch.Tensor,
        rl_bo: torch.Tensor,
        control_all: bool = False,
    ) -> dict[str, torch.Tensor]:
        st_c = rl_st.to(torch.float32).contiguous()
        th_c = rl_th.to(torch.float32).contiguous()
        bo_c = rl_bo.to(torch.uint8).contiguous()
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self._lib.launch_lagoon_step(
            self._course_ptrs, self._sim_ptrs, self._out_ptrs,
            st_c.data_ptr(), th_c.data_ptr(), bo_c.data_ptr(),
            self.B, self.K, self.player_slot, self.frame_skip,
            int(control_all), 1 if self.no_finish else 0,
            stream,
        )
        return {
            "delta_prog": self._out_dp,
            "grounded": self._out_grd,
            "ground_impact": self._out_gimp,
            "rescued": self._out_resc,
            "lap_done": self._out_lap,
            "just_finished": self._out_jfin,
            "buoy_hits": self._out_buoy,
            "boat_col_impact": self._out_bcol,
            "wet_cut_crossed": self._out_wet,
        }

    @torch.no_grad()
    def get_obs(self, slots: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(range(self.K)) if slots is None else tuple(slots)
        if key not in self._obs_cache:
            sl_t = torch.tensor(key, dtype=torch.int32, device=self.device)
            obs_buf = torch.empty((self.B, len(key), OBS_DIM), dtype=torch.float32, device=self.device)
            priv_buf = torch.empty((self.B, len(key), PRIV_DIM), dtype=torch.float32, device=self.device)
            self._obs_cache[key] = (sl_t, obs_buf, priv_buf)
        sl_t, obs_buf, priv_buf = self._obs_cache[key]
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self._lib.launch_lagoon_obs(
            self._course_ptrs, self._sim_ptrs,
            obs_buf.data_ptr(), priv_buf.data_ptr(), sl_t.data_ptr(),
            self.B, self.K, len(key), stream,
        )
        return obs_buf, priv_buf
