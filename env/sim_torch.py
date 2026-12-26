"""
GPU-vectorized exact physics simulator and RL environment for Lagoon Racer.
Loads verbatim course geometry (HM, NEAR, T, Q, VT, CUTS, buoys) dumped by extract_course.mjs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from typing import Optional

import numpy as np
import torch

TAU = 2.0 * math.pi
DT = 1.0 / 120.0
OBS_DIM = 128
PRIV_DIM = 32

LOOKAHEAD_OFFSETS = [2, 4, 7, 11, 16, 22, 30, 40, 52, 66, 82, 100]
RADAR_DISTS = [35.0, 90.0, 180.0, 320.0, 520.0]
RADAR_ANGLES_DEG = [-75.0, -40.0, -18.0, 0.0, 18.0, 40.0, 75.0]

PACE_SKILLS = [
    [0.83, 0.86, 0.89, 0.92, 0.95],
    [0.93, 0.955, 0.975, 0.995, 1.01],
    [0.99, 1.005, 1.02, 1.035, 1.05],
]
RIVAL_SKILL_MAP = [3, 4, 1, 2, 0]  # matches P[[3,4,1,2,0][i]] in Lagoon Racer.html
RIVAL_TYPES = [2, 1, 0, 1, 0]      # Miss Conch, Old Salt, Papaya, Blue Heron, Pelican
RIVAL_LANES = [-18.0, -9.0, 0.0, 9.0, 18.0]
CUT_PROBS = [0.2, 0.5, 0.8]

# Pairwise upper-triangle indices for 6 boats (15 pairs)
PAIR_I = [i for i in range(6) for j in range(i + 1, 6)]
PAIR_J = [j for i in range(6) for j in range(i + 1, 6)]


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, TAU) - math.pi


class CourseData:
    """Static course tables loaded once onto target torch.device."""

    def __init__(self, data_dir: str | Path = str(ROOT / "data"), device: torch.device | str = "cuda", dtype: torch.dtype = torch.float32):
        data_dir = Path(data_dir)
        self.device = torch.device(device)
        self.dtype = dtype

        with open(data_dir / "course_meta.json", "r") as f:
            meta = json.load(f)

        self.W = float(meta["W"])
        self.H = float(meta["H"])
        self.CS = float(meta["CS"])
        self.GW = int(meta["GW"])
        self.GH = int(meta["GH"])
        self.LAPS = int(meta["LAPS"])
        self.N = int(meta["N"])
        self.LEN = float(meta["LEN"])
        self.DS = float(meta["DS"])
        self.TIDES = torch.tensor(meta["TIDES"], dtype=dtype, device=self.device)

        hm_np = np.fromfile(data_dir / "hm.f32", dtype=np.float32).reshape(self.GH, self.GW)
        near_np = np.fromfile(data_dir / "near.i16", dtype=np.int16).reshape(self.GH, self.GW)
        self.HM = torch.from_numpy(hm_np.copy()).to(device=self.device, dtype=dtype)
        self.HM_flat = self.HM.reshape(-1)
        self.NEAR = torch.from_numpy(near_np.astype(np.int64)).to(self.device)
        self.NEAR_flat = self.NEAR.reshape(-1)

        T = meta["T"]
        self.Tx = torch.tensor([p["x"] for p in T], dtype=dtype, device=self.device)
        self.Ty = torch.tensor([p["y"] for p in T], dtype=dtype, device=self.device)
        self.Tw = torch.tensor([p["w"] for p in T], dtype=dtype, device=self.device)
        self.Ttx = torch.tensor([p["tx"] for p in T], dtype=dtype, device=self.device)
        self.Tty = torch.tensor([p["ty"] for p in T], dtype=dtype, device=self.device)
        self.Tk = torch.tensor([p["k"] for p in T], dtype=dtype, device=self.device)

        Q_pts = meta["Q_pts"]
        self.Qx = torch.tensor([p[0] for p in Q_pts], dtype=dtype, device=self.device)
        self.Qy = torch.tensor([p[1] for p in Q_pts], dtype=dtype, device=self.device)
        self.VT = torch.tensor(meta["VT"], dtype=dtype, device=self.device)

        # Cuts
        self.num_cuts = len(meta["CUTS"])
        self.cut_from = torch.tensor([c["from"] for c in meta["CUTS"]], dtype=torch.long, device=self.device)
        self.cut_to = torch.tensor([c["to"] for c in meta["CUTS"]], dtype=torch.long, device=self.device)
        self.cut_maxH = torch.tensor([c["maxH"] for c in meta["CUTS"]], dtype=dtype, device=self.device)
        self.cut_entry_x = torch.tensor([c["entry"][0] for c in meta["CUTS"]], dtype=dtype, device=self.device)
        self.cut_entry_y = torch.tensor([c["entry"][1] for c in meta["CUTS"]], dtype=dtype, device=self.device)
        self.cut_exit_x = torch.tensor([c["exit"][0] for c in meta["CUTS"]], dtype=dtype, device=self.device)
        self.cut_exit_y = torch.tensor([c["exit"][1] for c in meta["CUTS"]], dtype=dtype, device=self.device)
        self.cut_mid_x = 0.5 * (self.cut_entry_x + self.cut_exit_x)
        self.cut_mid_y = 0.5 * (self.cut_entry_y + self.cut_exit_y)
        max_pts = max(len(c["pts"]) for c in meta["CUTS"])
        cut_pts_x = np.zeros((self.num_cuts, max_pts), dtype=np.float64)
        cut_pts_y = np.zeros((self.num_cuts, max_pts), dtype=np.float64)
        cut_len = np.zeros((self.num_cuts,), dtype=np.int64)
        for idx, c in enumerate(meta["CUTS"]):
            pts = c["pts"]
            cut_len[idx] = len(pts)
            for k, p in enumerate(pts):
                cut_pts_x[idx, k] = p[0]
                cut_pts_y[idx, k] = p[1]
            for k in range(len(pts), max_pts):
                cut_pts_x[idx, k] = pts[-1][0]
                cut_pts_y[idx, k] = pts[-1][1]
        self.cut_pts_x = torch.from_numpy(cut_pts_x).to(device=self.device, dtype=dtype)
        self.cut_pts_y = torch.from_numpy(cut_pts_y).to(device=self.device, dtype=dtype)
        self.cut_len = torch.from_numpy(cut_len).to(self.device)

        # Buoys
        buoys = meta["buoys"]
        self.num_buoys = len(buoys)
        self.buoy_x = torch.tensor([u["x"] for u in buoys], dtype=dtype, device=self.device)
        self.buoy_y = torch.tensor([u["y"] for u in buoys], dtype=dtype, device=self.device)

        # Boat hull tables
        boats = meta["BOATS"]
        self.boat_v = torch.tensor([b["v"] for b in boats], dtype=dtype, device=self.device)
        self.boat_a = torch.tensor([b["a"] for b in boats], dtype=dtype, device=self.device)
        self.boat_turn = torch.tensor([b["turn"] for b in boats], dtype=dtype, device=self.device)
        self.boat_grip = torch.tensor([b["grip"] for b in boats], dtype=dtype, device=self.device)

        # Precomputed observation probes
        self.lookahead_offsets = torch.tensor(LOOKAHEAD_OFFSETS, dtype=torch.long, device=self.device)
        dists = torch.tensor(RADAR_DISTS, dtype=dtype, device=self.device)
        angs = torch.tensor([math.radians(a) for a in RADAR_ANGLES_DEG], dtype=dtype, device=self.device)
        dd, aa = torch.meshgrid(dists, angs, indexing="ij")
        self.radar_dx = (dd * torch.cos(aa)).reshape(-1)
        self.radar_dy = (dd * torch.sin(aa)).reshape(-1)

        # Precompute grid starting s & offsets for slots 0..5
        self.grid_s = torch.tensor(
            [-60.0 - (i // 2) * 82.0 - (i % 2) * 30.0 for i in range(6)],
            dtype=dtype, device=self.device,
        )
        self.grid_o = torch.tensor(
            [46.0 if (i % 2 == 1) else -46.0 for i in range(6)],
            dtype=dtype, device=self.device,
        )
        self.pace_skills = torch.tensor(PACE_SKILLS, dtype=dtype, device=self.device)
        self.cut_probs = torch.tensor(CUT_PROBS, dtype=dtype, device=self.device)
        self.pair_i = torch.tensor(PAIR_I, dtype=torch.long, device=self.device)
        self.pair_j = torch.tensor(PAIR_J, dtype=torch.long, device=self.device)
        # Incidence matrix [6, 15] for fast matmul pair-impulse aggregation: +1 on j, -1 on i
        inc = torch.zeros((6, len(PAIR_I)), dtype=dtype, device=self.device)
        for p_idx, (ii, jj) in enumerate(zip(PAIR_I, PAIR_J)):
            inc[ii, p_idx] = -1.0
            inc[jj, p_idx] = 1.0
        self.pair_inc = inc
        self.pair_inc_abs = inc.abs()

    def h_at(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Exact bilinear seabed height matching JS hAt(x, y)."""
        u = torch.clamp(x / self.CS - 0.5, 0.0, self.GW - 1.01)
        v = torch.clamp(y / self.CS - 0.5, 0.0, self.GH - 1.01)
        i = u.long()
        j = v.long()
        a = u - i.to(u.dtype)
        b = v - j.to(v.dtype)
        k = j * self.GW + i
        h00 = self.HM_flat[k]
        h10 = self.HM_flat[k + 1]
        h01 = self.HM_flat[k + self.GW]
        h11 = self.HM_flat[k + self.GW + 1]
        h0 = h00 + (h10 - h00) * a
        h1 = h01 + (h11 - h01) * a
        return h0 + (h1 - h0) * b

    def near_at(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Exact NEAR[cell(x, y)] lookup."""
        ix = torch.clamp(torch.floor(x / self.CS).long(), 0, self.GW - 1)
        iy = torch.clamp(torch.floor(y / self.CS).long(), 0, self.GH - 1)
        return self.NEAR_flat[iy * self.GW + ix]


class LagoonSim:
    """
    Batched exact Lagoon Racer physics engine on GPU or CPU.
    Supports both solo mode (K=1 boat, fast Stage 1/2) and full 6-boat race mode (K=6).
    """

    def __init__(
        self,
        course: CourseData,
        num_envs: int,
        num_boats: int = 6,
        frame_skip: int = 6,
        device: Optional[torch.device | str] = None,
    ):
        assert num_boats in (1, 6), "num_boats must be 1 (solo) or 6 (full race)"
        self.c = course
        self.B = num_envs
        self.K = num_boats
        self.frame_skip = frame_skip
        self.no_finish = False
        self.device = torch.device(device) if device is not None else course.device
        self.dtype = course.dtype
        self.player_slot = 0 if num_boats == 1 else 4

        B, K, dev, dt_f = self.B, self.K, self.device, self.dtype
        # Race-level tensors [B]
        self.time = torch.zeros(B, dtype=dt_f, device=dev)
        self.tide = torch.full((B,), float(course.TIDES[0].item()), dtype=dt_f, device=dev)
        self.target_tide_override = torch.full((B,), -1.0, dtype=dt_f, device=dev)  # >=0 fixes target tide (Stage 1)
        self.lead_lap = torch.zeros(B, dtype=torch.long, device=dev)
        self.pace = torch.full((B,), 2, dtype=torch.long, device=dev)

        # Boat-level tensors [B, K]
        self.x = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.y = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.a = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.vx = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.vy = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.w = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.prog = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.lap = torch.zeros((B, K), dtype=torch.long, device=dev)
        self.lap_at = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.best_lap = torch.full((B, K), 999.0, dtype=dt_f, device=dev)
        self.fin = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.fuel = torch.full((B, K), 0.35, dtype=dt_f, device=dev)
        self.slip = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.f_speed = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.l_speed = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.dep = torch.full((B, K), 0.9, dtype=dt_f, device=dev)
        self.boosting = torch.zeros((B, K), dtype=torch.bool, device=dev)
        self.stuck = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.lost = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.ghost = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.rank = torch.arange(1, K + 1, dtype=torch.long, device=dev).unsqueeze(0).expand(B, K).clone()

        # Boat properties [B, K]
        self.boat_type = torch.ones((B, K), dtype=torch.long, device=dev)
        self.is_ai = torch.zeros((B, K), dtype=torch.bool, device=dev)  # True -> applies skill + rubber-banding + 0.7x fuel
        self.is_me = torch.zeros((B, K), dtype=torch.bool, device=dev)
        self.skill = torch.ones((B, K), dtype=dt_f, device=dev)
        self.lane = torch.zeros((B, K), dtype=dt_f, device=dev)

        # Built-in robot AI internal state [B, K]
        self.cut = torch.full((B, K), -1, dtype=torch.long, device=dev)
        self.cut_i = torch.zeros((B, K), dtype=torch.long, device=dev)
        self.saw = torch.full((B, K), -1, dtype=torch.long, device=dev)
        self.burst = torch.full((B, K), 5.0, dtype=dt_f, device=dev)

        # Previous control inputs for obs [B, K]
        self.prev_st = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.prev_th = torch.zeros((B, K), dtype=dt_f, device=dev)
        self.prev_bo = torch.zeros((B, K), dtype=dt_f, device=dev)

        # Buoy states [B, M]
        M = course.num_buoys
        self.buoy_ox = torch.zeros((B, M), dtype=dt_f, device=dev)
        self.buoy_oy = torch.zeros((B, M), dtype=dt_f, device=dev)
        self.buoy_vx = torch.zeros((B, M), dtype=dt_f, device=dev)
        self.buoy_vy = torch.zeros((B, M), dtype=dt_f, device=dev)
        self.buoy_hit = torch.zeros((B, M), dtype=dt_f, device=dev)

        # Telemetry trackers per episode [B, K]
        self.in_cut_flags = torch.zeros((B, K, 3, 3), dtype=torch.bool, device=dev)  # [B, K, lap(0..2), cut(0..2)]
        self.total_rescues = torch.zeros((B, K), dtype=torch.long, device=dev)
        self.total_buoy_hits = torch.zeros((B, K), dtype=torch.long, device=dev)
        self.total_ground_ticks = torch.zeros((B, K), dtype=torch.long, device=dev)

    def _place_masked(self, env_ids: torch.Tensor, s: torch.Tensor, o: torch.Tensor):
        """Place boats for selected env_ids at spline distance s [M, K] and lateral offset o [M, K]."""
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
        """
        Reset selected environments.
        - random_spawn=True (Stage 1): uniform random spline position, lateral offset, speed, fuel.
        - random_tide=True (Stage 1): samples fixed or mid-transition tide levels across high/mid/low.
        - all_rl_fair=True (Stage 4 self-play): sets is_ai=False for all 6 boats (fair player physics/fuel).
        """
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

        if paces is None:
            p = torch.full((M,), 2, dtype=torch.long, device=dev)
        else:
            p = paces.to(dev).long()
        self.pace[env_ids] = p

        if boat_types is None:
            bt_player = torch.ones((M,), dtype=torch.long, device=dev)
        else:
            bt_player = boat_types.to(dev).long()

        if self.K == 1:
            self.boat_type[env_ids, 0] = bt_player
            self.is_ai[env_ids, 0] = False
            self.is_me[env_ids, 0] = True
            self.skill[env_ids, 0] = 1.0
            self.lane[env_ids, 0] = 0.0
            s_init = self.c.grid_s[4].expand(M, 1).clone()
            o_init = self.c.grid_o[4].expand(M, 1).clone()
        else:
            # Exact slot layout matching Lagoon Racer.html newRace(false)
            # Slots 0,1,2,3 = Rivals 0..3; Slot 4 = Player; Slot 5 = Rival 4
            bt = torch.empty((M, 6), dtype=torch.long, device=dev)
            bt[:, 0] = RIVAL_TYPES[0]
            bt[:, 1] = RIVAL_TYPES[1]
            bt[:, 2] = RIVAL_TYPES[2]
            bt[:, 3] = RIVAL_TYPES[3]
            bt[:, 4] = bt_player
            bt[:, 5] = RIVAL_TYPES[4]
            self.boat_type[env_ids] = bt

            if all_rl_fair:
                # Self-play: every boat uses fair player physics (skill=1, no rubber-band, 1.0x fuel charge)
                # Randomize hull types across all 6 boats for diversity (keep slot 4 = bt_player)
                self.boat_type[env_ids] = torch.randint(0, 3, (M, 6), device=dev)
                self.boat_type[env_ids, 4] = bt_player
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

                # Skill lookup from pace
                ps = c.pace_skills[p]  # [M, 5]
                sk = torch.ones((M, 6), dtype=self.dtype, device=dev)
                sk[:, 0] = ps[:, RIVAL_SKILL_MAP[0]]
                sk[:, 1] = ps[:, RIVAL_SKILL_MAP[1]]
                sk[:, 2] = ps[:, RIVAL_SKILL_MAP[2]]
                sk[:, 3] = ps[:, RIVAL_SKILL_MAP[3]]
                sk[:, 5] = ps[:, RIVAL_SKILL_MAP[4]]
                if skill_jitter > 0.0:
                    jitter = 1.0 + (torch.rand((M, 6), dtype=self.dtype, device=dev) * 2.0 - 1.0) * skill_jitter
                    jitter[:, 4] = 1.0
                    sk = sk * jitter
                self.skill[env_ids] = sk

                lanes = torch.tensor(
                    [RIVAL_LANES[0], RIVAL_LANES[1], RIVAL_LANES[2], RIVAL_LANES[3], 0.0, RIVAL_LANES[4]],
                    dtype=self.dtype, device=dev,
                ).unsqueeze(0).expand(M, 6)
                if skill_jitter > 0.0:
                    lanes = lanes + (torch.rand((M, 6), dtype=self.dtype, device=dev) * 2.0 - 1.0) * 12.0
                    lanes[:, 4] = 0.0
                self.lane[env_ids] = lanes

            s_init = c.grid_s.unsqueeze(0).expand(M, 6).clone()
            o_init = c.grid_o.unsqueeze(0).expand(M, 6).clone()

        if random_spawn:
            # Uniform spawn anywhere on the course with safe offset inside channel
            s_rand = torch.rand((M, self.K), dtype=self.dtype, device=dev) * c.LEN
            is_cut_spawn = torch.zeros((M, self.K), dtype=torch.bool, device=dev)
            q_cut = torch.zeros((M, self.K), dtype=torch.long, device=dev)
            if cut_spawn_prob > 0.0:
                is_cut_spawn = torch.rand((M, self.K), device=dev) < cut_spawn_prob
                q_cut = torch.randint(0, c.num_cuts, (M, self.K), device=dev)
                lead_in = 4.0 + torch.rand((M, self.K), dtype=self.dtype, device=dev) * 18.0
                s_cut = torch.remainder(c.cut_from[q_cut].to(self.dtype) - lead_in, float(c.N)) * c.DS
                s_rand = torch.where(is_cut_spawn, s_cut, s_rand)

            idx = torch.remainder(torch.floor(s_rand / c.DS).long(), c.N)
            w_local = c.Tw[idx]
            o_rand = (torch.rand((M, self.K), dtype=self.dtype, device=dev) * 2.0 - 1.0) * 0.55 * w_local
            self._place_masked(env_ids, s_rand, o_rand)

            # Heading jitter; for 35% of cut spawns, angle loosely toward cut entry to seed discovery
            base_a = wrap_angle(self.a[env_ids] + (torch.rand((M, self.K), dtype=self.dtype, device=dev) * 2.0 - 1.0) * 0.30)
            if cut_spawn_prob > 0.0:
                aim_cut = is_cut_spawn & (torch.rand((M, self.K), device=dev) < 0.35)
                ex = c.cut_entry_x[q_cut] - self.x[env_ids]
                ey = c.cut_entry_y[q_cut] - self.y[env_ids]
                a_to_cut = torch.atan2(ey, ex)
                da_cut = wrap_angle(a_to_cut - base_a)
                # Blend halfway toward cut entry (clamped to +-0.6 rad so boat stays smooth)
                base_a = torch.where(aim_cut, wrap_angle(base_a + torch.clamp(da_cut, -0.6, 0.6)), base_a)
            self.a[env_ids] = base_a

            spd = torch.where(
                is_cut_spawn,
                320.0 + torch.rand((M, self.K), dtype=self.dtype, device=dev) * 180.0,
                torch.rand((M, self.K), dtype=self.dtype, device=dev) * 420.0,
            )
            self.vx[env_ids] = torch.cos(self.a[env_ids]) * spd
            self.vy[env_ids] = torch.sin(self.a[env_ids]) * spd
            self.prog[env_ids] = s_rand
            self.fuel[env_ids] = torch.where(
                is_cut_spawn,
                0.35 + torch.rand((M, self.K), dtype=self.dtype, device=dev) * 0.65,
                torch.rand((M, self.K), dtype=self.dtype, device=dev),
            )
        else:
            self._place_masked(env_ids, s_init, o_init)
            self.prog[env_ids] = s_init
            self.fuel[env_ids] = 0.35

        if random_tide:
            # Mix: 30% high (0.34), 35% mid (0.17, crucial for boost-skim learning!), 25% low (0.00), 10% continuous [0..0.34]
            u = torch.rand((M,), device=dev)
            t_val = torch.where(
                u < 0.30,
                torch.full((M,), 0.34, dtype=self.dtype, device=dev),
                torch.where(
                    u < 0.65,
                    torch.full((M,), 0.17, dtype=self.dtype, device=dev),
                    torch.where(
                        u < 0.90,
                        torch.zeros((M,), dtype=self.dtype, device=dev),
                        torch.rand((M,), dtype=self.dtype, device=dev) * 0.34,
                    ),
                ),
            )
            self.tide[env_ids] = t_val
            self.target_tide_override[env_ids] = t_val
            # Match initial lap indicator to tide bucket so (lap, tide) matches real race distribution
            init_lap = torch.where(t_val > 0.25, 0, torch.where(t_val > 0.08, 1, 2)).long().unsqueeze(1).expand(M, self.K)
            self.lap[env_ids] = init_lap
            if random_spawn:
                self.prog[env_ids] = self.prog[env_ids] + init_lap.to(self.dtype) * c.LEN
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
            self.burst[env_ids] = (3.0 + torch.arange(self.K, dtype=self.dtype, device=dev) * 0.5).unsqueeze(0)
        else:
            self.burst[env_ids] = 3.0 + torch.rand((M, self.K), dtype=self.dtype, device=dev) * 4.0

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

    def _update_rank_all(self):
        if self.K == 1:
            self.rank.fill_(1)
            return
        # Match JS sort: (a.fin && b.fin) ? a.fin - b.fin : a.fin ? -1 : b.fin ? 1 : b.prog - a.prog
        # Convert to scalar score to sort descending:
        # finished boats get huge score (1e9 - fin); float64, because 1e9 - fin has steps of 64 in float32
        score = torch.where(self.fin > 0.0, 1e9 - self.fin.to(torch.float64), self.prog.to(torch.float64))
        order = torch.argsort(score, dim=1, descending=True)
        ranks = torch.arange(1, self.K + 1, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.B, self.K)
        self.rank.scatter_(1, order, ranks)

    @torch.no_grad()
    def robot_actions(self, dt: float = DT) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact batched port of Lagoon Racer.html robot(b, dt)."""
        c = self.c
        v = torch.hypot(self.vx, self.vy)
        i_f = self.prog / c.DS
        look = 64.0 + v * 0.4

        # Cut entry decision when cut < 0 and not finished
        can_decide = (self.cut < 0) & (self.fin == 0.0)
        tide_ok = (self.tide > 0.3).unsqueeze(1)  # [B, 1]
        cut_prob = c.cut_probs[self.pace].unsqueeze(1)  # [B, 1]
        for q in range(c.num_cuts):
            g = torch.remainder(float(c.cut_from[q].item()) - 3.0 - i_f, float(c.N))
            trig = can_decide & (g < 1.0) & (self.saw != q)
            self.saw = torch.where(trig, torch.full_like(self.saw, q), self.saw)
            take = trig & tide_ok & (torch.rand_like(v) < cut_prob)
            self.cut = torch.where(take, torch.full_like(self.cut, q), self.cut)
            self.cut_i = torch.where(take, torch.full_like(self.cut_i, 8), self.cut_i)
            can_decide = can_decide & (~take)

        in_cut = self.cut >= 0
        cut_idx_safe = torch.clamp(self.cut, 0, c.num_cuts - 1)
        max_len = c.cut_len[cut_idx_safe] - 1

        # Advance cut_i branchlessly (at most 2 advances per 1/120s tick)
        for _ in range(2):
            ci_safe = torch.clamp(self.cut_i, 0, c.cut_pts_x.shape[1] - 1)
            cx = c.cut_pts_x[cut_idx_safe, ci_safe]
            cy = c.cut_pts_y[cut_idx_safe, ci_safe]
            adv = in_cut & (self.cut_i < max_len) & (torch.hypot(cx - self.x, cy - self.y) < look)
            self.cut_i = torch.where(adv, self.cut_i + 1, self.cut_i)

        ci_safe = torch.clamp(self.cut_i, 0, c.cut_pts_x.shape[1] - 1)
        tx_cut = c.cut_pts_x[cut_idx_safe, ci_safe]
        ty_cut = c.cut_pts_y[cut_idx_safe, ci_safe]
        vt_cut = torch.full_like(v, 330.0)
        done_cut = in_cut & (self.cut_i >= max_len)
        self.cut = torch.where(done_cut, torch.full_like(self.cut, -1), self.cut)

        # Normal spline racing line + neighbor avoidance
        look_idx = torch.remainder(torch.floor(i_f + look / c.DS).long(), c.N)
        qx = c.Qx[look_idx]
        qy = c.Qy[look_idx]
        ptx = c.Ttx[look_idx]
        pty = c.Tty[look_idx]

        o = self.lane.clone()
        if self.K > 1:
            ca = torch.cos(self.a).unsqueeze(2)  # [B, K, 1]
            sa = torch.sin(self.a).unsqueeze(2)
            dx = self.x.unsqueeze(1) - self.x.unsqueeze(2)  # [B, K_self, K_other] -> Wait: other - self!
            # x.unsqueeze(1) is [B, 1, K] (other), x.unsqueeze(2) is [B, K, 1] (self)
            dy = self.y.unsqueeze(1) - self.y.unsqueeze(2)
            fwd = dx * ca + dy * sa
            side = -dx * sa + dy * ca
            eye = torch.eye(self.K, dtype=torch.bool, device=self.device).unsqueeze(0)
            avoid = (~eye) & (fwd > 0.0) & (fwd < 120.0) & (torch.abs(side) < 34.0)
            s_dir = torch.where(side == 0.0, torch.ones_like(side), torch.sign(side))
            o = o - (avoid.to(o.dtype) * s_dir * 34.0).sum(dim=2)

        tx_norm = qx - pty * o
        ty_norm = qy + ptx * o
        vt_idx = torch.remainder(torch.floor(i_f + v * 0.16 / c.DS).long(), c.N)
        vt_norm = c.VT[vt_idx] * 1.02 * self.skill

        tx = torch.where(in_cut, tx_cut, tx_norm)
        ty = torch.where(in_cut, ty_cut, ty_norm)
        vt = torch.where(in_cut, vt_cut, vt_norm)

        e = wrap_angle(torch.atan2(ty - self.y, tx - self.x) - self.a)
        st = torch.clamp(e * 2.7, -1.0, 1.0)
        self.burst = self.burst - dt
        bo = (self.fuel > 0.3) & (self.burst < 0.0) & (torch.abs(e) < 0.16) & (vt > 430.0)
        reset_b = bo & (self.burst < -1.1)
        self.burst = torch.where(reset_b, 5.0 + torch.rand_like(self.burst) * 5.0, self.burst)
        th = torch.where(v < vt, torch.ones_like(v), torch.where(v > vt * 1.1, torch.full_like(v, -0.25), torch.full_like(v, 0.35)))
        return st, th, bo

    @torch.no_grad()
    def step_physics_tick(
        self,
        st: torch.Tensor,
        th: torch.Tensor,
        bo: torch.Tensor,
        dt: float = DT,
    ) -> dict[str, torch.Tensor]:
        """
        Execute one 120 Hz physics tick across all B envs and K boats.
        Returns per-tick event accumulators [B, K].
        """
        c = self.c
        self.time = self.time + dt

        # Hull constants [B, K]
        kv = c.boat_v[self.boat_type]
        ka = c.boat_a[self.boat_type]
        kturn = c.boat_turn[self.boat_type]
        kgrip = c.boat_grip[self.boat_type]

        ca = torch.cos(self.a)
        sa = torch.sin(self.a)
        f = self.vx * ca + self.vy * sa
        l = -self.vx * sa + self.vy * ca

        tide_bk = self.tide.unsqueeze(1)
        dep = tide_bk - c.h_at(self.x, self.y)
        go = bo & (self.fuel > 0.0) & (th > 0.0)
        self.boosting = go
        self.dep = dep

        # Skill + rubber-banding multiplier
        m = torch.ones_like(f)
        if self.K > 1:
            me_prog = self.prog[:, self.player_slot : self.player_slot + 1]
            me_not_fin = (self.fin[:, self.player_slot : self.player_slot + 1] == 0.0)
            rb = 1.0 + torch.clamp((me_prog - self.prog) / 1800.0, -1.0, 1.0) * 0.045
            ai_m = torch.where(me_not_fin, self.skill * rb, self.skill)
            m = torch.where(self.is_ai & (self.fin == 0.0), ai_m, m)
        m = torch.where(self.fin > 0.0, torch.full_like(m, 0.62), m)

        vm = kv * m * torch.where(go, 1.36, 1.0)
        ac = ka * torch.where(go, 1.9, 1.0)

        f = f + torch.where(th > 0.0, ac * th, ac * 0.75 * th) * dt
        f = f - ac * f * torch.abs(f) / (vm * vm) * dt
        f = torch.where(th == 0.0, f - f * 0.45 * dt, f)

        # Thin water drag (planing over shallow cuts when boosting!)
        thin = torch.clamp(1.0 - dep / 0.17, 0.0, 1.0) * torch.where(go, 0.16, 1.0)
        f = f - f * thin * 3.2 * dt
        l = l - l * thin * 2.0 * dt

        # Lateral slip damping + 36% carved-turn slingshot back into forward speed
        hard = torch.abs(st) * torch.clamp(f / 300.0, 0.0, 1.0)
        g = kgrip * (1.0 - 0.24 * hard)
        dl = l * (1.0 - torch.exp(-g * dt))
        l = l - dl
        f_sign = torch.where(f < 0.0, -1.0, 1.0)  # matches JS sign(f || 1)
        f = f + torch.abs(dl) * 0.36 * f_sign

        # Steering bite & yaw update
        bite = (
            torch.clamp(torch.abs(f) / 150.0, 0.0, 1.0)
            * torch.where(f < -5.0, -1.0, 1.0)
            * (1.0 - 0.2 * torch.clamp(torch.abs(f) / kv, 0.0, 1.0))
            * (0.78 + 0.22 * torch.clamp(th, min=0.0))
        )
        self.w = self.w + (st * kturn * bite - self.w) * (1.0 - math.exp(-7.5 * dt))
        self.a = wrap_angle(self.a + self.w * dt)

        # Uses pre-turn ca, sa exactly as Lagoon Racer.html line 339
        self.vx = f * ca - l * sa
        self.vy = f * sa + l * ca
        self.x = self.x + self.vx * dt
        self.y = self.y + self.vy * dt
        self.slip = torch.abs(l)
        self.f_speed = f
        self.l_speed = l

        # Fuel drain / drift charge
        ai_charge_mul = torch.where(self.is_ai, 0.7, 1.0)
        charging = (~go) & (self.slip > 48.0) & (f > 120.0)
        fuel_after_go = torch.clamp(self.fuel - dt / 2.1, min=0.0)
        fuel_after_ch = torch.clamp(self.fuel + (self.slip - 30.0) / 430.0 * dt * ai_charge_mul, max=1.0)
        self.fuel = torch.where(go, fuel_after_go, torch.where(charging, fuel_after_ch, self.fuel))

        # Grounding check at bow (+18) and stern (-8) — branchless for zero GPU sync
        grounded = torch.zeros_like(go)
        ground_impact = torch.zeros_like(f)
        thresh = tide_bk - 0.012
        for o_hull in (18.0, -8.0):
            px = self.x + ca * o_hull
            py = self.y + sa * o_hull
            hit = c.h_at(px, py) > thresh
            grounded = grounded | hit
            gx = c.h_at(px + 9.0, py) - c.h_at(px - 9.0, py)
            gy = c.h_at(px, py + 9.0) - c.h_at(px, py - 9.0)
            q = torch.hypot(gx, gy)
            q = torch.where(q == 0.0, torch.ones_like(q), q)
            gx = gx / (-q)
            gy = gy / (-q)
            vn = self.vx * gx + self.vy * gy
            bounce = hit & (vn < 0.0)
            ground_impact = ground_impact + torch.where(bounce, -vn, 0.0)
            vx_new = torch.where(bounce, self.vx - 1.3 * vn * gx, self.vx) * (1.0 - 1.6 * dt)
            vy_new = torch.where(bounce, self.vy - 1.3 * vn * gy, self.vy) * (1.0 - 1.6 * dt)
            self.vx = torch.where(hit, vx_new, self.vx)
            self.vy = torch.where(hit, vy_new, self.vy)
            self.x = torch.where(hit, self.x + gx * 70.0 * dt, self.x)
            self.y = torch.where(hit, self.y + gy * 70.0 * dt, self.y)
            self.w = torch.where(hit, self.w + torch.sign(ca * gy - sa * gx) * 3.2 * dt, self.w)

        # Stuck & ghost
        v_now = torch.hypot(self.vx, self.vy)
        is_stuck_tick = (v_now < 34.0) & (self.is_ai | (dep < 0.03))
        self.stuck = torch.where(is_stuck_tick, self.stuck + dt, torch.zeros_like(self.stuck))
        self.ghost = torch.clamp(self.ghost - dt, min=0.0)

        # Progress tracking along spline
        n = c.near_at(self.x, self.y)
        valid_n = n >= 0
        n_safe = torch.clamp(n, 0, c.N - 1)
        s_now = n_safe.to(self.dtype) * c.DS + (self.x - c.Tx[n_safe]) * c.Ttx[n_safe] + (self.y - c.Ty[n_safe]) * c.Tty[n_safe]
        d_prog = torch.remainder(s_now - self.prog + c.LEN * 0.5, c.LEN) - c.LEN * 0.5
        ok_prog = valid_n & (torch.abs(d_prog) < c.LEN * 0.135)
        self.prog = torch.where(ok_prog, self.prog + d_prog, self.prog)
        self.lost = torch.where(ok_prog, torch.zeros_like(self.lost), self.lost + dt)

        # Rescue check (branchless)
        need_rescue = (self.stuck > 2.2) | (self.lost > 2.0)
        s_res = torch.clamp(self.prog, min=-400.0)
        fi = s_res / c.DS
        i0_raw = torch.floor(fi)
        t_r = fi - i0_raw
        i0 = torch.remainder(i0_raw.long(), c.N)
        i1 = torch.remainder(i0 + 1, c.N)
        rx = c.Tx[i0] + (c.Tx[i1] - c.Tx[i0]) * t_r
        ry = c.Ty[i0] + (c.Ty[i1] - c.Ty[i0]) * t_r
        ra = torch.atan2(c.Tty[i0], c.Ttx[i0])
        self.x = torch.where(need_rescue, rx, self.x)
        self.y = torch.where(need_rescue, ry, self.y)
        self.a = torch.where(need_rescue, ra, self.a)
        self.vx = torch.where(need_rescue, torch.zeros_like(self.vx), self.vx)
        self.vy = torch.where(need_rescue, torch.zeros_like(self.vy), self.vy)
        self.w = torch.where(need_rescue, torch.zeros_like(self.w), self.w)
        self.stuck = torch.where(need_rescue, torch.zeros_like(self.stuck), self.stuck)
        self.lost = torch.where(need_rescue, torch.zeros_like(self.lost), self.lost)
        self.ghost = torch.where(need_rescue, torch.full_like(self.ghost, 1.6), self.ghost)
        self.cut = torch.where(need_rescue, torch.full_like(self.cut, -1), self.cut)

        # Lap & finish completion (branchless)
        lap_done = (self.prog >= (self.lap + 1).to(self.dtype) * c.LEN) & (self.fin == 0.0)
        lt = self.time.unsqueeze(1) - self.lap_at
        self.best_lap = torch.where(lap_done, torch.minimum(self.best_lap, lt), self.best_lap)
        self.lap_at = torch.where(lap_done, self.time.unsqueeze(1), self.lap_at)
        self.lap = torch.where(lap_done, self.lap + 1, self.lap)
        if not self.no_finish:
            just_fin = lap_done & (self.lap >= c.LAPS)
            self.fin = torch.where(just_fin, self.time.unsqueeze(1), self.fin)

        # Vectorized pairwise boat-boat collisions across all 15 pairs simultaneously (1 matmul!)
        boat_col_impact = torch.zeros_like(f)
        if self.K > 1:
            pi, pj = c.pair_i, c.pair_j
            dx = self.x[:, pj] - self.x[:, pi]  # [B, 15]
            dy = self.y[:, pj] - self.y[:, pi]
            d = torch.hypot(dx, dy)
            coll = (d < 34.0) & (d > 0.0) & (self.ghost[:, pi] <= 0.0) & (self.ghost[:, pj] <= 0.0)
            d_safe = torch.where(coll, d, torch.ones_like(d))
            nx = dx / d_safe
            ny = dy / d_safe
            pen = torch.where(coll, (34.0 - d) * 0.5, torch.zeros_like(d))
            rv = (self.vx[:, pj] - self.vx[:, pi]) * nx + (self.vy[:, pj] - self.vy[:, pi]) * ny
            imp = coll & (rv < 0.0)
            q = torch.where(imp, -rv * 0.8, torch.zeros_like(rv))
            # Aggregate per-boat displacements & velocity impulses via [B, 15] @ [15, 6]
            inc_t = c.pair_inc.t()
            self.x = self.x + (nx * pen) @ inc_t
            self.y = self.y + (ny * pen) @ inc_t
            self.vx = self.vx + (nx * q) @ inc_t
            self.vy = self.vy + (ny * q) @ inc_t
            boat_col_impact = torch.where(imp, -rv, torch.zeros_like(rv)) @ c.pair_inc_abs.t()

        # Vectorized buoy collisions across all K boats x M buoys simultaneously!
        ux = (c.buoy_x.unsqueeze(0) + self.buoy_ox).unsqueeze(1)  # [B, 1, M]
        uy = (c.buoy_y.unsqueeze(0) + self.buoy_oy).unsqueeze(1)
        dx = ux - self.x.unsqueeze(2)  # [B, K, M]
        dy = uy - self.y.unsqueeze(2)
        near_box = (torch.abs(dx) < 26.0) & (torch.abs(dy) < 26.0)
        d = torch.hypot(dx, dy)
        d_safe = torch.where(d == 0.0, torch.ones_like(d), d)
        hit = near_box & (d < 24.0)  # [B, K, M]
        v_rel = torch.clamp((self.vx.unsqueeze(2) * dx + self.vy.unsqueeze(2) * dy) / d_safe, min=60.0)
        hit_f = hit.to(self.dtype)
        self.buoy_vx = self.buoy_vx + (hit_f * (dx / d_safe) * v_rel * 0.5).sum(dim=1)
        self.buoy_vy = self.buoy_vy + (hit_f * (dy / d_safe) * v_rel * 0.5).sum(dim=1)
        fresh = hit & (self.buoy_hit.unsqueeze(1) <= 0.0)
        buoy_hits = fresh.sum(dim=2).to(self.dtype)  # [B, K]
        slow_mul = 0.965 ** buoy_hits
        self.vx = self.vx * slow_mul
        self.vy = self.vy * slow_mul
        any_hit_m = hit.any(dim=1)  # [B, M]
        self.buoy_hit = torch.where(any_hit_m, torch.full_like(self.buoy_hit, 0.4), self.buoy_hit)

        self.buoy_hit = torch.clamp(self.buoy_hit - dt, min=0.0)
        self.buoy_vx = self.buoy_vx + (-self.buoy_ox * 22.0 - self.buoy_vx * 2.6) * dt
        self.buoy_vy = self.buoy_vy + (-self.buoy_oy * 22.0 - self.buoy_vy * 2.6) * dt
        self.buoy_ox = self.buoy_ox + self.buoy_vx * dt
        self.buoy_oy = self.buoy_oy + self.buoy_vy * dt

        # Rank & dynamic falling tide
        self._update_rank_all()
        ll = torch.clamp(self.lap.max(dim=1).values, 0, c.LAPS - 1)
        self.lead_lap = torch.maximum(self.lead_lap, ll)
        g_tide = torch.where(self.target_tide_override >= 0.0, self.target_tide_override, c.TIDES[self.lead_lap])
        self.tide = self.tide + torch.clamp(g_tide - self.tide, -0.026 * dt, 0.026 * dt)

        # Telemetry: branchless cut traversal detection (radius 100 around entry/exit midpoint)
        lap_clamped = torch.clamp(self.lap, 0, 2)
        dx_c = self.x.unsqueeze(-1) - c.cut_mid_x.view(1, 1, 3)  # [B, K, 3]
        dy_c = self.y.unsqueeze(-1) - c.cut_mid_y.view(1, 1, 3)
        near_cut = (dx_c * dx_c + dy_c * dy_c < 100.0 * 100.0) & (self.fin == 0.0).unsqueeze(-1)
        for lp in range(3):
            self.in_cut_flags[:, :, lp, :] |= near_cut & (lap_clamped == lp).unsqueeze(-1)

        self.total_rescues += need_rescue.long()
        self.total_buoy_hits += buoy_hits.long()
        self.total_ground_ticks += grounded.long()

        return {
            "grounded": grounded.to(self.dtype),
            "ground_impact": ground_impact,
            "rescued": need_rescue.to(self.dtype),
            "lap_done": lap_done.to(self.dtype),
            "buoy_hits": buoy_hits,
            "boat_col_impact": boat_col_impact,
        }

    @torch.no_grad()
    def step(
        self,
        rl_st: torch.Tensor,
        rl_th: torch.Tensor,
        rl_bo: torch.Tensor,
        control_all: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Advance `frame_skip` physics substeps (e.g. 6 ticks = 50 ms @ 20 Hz).
        If control_all=False: rl_* have shape [B] (controls player_slot); other boats run robot().
        If control_all=True: rl_* have shape [B, K] (all boats controlled by external policies).
        """
        B, K, dev, dt_f = self.B, self.K, self.device, self.dtype
        prev_prog = self.prog.clone()
        prev_fin = self.fin > 0.0
        prev_cuts = self.in_cut_flags.clone()

        sum_grounded = torch.zeros((B, K), dtype=dt_f, device=dev)
        sum_ground_impact = torch.zeros((B, K), dtype=dt_f, device=dev)
        sum_rescued = torch.zeros((B, K), dtype=dt_f, device=dev)
        sum_lap_done = torch.zeros((B, K), dtype=dt_f, device=dev)
        sum_buoy_hits = torch.zeros((B, K), dtype=dt_f, device=dev)
        sum_boat_col = torch.zeros((B, K), dtype=dt_f, device=dev)

        st_clamped = torch.clamp(rl_st.to(dt_f), -1.0, 1.0)
        th_clamped = torch.clamp(rl_th.to(dt_f), -1.0, 1.0)
        bo_bool = rl_bo.bool()

        for _ in range(self.frame_skip):
            if control_all:
                st = st_clamped
                th = th_clamped
                bo = bo_bool
                # Once a boat finishes a race, hand it to robot() like Lagoon Racer.html line 359
                fin_mask = self.fin > 0.0
                if fin_mask.any():
                    r_st, r_th, r_bo = self.robot_actions(DT)
                    st = torch.where(fin_mask, r_st, st)
                    th = torch.where(fin_mask, r_th, th)
                    bo = torch.where(fin_mask, r_bo, bo)
            elif self.K == 1:
                st = st_clamped.unsqueeze(1)
                th = th_clamped.unsqueeze(1)
                bo = bo_bool.unsqueeze(1)
            else:
                st, th, bo = self.robot_actions(DT)
                p = self.player_slot
                not_fin = self.fin[:, p] == 0.0
                st[:, p] = torch.where(not_fin, st_clamped, st[:, p])
                th[:, p] = torch.where(not_fin, th_clamped, th[:, p])
                bo[:, p] = torch.where(not_fin, bo_bool, bo[:, p])

            ev = self.step_physics_tick(st, th, bo, DT)
            sum_grounded += ev["grounded"]
            sum_ground_impact += ev["ground_impact"]
            sum_rescued += ev["rescued"]
            sum_lap_done += ev["lap_done"]
            sum_buoy_hits += ev["buoy_hits"]
            sum_boat_col += ev["boat_col_impact"]

        # Store last commanded RL inputs for observation
        if control_all:
            self.prev_st = st_clamped
            self.prev_th = th_clamped
            self.prev_bo = bo_bool.to(self.dtype)
        else:
            p = self.player_slot
            self.prev_st[:, p] = st_clamped
            self.prev_th[:, p] = th_clamped
            self.prev_bo[:, p] = bo_bool.to(self.dtype)

        delta_prog = self.prog - prev_prog
        just_finished = (self.fin > 0.0) & (~prev_fin)
        new_cuts = self.in_cut_flags & (~prev_cuts)
        wet_mask = self.tide.view(B, 1, 1, 1) > (self.c.cut_maxH.view(1, 1, 1, 3) + 0.015)
        wet_cut_crossed = (new_cuts & wet_mask).any(dim=2).to(dt_f).sum(dim=-1)

        return {
            "delta_prog": delta_prog,
            "grounded": sum_grounded / float(self.frame_skip),
            "ground_impact": sum_ground_impact,
            "rescued": sum_rescued,
            "lap_done": sum_lap_done,
            "just_finished": just_finished,
            "buoy_hits": sum_buoy_hits,
            "boat_col_impact": sum_boat_col,
            "wet_cut_crossed": wet_cut_crossed,
        }

    @torch.no_grad()
    def get_obs(self, slots: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute exact 128-dim egocentric policy obs and 32-dim privileged critic extras.
        Returns:
          obs: [B, S, 128] (or [B, 128] if slots is None and K==1 or single player_slot)
          priv: [B, S, 32]
        If slots is None, computes for ALL K boats -> [B, K, 128], [B, K, 32].
        """
        c = self.c
        B, K, dev = self.B, self.K, self.device
        if slots is None:
            idx_list = list(range(K))
        else:
            idx_list = slots
        S = len(idx_list)
        sl = torch.tensor(idx_list, dtype=torch.long, device=dev)

        x = self.x[:, sl]       # [B, S]
        y = self.y[:, sl]
        a = self.a[:, sl]
        vx = self.vx[:, sl]
        vy = self.vy[:, sl]
        w = self.w[:, sl]
        prog = self.prog[:, sl]
        lap = self.lap[:, sl]
        fuel = self.fuel[:, sl]
        boosting = self.boosting[:, sl].to(torch.float32)
        ghost = self.ghost[:, sl]
        stuck = self.stuck[:, sl]
        lost = self.lost[:, sl]
        rank = self.rank[:, sl]
        bt = self.boat_type[:, sl]
        prev_st = self.prev_st[:, sl]
        prev_th = self.prev_th[:, sl]
        prev_bo = self.prev_bo[:, sl]

        ca = torch.cos(a)
        sa = torch.sin(a)
        f = vx * ca + vy * sa
        l = -vx * sa + vy * ca
        slip_excess = torch.clamp(torch.abs(l) - 48.0, min=0.0) / 150.0

        tide_bs = self.tide.unsqueeze(1).expand(B, S)
        target_tide = torch.where(self.target_tide_override >= 0.0, self.target_tide_override, c.TIDES[self.lead_lap])
        target_tide_bs = target_tide.unsqueeze(1).expand(B, S)
        dep = tide_bs - c.h_at(x, y)
        thin_base = torch.clamp(1.0 - dep / 0.17, 0.0, 1.0)

        # 1. Ego kinematics & state (14)
        obs_ego = torch.stack([
            f / 550.0,
            l / 250.0,
            w / 3.0,
            slip_excess,
            fuel,
            boosting,
            ghost / 1.6,
            stuck / 2.2,
            lost / 2.0,
            torch.clamp(dep, -0.3, 1.0),
            thin_base,
            prev_st,
            prev_th,
            prev_bo,
        ], dim=-1)  # [B, S, 14]

        # 2. Hull parameters (4)
        obs_hull = torch.stack([
            (c.boat_v[bt] - 404.0) / 20.0,
            (c.boat_a[bt] - 305.0) / 40.0,
            (c.boat_turn[bt] - 2.5) / 0.3,
            (c.boat_grip[bt] - 3.5) / 0.6,
        ], dim=-1)  # [B, S, 4]

        # 3. Tide & race context (8)
        phase = TAU * (prog / c.LEN)
        max_prog = self.prog.max(dim=1).values  # [B]
        lead_dist = torch.clamp(((self.lead_lap + 1).to(torch.float32) * c.LEN - max_prog) / c.LEN, 0.0, 1.0)
        lead_dist_bs = lead_dist.unsqueeze(1).expand(B, S)
        obs_ctx = torch.stack([
            tide_bs / 0.34,
            target_tide_bs / 0.34,
            (target_tide_bs - tide_bs) / 0.17,
            lap.to(torch.float32) / 3.0,
            torch.sin(phase),
            torch.cos(phase),
            lead_dist_bs,
            (rank.to(torch.float32) - 1.0) / 5.0,
        ], dim=-1)  # [B, S, 8]

        # 4. Spline local + 12 lookahead points (39)
        s_idx = torch.remainder(torch.floor(prog / c.DS).long(), c.N)  # [B, S]
        # Local offset & heading alignment
        dx_loc = x - c.Tx[s_idx]
        dy_loc = y - c.Ty[s_idx]
        lat_off = (-dx_loc * c.Tty[s_idx] + dy_loc * c.Ttx[s_idx]) / c.Tw[s_idx]
        tan_a = torch.atan2(c.Tty[s_idx], c.Ttx[s_idx])
        d_theta = wrap_angle(tan_a - a)
        obs_local = torch.stack([
            torch.clamp(lat_off, -3.0, 3.0),
            torch.sin(d_theta),
            torch.cos(d_theta),
        ], dim=-1)  # [B, S, 3]

        la_idx = torch.remainder(s_idx.unsqueeze(-1) + c.lookahead_offsets.view(1, 1, -1), c.N)  # [B, S, 12]
        la_dx = c.Tx[la_idx] - x.unsqueeze(-1)
        la_dy = c.Ty[la_idx] - y.unsqueeze(-1)
        la_xb = (la_dx * ca.unsqueeze(-1) + la_dy * sa.unsqueeze(-1)) / 1500.0
        la_yb = (-la_dx * sa.unsqueeze(-1) + la_dy * ca.unsqueeze(-1)) / 1500.0
        la_w = c.Tw[la_idx] / 150.0
        obs_la = torch.stack([la_xb, la_yb, la_w], dim=-1).reshape(B, S, 36)  # [B, S, 36]

        # 5. Polar seabed depth radar (35)
        # World probe coordinates: px = x + ca*rdx - sa*rdy, py = y + sa*rdx + ca*rdy
        rdx = c.radar_dx.view(1, 1, 35)
        rdy = c.radar_dy.view(1, 1, 35)
        px = x.unsqueeze(-1) + ca.unsqueeze(-1) * rdx - sa.unsqueeze(-1) * rdy
        py = y.unsqueeze(-1) + sa.unsqueeze(-1) * rdx + ca.unsqueeze(-1) * rdy
        probe_dep = tide_bs.unsqueeze(-1) - c.h_at(px, py)
        obs_radar = torch.clamp(probe_dep, -0.3, 0.6) / 0.3  # [B, S, 35]

        # 6. Next upcoming sandbar cut summary (6)
        # Forward spline distance from (s_idx - 12) to cut_from
        dist_to_cuts = torch.remainder(
            c.cut_from.view(1, 1, 3) - s_idx.unsqueeze(-1) + 12,
            c.N,
        )  # [B, S, 3]
        best_cut = dist_to_cuts.argmin(dim=-1)  # [B, S]
        best_cut_dist = dist_to_cuts.gather(-1, best_cut.unsqueeze(-1)).squeeze(-1).to(torch.float32) * c.DS
        ex = c.cut_entry_x[best_cut] - x
        ey = c.cut_entry_y[best_cut] - y
        zx = c.cut_exit_x[best_cut] - x
        zy = c.cut_exit_y[best_cut] - y
        obs_cut = torch.stack([
            (ex * ca + ey * sa) / 1500.0,
            (-ex * sa + ey * ca) / 1500.0,
            (zx * ca + zy * sa) / 1500.0,
            (-zx * sa + zy * ca) / 1500.0,
            torch.clamp(tide_bs - c.cut_maxH[best_cut], -0.3, 0.3) / 0.17,
            torch.clamp(best_cut_dist / 3000.0, 0.0, 1.0),
        ], dim=-1)  # [B, S, 6]

        # 7. 3 nearest rivals within 700 units (18)
        if K == 1:
            obs_rivals = torch.zeros((B, S, 18), dtype=torch.float32, device=dev)
        else:
            # All K boats vs S queried boats: [B, S, K]
            rx = self.x.unsqueeze(1) - x.unsqueeze(2)
            ry = self.y.unsqueeze(1) - y.unsqueeze(2)
            dist = torch.hypot(rx, ry)
            # Mask self
            self_mask = sl.view(1, S, 1) == torch.arange(K, device=dev).view(1, 1, K)
            dist = torch.where(self_mask, torch.full_like(dist, 1e9), dist)
            top_d, top_idx = torch.topk(dist, k=3, dim=-1, largest=False)  # [B, S, 3]
            valid_r = (top_d < 700.0).to(torch.float32)

            # Gather rival attributes [B, S, 3]
            ox = self.x.unsqueeze(1).expand(B, S, K).gather(2, top_idx)
            oy = self.y.unsqueeze(1).expand(B, S, K).gather(2, top_idx)
            ovx = self.vx.unsqueeze(1).expand(B, S, K).gather(2, top_idx)
            ovy = self.vy.unsqueeze(1).expand(B, S, K).gather(2, top_idx)
            ogh = self.ghost.unsqueeze(1).expand(B, S, K).gather(2, top_idx)
            opr = self.prog.unsqueeze(1).expand(B, S, K).gather(2, top_idx)

            drx = ox - x.unsqueeze(-1)
            dry = oy - y.unsqueeze(-1)
            dvx = ovx - vx.unsqueeze(-1)
            dvy = ovy - vy.unsqueeze(-1)
            ca3, sa3 = ca.unsqueeze(-1), sa.unsqueeze(-1)

            r_feat = torch.stack([
                (drx * ca3 + dry * sa3) / 700.0,
                (-drx * sa3 + dry * ca3) / 700.0,
                (dvx * ca3 + dvy * sa3) / 500.0,
                (-dvx * sa3 + dvy * ca3) / 500.0,
                ogh / 1.6,
                torch.clamp((opr - prog.unsqueeze(-1)) / 1000.0, -1.0, 1.0),
            ], dim=-1) * valid_r.unsqueeze(-1)
            obs_rivals = r_feat.reshape(B, S, 18)

        # 8. 2 nearest buoys within 220 units (4)
        ux = c.buoy_x.view(1, 1, -1) + self.buoy_ox.unsqueeze(1)  # [B, 1, M]
        uy = c.buoy_y.view(1, 1, -1) + self.buoy_oy.unsqueeze(1)
        bdx = ux - x.unsqueeze(-1)  # [B, S, M]
        bdy = uy - y.unsqueeze(-1)
        bdist2 = bdx * bdx + bdy * bdy
        b_d2, b_idx = torch.topk(bdist2, k=2, dim=-1, largest=False)  # [B, S, 2]
        b_valid = (b_d2 < (220.0 * 220.0)).to(torch.float32)
        nbdx = bdx.gather(2, b_idx)
        nbdy = bdy.gather(2, b_idx)
        ca2, sa2 = ca.unsqueeze(-1), sa.unsqueeze(-1)
        obs_buoys = (torch.stack([
            (nbdx * ca2 + nbdy * sa2) / 220.0,
            (-nbdx * sa2 + nbdy * ca2) / 220.0,
        ], dim=-1) * b_valid.unsqueeze(-1)).reshape(B, S, 4)

        obs = torch.cat([obs_ego, obs_hull, obs_ctx, obs_local, obs_la, obs_radar, obs_cut, obs_rivals, obs_buoys], dim=-1)

        # Privileged critic extras (32 dims)
        priv = torch.zeros((B, S, PRIV_DIM), dtype=torch.float32, device=dev)
        if K == 6:
            all_spd = torch.hypot(self.vx, self.vy) / 550.0
            all_bo = self.boosting.to(torch.float32)
            all_lap = self.lap.to(torch.float32) / 3.0
            for si, slot_id in enumerate(idx_list):
                others = [j for j in range(6) if j != slot_id]
                o_t = torch.tensor(others, dtype=torch.long, device=dev)
                p_rel = torch.clamp((self.prog[:, o_t] - self.prog[:, slot_id : slot_id + 1]) / 2000.0, -1.0, 1.0)
                p_feat = torch.stack([
                    p_rel,
                    self.fuel[:, o_t],
                    all_spd[:, o_t],
                    all_bo[:, o_t],
                    all_lap[:, o_t],
                    torch.ones_like(p_rel),
                ], dim=-1).reshape(B, 30)
                priv[:, si, :30] = p_feat
        priv[:, :, 30] = (self.time / 120.0).unsqueeze(1).expand(B, S)
        priv[:, :, 31] = 1.0 if K == 6 else 0.0

        return obs, priv
