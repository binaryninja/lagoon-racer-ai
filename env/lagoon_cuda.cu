#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define PI_F 3.14159265358979323846f
#define TAU_F 6.28318530717958647692f
#define DT_F (1.0f / 120.0f)
#define GW_C 700
#define GH_C 467
#define CS_C 6.0f
#define N_SPLINE 480
#define MAX_BOATS 6
#define MAX_BUOYS 160
#define OBS_DIM_C 128
#define PRIV_DIM_C 32

struct CoursePtrs {
    const float* HM;
    const int32_t* NEAR;
    const float* Tx;
    const float* Ty;
    const float* Tw;
    const float* Ttx;
    const float* Tty;
    const float* Qx;
    const float* Qy;
    const float* VT;
    const int32_t* cut_from;
    const int32_t* cut_to;
    const int32_t* cut_len;
    const float* cut_maxH;
    const float* cut_entry_x;
    const float* cut_entry_y;
    const float* cut_exit_x;
    const float* cut_exit_y;
    const float* cut_mid_x;
    const float* cut_mid_y;
    const float* cut_pts_x;
    const float* cut_pts_y;
    const float* buoy_x;
    const float* buoy_y;
    const float* boat_v;
    const float* boat_a;
    const float* boat_turn;
    const float* boat_grip;
    const float* radar_dx;
    const float* radar_dy;
    const int32_t* la_offsets;
    float LEN;
    float DS;
    int32_t num_buoys;
    int32_t max_cut_pts;
};

struct SimPtrs {
    // [B]
    float* time;
    float* tide;
    float* target_tide_override;
    int32_t* lead_lap;
    int32_t* pace;
    uint32_t* rng_state;

    // [B, K] float32
    float* x;
    float* y;
    float* a;
    float* vx;
    float* vy;
    float* w;
    float* prog;
    float* lap_at;
    float* best_lap;
    float* fin;
    float* fuel;
    float* slip;
    float* f_speed;
    float* l_speed;
    float* dep;
    float* stuck;
    float* lost;
    float* ghost;
    float* skill;
    float* lane;
    float* burst;
    float* prev_st;
    float* prev_th;
    float* prev_bo;

    // [B, K] int32
    int32_t* lap;
    int32_t* rank;
    int32_t* boat_type;
    int32_t* cut;
    int32_t* cut_i;
    int32_t* saw;
    int32_t* total_rescues;
    int32_t* total_buoy_hits;
    int32_t* total_ground_ticks;

    // [B, K] uint8
    uint8_t* boosting;
    uint8_t* is_ai;
    uint8_t* is_me;
    // [B, K, 3, 3] uint8
    uint8_t* in_cut_flags;

    // [B, M] float32
    float* buoy_ox;
    float* buoy_oy;
    float* buoy_vx;
    float* buoy_vy;
    float* buoy_hit;
};

struct StepOutPtrs {
    float* delta_prog;
    float* grounded;
    float* ground_impact;
    float* rescued;
    float* lap_done;
    float* buoy_hits;
    float* boat_col_impact;
    float* wet_cut_crossed;
    uint8_t* just_finished;
};

__device__ __forceinline__ float clampf(float v, float a, float b) {
    return v < a ? a : (v > b ? b : v);
}

__device__ __forceinline__ int clampi(int v, int a, int b) {
    return v < a ? a : (v > b ? b : v);
}

__device__ __forceinline__ int modi(int a, int n) {
    int r = a % n;
    return r < 0 ? r + n : r;
}

__device__ __forceinline__ float modf_pos(float a, float n) {
    float r = fmodf(a, n);
    return r < 0.0f ? r + n : r;
}

__device__ __forceinline__ float wrap_a(float a) {
    return modf_pos(a + PI_F, TAU_F) - PI_F;
}

__device__ __forceinline__ float rand_u01(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return (float)(st & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float h_at_dev(const float* __restrict__ HM, float x, float y) {
    float u = clampf(x / CS_C - 0.5f, 0.0f, (float)GW_C - 1.01f);
    float v = clampf(y / CS_C - 0.5f, 0.0f, (float)GH_C - 1.01f);
    int i = (int)u;
    int j = (int)v;
    float a = u - (float)i;
    float b = v - (float)j;
    int k = j * GW_C + i;
    float h00 = HM[k];
    float h10 = HM[k + 1];
    float h01 = HM[k + GW_C];
    float h11 = HM[k + GW_C + 1];
    float h0 = h00 + (h10 - h00) * a;
    float h1 = h01 + (h11 - h01) * a;
    return h0 + (h1 - h0) * b;
}

__device__ __forceinline__ int near_at_dev(const int32_t* __restrict__ NEAR, float x, float y) {
    int ix = clampi((int)floorf(x / CS_C), 0, GW_C - 1);
    int iy = clampi((int)floorf(y / CS_C), 0, GH_C - 1);
    return NEAR[iy * GW_C + ix];
}

__device__ __forceinline__ float tide_target_val(int lead_lap) {
    if (lead_lap <= 0) return 0.34f;
    if (lead_lap == 1) return 0.17f;
    return 0.0f;
}

__device__ __forceinline__ float cut_prob_val(int pace) {
    if (pace <= 0) return 0.2f;
    if (pace == 1) return 0.5f;
    return 0.8f;
}

__global__ void lagoon_step_kernel(
    CoursePtrs c,
    SimPtrs s,
    StepOutPtrs out,
    const float* __restrict__ rl_st,
    const float* __restrict__ rl_th,
    const uint8_t* __restrict__ rl_bo,
    int B,
    int K,
    int player_slot,
    int frame_skip,
    int control_all,
    int no_finish
) {
    // Load static buoy anchors into shared memory once per block
    __shared__ float s_bx[MAX_BUOYS];
    __shared__ float s_by[MAX_BUOYS];
    for (int idx = threadIdx.x; idx < c.num_buoys; idx += blockDim.x) {
        s_bx[idx] = c.buoy_x[idx];
        s_by[idx] = c.buoy_y[idx];
    }
    __syncthreads();

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    // Load race scalars into registers
    float r_time = s.time[e];
    float r_tide = s.tide[e];
    float r_tide_ovr = s.target_tide_override[e];
    int r_lead_lap = s.lead_lap[e];
    int r_pace = s.pace[e];
    uint32_t r_rng = s.rng_state[e];
    if (r_rng == 0u) r_rng = (uint32_t)(e * 747796405u + 2891336453u) | 1u;

    // Load all K boats into thread-local registers
    int base = e * K;
    float bx[MAX_BOATS], by[MAX_BOATS], ba[MAX_BOATS], bvx[MAX_BOATS], bvy[MAX_BOATS], bw[MAX_BOATS];
    float bprog[MAX_BOATS], blap_at[MAX_BOATS], bbest[MAX_BOATS], bfin[MAX_BOATS], bfuel[MAX_BOATS];
    float bslip[MAX_BOATS], bf[MAX_BOATS], bl[MAX_BOATS], bdep[MAX_BOATS];
    float bstuck[MAX_BOATS], blost[MAX_BOATS], bghost[MAX_BOATS], bskill[MAX_BOATS], blane[MAX_BOATS], bburst[MAX_BOATS];
    int blap[MAX_BOATS], brank[MAX_BOATS], btype[MAX_BOATS], bcut[MAX_BOATS], bcut_i[MAX_BOATS], bsaw[MAX_BOATS];
    int bt_resc[MAX_BOATS], bt_buoy[MAX_BOATS], bt_grd[MAX_BOATS];
    uint8_t bboost[MAX_BOATS], bai[MAX_BOATS], bme[MAX_BOATS];
    uint8_t bcuts[MAX_BOATS][9];
    uint8_t prev_cuts[MAX_BOATS][9];

    float prev_prog[MAX_BOATS];
    uint8_t prev_fin[MAX_BOATS];
    float sum_grd[MAX_BOATS], sum_gimp[MAX_BOATS], sum_resc[MAX_BOATS], sum_lap[MAX_BOATS], sum_buoy[MAX_BOATS], sum_bcol[MAX_BOATS];
    float cmd_st[MAX_BOATS], cmd_th[MAX_BOATS];
    uint8_t cmd_bo[MAX_BOATS];

    for (int k = 0; k < K; k++) {
        int id = base + k;
        bx[k] = s.x[id]; by[k] = s.y[id]; ba[k] = s.a[id];
        bvx[k] = s.vx[id]; bvy[k] = s.vy[id]; bw[k] = s.w[id];
        bprog[k] = s.prog[id]; blap_at[k] = s.lap_at[id]; bbest[k] = s.best_lap[id];
        bfin[k] = s.fin[id]; bfuel[k] = s.fuel[id];
        bslip[k] = s.slip[id]; bf[k] = s.f_speed[id]; bl[k] = s.l_speed[id]; bdep[k] = s.dep[id];
        bstuck[k] = s.stuck[id]; blost[k] = s.lost[id]; bghost[k] = s.ghost[id];
        bskill[k] = s.skill[id]; blane[k] = s.lane[id]; bburst[k] = s.burst[id];
        blap[k] = s.lap[id]; brank[k] = s.rank[id]; btype[k] = s.boat_type[id];
        bcut[k] = s.cut[id]; bcut_i[k] = s.cut_i[id]; bsaw[k] = s.saw[id];
        bt_resc[k] = s.total_rescues[id]; bt_buoy[k] = s.total_buoy_hits[id]; bt_grd[k] = s.total_ground_ticks[id];
        bboost[k] = s.boosting[id]; bai[k] = s.is_ai[id]; bme[k] = s.is_me[id];

        int cbase = id * 9;
        for (int m = 0; m < 9; m++) {
            uint8_t v = s.in_cut_flags[cbase + m];
            bcuts[k][m] = v;
            prev_cuts[k][m] = v;
        }
        prev_prog[k] = bprog[k];
        prev_fin[k] = (bfin[k] > 0.0f) ? 1 : 0;
        sum_grd[k] = 0.0f; sum_gimp[k] = 0.0f; sum_resc[k] = 0.0f;
        sum_lap[k] = 0.0f; sum_buoy[k] = 0.0f; sum_bcol[k] = 0.0f;

        if (control_all) {
            cmd_st[k] = clampf(rl_st[id], -1.0f, 1.0f);
            cmd_th[k] = clampf(rl_th[id], -1.0f, 1.0f);
            cmd_bo[k] = rl_bo[id] ? 1 : 0;
        } else if (k == player_slot) {
            cmd_st[k] = clampf(rl_st[e], -1.0f, 1.0f);
            cmd_th[k] = clampf(rl_th[e], -1.0f, 1.0f);
            cmd_bo[k] = rl_bo[e] ? 1 : 0;
        } else {
            cmd_st[k] = 0.0f; cmd_th[k] = 0.0f; cmd_bo[k] = 0;
        }
    }

    const float exp_w = 1.0f - expf(-7.5f * DT_F);
    const float cprob = cut_prob_val(r_pace);
    const int buoy_base = e * c.num_buoys;

    // Run `frame_skip` exact 120 Hz physics ticks in registers!
    for (int sub = 0; sub < frame_skip; sub++) {
        r_time += DT_F;

        // 1. Drive each boat sequentially (exact Lagoon Racer.html loop order!)
        for (int k = 0; k < K; k++) {
            float inp_st, inp_th;
            bool inp_bo;

            bool use_robot = (bfin[k] > 0.0f) || (!control_all && K > 1 && k != player_slot) || (control_all == 2 && bai[k]);
            if (use_robot) {
                float v = hypotf(bvx[k], bvy[k]);
                float i_f = bprog[k] / c.DS;
                float look = 64.0f + v * 0.4f;
                if (bcut[k] < 0 && bfin[k] == 0.0f) {
                    for (int q = 0; q < 3; q++) {
                        float g = modf_pos((float)c.cut_from[q] - 3.0f - i_f, (float)N_SPLINE);
                        if (g < 1.0f && bsaw[k] != q) {
                            bsaw[k] = q;
                            if (r_tide > 0.3f && rand_u01(r_rng) < cprob) {
                                bcut[k] = q;
                                bcut_i[k] = 8;
                            }
                        }
                    }
                }
                float tx, ty, vt;
                if (bcut[k] >= 0) {
                    int q = bcut[k];
                    int mlen = c.cut_len[q] - 1;
                    int pbase = q * c.max_cut_pts;
                    while (bcut_i[k] < mlen && hypotf(c.cut_pts_x[pbase + bcut_i[k]] - bx[k], c.cut_pts_y[pbase + bcut_i[k]] - by[k]) < look) {
                        bcut_i[k]++;
                    }
                    tx = c.cut_pts_x[pbase + bcut_i[k]];
                    ty = c.cut_pts_y[pbase + bcut_i[k]];
                    vt = 330.0f;
                    if (bcut_i[k] >= mlen) bcut[k] = -1;
                } else {
                    int li = modi((int)floorf(i_f + look / c.DS), N_SPLINE);
                    float o = blane[k];
                    float ca_r = cosf(ba[k]), sa_r = sinf(ba[k]);
                    for (int j = 0; j < K; j++) {
                        if (j == k) continue;
                        float dx = bx[j] - bx[k], dy = by[j] - by[k];
                        float f_r = dx * ca_r + dy * sa_r;
                        float s_r = -dx * sa_r + dy * ca_r;
                        if (f_r > 0.0f && f_r < 120.0f && fabsf(s_r) < 34.0f) {
                            o -= (s_r < 0.0f ? -1.0f : 1.0f) * 34.0f;
                        }
                    }
                    tx = c.Qx[li] - c.Tty[li] * o;
                    ty = c.Qy[li] + c.Ttx[li] * o;
                    int vi = modi((int)floorf(i_f + v * 0.16f / c.DS), N_SPLINE);
                    vt = c.VT[vi] * 1.02f * bskill[k];
                }
                float ang_e = wrap_a(atan2f(ty - by[k], tx - bx[k]) - ba[k]);
                inp_st = clampf(ang_e * 2.7f, -1.0f, 1.0f);
                bburst[k] -= DT_F;
                inp_bo = (bfuel[k] > 0.3f) && (bburst[k] < 0.0f) && (fabsf(ang_e) < 0.16f) && (vt > 430.0f);
                if (inp_bo && bburst[k] < -1.1f) {
                    bburst[k] = 5.0f + rand_u01(r_rng) * 5.0f;
                }
                inp_th = (v < vt) ? 1.0f : ((v > vt * 1.1f) ? -0.25f : 0.35f);
            } else {
                inp_st = cmd_st[k];
                inp_th = cmd_th[k];
                inp_bo = (cmd_bo[k] != 0);
            }

            // drive() physics
            int bt = btype[k];
            float kv = c.boat_v[bt], ka = c.boat_a[bt], kturn = c.boat_turn[bt], kgrip = c.boat_grip[bt];
            float ca = cosf(ba[k]), sa = sinf(ba[k]);
            float f = bvx[k] * ca + bvy[k] * sa;
            float l = -bvx[k] * sa + bvy[k] * ca;

            float dep = r_tide - h_at_dev(c.HM, bx[k], by[k]);
            bool go = inp_bo && (bfuel[k] > 0.0f) && (inp_th > 0.0f);
            bboost[k] = go ? 1 : 0;
            bdep[k] = dep;

            float m = 1.0f;
            if (bai[k] && bfin[k] == 0.0f) {
                m = bskill[k];
                if (K > 1 && bfin[player_slot] == 0.0f) {
                    m *= 1.0f + clampf((bprog[player_slot] - bprog[k]) / 1800.0f, -1.0f, 1.0f) * 0.045f;
                }
            }
            if (bfin[k] > 0.0f) m = 0.62f;

            float vm = kv * m * (go ? 1.36f : 1.0f);
            float ac = ka * (go ? 1.9f : 1.0f);
            f += (inp_th > 0.0f ? ac * inp_th : ac * 0.75f * inp_th) * DT_F;
            f -= ac * f * fabsf(f) / (vm * vm) * DT_F;
            if (inp_th == 0.0f) f -= f * 0.45f * DT_F;

            float thin = clampf(1.0f - dep / 0.17f, 0.0f, 1.0f) * (go ? 0.16f : 1.0f);
            f -= f * thin * 3.2f * DT_F;
            l -= l * thin * 2.0f * DT_F;

            float hard = fabsf(inp_st) * clampf(f / 300.0f, 0.0f, 1.0f);
            float g = kgrip * (1.0f - 0.24f * hard);
            float dl = l * (1.0f - expf(-g * DT_F));
            l -= dl;
            f += fabsf(dl) * 0.36f * (f < 0.0f ? -1.0f : 1.0f);

            float bite = clampf(fabsf(f) / 150.0f, 0.0f, 1.0f)
                       * (f < -5.0f ? -1.0f : 1.0f)
                       * (1.0f - 0.2f * clampf(fabsf(f) / kv, 0.0f, 1.0f))
                       * (0.78f + 0.22f * fmaxf(0.0f, inp_th));
            bw[k] += (inp_st * kturn * bite - bw[k]) * exp_w;
            ba[k] = wrap_a(ba[k] + bw[k] * DT_F);

            bvx[k] = f * ca - l * sa;
            bvy[k] = f * sa + l * ca;
            bx[k] += bvx[k] * DT_F;
            by[k] += bvy[k] * DT_F;
            bslip[k] = fabsf(l);
            bf[k] = f;
            bl[k] = l;

            if (go) {
                bfuel[k] = fmaxf(0.0f, bfuel[k] - DT_F / 2.1f);
            } else if (bslip[k] > 48.0f && f > 120.0f) {
                bfuel[k] = fminf(1.0f, bfuel[k] + (bslip[k] - 30.0f) / 430.0f * DT_F * (bai[k] ? 0.7f : 1.0f));
            }

            // Grounding check at bow (+18) and stern (-8)
            bool grd_tick = false;
            float thresh = r_tide - 0.012f;
            const float hull_offs[2] = {18.0f, -8.0f};
            for (int hi = 0; hi < 2; hi++) {
                float px = bx[k] + ca * hull_offs[hi];
                float py = by[k] + sa * hull_offs[hi];
                if (h_at_dev(c.HM, px, py) > thresh) {
                    grd_tick = true;
                    float gx = h_at_dev(c.HM, px + 9.0f, py) - h_at_dev(c.HM, px - 9.0f, py);
                    float gy = h_at_dev(c.HM, px, py + 9.0f) - h_at_dev(c.HM, px, py - 9.0f);
                    float q = hypotf(gx, gy);
                    if (q == 0.0f) q = 1.0f;
                    gx /= -q; gy /= -q;
                    float vn = bvx[k] * gx + bvy[k] * gy;
                    if (vn < 0.0f) {
                        bvx[k] -= 1.3f * vn * gx;
                        bvy[k] -= 1.3f * vn * gy;
                        sum_gimp[k] += -vn;
                    }
                    bvx[k] *= (1.0f - 1.6f * DT_F);
                    bvy[k] *= (1.0f - 1.6f * DT_F);
                    bx[k] += gx * 70.0f * DT_F;
                    by[k] += gy * 70.0f * DT_F;
                    float cross = ca * gy - sa * gx;
                    bw[k] += (cross > 0.0f ? 1.0f : (cross < 0.0f ? -1.0f : 0.0f)) * 3.2f * DT_F;
                }
            }
            if (grd_tick) {
                sum_grd[k] += 1.0f;
                bt_grd[k] += 1;
            }

            float v_now = hypotf(bvx[k], bvy[k]);
            bstuck[k] = (v_now < 34.0f && (bai[k] || dep < 0.03f)) ? (bstuck[k] + DT_F) : 0.0f;
            bghost[k] = fmaxf(0.0f, bghost[k] - DT_F);

            // Progress along spline
            int n = near_at_dev(c.NEAR, bx[k], by[k]);
            if (n >= 0) {
                float s_now = (float)n * c.DS + (bx[k] - c.Tx[n]) * c.Ttx[n] + (by[k] - c.Ty[n]) * c.Tty[n];
                float d = modf_pos(s_now - bprog[k] + c.LEN * 0.5f, c.LEN) - c.LEN * 0.5f;
                if (fabsf(d) < c.LEN * 0.135f) {
                    bprog[k] += d;
                    blost[k] = 0.0f;
                } else {
                    blost[k] += DT_F;
                }
            } else {
                blost[k] += DT_F;
            }

            // Rescue
            if (bstuck[k] > 2.2f || blost[k] > 2.0f) {
                float s_res = fmaxf(bprog[k], -400.0f);
                float fi = s_res / c.DS;
                float fl = floorf(fi);
                float tr = fi - fl;
                int i0 = modi((int)fl, N_SPLINE);
                int i1 = modi(i0 + 1, N_SPLINE);
                bx[k] = c.Tx[i0] + (c.Tx[i1] - c.Tx[i0]) * tr;
                by[k] = c.Ty[i0] + (c.Ty[i1] - c.Ty[i0]) * tr;
                ba[k] = atan2f(c.Tty[i0], c.Ttx[i0]);
                bvx[k] = 0.0f; bvy[k] = 0.0f; bw[k] = 0.0f;
                bstuck[k] = 0.0f; blost[k] = 0.0f; bghost[k] = 1.6f; bcut[k] = -1;
                sum_resc[k] += 1.0f;
                bt_resc[k] += 1;
            }

            // Lap & finish
            if (bprog[k] >= (float)(blap[k] + 1) * c.LEN && bfin[k] == 0.0f) {
                float lt = r_time - blap_at[k];
                if (lt < bbest[k]) bbest[k] = lt;
                blap_at[k] = r_time;
                blap[k] += 1;
                sum_lap[k] += 1.0f;
                if (!no_finish && blap[k] >= 3) {
                    bfin[k] = r_time;
                }
            }
        }

        // 2. Pairwise boat-boat collisions (exact JS sequential order)
        if (K > 1) {
            for (int i = 0; i < K; i++) {
                for (int j = i + 1; j < K; j++) {
                    if (bghost[i] > 0.0f || bghost[j] > 0.0f) continue;
                    float dx = bx[j] - bx[i], dy = by[j] - by[i];
                    float d = hypotf(dx, dy);
                    if (d < 34.0f && d > 0.0f) {
                        float nx = dx / d, ny = dy / d;
                        float pen = (34.0f - d) * 0.5f;
                        float rv = (bvx[j] - bvx[i]) * nx + (bvy[j] - bvy[i]) * ny;
                        bx[i] -= nx * pen; by[i] -= ny * pen;
                        bx[j] += nx * pen; by[j] += ny * pen;
                        if (rv < 0.0f) {
                            float q = -rv * 0.8f;
                            bvx[i] -= nx * q; bvy[i] -= ny * q;
                            bvx[j] += nx * q; bvy[j] += ny * q;
                            sum_bcol[i] += -rv;
                            sum_bcol[j] += -rv;
                        }
                    }
                }
            }
        }

        // 3. Buoy collisions + spring-damper recovery (zero-write fast path for undisturbed buoys)
        for (int u = 0; u < c.num_buoys; u++) {
            int uid = buoy_base + u;
            float ox = s.buoy_ox[uid];
            float oy = s.buoy_oy[uid];
            float ux = s_bx[u] + ox;
            float uy = s_by[u] + oy;
            float uvx = s.buoy_vx[uid];
            float uvy = s.buoy_vy[uid];
            float uhit = s.buoy_hit[uid];
            bool dirty = (ox != 0.0f || oy != 0.0f || uvx != 0.0f || uvy != 0.0f || uhit != 0.0f);

            for (int k = 0; k < K; k++) {
                float dx = ux - bx[k];
                float dy = uy - by[k];
                if (fabsf(dx) < 26.0f && fabsf(dy) < 26.0f) {
                    float d = hypotf(dx, dy);
                    if (d == 0.0f) d = 1.0f;
                    if (d < 24.0f) {
                        float v_rel = fmaxf(60.0f, (bvx[k] * dx + bvy[k] * dy) / d);
                        uvx += (dx / d) * v_rel * 0.5f;
                        uvy += (dy / d) * v_rel * 0.5f;
                        if (uhit <= 0.0f) {
                            bvx[k] *= 0.965f;
                            bvy[k] *= 0.965f;
                            sum_buoy[k] += 1.0f;
                            bt_buoy[k] += 1;
                        }
                        uhit = 0.4f;
                        dirty = true;
                    }
                }
            }
            if (dirty) {
                uhit = fmaxf(0.0f, uhit - DT_F);
                uvx += (-ox * 22.0f - uvx * 2.6f) * DT_F;
                uvy += (-oy * 22.0f - uvy * 2.6f) * DT_F;
                ox += uvx * DT_F;
                oy += uvy * DT_F;
                if (uhit == 0.0f && fabsf(ox) < 1e-6f && fabsf(oy) < 1e-6f && fabsf(uvx) < 1e-6f && fabsf(uvy) < 1e-6f) {
                    ox = oy = uvx = uvy = 0.0f;
                }
                s.buoy_ox[uid] = ox;
                s.buoy_oy[uid] = oy;
                s.buoy_vx[uid] = uvx;
                s.buoy_vy[uid] = uvy;
                s.buoy_hit[uid] = uhit;
            }
        }

        // 4. Rank & dynamic falling tide (exact float32-safe finish comparison — avoids 1e9f ULP=64 collision!)
        if (K == 1) {
            brank[0] = 1;
        } else {
            for (int k = 0; k < K; k++) {
                int r = 1;
                bool fk = (bfin[k] > 0.0f);
                for (int j = 0; j < K; j++) {
                    if (j == k) continue;
                    bool fj = (bfin[j] > 0.0f);
                    bool j_ahead;
                    if (fj && fk) {
                        j_ahead = (bfin[j] < bfin[k]) || (bfin[j] == bfin[k] && j < k);
                    } else if (fj != fk) {
                        j_ahead = fj;
                    } else {
                        j_ahead = (bprog[j] > bprog[k]) || (bprog[j] == bprog[k] && j < k);
                    }
                    if (j_ahead) r++;
                }
                brank[k] = r;
            }
        }
        int max_lap = 0;
        for (int k = 0; k < K; k++) if (blap[k] > max_lap) max_lap = blap[k];
        int ll = clampi(max_lap, 0, 2);
        if (ll > r_lead_lap) r_lead_lap = ll;
        float g_tide = (r_tide_ovr >= 0.0f) ? r_tide_ovr : tide_target_val(r_lead_lap);
        r_tide += clampf(g_tide - r_tide, -0.026f * DT_F, 0.026f * DT_F);

        // 5. Cut traversal telemetry
        for (int k = 0; k < K; k++) {
            if (bfin[k] > 0.0f) continue;
            int lp = clampi(blap[k], 0, 2);
            for (int q = 0; q < 3; q++) {
                float dx = bx[k] - c.cut_mid_x[q], dy = by[k] - c.cut_mid_y[q];
                if (dx * dx + dy * dy < 10000.0f) {
                    bcuts[k][lp * 3 + q] = 1;
                }
            }
        }
    }

    // Store updated state back to global memory
    s.time[e] = r_time;
    s.tide[e] = r_tide;
    s.lead_lap[e] = r_lead_lap;
    s.rng_state[e] = r_rng;

    for (int k = 0; k < K; k++) {
        int id = base + k;
        s.x[id] = bx[k]; s.y[id] = by[k]; s.a[id] = ba[k];
        s.vx[id] = bvx[k]; s.vy[id] = bvy[k]; s.w[id] = bw[k];
        s.prog[id] = bprog[k]; s.lap_at[id] = blap_at[k]; s.best_lap[id] = bbest[k];
        s.fin[id] = bfin[k]; s.fuel[id] = bfuel[k];
        s.slip[id] = bslip[k]; s.f_speed[id] = bf[k]; s.l_speed[id] = bl[k]; s.dep[id] = bdep[k];
        s.stuck[id] = bstuck[k]; s.lost[id] = blost[k]; s.ghost[id] = bghost[k];
        s.burst[id] = bburst[k];
        s.lap[id] = blap[k]; s.rank[id] = brank[k];
        s.cut[id] = bcut[k]; s.cut_i[id] = bcut_i[k]; s.saw[id] = bsaw[k];
        s.total_rescues[id] = bt_resc[k]; s.total_buoy_hits[id] = bt_buoy[k]; s.total_ground_ticks[id] = bt_grd[k];
        s.boosting[id] = bboost[k];

        if (control_all || k == player_slot) {
            s.prev_st[id] = cmd_st[k];
            s.prev_th[id] = cmd_th[k];
            s.prev_bo[id] = cmd_bo[k] ? 1.0f : 0.0f;
        }

        int cbase = id * 9;
        float wet_cross = 0.0f;
        for (int q = 0; q < 3; q++) {
            bool is_wet = r_tide > (c.cut_maxH[q] + 0.015f);
            bool newly = false;
            for (int lp = 0; lp < 3; lp++) {
                int m = lp * 3 + q;
                s.in_cut_flags[cbase + m] = bcuts[k][m];
                if (bcuts[k][m] && !prev_cuts[k][m]) newly = true;
            }
            if (newly && is_wet) wet_cross += 1.0f;
        }

        out.delta_prog[id] = bprog[k] - prev_prog[k];
        out.grounded[id] = sum_grd[k] / (float)frame_skip;
        out.ground_impact[id] = sum_gimp[k];
        out.rescued[id] = sum_resc[k];
        out.lap_done[id] = sum_lap[k];
        out.buoy_hits[id] = sum_buoy[k];
        out.boat_col_impact[id] = sum_bcol[k];
        out.wet_cut_crossed[id] = wet_cross;
        out.just_finished[id] = (bfin[k] > 0.0f && prev_fin[k] == 0) ? 1 : 0;
    }
}

__global__ void lagoon_obs_kernel(
    CoursePtrs c,
    SimPtrs s,
    float* __restrict__ out_obs,
    float* __restrict__ out_priv,
    const int32_t* __restrict__ slots,
    int B,
    int K,
    int S
) {
    __shared__ float s_bx[MAX_BUOYS];
    __shared__ float s_by[MAX_BUOYS];
    for (int idx = threadIdx.x; idx < c.num_buoys; idx += blockDim.x) {
        s_bx[idx] = c.buoy_x[idx];
        s_by[idx] = c.buoy_y[idx];
    }
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * S;
    if (tid >= total) return;

    int e = tid / S;
    int si = tid - e * S;
    int slot = slots[si];
    int base = e * K;
    int id = base + slot;

    float* o = out_obs + tid * OBS_DIM_C;
    float* p = out_priv + tid * PRIV_DIM_C;

    float x = s.x[id], y = s.y[id], a = s.a[id];
    float vx = s.vx[id], vy = s.vy[id], w = s.w[id];
    float prog = s.prog[id], fuel = s.fuel[id];
    float ghost = s.ghost[id], stuck = s.stuck[id], lost = s.lost[id];
    int lap = s.lap[id], rank = s.rank[id], bt = s.boat_type[id];

    float ca = cosf(a), sa = sinf(a);
    float f = vx * ca + vy * sa;
    float l = -vx * sa + vy * ca;
    float tide = s.tide[e];
    float ovr = s.target_tide_override[e];
    int lead_lap = s.lead_lap[e];
    float target_tide = (ovr >= 0.0f) ? ovr : tide_target_val(lead_lap);
    float dep = tide - h_at_dev(c.HM, x, y);
    float thin_base = clampf(1.0f - dep / 0.17f, 0.0f, 1.0f);

    // 1. Ego kinematics & state (14)
    o[0] = f / 550.0f;
    o[1] = l / 250.0f;
    o[2] = w / 3.0f;
    o[3] = fmaxf(0.0f, fabsf(l) - 48.0f) / 150.0f;
    o[4] = fuel;
    o[5] = s.boosting[id] ? 1.0f : 0.0f;
    o[6] = ghost / 1.6f;
    o[7] = stuck / 2.2f;
    o[8] = lost / 2.0f;
    o[9] = clampf(dep, -0.3f, 1.0f);
    o[10] = thin_base;
    o[11] = s.prev_st[id];
    o[12] = s.prev_th[id];
    o[13] = s.prev_bo[id];

    // 2. Hull parameters (4)
    o[14] = (c.boat_v[bt] - 404.0f) / 20.0f;
    o[15] = (c.boat_a[bt] - 305.0f) / 40.0f;
    o[16] = (c.boat_turn[bt] - 2.5f) / 0.3f;
    o[17] = (c.boat_grip[bt] - 3.5f) / 0.6f;

    // 3. Tide & race context (8)
    float max_prog = -1e9f;
    for (int k = 0; k < K; k++) {
        float pr = s.prog[base + k];
        if (pr > max_prog) max_prog = pr;
    }
    float phase = TAU_F * (prog / c.LEN);
    float lead_dist = clampf(((float)(lead_lap + 1) * c.LEN - max_prog) / c.LEN, 0.0f, 1.0f);
    o[18] = tide / 0.34f;
    o[19] = target_tide / 0.34f;
    o[20] = (target_tide - tide) / 0.17f;
    o[21] = (float)lap / 3.0f;
    o[22] = sinf(phase);
    o[23] = cosf(phase);
    o[24] = lead_dist;
    o[25] = (float)(rank - 1) / 5.0f;

    // 4. Spline local + 12 lookahead (39)
    int s_idx = modi((int)floorf(prog / c.DS), N_SPLINE);
    float dx0 = x - c.Tx[s_idx], dy0 = y - c.Ty[s_idx];
    float lat_off = (-dx0 * c.Tty[s_idx] + dy0 * c.Ttx[s_idx]) / c.Tw[s_idx];
    float d_theta = wrap_a(atan2f(c.Tty[s_idx], c.Ttx[s_idx]) - a);
    o[26] = clampf(lat_off, -3.0f, 3.0f);
    o[27] = sinf(d_theta);
    o[28] = cosf(d_theta);

    for (int k = 0; k < 12; k++) {
        int li = modi(s_idx + c.la_offsets[k], N_SPLINE);
        float dx = c.Tx[li] - x, dy = c.Ty[li] - y;
        o[29 + k * 3] = (dx * ca + dy * sa) / 1500.0f;
        o[30 + k * 3] = (-dx * sa + dy * ca) / 1500.0f;
        o[31 + k * 3] = c.Tw[li] / 150.0f;
    }

    // 5. Polar seabed depth radar (35)
    for (int r = 0; r < 35; r++) {
        float rdx = c.radar_dx[r], rdy = c.radar_dy[r];
        float px = x + ca * rdx - sa * rdy;
        float py = y + sa * rdx + ca * rdy;
        o[65 + r] = clampf(tide - h_at_dev(c.HM, px, py), -0.3f, 0.6f) / 0.3f;
    }

    // 6. Next upcoming cut summary (6)
    int best_c = 0;
    int best_d = 999999;
    for (int q = 0; q < 3; q++) {
        int d = modi(c.cut_from[q] - s_idx + 12, N_SPLINE);
        if (d < best_d) { best_d = d; best_c = q; }
    }
    float ex = c.cut_entry_x[best_c] - x, ey = c.cut_entry_y[best_c] - y;
    float zx = c.cut_exit_x[best_c] - x, zy = c.cut_exit_y[best_c] - y;
    o[100] = (ex * ca + ey * sa) / 1500.0f;
    o[101] = (-ex * sa + ey * ca) / 1500.0f;
    o[102] = (zx * ca + zy * sa) / 1500.0f;
    o[103] = (-zx * sa + zy * ca) / 1500.0f;
    o[104] = clampf(tide - c.cut_maxH[best_c], -0.3f, 0.3f) / 0.17f;
    o[105] = clampf(((float)best_d * c.DS) / 3000.0f, 0.0f, 1.0f);

    // 7. 3 nearest rivals within 700 units (18)
    for (int i = 106; i < 124; i++) o[i] = 0.0f;
    if (K > 1) {
        float rd[3] = {700.0f, 700.0f, 700.0f};
        int ri[3] = {-1, -1, -1};
        for (int k = 0; k < K; k++) {
            if (k == slot) continue;
            int oid = base + k;
            float d = hypotf(s.x[oid] - x, s.y[oid] - y);
            if (d < rd[0]) {
                rd[2] = rd[1]; ri[2] = ri[1];
                rd[1] = rd[0]; ri[1] = ri[0];
                rd[0] = d; ri[0] = oid;
            } else if (d < rd[1]) {
                rd[2] = rd[1]; ri[2] = ri[1];
                rd[1] = d; ri[1] = oid;
            } else if (d < rd[2]) {
                rd[2] = d; ri[2] = oid;
            }
        }
        for (int m = 0; m < 3; m++) {
            int oid = ri[m];
            if (oid < 0) break;
            float drx = s.x[oid] - x, dry = s.y[oid] - y;
            float dvx = s.vx[oid] - vx, dvy = s.vy[oid] - vy;
            int b_o = 106 + m * 6;
            o[b_o + 0] = (drx * ca + dry * sa) / 700.0f;
            o[b_o + 1] = (-drx * sa + dry * ca) / 700.0f;
            o[b_o + 2] = (dvx * ca + dvy * sa) / 500.0f;
            o[b_o + 3] = (-dvx * sa + dvy * ca) / 500.0f;
            o[b_o + 4] = s.ghost[oid] / 1.6f;
            o[b_o + 5] = clampf((s.prog[oid] - prog) / 1000.0f, -1.0f, 1.0f);
        }
    }

    // 8. 2 nearest buoys within 220 units (4)
    float b1d2 = 220.0f * 220.0f, b2d2 = 220.0f * 220.0f;
    float b1dx = 0.0f, b1dy = 0.0f, b2dx = 0.0f, b2dy = 0.0f;
    int buoy_base = e * c.num_buoys;
    for (int u = 0; u < c.num_buoys; u++) {
        float dx = s_bx[u] + s.buoy_ox[buoy_base + u] - x;
        float dy = s_by[u] + s.buoy_oy[buoy_base + u] - y;
        float d2 = dx * dx + dy * dy;
        if (d2 < b1d2) {
            b2d2 = b1d2; b2dx = b1dx; b2dy = b1dy;
            b1d2 = d2; b1dx = dx; b1dy = dy;
        } else if (d2 < b2d2) {
            b2d2 = d2; b2dx = dx; b2dy = dy;
        }
    }
    if (b1d2 < 220.0f * 220.0f) {
        o[124] = (b1dx * ca + b1dy * sa) / 220.0f;
        o[125] = (-b1dx * sa + b1dy * ca) / 220.0f;
    } else {
        o[124] = 0.0f; o[125] = 0.0f;
    }
    if (b2d2 < 220.0f * 220.0f) {
        o[126] = (b2dx * ca + b2dy * sa) / 220.0f;
        o[127] = (-b2dx * sa + b2dy * ca) / 220.0f;
    } else {
        o[126] = 0.0f; o[127] = 0.0f;
    }

    // Privileged critic extras (32 dims)
    for (int i = 0; i < 30; i++) p[i] = 0.0f;
    if (K == 6) {
        int out_i = 0;
        for (int k = 0; k < 6; k++) {
            if (k == slot) continue;
            int oid = base + k;
            p[out_i + 0] = clampf((s.prog[oid] - prog) / 2000.0f, -1.0f, 1.0f);
            p[out_i + 1] = s.fuel[oid];
            p[out_i + 2] = hypotf(s.vx[oid], s.vy[oid]) / 550.0f;
            p[out_i + 3] = s.boosting[oid] ? 1.0f : 0.0f;
            p[out_i + 4] = (float)s.lap[oid] / 3.0f;
            p[out_i + 5] = 1.0f;
            out_i += 6;
        }
    }
    p[30] = s.time[e] / 120.0f;
    p[31] = (K == 6) ? 1.0f : 0.0f;
}

extern "C" void launch_lagoon_step(
    CoursePtrs c,
    SimPtrs s,
    StepOutPtrs out,
    const float* rl_st,
    const float* rl_th,
    const uint8_t* rl_bo,
    int B,
    int K,
    int player_slot,
    int frame_skip,
    int control_all,
    int no_finish,
    cudaStream_t stream
) {
    int threads = 128;
    int blocks = (B + threads - 1) / threads;
    lagoon_step_kernel<<<blocks, threads, 0, stream>>>(
        c, s, out, rl_st, rl_th, rl_bo, B, K, player_slot, frame_skip, control_all, no_finish
    );
}

extern "C" void launch_lagoon_obs(
    CoursePtrs c,
    SimPtrs s,
    float* out_obs,
    float* out_priv,
    const int32_t* slots,
    int B,
    int K,
    int S,
    cudaStream_t stream
) {
    int total = B * S;
    int threads = 128;
    int blocks = (total + threads - 1) / threads;
    lagoon_obs_kernel<<<blocks, threads, 0, stream>>>(c, s, out_obs, out_priv, slots, B, K, S);
}
