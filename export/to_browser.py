"""
Exports a trained LagoonActorCritic PyTorch checkpoint into:
  1. export/policy_weights.json (for Node.js parity tests & inspection)
  2. game/lagoon-racer-ai.html (standalone playable HTML with Watch RL AI, Race vs RL AI,
     Human Classic modes, and live depth-radar overlay).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import torch

sys.path.insert(0, str(ROOT / "train"))
from networks import LagoonActorCritic


def tensor_to_b64_f32(t: torch.Tensor) -> str:
    arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _serialize_policy(policy: LagoonActorCritic) -> dict[str, str]:
    # Precompute inv_std matching RunningMeanStd.forward exactly: rsqrt(clamp(var, min=min_var) + eps)
    inv_std = torch.rsqrt(torch.clamp(policy.obs_rms.var, min=policy.obs_rms.min_var) + policy.obs_rms.eps)
    return {
        "obs_mean": tensor_to_b64_f32(policy.obs_rms.mean),
        "obs_inv_std": tensor_to_b64_f32(inv_std),
        "ln_w": tensor_to_b64_f32(policy.actor_ln.weight),
        "ln_b": tensor_to_b64_f32(policy.actor_ln.bias),
        "fc1_w": tensor_to_b64_f32(policy.actor_fc1.weight),  # [hidden, obs_dim]
        "fc1_b": tensor_to_b64_f32(policy.actor_fc1.bias),
        "fc2_w": tensor_to_b64_f32(policy.actor_fc2.weight),  # [hidden, hidden]
        "fc2_b": tensor_to_b64_f32(policy.actor_fc2.bias),
        "head_w": tensor_to_b64_f32(policy.actor_head.weight),  # [3, hidden]
        "head_b": tensor_to_b64_f32(policy.actor_head.bias),
    }


def extract_actor_payload(ckpt_path: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", 128))
    priv_dim = int(ckpt.get("priv_dim", 32))
    hidden = int(ckpt.get("hidden", 256))
    frame_skip = int(ckpt.get("frame_skip", 6))
    hz = int(round(120.0 / frame_skip))

    models_b64 = []
    is_specialist = "specialists" in ckpt
    if is_specialist:
        specs = ckpt["specialists"]
        for h in range(3):
            sd = specs[h] if h in specs else specs[str(h)]
            pol = LagoonActorCritic(obs_dim, priv_dim, hidden=hidden)
            pol.load_state_dict(sd)
            pol.eval()
            models_b64.append(_serialize_policy(pol))
        ref_pol = pol
    else:
        pol = LagoonActorCritic(obs_dim, priv_dim, hidden=hidden)
        pol.load_state_dict(ckpt["model_state_dict"])
        pol.eval()
        models_b64.append(_serialize_policy(pol))
        ref_pol = pol

    return {
        "obs_dim": obs_dim,
        "hidden": hidden,
        "frame_skip": frame_skip,
        "hz": hz,
        "specialist": is_specialist,
        "rms_clip": float(ref_pol.obs_rms.clip),
        "ln_eps": float(ref_pol.actor_ln.eps),
        "stage": str(ckpt.get("stage", 0)),
        "total_steps": int(ckpt.get("total_steps", 0)),
        "metrics": ckpt.get("metrics", {}),
        "models_b64": models_b64,
    }


RL_JS_BLOCK = r"""
/* ---------- Embedded RL Policy (PPO + 4-stage curriculum + league self-play) ---------- */
const RL_PAYLOAD = __RL_PAYLOAD_JSON__;
const RL_RIVAL_PAYLOAD = __RL_RIVAL_PAYLOAD_JSON__;
const RL_DEC_F32 = b64 => {
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
};
const RL_DECODE = p => p.models_b64.map(m => Object.fromEntries(Object.entries(m).map(([k, v]) => [k, RL_DEC_F32(v)])));
const RL_MODELS = RL_DECODE(RL_PAYLOAD);
// Race vs RL AI can use a second network for the rivals. It is unpacked the first time that mode starts.
let rlRivalCache = null;
const rlRivalModels = () => rlRivalCache || (rlRivalCache = RL_RIVAL_PAYLOAD ? RL_DECODE(RL_RIVAL_PAYLOAD) : RL_MODELS);
const RL_OBS_DIM = RL_PAYLOAD.obs_dim, RL_H = RL_PAYLOAD.hidden, RL_CLIP = RL_PAYLOAD.rms_clip, RL_LN_EPS = RL_PAYLOAD.ln_eps;
const RL_FRAME_SKIP = RL_PAYLOAD.frame_skip || 6;
const RL_LA = [2, 4, 7, 11, 16, 22, 30, 40, 52, 66, 82, 100];
const RL_RADAR_D = [35, 90, 180, 320, 520];
const RL_RADAR_A = [-75, -40, -18, 0, 18, 40, 75].map(d => d * PI / 180);
const RL_RDX = new Float32Array(35), RL_RDY = new Float32Array(35);
{ let r = 0; for (const d of RL_RADAR_D) for (const a of RL_RADAR_A) { RL_RDX[r] = d * cos(a); RL_RDY[r] = d * sin(a); r++; } }
const RL_CUT_INFO = CUTS.map(c => {
  let maxH = -9; for (const p of c.pts) maxH = max(maxH, hAt(p[0], p[1]));
  return { from: c.from, entry: c.pts[c.a], exit: c.pts[c.z], maxH };
});
const RL_OBS_BUF = new Float32Array(RL_OBS_DIM);
const RL_LN_BUF = new Float32Array(RL_OBS_DIM);
const RL_H1 = new Float32Array(RL_H), RL_H2 = new Float32Array(RL_H);

const rlBuildObs = b => {
  const o = RL_OBS_BUF; o.fill(0);
  const ca = cos(b.a), sa = sin(b.a);
  const f = b.vx * ca + b.vy * sa, l = -b.vx * sa + b.vy * ca;
  const dep = tide - hAt(b.x, b.y), thinBase = clamp(1 - dep / 0.17, 0, 1);
  // 1. Ego kinematics & state (14)
  o[0] = f / 550; o[1] = l / 250; o[2] = b.w / 3; o[3] = max(0, abs(l) - 48) / 150;
  o[4] = b.fuel; o[5] = b.boosting ? 1 : 0; o[6] = b.ghost / 1.6; o[7] = b.stuck / 2.2;
  o[8] = b.lost / 2.0; o[9] = clamp(dep, -0.3, 1.0); o[10] = thinBase;
  o[11] = b._prevSt || 0; o[12] = b._prevTh || 0; o[13] = b._prevBo ? 1 : 0;
  // 2. Hull parameters (4)
  const K = BOATS[b.type];
  o[14] = (K.v - 404) / 20; o[15] = (K.a - 305) / 40; o[16] = (K.turn - 2.5) / 0.3; o[17] = (K.grip - 3.5) / 0.6;
  // 3. Tide & race context (8)
  const targetTide = TIDES[leadLap], phase = TAU * (b.prog / LEN);
  let maxProg = -1e9; for (const q of boats) if (q.prog > maxProg) maxProg = q.prog;
  const leadDist = clamp(((leadLap + 1) * LEN - maxProg) / LEN, 0, 1);
  o[18] = tide / 0.34; o[19] = targetTide / 0.34; o[20] = (targetTide - tide) / 0.17;
  o[21] = b.lap / 3; o[22] = sin(phase); o[23] = cos(phase); o[24] = leadDist; o[25] = (b.rank - 1) / 5;
  // 4. Spline local + 12 lookahead (39)
  const sIdx = mod(floor(b.prog / DS), N), p0 = T[sIdx];
  const dx0 = b.x - p0.x, dy0 = b.y - p0.y;
  o[26] = clamp((-dx0 * p0.ty + dy0 * p0.tx) / p0.w, -3, 3);
  const dTh = wrapA(atan2(p0.ty, p0.tx) - b.a);
  o[27] = sin(dTh); o[28] = cos(dTh);
  for (let k = 0; k < 12; k++) {
    const pk = T[mod(sIdx + RL_LA[k], N)], dx = pk.x - b.x, dy = pk.y - b.y;
    o[29 + k * 3] = (dx * ca + dy * sa) / 1500;
    o[30 + k * 3] = (-dx * sa + dy * ca) / 1500;
    o[31 + k * 3] = pk.w / 150;
  }
  // 5. Seabed depth radar (35)
  for (let r = 0; r < 35; r++) {
    const px = b.x + ca * RL_RDX[r] - sa * RL_RDY[r], py = b.y + sa * RL_RDX[r] + ca * RL_RDY[r];
    o[65 + r] = clamp(tide - hAt(px, py), -0.3, 0.6) / 0.3;
  }
  // 6. Next upcoming cut summary (6)
  let bestC = 0, bestD = 1e9;
  for (let q = 0; q < RL_CUT_INFO.length; q++) {
    const d = mod(RL_CUT_INFO[q].from - sIdx + 12, N);
    if (d < bestD) { bestD = d; bestC = q; }
  }
  const ci = RL_CUT_INFO[bestC];
  const ex = ci.entry[0] - b.x, ey = ci.entry[1] - b.y, zx = ci.exit[0] - b.x, zy = ci.exit[1] - b.y;
  o[100] = (ex * ca + ey * sa) / 1500; o[101] = (-ex * sa + ey * ca) / 1500;
  o[102] = (zx * ca + zy * sa) / 1500; o[103] = (-zx * sa + zy * ca) / 1500;
  o[104] = clamp(tide - ci.maxH, -0.3, 0.3) / 0.17; o[105] = clamp((bestD * DS) / 3000, 0, 1);
  // 7. 3 nearest rivals within 700 units (18)
  const others = [];
  for (const q of boats) if (q !== b) others.push({ q, d: hypot(q.x - b.x, q.y - b.y) });
  others.sort((u, v) => u.d - v.d);
  for (let k = 0; k < 3 && k < others.length; k++) {
    if (others[k].d >= 700) break;
    const q = others[k].q, drx = q.x - b.x, dry = q.y - b.y, dvx = q.vx - b.vx, dvy = q.vy - b.vy;
    const base = 106 + k * 6;
    o[base] = (drx * ca + dry * sa) / 700; o[base + 1] = (-drx * sa + dry * ca) / 700;
    o[base + 2] = (dvx * ca + dvy * sa) / 500; o[base + 3] = (-dvx * sa + dvy * ca) / 500;
    o[base + 4] = q.ghost / 1.6; o[base + 5] = clamp((q.prog - b.prog) / 1000, -1, 1);
  }
  // 8. 2 nearest buoys within 220 units (4)
  let b1d = 220 * 220, b2d = 220 * 220, b1 = null, b2 = null;
  for (const u of buoys) {
    const dx = u.x + u.ox - b.x, dy = u.y + u.oy - b.y, d2 = dx * dx + dy * dy;
    if (d2 < b1d) { b2d = b1d; b2 = b1; b1d = d2; b1 = [dx, dy]; }
    else if (d2 < b2d) { b2d = d2; b2 = [dx, dy]; }
  }
  if (b1) { o[124] = (b1[0] * ca + b1[1] * sa) / 220; o[125] = (-b1[0] * sa + b1[1] * ca) / 220; }
  if (b2) { o[126] = (b2[0] * ca + b2[1] * sa) / 220; o[127] = (-b2[0] * sa + b2[1] * ca) / 220; }
  return o;
};

const rlForward = (obs, boatType = 1, models = RL_MODELS) => {
  const W = models.length === 3 ? models[boatType] : models[0];
  const mean = W.obs_mean, inv = W.obs_inv_std;
  let m = 0;
  for (let i = 0; i < RL_OBS_DIM; i++) {
    const v = clamp((obs[i] - mean[i]) * inv[i], -RL_CLIP, RL_CLIP);
    RL_LN_BUF[i] = v; m += v;
  }
  m /= RL_OBS_DIM;
  let vr = 0;
  for (let i = 0; i < RL_OBS_DIM; i++) { const d = RL_LN_BUF[i] - m; vr += d * d; }
  const lnScale = 1 / sqrt(vr / RL_OBS_DIM + RL_LN_EPS);
  const lnW = W.ln_w, lnB = W.ln_b;
  for (let i = 0; i < RL_OBS_DIM; i++) RL_LN_BUF[i] = (RL_LN_BUF[i] - m) * lnScale * lnW[i] + lnB[i];

  const w1 = W.fc1_w, b1 = W.fc1_b;
  for (let j = 0; j < RL_H; j++) {
    let s = b1[j], off = j * RL_OBS_DIM;
    for (let i = 0; i < RL_OBS_DIM; i++) s += w1[off + i] * RL_LN_BUF[i];
    RL_H1[j] = s / (1 + exp(-s));
  }
  const w2 = W.fc2_w, b2 = W.fc2_b;
  for (let j = 0; j < RL_H; j++) {
    let s = b2[j], off = j * RL_H;
    for (let i = 0; i < RL_H; i++) s += w2[off + i] * RL_H1[i];
    RL_H2[j] = s / (1 + exp(-s));
  }
  const wh = W.head_w, bh = W.head_b;
  const raw = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    let s = bh[k], off = k * RL_H;
    for (let i = 0; i < RL_H; i++) s += wh[off + i] * RL_H2[i];
    raw[k] = s;
  }
  const st = Math.tanh(5.0 * Math.tanh(raw[0] / 5.0));
  const th = Math.tanh(5.0 * Math.tanh(raw[1] / 5.0));
  const bo = raw[2] > 0.0;
  return { st, th, bo };
};

// Action-repeat matched to trained policy rate (e.g., 2 ticks = 60 Hz, 6 ticks = 20 Hz)
const rlDriver = b => {
  if (b._rlTick === undefined) { b._rlTick = 0; b._prevSt = 0; b._prevTh = 0; b._prevBo = 0; }
  if (b._rlTick % RL_FRAME_SKIP === 0 || !b._rlAct) {
    const obs = rlBuildObs(b);
    const act = rlForward(obs, b.type, b.rlRival ? rlRivalModels() : RL_MODELS);
    b._rlAct = act;
    b._prevSt = act.st; b._prevTh = act.th; b._prevBo = act.bo ? 1 : 0;
  }
  b._rlTick++;
  return b._rlAct;
};
let rlRadarOn = false;
"""


def rival_payload(payload: dict, rival: dict) -> dict:
    """Weights of the rivals' network. It runs through the same code, so everything but the weights has to match."""
    for k in ("obs_dim", "hidden", "frame_skip", "rms_clip", "ln_eps"):
        assert payload[k] == rival[k], f"The two networks differ in {k}: {payload[k]} and {rival[k]}"
    return {k: rival[k] for k in ("stage", "models_b64")}


def build_ai_html(orig_html_path: Path, out_html_path: Path, payload: dict, rival: dict | None = None):
    html = orig_html_path.read_text(encoding="utf-8")

    # 1. Update page title & menu UI to include RL mode selector
    html = html.replace("<title>Lagoon Racer</title>", "<title>Lagoon Racer — RL AI Edition</title>", 1)

    pace_css = "#pace button[aria-pressed=true]{background:#087687;color:#fff}"
    mode_css = (
        pace_css
        + "\n#rlmode{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));background:var(--foam);border-radius:12px;padding:4px}"
        + "\n#rlmode button{background:none;border-radius:9px;font-weight:600;font-size:15px}"
        + "\n#rlmode button[aria-pressed=true]{background:#d93a25;color:#fff}"
        + "\n#rlBadge{position:absolute;left:50%;top:14px;transform:translateX(-50%);background:rgba(6,50,60,.86);color:#fff;padding:5px 14px;border-radius:999px;font-size:15px;font-weight:700;letter-spacing:.02em;border:2px solid #ffd84a}"
    )
    assert pace_css in html, "Could not locate #pace CSS anchor"
    html = html.replace(pace_css, mode_css, 1)

    menu_anchor = '<div><h2>Rivals</h2><div id="pace"><button data-p="0">Easygoing</button><button data-p="1">Even</button><button data-p="2">Fierce</button></div></div>'
    menu_patch = (
        '<div><h2>Mode</h2><div id="rlmode">'
        '<button data-m="watch">Watch RL AI</button>'
        '<button data-m="versus">Race vs RL AI</button>'
        '<button data-m="human">Human</button>'
        "</div></div>\n  "
        + menu_anchor
    )
    assert menu_anchor in html, "Could not locate menu anchor"
    html = html.replace(menu_anchor, menu_patch, 1)

    tools_anchor = '<div class="tools"><button id="mute">Sound on</button><button id="pauseBtn">Pause</button></div>'
    tools_patch = '<div class="tools"><button id="radarBtn">Radar off</button><button id="mute">Sound on</button><button id="pauseBtn">Pause</button></div>'
    assert tools_anchor in html, "Could not locate tools anchor"
    html = html.replace(tools_anchor, tools_patch, 1)

    hud_anchor = '<div id="toast" role="status"></div>'
    hud_patch = '<div id="rlBadge" hidden>RL AI PILOT</div>\n  ' + hud_anchor
    assert hud_anchor in html, "Could not locate hud anchor"
    html = html.replace(hud_anchor, hud_patch, 1)

    # 2. Extend default settings with rlMode:'watch'
    set_anchor = "const set=Object.assign({boat:1,pace:1,mute:false},store('lagoon-racer-set')||{})"
    set_patch = "const set=Object.assign({boat:1,pace:2,mute:false,rlMode:'watch'},store('lagoon-racer-set')||{})"
    assert set_anchor in html, "Could not locate set anchor"
    html = html.replace(set_anchor, set_patch, 1)

    # 3. Inject RL policy runtime right after `const robot=` block
    inject_anchor = "const bump=(b,v)=>{"
    rl_code = RL_JS_BLOCK.replace("__RL_PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")))
    rl_code = rl_code.replace("__RL_RIVAL_PAYLOAD_JSON__", json.dumps(rival, separators=(",", ":")))
    assert inject_anchor in html, "Could not locate bump anchor"
    html = html.replace(inject_anchor, rl_code + "\n" + inject_anchor, 1)

    # 4. Reset RL tick state cleanly in newRace & configure RL rivals in versus mode
    newrace_anchor = "rank()};"
    newrace_patch = (
        "boats.forEach(b=>{b._rlTick=0;b._prevSt=0;b._prevTh=0;b._prevBo=0;b._rlAct=null;"
        "if(!demo&&set.rlMode==='versus'&&!b.me){b.rlRival=true;b.ai=false;b.skill=1}else b.rlRival=false});"
        "if(!demo&&set.rlMode==='versus')rlRivalModels();"
        "if(!demo&&set.rlMode==='watch'&&me){me.name='RL AI';me.rlPilot=true}else if(me){me.rlPilot=false}"
        "rank()};"
    )
    assert newrace_anchor in html, "Could not locate newRace end anchor"
    html = html.replace(newrace_anchor, newrace_patch, 1)

    # 5. Route boat controls in step(): RL pilot for player in 'watch' mode, RL rivals in 'versus' mode
    step_drive_anchor = "for(const b of boats)drive(b,dt,b.ai||b.fin?robot(b,dt):human(b));"
    step_drive_patch = (
        "for(const b of boats){"
        "const inp=b.fin?robot(b,dt):(b.rlPilot||b.rlRival)?rlDriver(b):(b.ai?robot(b,dt):human(b));"
        "drive(b,dt,inp)}"
    )
    assert step_drive_anchor in html, "Could not locate step drive anchor"
    html = html.replace(step_drive_anchor, step_drive_patch, 1)

    # 5b. The game puts its own boats back in the channel after 2.2 s of barely moving. The network rivals are not marked
    # as b.ai, so give them the same rescue. It has its own timer because the networks read b.stuck as an input.
    rescue_anchor = "if(b.stuck>2.2||b.lost>2)rescue(b);"
    rescue_patch = (
        "b.rlSlow=b.rlRival&&!b.fin&&v<34?(b.rlSlow||0)+dt:0;"
        "if(b.stuck>2.2||b.lost>2||b.rlSlow>2.2){b.rlSlow=0;rescue(b)}"
    )
    assert rescue_anchor in html, "Could not locate rescue anchor"
    html = html.replace(rescue_anchor, rescue_patch, 1)

    # 6. Draw optional live depth-radar overlay in world coordinates right before touch-stick overlay
    draw_anchor = "if(stick.id!==null&&state==='race'){"
    radar_draw = (
        "if(rlRadarOn&&me&&state==='race'){"
        "const ca=cos(me.a),sa=sin(me.a);"
        "for(let r=0;r<35;r++){"
        "const px=me.x+ca*RL_RDX[r]-sa*RL_RDY[r],py=me.y+sa*RL_RDX[r]+ca*RL_RDY[r],d=tide-hAt(px,py);"
        "g.fillStyle=d<0.012?'rgba(242,69,47,.95)':d<0.17?'rgba(255,216,74,.95)':'rgba(120,255,210,.75)';"
        "g.beginPath();g.arc(px,py,5,0,TAU);g.fill()}"
        "}\n  " + draw_anchor
    )
    assert draw_anchor in html, "Could not locate draw anchor"
    html = html.replace(draw_anchor, radar_draw, 1)

    # 7. Wire menu mode buttons, radar button, badge, and window.lagoon exports
    picks_anchor = "$('mute').textContent=set.mute?'Sound off':'Sound on'};"
    picks_patch = (
        "$('mute').textContent=set.mute?'Sound off':'Sound on';"
        "document.querySelectorAll('#rlmode button').forEach(e=>e.setAttribute('aria-pressed',e.dataset.m===set.rlMode));"
        "$('radarBtn').textContent=rlRadarOn?'Radar on':'Radar off';"
        "$('rlBadge').hidden=!(state==='race'||state==='count')||set.rlMode==='human';"
        "$('rlBadge').textContent=set.rlMode==='watch'?`RL AI PILOT (${RL_PAYLOAD.hz} Hz${RL_PAYLOAD.specialist?' 3-Hull Specialist':''})`:`RACING VS ${RL_PAYLOAD.hz} Hz RL AI`};"
    )
    assert picks_anchor in html, "Could not locate picks anchor"
    html = html.replace(picks_anchor, picks_patch, 1)

    pace_click_anchor = "$('pace').onclick=e=>{if(e.target.dataset.p){set.pace=+e.target.dataset.p;picks()}};"
    mode_click_patch = (
        pace_click_anchor
        + "\n$('rlmode').onclick=e=>{if(e.target.dataset.m){set.rlMode=e.target.dataset.m;picks()}};"
        + "\n$('radarBtn').onclick=e=>{rlRadarOn=!rlRadarOn;picks();e.currentTarget.blur()};"
    )
    assert pace_click_anchor in html, "Could not locate pace onclick anchor"
    html = html.replace(pace_click_anchor, mode_click_patch, 1)

    begin_anchor = "show('hud');look(0,true);"
    begin_patch = "show('hud');picks();look(0,true);"
    assert begin_anchor in html, "Could not locate begin anchor"
    html = html.replace(begin_anchor, begin_patch, 1)

    key_anchor = "if(e.code==='KeyM'&&!e.repeat)mute()});"
    key_patch = "if(e.code==='KeyM'&&!e.repeat)mute();if(e.code==='KeyV'&&!e.repeat){rlRadarOn=!rlRadarOn;picks()}});"
    assert key_anchor in html, "Could not locate keydown anchor"
    html = html.replace(key_anchor, key_patch, 1)

    lagoon_anchor = "window.lagoon={Q,at,CUTS,DS,"
    lagoon_patch = "window.lagoon={Q,at,CUTS,DS,buoys,rlBuildObs,rlForward,rlDriver,rlRivalModels,RL_PAYLOAD,"
    assert lagoon_anchor in html, "Could not locate window.lagoon anchor"
    html = html.replace(lagoon_anchor, lagoon_patch, 1)

    out_html_path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints/best.pt"))
    parser.add_argument("--rival-checkpoint", type=str, default=None, help="network for the rivals in Race vs RL AI (default: the same one)")
    parser.add_argument("--src-html", type=str, default=str(ROOT / "game/lagoon-racer.html"))
    parser.add_argument("--out-html", type=str, default=str(ROOT / "game/lagoon-racer-ai.html"))
    parser.add_argument("--out-json", type=str, default=str(ROOT / "export/policy_weights.json"))
    args = parser.parse_args()

    payload = extract_actor_payload(Path(args.checkpoint))
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")

    rival = rival_payload(payload, extract_actor_payload(Path(args.rival_checkpoint))) if args.rival_checkpoint else None
    build_ai_html(Path(args.src_html), Path(args.out_html), payload, rival)
    size_kb = Path(args.out_html).stat().st_size / 1024.0
    print(f"Exported RL checkpoint {args.checkpoint}:")
    print(f"  Rivals' network: {args.rival_checkpoint or 'the same'}")
    print(f"  Weights JSON : {out_json} ({out_json.stat().st_size/1024:.1f} KB)")
    print(f"  Playable HTML: {args.out_html} ({size_kb:.1f} KB)")
    print(f"  Checkpoint metadata: stage={payload['stage']}, steps={payload['total_steps']:,}, metrics={payload['metrics']}")


if __name__ == "__main__":
    main()
