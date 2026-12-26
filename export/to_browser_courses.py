"""
Put the five-course network into a playable game with a course picker: the original course and all ten new ones.

The chosen course is kept in location.hash, and picking another reloads the page. Run `node courses/build_courses.mjs`
first if you changed a course.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "export"))
from to_browser import extract_actor_payload, build_ai_html

ORIG_COURSE_DEF = {
    "id": "c0_classic",
    "name": "Classic Atoll",
    "tagline": "The original tropical atoll",
    "seed": 11,
    "direction": "CCW",
    "CP": [
        [1300,2400,140],[2000,2420,150],[2750,2380,150],[3400,2250,140],[3700,1850,130],[3450,1480,125],
        [2950,1560,125],[2520,1800,125],[2080,1700,130],[2080,1280,130],[2480,1080,120],[3000,1100,120],
        [3480,900,125],[3450,500,130],[2950,380,130],[2350,520,125],[1750,680,120],[1200,420,125],
        [650,500,130],[480,950,130],[820,1250,120],[1350,1200,115],[1520,1560,120],[1150,1850,120],
        [620,1900,125],[600,2280,130],
    ],
    "CUTS": [
        [[2560,1790],[2300,1650],[2270,1330],[2500,1080]],
        [[3130,1070],[3270,880],[3260,570],[3060,390]],
        [[1060,1870],[860,1990],[850,2220],[1080,2375]],
    ],
    "huts": [[8,5,1],[60,4,1],[250,4,-1],[362,4,1]],
}


def build_multicourse_html(
    checkpoint_path: Path,
    orig_html_path: Path,
    course_defs_path: Path,
    out_html_path: Path,
):
    payload = extract_actor_payload(checkpoint_path)
    # Build base RL AI HTML into a temporary string via build_ai_html
    tmp_path = out_html_path.with_suffix(".tmp.html")
    build_ai_html(orig_html_path, tmp_path, payload)
    html = tmp_path.read_text(encoding="utf-8")
    tmp_path.unlink(missing_ok=True)

    new_defs = json.loads(course_defs_path.read_text(encoding="utf-8"))
    all_courses = [ORIG_COURSE_DEF] + [
        {
            "id": d["id"],
            "name": d["name"],
            "tagline": d["tagline"],
            "seed": d["seed"],
            "direction": d["direction"],
            "CP": d["CP"],
            "CUTS": d["CUTS"],
            "huts": d["huts"],
        }
        for d in new_defs
    ]

    # 1. Title & Course Picker CSS
    html = html.replace(
        "<title>Lagoon Racer — RL AI Edition</title>",
        f"<title>Lagoon Racer — {len(all_courses)}-Course General RL AI Edition</title>",
        1,
    )
    css_anchor = "#rlmode button[aria-pressed=true]{background:#d93a25;color:#fff}"
    css_patch = (
        css_anchor
        + "\n#courses{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;background:var(--foam);border-radius:12px;padding:6px}"
        + "\n#courses button{background:#fff;border-radius:9px;font-weight:700;font-size:13px;padding:7px 8px;line-height:1.2;text-align:left;color:var(--ink);border:1px solid rgba(6,50,60,.12)}"
        + "\n#courses button span{display:block;font-size:11px;font-weight:500;opacity:.75}"
        + "\n#courses button[aria-pressed=true]{background:#087687;color:#fff;border-color:#087687}"
        + "\n#courses button[aria-pressed=true] span{opacity:.92}"
    )
    assert css_anchor in html
    html = html.replace(css_anchor, css_patch, 1)
    # A long picker can overflow the menu: "safe" keeps the title reachable by scrolling instead of clipping it
    menu_css = "flex-direction:column;justify-content:center;gap:clamp(12px,2.2vh,22px)}"
    assert html.count(menu_css) == 1
    html = html.replace(menu_css, menu_css.replace("center", "safe center"), 1)

    # 2. Course Picker HTML inside Menu (right above Mode)
    mode_html_anchor = '<div><h2>Mode</h2><div id="rlmode">'
    btns = "".join(
        f'<button data-c="{c["id"]}">{i}. {c["name"]}<span>{c["direction"]} · {"Orig" if i==0 else "New"}</span></button>'
        for i, c in enumerate(all_courses)
    )
    course_html = f'<div><h2>Course</h2><div id="courses">{btns}</div></div>\n  ' + mode_html_anchor
    assert mode_html_anchor in html
    html = html.replace(mode_html_anchor, course_html, 1)

    # 3. Inject COURSES table & active course selection right before `const rnd=seeded(11)`
    rnd_anchor = "const rnd=seeded(11), LAT=Float32Array.from({length:65536},rnd);"
    course_boot_js = (
        f"const ALL_COURSES={json.dumps(all_courses, separators=(',', ':'))};\n"
        "const _hashId=(location.hash||'').replace(/^#/,'');\n"
        "const ACTIVE_COURSE=ALL_COURSES.find(c=>c.id===_hashId)||ALL_COURSES[1];\n"
        "const rnd=seeded(ACTIVE_COURSE.seed), LAT=Float32Array.from({length:65536},rnd);"
    )
    assert rnd_anchor in html
    html = html.replace(rnd_anchor, course_boot_js, 1)

    # 4. Replace hardcoded CP, CUTS, and huts with ACTIVE_COURSE
    cp_prefix = "const CP=[[1300,2400,140],"
    cp_idx = html.index(cp_prefix)
    cp_end = html.index("];\n", cp_idx) + 2
    html = html[:cp_idx] + "const CP=ACTIVE_COURSE.CP;" + html[cp_end:]

    cuts_prefix = "const CUTS=[[[2560,1790],"
    cuts_idx = html.index(cuts_prefix)
    cuts_end = html.index(".map(", cuts_idx)
    html = html[:cuts_idx] + "const CUTS=ACTIVE_COURSE.CUTS" + html[cuts_end:]

    huts_old = "[[8,5,1],[60,4,1],[250,4,-1],[362,4,1]].forEach"
    assert huts_old in html
    html = html.replace(huts_old, "ACTIVE_COURSE.huts.forEach", 1)

    # 5. Show active course name in badge + wire Course Picker clicks
    badge_old = "`RL AI PILOT (${RL_PAYLOAD.hz} Hz${RL_PAYLOAD.specialist?' 3-Hull Specialist':''})`"
    badge_new = "`GENERAL RL AI (${RL_PAYLOAD.hz} Hz) · ${ACTIVE_COURSE.name}`"
    assert badge_old in html
    html = html.replace(badge_old, badge_new, 1)

    picks_end = "$('rlBadge').textContent="
    picks_idx = html.index(picks_end)
    picks_insert = (
        "document.querySelectorAll('#courses button').forEach(e=>e.setAttribute('aria-pressed',e.dataset.c===ACTIVE_COURSE.id));\n  "
    )
    html = html[:picks_idx] + picks_insert + html[picks_idx:]

    click_anchor = "$('radarBtn').onclick=e=>{rlRadarOn=!rlRadarOn;picks();e.currentTarget.blur()};"
    click_patch = (
        click_anchor
        + "\n$('courses').onclick=e=>{const btn=e.target.closest('button');if(btn&&btn.dataset.c&&btn.dataset.c!==ACTIVE_COURSE.id){location.hash=btn.dataset.c;location.reload()}};"
    )
    assert click_anchor in html
    html = html.replace(click_anchor, click_patch, 1)

    # 6. Export ACTIVE_COURSE on window.lagoon for Node verification
    html = html.replace(
        "window.lagoon={Q,at,CUTS,DS,buoys,",
        "window.lagoon={ACTIVE_COURSE,ALL_COURSES,Q,at,CUTS,DS,buoys,",
        1,
    )

    out_html_path.write_text(html, encoding="utf-8")
    print(f"Exported playable {len(all_courses)}-course HTML: {out_html_path} ({out_html_path.stat().st_size/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints_multi/general_5course_best.pt"))
    ap.add_argument("--out-html", type=str, default=str(ROOT / "game/lagoon-racer-11-courses.html"))
    args = ap.parse_args()
    build_multicourse_html(
        Path(args.checkpoint),
        ROOT / "game/lagoon-racer.html",
        ROOT / "courses/course_defs.json",
        Path(args.out_html),
    )


if __name__ == "__main__":
    main()
