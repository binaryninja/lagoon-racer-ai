"""
Captures authentic, crisp 1280x720 WebGL 2 screenshots of game/lagoon-racer-ai.html
using Playwright + deterministic window.lagoon stepping to freeze exact iconic frames:
  1. shot_radar_cut.png       : Lap 1 Cut 2 traversal with 35-probe seabed depth radar ON
  2. shot_lap2_boost_skim.png : Lap 2 mid-tide boost-skim across shallow Cut 1/Cut 2
  3. shot_finish_podium.png   : Finish screen showing 1st place (~1:12.5s) vs Fierce rivals
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from playwright.sync_api import sync_playwright

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HTML_URL = (ROOT / "game/lagoon-racer-ai.html").as_uri()


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path="/usr/bin/google-chrome",
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader-webgl",
                "--enable-webgl",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
            ],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=2)
        page.goto(HTML_URL, wait_until="domcontentloaded")
        page.wait_for_function("() => window.lagoon && window.lagoon.s")
        page.wait_for_timeout(400)

        # Configure Watch RL AI + Barracuda (boat=2) + Fierce (pace=2)
        page.evaluate("""() => {
            const L = window.lagoon;
            L.hold(true);
            L.set.rlMode = 'watch';
            L.set.boat = 2;
            L.set.pace = 2;
            L.begin();
            while (L.s.state === 'count') L.run(1);
        }""")
        # Turn on live depth radar via button click so HUD reflects "Radar on"
        page.click("#radarBtn")

        # Advance tick-by-tick until Barracuda is right inside Lap 1 Cut 1 (index 210..253, mid ~ (3265, 725))
        info1 = page.evaluate("""() => {
            const L = window.lagoon;
            const c = L.CUTS[1];
            const mx = 0.5 * (c.pts[c.a][0] + c.pts[c.z][0]);
            const my = 0.5 * (c.pts[c.a][1] + c.pts[c.z][1]);
            for (let t = 0; t < 120 * 25; t++) {
                L.run(1);
                const me = L.s.me;
                if (me.lap === 0 && Math.hypot(me.x - mx, me.y - my) < 55) break;
            }
            L.render();
            return { t: L.s.time, lap: L.s.me.lap, tide: L.s.tide, boosting: L.s.me.boosting, gl: L.s.gl };
        }""")
        page.wait_for_timeout(150)
        page.screenshot(path=str(OUT_DIR / "shot_radar_cut.png"))
        print("Captured shot_radar_cut.png:", info1)

        # Continue advancing into Lap 2 until Barracuda is actively boost-skimming across Lap 2 Cut 2 (shallowest cut!)
        info2 = page.evaluate("""() => {
            const L = window.lagoon;
            const c = L.CUTS[2];
            const mx = 0.5 * (c.pts[c.a][0] + c.pts[c.z][0]);
            const my = 0.5 * (c.pts[c.a][1] + c.pts[c.z][1]);
            let bestHit = false;
            for (let t = 0; t < 120 * 40; t++) {
                L.run(1);
                const me = L.s.me;
                if (me.lap === 1 && Math.hypot(me.x - mx, me.y - my) < 65 && me.boosting) {
                    bestHit = true;
                    break;
                }
            }
            if (!bestHit) {
                // fallback: stop near Cut 2 midpoint on Lap 2 even if boost toggled 1 tick ago
                L.begin(); while (L.s.state === 'count') L.run(1);
                for (let t = 0; t < 120 * 55; t++) {
                    L.run(1);
                    const me = L.s.me;
                    if (me.lap === 1 && Math.hypot(me.x - mx, me.y - my) < 50) break;
                }
            }
            L.render();
            return { t: L.s.time, lap: L.s.me.lap, tide: L.s.tide, boosting: L.s.me.boosting, dep: L.s.me.dep, hit: bestHit };
        }""")
        page.wait_for_timeout(150)
        page.screenshot(path=str(OUT_DIR / "shot_lap2_boost_skim.png"))
        print("Captured shot_lap2_boost_skim.png:", info2)

        # Turn off radar and run cleanly to the finish podium!
        page.click("#radarBtn")
        info3 = page.evaluate("""() => {
            const L = window.lagoon;
            for (let t = 0; t < 120 * 45; t++) {
                L.run(1);
                if (L.s.me.fin > 0) break;
            }
            L.render();
            return { fin: L.s.me.fin, rank: L.s.me.rank, laps: L.s.me.laps };
        }""")
        # Wait 1.5s for the finish sheet setTimeout(1300ms) to pop up cleanly
        page.wait_for_timeout(1600)
        page.evaluate("() => { window.lagoon.render(); }")
        page.wait_for_timeout(150)
        page.screenshot(path=str(OUT_DIR / "shot_finish_podium.png"))
        print("Captured shot_finish_podium.png:", info3)

        browser.close()


if __name__ == "__main__":
    main()
