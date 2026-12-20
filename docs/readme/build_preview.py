"""Draw docs/preview.png, the picture that apps show when someone shares a link to the website.

It is a still of the website's opening scene. Needs Google Chrome to turn the drawing into a PNG.

Usage: python docs/readme/build_preview.py
"""
import random
import subprocess
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path(__file__).resolve().parent.parent / "preview.png"
W, H = 1280, 640
STAR_X, STAR_Y, STAR_R = 960, 250, 170


def curve():
    """A light curve that dips while the planet is in front of the star."""
    rng, points = random.Random(3), []
    for x in range(0, W + 1, 6):
        distance = abs(x - STAR_X)
        depth = min(1, max(0, (STAR_R + 35 - distance) / 70))
        points.append(f"{x} {520 + 50 * depth + rng.uniform(-3, 3):.1f}")
    return "M" + "L".join(points)


def drawing():
    rng = random.Random(8)
    places = [(rng.uniform(0, W), rng.uniform(0, H)) for _ in range(130)]
    stars = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{rng.uniform(.6, 1.7):.1f}" fill="#fff" opacity="{rng.uniform(.25, .8):.2f}"/>'
                    for x, y in places if not (60 < x < 610 and 100 < y < 425))  # none behind the words
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Arial,Helvetica,sans-serif">
<defs>
<radialGradient id="star"><stop offset="0" stop-color="#FFF6E0"/><stop offset=".75" stop-color="#F3D9A8"/><stop offset="1" stop-color="#E09A4A"/></radialGradient>
<radialGradient id="glow"><stop offset=".45" stop-color="#F08A35" stop-opacity=".7"/><stop offset="1" stop-color="#F08A35" stop-opacity="0"/></radialGradient>
<radialGradient id="planet" cx=".5" cy=".12" r=".95"><stop offset="0" stop-color="#6E9BE8"/><stop offset=".4" stop-color="#1D3263"/><stop offset="1" stop-color="#070B1A"/></radialGradient>
</defs>
<rect width="{W}" height="{H}" fill="#070B1A"/>{stars}
<circle cx="{STAR_X}" cy="{STAR_Y}" r="{STAR_R * 1.78:.0f}" fill="url(#glow)"/>
<circle cx="{STAR_X}" cy="{STAR_Y}" r="{STAR_R}" fill="url(#star)"/>
<circle cx="{STAR_X}" cy="{STAR_Y + 50}" r="34" fill="url(#planet)"/>
<path d="{curve()}" fill="none" stroke="#7FB2FF" stroke-width="4" stroke-linejoin="round"/>
<circle cx="{STAR_X}" cy="570" r="11" fill="#FFB454"/>
<g fill="#fff" font-size="92" font-weight="bold" letter-spacing="-2"><text x="72" y="190">Planet or</text><text x="72" y="288">false alarm?</text></g>
<g fill="#7FB2FF" font-size="34"><text x="74" y="362">Sorting NASA's Kepler objects</text><text x="74" y="406">with machine learning</text></g>
</svg>"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "preview.html"
        page.write_text(f"<!DOCTYPE html><style>body{{margin:0}}svg{{display:block}}</style>{drawing()}")
        subprocess.run([CHROME, "--headless", "--hide-scrollbars", f"--user-data-dir={folder}/profile", f"--window-size={W},{H}",
                        "--force-device-scale-factor=1", f"--screenshot={OUT}", page.as_uri()], check=True, capture_output=True, timeout=50)
    print(f"Saved {OUT.name}, {OUT.stat().st_size // 1024} KB")
