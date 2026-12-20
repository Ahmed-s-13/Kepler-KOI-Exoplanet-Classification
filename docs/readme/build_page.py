"""Draw the animations of the three models and the cutoff, then build the one-page site.

The result, docs/index.html, holds every diagram inside it, so the single file can be shared on its own.
Run build_graphics.py and build_conformal.py first if the results changed.

Usage: python docs/readme/build_page.py
"""
import csv
import json
import math
import random
import re

from build_conformal import BODY_DEFS, planet, save, star_pair, unknown
from build_graphics import AMBER, BLUE, CARD, EDGE, HERE, MUTED, NIGHT, RED, RESULTS, SLATE, WHITE, load_scores, sky, text

SMALL = 640, 440  # size of the model animations

# One confirmed planet from the test set is followed through all three models
OBJECT = {"name": "K00288.01", "period": 10.28, "radius": 3.04, "signal": 99.5}
# Questions of a depth 2 tree fitted on the training set
RADIUS_SPLIT, SIGNAL_SPLIT = 14.3, 14.5
# How the 100 trees of the best Random Forest vote on this object
VOTES = [("Planet", 64, BLUE), ("Candidate", 21, AMBER), ("False positive", 15, RED)]
# Planet scores of the 542 calibration planets, reduced to 40 evenly spaced ones
CALIBRATION = [.223, .382, .465, .538, .585, .624, .667, .705, .745, .771, .786, .805, .827, .843, .856, .869, .883, .893, .905, .917,
               .926, .935, .947, .951, .956, .963, .97, .976, .98, .983, .985, .987, .99, .992, .993, .994, .996, .998, 1, 1]
# 60 training objects as (log10 period, log10 radius)
KNN_POINTS = {
    "Candidate": [
        (1.84, .55), (1.39, .05), (.83, .09), (.89, -.17), (1.06, 1.36), (1.45, .09), (1.8, 1.07), (1.34, .35),
        (1.7, .47), (1.42, .13), (1.83, .2), (1.97, .28),
    ],
    "Planet": [
        (.39, -.17), (1.35, .43), (1.44, 1.14), (.67, .16), (.34, .1), (.38, -.01), (1.56, .34), (1.19, .41),
        (1.04, .26), (.29, .38), (1.55, -.01), (1.55, .51), (1.52, .47), (.19, 1.13), (.55, 1.17), (.17, 1.16),
        (.91, .11), (.81, .44),
    ],
    "False positive": [
        (.68, -.09), (1.61, .38), (1.17, 1.46), (1.5, -.13), (1.97, .26), (.4, .22), (.84, 1.08), (.47, .01),
        (1.42, .06), (.28, 1.41), (1.35, 1.09), (.71, .33), (.28, .71), (.02, .04), (.15, 1.28), (.95, .04),
        (.17, .08), (.35, 1.3), (.31, .46), (.43, .18), (.47, -.19), (.46, .47), (.15, 0), (1.78, .72),
        (.89, 1.33), (.14, .17), (.87, 1.57), (.47, .12), (1.12, .55), (.8, 1.26),
    ],
}


class Loop:
    """Collects the CSS of one looping animation. Times are percentages of the loop."""

    def __init__(self, name, seconds):
        self.name, self.seconds, self.rules = name, seconds, {}

    def add(self, key, keyframes, content, timing="ease-in-out"):
        key = f"{self.name}-{key}"
        self.rules[key] = f"@keyframes {key}{{{keyframes}}}.{key}{{animation:{key} {self.seconds}s {timing} infinite}}"
        return f'<g class="{key}">{content}</g>'

    def show(self, start, content):
        return self.add(f"show{start}", f"0%,{start}%{{opacity:0}}{start + 3}%,95%{{opacity:1}}99%,100%{{opacity:0}}", content, "linear")

    def css(self):
        return "<style>" + "".join(self.rules.values()) + "@media (prefers-reduced-motion:reduce){[class]{animation:none!important}}</style>"


def panel():
    return f'<rect x=".5" y=".5" width="{SMALL[0] - 1}" height="{SMALL[1] - 1}" rx="18" fill="{CARD}" stroke="{EDGE}"/>'


def mark(kind, x, y):
    """Each class has its own shape as well as its own colour."""
    if kind == "Planet":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{BLUE}"/>'
    if kind == "False positive":
        return f'<path d="M{x:.1f} {y - 8:.1f}l8 8l-8 8l-8-8z" fill="{RED}"/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="none" stroke="{AMBER}" stroke-width="3"/>'


def legend():
    return "".join(mark(kind, x, 34) + text(x + 16, 41, kind, 19, MUTED) for kind, x in [("Planet", 40), ("Candidate", 150), ("False positive", 290)])


def knn():
    def place(period, radius):
        return 62 + period * 265, 346 - (radius + .2) * 150

    loop = Loop("knn", 11)
    x, y = place(math.log10(OBJECT["period"]), math.log10(OBJECT["radius"]))
    points = [(kind, *place(*point)) for kind, group in KNN_POINTS.items() for point in group]
    nearest = sorted(points, key=lambda p: math.dist(p[1:], (x, y)))[:5]
    reach = math.dist(nearest[-1][1:], (x, y)) + 10
    planets = sum(kind == "Planet" for kind, *_ in nearest)

    ring = f'<circle r="{reach:.1f}" fill="{WHITE}" fill-opacity=".1" stroke="{WHITE}" stroke-width="2.5"/>'
    lines = [f'<path d="M{x:.1f} {y:.1f}L{px:.1f} {py:.1f}" stroke="{WHITE}" stroke-width="2.5"/>' for _, px, py in nearest]
    body = [
        panel(), legend(), f'<path d="M40 64V378H604" fill="none" stroke="{EDGE}" stroke-width="2"/>',
        text(604, 368, "longer orbit", 17, SLATE, anchor="end"), text(52, 80, "bigger", 17, SLATE),
        f'<g transform="translate({x:.1f} {y:.1f})">'
        + loop.add("grow", "0%,22%{transform:scale(0)}40%,95%{transform:scale(1)}99%,100%{transform:scale(0)}", ring) + "</g>",
        *[loop.show(44 + 4 * i, line) for i, line in enumerate(lines)],
        *[mark(*point) for point in points],
        loop.add("fly", "0%{transform:translate(120px,-150px);opacity:0}4%{opacity:1}16%,95%{transform:none;opacity:1}99%,100%{transform:none;opacity:0}",
                 unknown(round(x, 1), round(y, 1), 15)),
        loop.show(68, text(320, 416, f"{planets} of its 5 nearest neighbours are planets", 22, weight="bold", anchor="middle")),
    ]
    save("model_knn", SMALL[1], f"K-Nearest Neighbours, animated. A new object lands among 60 known ones, a circle grows until it holds "
         f"the 5 nearest, and {planets} of them are planets.", loop.css() + "".join(body), SMALL[0])


def tree():
    loop = Loop("tree", 11)

    def question(x, y, w, content):
        return (f'<rect x="{x - w / 2}" y="{y - 26}" width="{w}" height="52" rx="12" fill="{NIGHT}" stroke="{SLATE}" stroke-width="2"/>'
                + text(x, y + 7, content, 20, anchor="middle"))

    def edge(x1, y1, x2, y2, colour=EDGE, width=3):
        return f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>'

    first, second, leaf = (250, 98), (340, 218), (430, 330)
    body = [
        panel(), BODY_DEFS, edge(250, 124, 110, 196), edge(250, 124, 340, 192), edge(340, 244, 250, 296), edge(340, 244, 430, 296),
        loop.show(24, edge(250, 124, 340, 192, BLUE, 6)), loop.show(48, edge(340, 244, 430, 296, BLUE, 6)),
        text(158, 154, "yes", 18, MUTED, anchor="end"), text(312, 154, "no", 18, MUTED), text(272, 268, "no", 18, MUTED, anchor="end"), text(404, 268, "yes", 18, MUTED),
        question(*first, 330, f"Wider than {RADIUS_SPLIT} Earths?"), question(*second, 300, f"Signal above {SIGNAL_SPLIT}?"),
        star_pair(110, 226, 24), text(110, 276, "False positive", 19, MUTED, anchor="middle"),
        unknown(250, 324, 22), text(250, 386, "Candidate", 19, MUTED, anchor="middle"),
        planet(430, 324, 22), text(430, 386, "Planet", 19, MUTED, anchor="middle"),
        loop.show(17, text(430, 104, f'it is {OBJECT["radius"]}', 20, BLUE, "bold")),
        loop.show(41, text(505, 224, f'it is {OBJECT["signal"]}', 20, BLUE, "bold")),
        loop.show(64, f'<circle cx="430" cy="324" r="43" fill="none" stroke="{BLUE}" stroke-width="3"/>'),
        # the object falls from question to question, then fades as its planet lights up
        loop.add("fall", "0%{transform:translate(-90px,-330px);opacity:0}4%{opacity:1}10%,24%{transform:translate(-180px,-282px)}"
                 "34%,48%{transform:translate(-90px,-162px)}60%{transform:none;opacity:1}66%,100%{transform:none;opacity:0}",
                 f'<circle cx="430" cy="324" r="13" fill="{AMBER}" stroke="{NIGHT}" stroke-width="3"/>'
                 + text(430, 331, "?", 19, NIGHT, "bold", "middle")),
        loop.show(68, text(320, 420, "Two questions lead it to planet", 22, weight="bold", anchor="middle")),
    ]
    save("model_tree", SMALL[1], "Decision Tree, animated. An object answers two questions, about its radius and its signal strength, "
         "and ends at planet.", loop.css() + "".join(body), SMALL[0])


def forest():
    loop = Loop("forest", 11)
    colours = [colour for _, count, colour in VOTES for _ in range(count)]
    random.Random(8).shuffle(colours)
    body = [panel(), legend()]
    for i, colour in enumerate(colours):
        shape = f'<path d="M0-18L11 4H-11ZM-3 4h6v9h-6z" transform="translate({54 + (i // 5) * 28} {92 + (i % 5) * 42})"'
        body += [f'{shape} fill="{EDGE}"/>', loop.show(4 + (i // 5) * 2, f'{shape} fill="{colour}"/>')]
    x, bars = 40, ""
    for _, count, colour in VOTES:
        w = 560 * count / 100
        bars += f'<rect x="{x + 1:.1f}" y="306" width="{w - 2:.1f}" height="46" rx="7" fill="{colour}"/>' + text(round(x + w / 2), 337, count, 23, NIGHT, "bold", "middle")
        x += w
    body += [loop.show(52, bars), loop.show(64, text(320, 402, f"{VOTES[0][1]} of 100 trees say planet", 22, weight="bold", anchor="middle"))]
    save("model_forest", SMALL[1], "Random Forest, animated. 100 trees vote on one object: 64 say planet, 21 candidate and 15 false positive.",
         loop.css() + "".join(body), SMALL[0])


def cutoff(value):
    """How calibration finds the planet cutoff: slide a line up until 5% of the known planets are behind it."""
    loop = Loop("cutoff", 12)
    left, width, y = 60, 1080, 410
    stacks, body = {}, [sky(490, 15), BODY_DEFS]
    missed = sum(score < value for score in CALIBRATION)
    kept = len(CALIBRATION) - missed
    edge = left + width * value
    body += [
        loop.show(60, f'<rect x="{edge:.0f}" y="120" width="{left + width - edge + 20:.0f}" height="290" rx="8" fill="{BLUE}" opacity=".12"/>'),
        f'<path d="M{left} {y}H{left + width + 14}" stroke="{SLATE}" stroke-width="3" stroke-linecap="round"/>',
        text(left, y + 36, "0%", 20, MUTED), text(left + width + 14, y + 36, "planet score 100%", 20, MUTED, anchor="end"),
        text(left, 56, "Known planets, placed by the score the model gave them", 26, weight="bold"),
    ]
    for j, score in enumerate(CALIBRATION):
        column = round(score * 44)
        level = stacks[column] = stacks.get(column, -1) + 1
        x, py = left + width * column / 44, y - 16 - level * 20
        start = 3 + j // 2
        drop = loop.add(f"drop{start}", f"0%,{start}%{{transform:translateY(-70px);opacity:0}}{start + 5}%,95%{{transform:none;opacity:1}}99%,100%{{transform:none;opacity:0}}",
                        planet(x, py, 6.3))
        body.append(drop)
        if score < value:
            body.append(loop.show(56, f'<path d="M{x - 10:.1f} {py - 10}l20 20m0-20l-20 20" stroke="{WHITE}" stroke-width="3.5" stroke-linecap="round"/>'))
    line = f'<path d="M{edge:.0f} 106V{y + 10}" stroke="{AMBER}" stroke-width="5" stroke-linecap="round"/>'
    body += [
        loop.add("sweep", f"0%,30%{{transform:translateX({-width * value:.0f}px);opacity:0}}34%{{transform:translateX({-width * value:.0f}px);opacity:1}}"
                 "52%,95%{transform:none;opacity:1}99%,100%{transform:none;opacity:0}", line),
        loop.show(56, text(round(edge), y + 40, f"cutoff {value:.0%}", 24, AMBER, "bold", "middle")),
        loop.show(60, text(round(edge) - 24, 140, f"{missed} of {len(CALIBRATION)} missed", 22, MUTED, anchor="end")),
        loop.show(60, text(round(edge) + 24, 140, f"{kept} of {len(CALIBRATION)} kept, which is {kept / len(CALIBRATION):.0%}", 22, weight="bold")),
    ]
    save("conformal_cutoff", 490, f"Animated. Known planets drop onto a line at the score the model gave them. A cutoff slides up from 0 "
         f"and stops at {value:.0%}, where {kept} of {len(CALIBRATION)} planets are still above it.", loop.css() + "".join(body))


def inline(name):
    """An SVG file ready to sit in the page, with ids that cannot clash with the other diagrams."""
    svg = (HERE / f"{name}.svg").read_text().strip()
    svg = re.sub(r'id="(\w+)"', rf'id="{name}-\1"', svg)
    return re.sub(r"url\(#(\w+)\)", rf"url(#{name}-\1)", svg)


def page(candidates, scores):
    counts = {v: sum(c["verdict"] == v for c in candidates) for v in ("PLANET", "COULD BE EITHER", "FALSE POSITIVE", "NOT ENOUGH EVIDENCE")}
    html = (HERE / "page_template.html").read_text()
    html = re.sub(r"\{\{svg:(\w+)\}\}", lambda m: inline(m[1]), html)
    html = re.sub(r"\{\{f1:([^}]+)\}\}", lambda m: f'{scores[m[1], "All Features"]["F1"]:.2f}', html)
    html = html.replace("{{counts}}", json.dumps(list(counts.values())))
    (HERE.parent / "index.html").write_text(html)


if __name__ == "__main__":
    coverage = {row["True Class"]: row for row in csv.DictReader((RESULTS.parent / "conformal_coverage.csv").open())}
    candidates = list(csv.DictReader((RESULTS.parent / "candidate_predictions.csv").open()))
    knn(), tree(), forest(), cutoff(float(coverage["CONFIRMED"]["Cutoff"]))
    page(candidates, load_scores())
