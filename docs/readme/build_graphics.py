"""Draw the README graphics as SVG, in the colours of the project slides.

Model scores are read from results/model_comparison.csv, so run this again after train.py.

Usage: python docs/readme/build_graphics.py
"""
import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "results" / "model_comparison.csv"

RED, BLUE, AMBER = "#FC3D21", "#7FB2FF", "#FFB454"
WHITE, MUTED, SLATE = "#FFFFFF", "#AEB8D4", "#7482AE"
CARD, EDGE, NIGHT = "#131C38", "#2A355C", "#070B1A"
FONT = "Arial, Helvetica, 'Liberation Sans', sans-serif"
W = 1200

# F1 per class of the best Random Forest, from the report train.py prints
CLASS_F1 = [("Confirmed", 0.827, BLUE), ("False positive", 0.811, RED), ("Candidate", 0.567, AMBER)]
CLASS_COUNTS = [("False positive", 4581, RED), ("Confirmed", 2746, BLUE), ("Candidate", 1873, AMBER)]


def text(x, y, content, size=24, fill=WHITE, weight="normal", anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{content}</text>')


def card(x, y, w, h):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{CARD}" stroke="{EDGE}"/>'


def bar(x, y, w, h, fill, r=5):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}"/>'


def sky(height, seed):
    """Rounded night-sky panel: two soft nebula glows and scattered stars."""
    rng = random.Random(seed)
    stars = "".join(
        f'<circle cx="{rng.uniform(10, W - 10):.0f}" cy="{rng.uniform(10, height - 10):.0f}" '
        f'r="{rng.choice([0.8, 0.8, 1.1, 1.6])}" fill="#fff" opacity="{rng.uniform(0.15, 0.6):.2f}"/>'
        for _ in range(int(height * 0.28))
    )
    return (
        '<defs><radialGradient id="blue"><stop offset="0" stop-color="#22397F" stop-opacity=".75"/>'
        '<stop offset="1" stop-color="#22397F" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="red"><stop offset="0" stop-color="#6B2A35" stop-opacity=".6"/>'
        '<stop offset="1" stop-color="#6B2A35" stop-opacity="0"/></radialGradient>'
        f'<clipPath id="panel"><rect width="{W}" height="{height}" rx="18"/></clipPath></defs>'
        f'<g clip-path="url(#panel)"><rect width="{W}" height="{height}" fill="{NIGHT}"/>'
        f'<ellipse cx="1050" cy="{height * .75:.0f}" rx="620" ry="{height * .9:.0f}" fill="url(#blue)"/>'
        f'<ellipse cx="420" cy="{height * .2:.0f}" rx="560" ry="{height * .8:.0f}" fill="url(#red)"/>{stars}</g>'
    )


def write(name, height, label, body, width=W):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="{label}" font-family="{FONT}">{body}</svg>\n')
    (HERE / name).write_text(svg)


def light_curve(x0, x1, base, depth, dips, seed, noise=2.2):
    """Noisy brightness line. Each dip is (centre, half width at the top, half width at the bottom)."""
    rng = random.Random(seed)
    points = []
    for x in range(x0, x1 + 1, 2):
        drop = 0
        for centre, outer, inner in dips:
            drop = max(drop, min(1, max(0, (outer - abs(x - centre)) / (outer - inner))))
        points.append(f"{x},{base + depth * drop + rng.gauss(0, noise):.1f}")
    return f'<polyline points="{" ".join(points)}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>'


STAR_DEFS = (
    '<defs><radialGradient id="star"><stop offset="0" stop-color="#FFF6E0"/><stop offset=".75" stop-color="#F3D9A8"/>'
    '<stop offset="1" stop-color="#E09A4A"/></radialGradient>'
    '<radialGradient id="glow"><stop offset=".5" stop-color="#F08A35" stop-opacity=".75"/>'
    '<stop offset="1" stop-color="#F08A35" stop-opacity="0"/></radialGradient></defs>'
)


def logo():
    body = (
        STAR_DEFS
        + f'<circle cx="60" cy="60" r="60" fill="{NIGHT}"/><circle cx="60" cy="48" r="42" fill="url(#glow)"/>'
        '<circle cx="60" cy="48" r="27" fill="url(#star)"/>'
        f'<circle cx="68" cy="55" r="7" fill="{NIGHT}"/>'
        f'<path d="M20 88H42L48 102H72L78 88H100" fill="none" stroke="{BLUE}" stroke-width="4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )
    write("logo.svg", 120, "Logo: a planet crossing its star above the dip it leaves in the light curve", body, 120)


def banner():
    # the planet and the dot on the light curve share the same x, so the dip lines up with the real transit
    cx, cy, star_r, planet_r, offset, reach = 925, 165, 95, 17, 30, 225
    base, depth = 335, 46
    outer = math.sqrt((star_r + planet_r) ** 2 - offset ** 2)
    inner = math.sqrt((star_r - planet_r) ** 2 - offset ** 2)
    pct = [100 * (reach + d) / (2 * reach) for d in (-outer, -inner, inner, outer)]
    style = f"""<style>
.planet,.dot{{animation:9s linear -3.4s infinite}}  /* starts mid-transit */
.planet{{animation-name:cross}} .dot{{animation-name:trace}}
@keyframes cross{{0%{{transform:translateX(-{reach}px);opacity:0}}12%{{opacity:1}}88%{{opacity:1}}100%{{transform:translateX({reach}px);opacity:0}}}}
@keyframes trace{{0%{{transform:translate(-{reach}px,-{depth}px)}}{pct[0]:.2f}%{{transform:translate(-{outer:.1f}px,-{depth}px)}}{pct[1]:.2f}%{{transform:translate(-{inner:.1f}px,0)}}{pct[2]:.2f}%{{transform:translate({inner:.1f}px,0)}}{pct[3]:.2f}%{{transform:translate({outer:.1f}px,-{depth}px)}}100%{{transform:translate({reach}px,-{depth}px)}}}}
@media (prefers-reduced-motion:reduce){{.planet,.dot{{animation:none}}}}
</style>"""
    body = (
        style + sky(420, 4) + STAR_DEFS
        + text(60, 95, "CMP 466  |  MACHINE LEARNING AND DATA MINING", 17, RED, "bold", extra='letter-spacing="3"')
        + text(60, 178, "Exoplanet Classification", 50, weight="bold")
        + text(60, 238, "on NASA’s Kepler Objects", 50, weight="bold")
        + text(60, 290, "Planet, candidate or false alarm?", 28, BLUE)
        + text(60, 360, "9,200 objects  ·  13 measurements  ·  3 classes", 22, MUTED)
        + f'<circle cx="{cx}" cy="{cy}" r="150" fill="url(#glow)"/><circle cx="{cx}" cy="{cy}" r="{star_r}" fill="url(#star)"/>'
        + f'<circle class="planet" cx="{cx}" cy="{cy + offset}" r="{planet_r}" fill="{NIGHT}" stroke="#3A2A20"/>'
        + light_curve(cx - reach, cx + reach, base, depth, [(cx, outer, inner)], 7)
        + f'<circle class="dot" cx="{cx}" cy="{base + depth}" r="7" fill="{AMBER}"/>'
    )
    write("banner.svg", 420, "Exoplanet Classification on NASA’s Kepler Objects. A planet crosses its star "
          "and the light curve below dips at the same moment.", body)


def transit():
    base, depth, dips = 120, 130, [(330, 125, 88), (830, 125, 88)]
    arrow = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{AMBER}"/></marker></defs>')

    def arrows(x1, y1, x2, y2):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{AMBER}" stroke-width="2.5" '
                'marker-start="url(#a)" marker-end="url(#a)"/>')

    body = (
        sky(350, 9) + arrow + light_curve(50, 1150, base, depth, dips, 3, 2.6)
        + arrows(330, 88, 830, 88) + text(580, 70, "Period", 24, AMBER, "bold", "middle")
        + arrows(290, base + 8, 290, base + depth - 6) + text(306, 195, "Depth", 24, AMBER, "bold")
        + arrows(205, 282, 455, 282) + text(330, 318, "Duration", 24, AMBER, "bold", "middle")
        + text(1150, 318, "Star brightness over time: each dip is one transit", 22, MUTED, anchor="end")
    )
    write("transit.svg", 350, "Light curve with two dips, marking the period between transits, "
          "the depth of the dip and its duration", body)


def classes():
    total = sum(n for _, n, _ in CLASS_COUNTS)
    x, parts = 50, [sky(190, 12)]
    for name, count, colour in CLASS_COUNTS:
        w = 1100 * count / total
        parts.append(bar(x, 45, w - 6, 50, colour, 8))
        parts.append(text(x + (w - 6) / 2, 79, f"{count / total:.0%}", 24, NIGHT, "bold", "middle"))
        parts.append(text(x + 2, 130, name, 24, weight="bold"))
        parts.append(text(x + 2, 160, f"{count:,} objects", 21, MUTED))
        x += w
    write("classes.svg", 190, "Class sizes: 4,581 false positives (50%), 2,746 confirmed (30%), "
          "1,873 candidates (20%)", "".join(parts))


def pipeline():
    line = f'fill="none" stroke="{WHITE}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"'
    icons = {
        "Prepare": f'<g {line}><ellipse cx="0" cy="-12" rx="15" ry="6"/><path d="M-15-12V12C-15 20 15 20 15 12V-12M-15 0C-15 8 15 8 15 0"/></g>',
        "Model": f'<circle r="11" fill="{WHITE}"/><ellipse rx="22" ry="7" transform="rotate(-25)" {line}/>',
        "Tune": f'<g {line}><path d="M-17-11H17M-17 1H17M-17 13H17"/></g><g fill="{WHITE}"><circle cx="-6" cy="-11" r="5.5"/><circle cx="8" cy="1" r="5.5"/><circle cx="-3" cy="13" r="5.5"/></g>',
        "Reduce": f'<path d="M-17-6H-6V-17M17-6H6V-17M-17 6H-6V17M17 6H6V17" {line}/>',
        "Balance": f'<path d="M0-17V16M-10 16H10M-16-11H16M-16-11L-22 3H-10ZM16-11L10 3H22Z" {line}/>',
        "Evaluate": f'<path d="M-15 16V2M-5 16V-8M5 16V-3M15 16V-16" {line.replace("3.5", "5.5")}/>',
    }
    details = {
        "Prepare": ["80/20 stratified", "scaled on train only"],
        "Model": ["KNN, Decision Tree,", "Random Forest"],
        "Tune": ["grid search,", "5-fold CV"],
        "Reduce": ["PCA and", "SelectKBest"],
        "Balance": ["class weights", "vs SMOTE"],
        "Evaluate": ["held-out test set,", "macro F1 and AUC"],
    }
    parts = [sky(300, 21), f'<path d="M110 100H1090" stroke="{BLUE}" stroke-width="2.5" stroke-dasharray="9 8"/>']
    for i, (name, icon) in enumerate(icons.items()):
        x = 110 + i * 196
        ring = RED if name == "Evaluate" else BLUE
        parts.append(f'<g transform="translate({x} 100)"><circle r="46" fill="{NIGHT}" stroke="{ring}" stroke-width="3"/>{icon}</g>')
        parts.append(text(x, 190, name, 26, weight="bold", anchor="middle"))
        parts += [text(x, 224 + 27 * j, row, 19, MUTED, anchor="middle") for j, row in enumerate(details[name])]
    write("pipeline.svg", 300, "Pipeline: prepare, model, tune, reduce, balance, evaluate", "".join(parts))


def best_model(scores):
    best = scores["Random Forest", "All Features"]
    tiles = [(f"{best['Accuracy']:.1%}", "Test accuracy", AMBER), (f"{best['F1']:.3f}", "Macro F1", WHITE),
             (f"{best['AUC']:.3f}", "Macro ROC-AUC", WHITE)]
    parts = [sky(310, 30)]
    for i, (value, label, colour) in enumerate(tiles):
        y = 30 + i * 86
        parts += [card(40, y, 400, 76), text(64, y + 51, value, 40, colour, "bold"), text(418, y + 47, label, 21, MUTED, anchor="end")]
    parts.append(text(500, 62, "F1 score per class", 24, weight="bold"))
    for i, (name, f1, colour) in enumerate(CLASS_F1):
        y = 92 + i * 64
        parts += [text(660, y + 31, name, 22, MUTED, anchor="end"), bar(676, y, 480 * f1, 46, colour),
                  text(676 + 480 * f1 + 12, y + 32, f"{f1:.2f}", 23, weight="bold")]
    write("best_model.svg", 310, f"Random Forest on all 13 features: {tiles[0][0]} accuracy, {tiles[1][0]} macro F1, "
          f"{tiles[2][0]} AUC. F1 per class: confirmed 0.83, false positive 0.81, candidate 0.57", "".join(parts))


def comparison(scores):
    series = [("All Features", "All 13 features", BLUE), ("PCA", "PCA (9 components)", SLATE), ("SelectKBest", "SelectKBest", AMBER)]
    floor, scale = 400, 380
    parts = [sky(470, 41), text(50, 58, "Macro F1 on the held-out test set", 26, weight="bold")]
    x = 1150
    for _, label, colour in reversed(series):
        x -= len(label) * 10.5
        parts += [text(x, 57, label, 20, MUTED), bar(x - 26, 41, 18, 18, colour, 4)]
        x -= 50
    for tick in (0.2, 0.4, 0.6, 0.8):
        y = floor - scale * tick
        parts += [f'<path d="M100 {y:.0f}H1150" stroke="{EDGE}"/>', text(84, y + 7, tick, 19, MUTED, anchor="end")]
    parts.append(f'<path d="M100 {floor}H1150" stroke="{SLATE}"/>')
    for i, model in enumerate(("KNN", "Decision Tree", "Random Forest")):
        left = 130 + i * 350
        for j, (key, _, colour) in enumerate(series):
            f1 = scores[model, key]["F1"]
            x = left + j * 98
            parts += [bar(x, floor - scale * f1, 90, scale * f1, colour),
                      text(x + 45, floor - scale * f1 - 10, f"{f1:.3f}", 22, weight="bold", anchor="middle")]
        parts.append(text(left + 143, 440, model, 24, weight="bold", anchor="middle"))
    write("comparison.svg", 470, "Macro F1 by model and feature set. "
          + "; ".join(f"{m} {k}: {v['F1']:.3f}" for (m, k), v in scores.items()), "".join(parts))


def load_scores():
    scores = {}
    with RESULTS.open() as file:
        for row in csv.DictReader(file):
            model, features = row.pop("Model").rstrip(")").split(" (")
            scores[model, features] = {k: float(v) for k, v in row.items()}
    return scores


if __name__ == "__main__":
    scores = load_scores()
    logo(), banner(), transit(), classes(), pipeline(), best_model(scores), comparison(scores)
