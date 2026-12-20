"""Draw the stage 2 diagrams that explain conformal prediction, in the same style as build_graphics.py.

Cutoffs, coverage and verdicts are read from results/, so run this again after src/conformal.py.

Usage: python docs/readme/build_conformal.py
"""
import csv
import math
import re

from build_graphics import (AMBER, BLUE, EDGE, MUTED, NIGHT, RED, RESULTS, SLATE, STAR_DEFS, W, WHITE,
                            card, light_curve, sky, text, write)

BODY_DEFS = (
    '<defs><radialGradient id="planet" cx=".35" cy=".3"><stop offset="0" stop-color="#D6E6FF"/>'
    f'<stop offset=".5" stop-color="{BLUE}"/><stop offset="1" stop-color="#2B4F96"/></radialGradient>'
    '<radialGradient id="redstar"><stop offset="0" stop-color="#FFD9C9"/><stop offset=".55" stop-color="#FF7A5C"/>'
    f'<stop offset="1" stop-color="{RED}"/></radialGradient></defs>'
)


# --- the three things we draw everywhere: a planet, a pair of stars, an unknown object ---

def planet(x, y, r):
    ring = f'rx="{r * 1.75:.1f}" ry="{r * .45:.1f}" fill="none" stroke="{BLUE}" stroke-width="{max(1.2, r * .13):.1f}"'
    return (f'<g transform="translate({x:.1f} {y:.1f}) rotate(-18)"><ellipse {ring} opacity=".55"/>'
            f'<circle r="{r}" fill="url(#planet)"/><path d="M{-r * 1.75:.1f} 0A{r * 1.75:.1f} {r * .45:.1f} 0 0 0 {r * 1.75:.1f} 0" '
            f'fill="none" stroke="#CFE1FF" stroke-width="{max(1.2, r * .13):.1f}"/></g>')


def star_pair(x, y, r):
    return (f'<circle cx="{x - r * .5:.1f}" cy="{y - r * .15:.1f}" r="{r * .85:.1f}" fill="url(#redstar)"/>'
            f'<circle cx="{x + r * .75:.1f}" cy="{y + r * .4:.1f}" r="{r * .5:.1f}" fill="url(#redstar)" '
            f'stroke="{NIGHT}" stroke-width="{max(1, r * .1):.1f}"/>')


def unknown(x, y, r):
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="{NIGHT}" stroke="{AMBER}" stroke-width="{max(1.5, r * .1):.1f}" '
            f'stroke-dasharray="{r * .35:.1f} {r * .22:.1f}"/>' + text(x, y + r * .42, "?", round(r * 1.2), AMBER, "bold", "middle"))


def save(name, height, label, body, width=W):
    """Give every id the name of its file, so the notebook can show several diagrams on one page."""
    body = re.sub(r'id="(\w+)"', rf'id="{name}-\1"', body)
    body = re.sub(r"url\(#(\w+)\)", rf"url(#{name}-\1)", body)
    write(f"{name}.svg", height, label, body, width)


# --- the diagrams ---

def objects():
    """What a planet, a false positive and a candidate look like to the telescope."""
    cy, base, reach = 130, 262, 140
    scenes = [  # name, caption, colour, radius of the passing object, its offset, depth of the dip, noise
        ("Confirmed planet", "Small dip with a flat bottom", BLUE, 12, 14, 22, 1.2),
        ("False positive", "Often two stars: a deep V dip", RED, 34, 36, 62, 1.2),
        ("Candidate", "Faint dip. Which one is it?", AMBER, 9, 14, 13, 4.5),
    ]
    style, parts = "", [sky(440, 52), STAR_DEFS, BODY_DEFS]
    for i, (name, caption, colour, r, offset, depth, noise) in enumerate(scenes):
        cx, star_r = 217 + i * 383, 56
        outer = math.sqrt((star_r + r) ** 2 - offset ** 2)
        inner = math.sqrt((star_r - r) ** 2 - offset ** 2) if name != "False positive" else 2
        p = [100 * (reach + d) / (2 * reach) for d in (-outer, -inner, inner, outer)]
        # the dot sits right under the passing object, so the dip happens exactly when it crosses
        style += (
            f".body{i},.dot{i}{{animation:8s linear -4s infinite}}.body{i}{{animation-name:cross}}.dot{i}{{animation-name:trace{i}}}"
            f"@keyframes trace{i}{{0%{{transform:translate(-{reach}px,-{depth}px)}}{p[0]:.1f}%{{transform:translate(-{outer:.1f}px,-{depth}px)}}"
            f"{p[1]:.1f}%{{transform:translate(-{inner:.1f}px,0)}}{p[2]:.1f}%{{transform:translate({inner:.1f}px,0)}}"
            f"{p[3]:.1f}%{{transform:translate({outer:.1f}px,-{depth}px)}}100%{{transform:translate({reach}px,-{depth}px)}}}}"
        )
        body = {
            "Confirmed planet": f'<circle cx="{cx}" cy="{cy + offset}" r="{r}" fill="url(#planet)" stroke="{NIGHT}" stroke-width="2"/>',
            "False positive": f'<circle cx="{cx}" cy="{cy + offset}" r="{r}" fill="url(#redstar)" stroke="{NIGHT}" stroke-width="2"/>',
            "Candidate": unknown(cx, cy + offset, r + 5),
        }[name]
        parts += [
            card(cx - 177, 24, 354, 392),
            f'<g opacity="{0.5 if name == "Candidate" else 1}"><circle cx="{cx}" cy="{cy}" r="88" fill="url(#glow)"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{star_r}" fill="url(#star)"/></g>',
            f'<g class="body{i}">{body}</g>',
            light_curve(cx - 160, cx + 160, base, depth, [(cx, outer, inner)], 60 + i, noise),
            f'<circle class="dot{i}" cx="{cx}" cy="{base + depth}" r="6" fill="{WHITE}"/>',
            f'<rect x="{cx - 24}" y="340" width="48" height="4" rx="2" fill="{colour}"/>',
            text(cx, 372, name, 25, weight="bold", anchor="middle"),
            text(cx, 400, caption, 19, MUTED, anchor="middle"),
        ]
    style = (f"<style>{style}@keyframes cross{{0%{{transform:translateX(-{reach}px);opacity:0}}10%{{opacity:1}}90%{{opacity:1}}"
             f"100%{{transform:translateX({reach}px);opacity:0}}}}"
             "@media (prefers-reduced-motion:reduce){[class]{animation:none!important}}</style>")
    save("conformal_objects", 440, "Three stars with something crossing in front. A planet makes a small flat dip, two stars make "
         "a deep V-shaped dip, and a candidate makes a faint dip that could be either.", style + "".join(parts))


def steps():
    """The method in four pictures."""
    titles = [("1. Learn", "from objects with", "a known answer"), ("2. Practise", "score known objects", "it has not seen"),
              ("3. Set the cutoff", "so 19 of every 20", "planets pass it"), ("4. Judge", "each candidate", "with that cutoff")]
    parts = [sky(430, 33), BODY_DEFS]
    for i, (title, *lines) in enumerate(titles):
        x = 30 + i * 290
        parts += [card(x, 30, 270, 370), text(x + 135, 318, title, 25, weight="bold", anchor="middle")]
        parts += [text(x + 135, 348 + 25 * j, line, 19, MUTED, anchor="middle") for j, line in enumerate(lines)]
        if i:
            parts.append(f'<path d="M{x - 17} 150l14 12l-14 12" fill="none" stroke="{BLUE}" stroke-width="4" '
                         'stroke-linecap="round" stroke-linejoin="round"/>')

    # 1: two labelled groups
    for j in range(3):
        parts += [planet(90 + j * 75, 90, 17), star_pair(90 + j * 75, 205, 20)]
    parts += [text(165, 140, "planets", 19, BLUE, anchor="middle"), text(165, 258, "not planets", 19, "#FF8A73", anchor="middle")]

    # 2: each object gets a place on the planet score line
    parts += [text(398, 72, "not planet", 16, MUTED), text(562, 72, "planet", 16, MUTED, anchor="end")]
    for j, (draw, score) in enumerate([(planet, .92), (planet, .70), (star_pair, .33), (star_pair, .08)]):
        y = 102 + j * 48
        parts += [draw(360, y, 13), f'<path d="M398 {y}H562" stroke="{EDGE}" stroke-width="7" stroke-linecap="round"/>',
                  f'<circle cx="{398 + 164 * score:.0f}" cy="{y}" r="8" fill="{WHITE}"/>']

    # 3: twenty planets from lowest to highest score, the cutoff leaves one out
    for j in range(20):
        x, y = 655 + (j % 5) * 45, 78 + (j // 5) * 50
        parts.append(planet(x, y, 11) if j else
                     f'<circle cx="{x}" cy="{y}" r="12" fill="none" stroke="{SLATE}" stroke-width="2" stroke-dasharray="4 3"/>'
                     f'<path d="M{x - 5} {y - 5}l10 10m0-10l-10 10" stroke="{SLATE}" stroke-width="2.5" stroke-linecap="round"/>')
    parts.append(text(745, 278, "1 missed, 19 kept", 18, MUTED, anchor="middle"))

    # 4: one unknown object, three possible verdicts
    parts.append(unknown(945, 162, 27))
    for y, draw, label in [(80, planet, "planet"), (162, None, "either"), (244, star_pair, "not planet")]:
        parts.append(f'<path d="M980 162L1008 {y}" stroke="{SLATE}" stroke-width="2.5" stroke-linecap="round"/>')
        parts += [draw(1038, y, 14)] if draw else [planet(1029, y - 7, 9), star_pair(1047, y + 9, 10)]
        parts.append(text(1070, y + 6, label, 18))
    save("conformal_steps", 430, "Four steps. Learn from known planets and false positives, practise on known objects the model has "
         "not seen, set a cutoff that 19 of 20 planets pass, then judge each candidate.", "".join(parts))


def example(candidates, verdict, target):
    """The real candidate with this verdict whose score is closest to the target."""
    return min((c for c in candidates if c["verdict"] == verdict), key=lambda c: abs(float(c["planet_score"]) - target))


def demo(planet_cutoff, fp_cutoff, candidates):
    """Animated: the model scores three real candidates, then conformal prediction decides what that score is worth."""
    low, high = planet_cutoff, 1 - fp_cutoff
    rows = [("PLANET", "Planet", (high + 1) / 2), ("COULD BE EITHER", "Could be either", (low + high) / 2),
            ("FALSE POSITIVE", "False positive", low / 2)]
    rules = {}

    def show(start, content):
        """Fade something in at this percentage of the loop. Everything fades out together at the end."""
        rules[f"show{start}"] = (f"@keyframes show{start}{{0%,{start}%{{opacity:0}}{start + 3}%,95%{{opacity:1}}99%,100%{{opacity:0}}}}"
                                 f".show{start}{{animation:show{start} 14s linear infinite}}")
        return f'<g class="show{start}">{content}</g>'

    parts = [card(30, 30, 550, 570), card(620, 30, 550, 570),
             text(54, 74, "1. The model gives a score", 26, weight="bold"),
             text(54, 104, "Blue trees lean planet, red trees lean false positive", 19, MUTED),
             text(644, 74, "2. Conformal prediction checks it", 26, weight="bold"),
             text(644, 104, "Which answers pass their cutoff?", 19, MUTED),
             show(30, f'<path d="M593 303l14 12l-14 12" fill="none" stroke="{BLUE}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')]
    left, width = 648, 270  # the score line on the right
    for i, (verdict, label, target) in enumerate(rows):
        y = 190 + i * 150
        candidate = example(candidates, verdict, target)
        score = float(candidate["planet_score"])
        if i:
            parts.append(f'<path d="M54 {y - 72}H556M644 {y - 72}H1146" stroke="{EDGE}"/>')

        # left: the trees light up, then the score and the answer the model would have to give
        parts += [unknown(92, y - 8, 27), text(92, y + 48, candidate["kepoi_name"], 17, MUTED, anchor="middle")]
        tree = '<path d="M0-15L10 4H-10ZM-2.5 4h5v8h-5z"'
        for j in range(20):
            spot = f'transform="translate({168 + (j // 2) * 25} {y - 22 + (j % 2) * 36})"'
            colour = BLUE if j < round(20 * score) else RED
            parts += [f'{tree} {spot} fill="{EDGE}"/>', show(3 + (j // 2) * 2, f'{tree} {spot} fill="{colour}"/>')]
        guess = "planet" if score >= 0.5 else "false positive"
        parts.append(show(25, text(493, y + 4, f"{score:.0%}", 36, weight="bold", anchor="middle")
                          + text(493, y + 34, f"so: {guess}", 18, MUTED, anchor="middle")))

        # right: the zones appear, the score slides into one, and the answers that fail are crossed out
        zones = "".join(f'<rect x="{left + width * a + 1:.1f}" y="{y - 9}" width="{width * (b - a) - 2:.1f}" height="18" rx="5" fill="{colour}"/>'
                        for a, b, colour in [(0, low, RED), (low, high, AMBER), (high, 1, BLUE)])
        cutoffs = "".join(text(round(left + width * c), y + 34, f"{c:.0%}", 17, MUTED, anchor="middle") for c in (low, high))
        parts += [f'<rect x="{left}" y="{y - 9}" width="{width}" height="18" rx="5" fill="{EDGE}"/>', show(34, zones + cutoffs)]
        rules[f"slide{i}"] = (f"@keyframes slide{i}{{0%,42%{{transform:translateX({-width * score:.1f}px)}}52%,100%{{transform:none}}}}"
                              f".slide{i}{{animation:slide{i} 14s ease-in-out infinite}}")
        parts.append(show(38, f'<circle class="slide{i}" cx="{left + width * score:.1f}" cy="{y}" r="13" fill="{WHITE}" stroke="{NIGHT}" stroke-width="4"/>'))
        answers = ""
        for x, draw, kept in [(1008, planet, score >= low), (1084, star_pair, score <= high)]:
            cross = f'<path d="M{x - 15} {y - 33}l30 30m0-30l-30 30" stroke="{WHITE}" stroke-width="4" stroke-linecap="round"/>'
            answers += f'<g opacity="{1 if kept else .3}">{draw(x, y - 18, 18)}</g>' + ("" if kept else cross)
        parts += [show(55, answers), show(60, text(1046, y + 34, label, 22, weight="bold", anchor="middle"))]

    middle = float(example(candidates, *rows[1][::2])["planet_score"])
    parts.append(text(600, 642, f"The model always picks a side, even at {middle:.0%}. Conformal prediction can say it is too close to call.", 21, anchor="middle"))
    style = "<style>" + "".join(rules.values()) + "@media (prefers-reduced-motion:reduce){[class]{animation:none!important}}</style>"
    save("conformal_demo", 670, "Animated, with three real candidates. The model scores each one and picks a side. Conformal prediction then "
         "keeps only the answers that pass their cutoff, so one is a planet, one is a false positive and one could be either.",
         style + sky(670, 64) + BODY_DEFS + "".join(parts))


def scale(planet_cutoff, fp_cutoff, candidates):
    """Where the score has to land for each verdict, with one real candidate per zone."""
    left, width, y = 50, 1100, 205
    low, high = planet_cutoff, 1 - fp_cutoff  # the planet score where each answer drops in or out
    zones = [(0, low, RED, "False positive", star_pair, "FALSE POSITIVE"), (low, high, AMBER, "Could be either", unknown, "COULD BE EITHER"),
             (high, 1, BLUE, "Planet", planet, "PLANET")]
    parts = [sky(400, 71), BODY_DEFS]
    for start, end, colour, name, draw, verdict in zones:
        x, w = left + width * start, width * (end - start)
        middle = x + w / 2
        # the example is the judged candidate whose score is closest to the middle of the zone
        candidate = example(candidates, verdict, (start + end) / 2)
        marker = left + width * float(candidate["planet_score"])
        parts += [
            text(middle, 50, name, 25, weight="bold", anchor="middle"), draw(middle, 112, 32),
            f'<rect x="{x + 2:.1f}" y="{y}" width="{w - 4:.1f}" height="34" rx="6" fill="{colour}"/>',
            f'<path d="M{marker:.1f} {y - 4}v42" stroke="{NIGHT}" stroke-width="7"/><path d="M{marker:.1f} {y - 8}v50" stroke="{WHITE}" stroke-width="3"/>',
            text(middle, 318, candidate["kepoi_name"], 20, weight="bold", anchor="middle"),
            text(middle, 344, f'scored {float(candidate["planet_score"]):.0%}', 19, MUTED, anchor="middle"),
        ]
    for position in (0, low, high, 1):
        anchor = {0: "start", 1: "end"}.get(position, "middle")
        parts.append(text(round(left + width * position), 272, f"{position:.0%}", 21, weight="bold", anchor=anchor))
    parts.append(text(600, 382, "The planet score decides the verdict. The white marks are three real candidates.", 19, MUTED, anchor="middle"))
    save("conformal_scale", 400, f"Planet score from 0 to 100%. Below {low:.0%} is a false positive, {low:.0%} to {high:.0%} could be "
         f"either, and above {high:.0%} is a planet.", "".join(parts))


def promise(planet_coverage, fp_coverage):
    """What the 95% means: a share of many objects, not the certainty of one."""
    parts = [sky(400, 88), BODY_DEFS]
    for left, coverage, draw, r, name in [(40, planet_coverage, planet, 6.5, "real planets"), (615, fp_coverage, star_pair, 8, "false positives")]:
        kept = round(100 * coverage)
        parts += [card(left, 30, 545, 300), text(left + 24, 70, f"Out of 100 {name}", 25, weight="bold"),
                  text(left + 24, 100, f"{kept} kept the true answer, {100 - kept} missed it", 20, MUTED)]
        for i in range(100):
            x, y = left + 32 + (i % 20) * 25.3, 142 + (i // 20) * 38
            parts.append(draw(x, y, r) if i < kept else
                         f'<path d="M{x - 6:.1f} {y - 6}l12 12m0-12l-12 12" stroke="{WHITE}" stroke-width="3" stroke-linecap="round"/>')
    parts.append(text(600, 372, "The 95% is a promise about the whole crowd, not about any single object.", 22, anchor="middle"))
    save("conformal_promise", 400, f"Out of 100 real planets, {planet_coverage:.0%} kept the true answer. "
         f"Out of 100 false positives, {fp_coverage:.0%} did.", "".join(parts))


def spiral(cx, cy, n, spacing=4.7):
    """n evenly packed dots in a disc, so a bigger disc always means more objects."""
    return "".join(f'<circle cx="{cx + spacing * math.sqrt(i + .5) * math.cos(i * 2.39996):.1f}" '
                   f'cy="{cy + spacing * math.sqrt(i + .5) * math.sin(i * 2.39996):.1f}" r="3.3"/>' for i in range(n))


def verdicts(candidates):
    """Every candidate as one dot, grouped by verdict."""
    cy = 190
    groups = [("PLANET", "Planet", 160, BLUE), ("COULD BE EITHER", "Could be either", 385, AMBER),
              ("FALSE POSITIVE", "False positive", 640, RED), ("NOT ENOUGH EVIDENCE", "Too faint to judge", 1000, SLATE)]
    parts = [sky(440, 97)]
    for verdict, name, cx, colour in groups:
        n = sum(c["verdict"] == verdict for c in candidates)
        if verdict == "FALSE POSITIVE":  # two discs, like a pair of stars
            big = round(n * .7)
            dots = spiral(cx - 62, cy - 12, big) + spiral(cx + 4.7 * math.sqrt(big) + 4.7 * math.sqrt(n - big) - 56, cy + 24, n - big)
        else:
            dots = spiral(cx, cy, n)
        parts.append(f'<g fill="{colour}">{dots}</g>')
        if verdict == "PLANET":
            parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="140" ry="30" transform="rotate(-18 {cx} {cy})" fill="none" '
                         f'stroke="#CFE1FF" stroke-width="3"/>')
        parts += [text(cx, 372, f"{n:,}", 36, weight="bold", anchor="middle"), text(cx, 402, name, 21, MUTED, anchor="middle")]
    save("conformal_verdicts", 440, f"All {len(candidates):,} candidates as dots: " + ", ".join(
        f'{sum(c["verdict"] == v for c in candidates)} {n.lower()}' for v, n, _, _ in groups), "".join(parts))


if __name__ == "__main__":
    coverage = {row["True Class"]: row for row in csv.DictReader((RESULTS.parent / "conformal_coverage.csv").open())}
    candidates = list(csv.DictReader((RESULTS.parent / "candidate_predictions.csv").open()))
    confirmed, false_positive = coverage["CONFIRMED"], coverage["FALSE POSITIVE"]
    objects(), steps()
    demo(float(confirmed["Cutoff"]), float(false_positive["Cutoff"]), candidates)
    scale(float(confirmed["Cutoff"]), float(false_positive["Cutoff"]), candidates)
    promise(float(confirmed["Coverage"]), float(false_positive["Coverage"]))
    verdicts(candidates)
