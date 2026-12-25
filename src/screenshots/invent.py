"""Invent new Staunton-style piece sets for training.

Few openly licensed styles show pieces as slim statues seen from the side, and the
reader used to fail on those. So every call makes up a new set: random height, base,
waist, crown and outline. Half of the sets get an invented knight, the others borrow
one from an existing training style.
"""
import cv2
import numpy as np

SIZE = 256        # drawn large, then shrunk to `size` for smooth edges
FLOOR = 0.95      # y of the bottom of every piece, as a share of the picture


class _Pen:
    """Collects a silhouette (mask) and the lines drawn on top of it."""

    def __init__(self) -> None:
        self.mask = np.zeros((SIZE, SIZE), np.uint8)
        self.lines = np.zeros((SIZE, SIZE), np.uint8)

    @staticmethod
    def at(x: float, y: float) -> tuple[int, int]:
        """x: -0.5..0.5 from the middle, y: 0..1 above the floor -> pixel"""
        return round((0.5 + x) * SIZE), round((FLOOR - y * 0.9) * SIZE)

    def body(self, outline: list[tuple[float, float]]) -> None:
        """outline: (height, half width) from bottom to top, mirrored left and right."""
        right = [self.at(w, y) for y, w in outline]
        left = [self.at(-w, y) for y, w in reversed(outline)]
        cv2.fillPoly(self.mask, [np.int32(right + left)], 255)

    def ball(self, x: float, y: float, rx: float, ry: float | None = None) -> None:
        axes = (max(1, round(rx * SIZE)), max(1, round((ry or rx) * 0.9 * SIZE)))
        cv2.ellipse(self.mask, self.at(x, y), axes, 0, 0, 360, 255, -1)

    def line(self, a: tuple[float, float], b: tuple[float, float], width: float) -> None:
        cv2.line(self.lines, self.at(*a), self.at(*b), 255, max(1, round(width * SIZE)))

    def cross(self, x: float, y: float, arm: float, width: float, target: np.ndarray) -> None:
        w = max(2, round(width * SIZE))
        cv2.line(target, self.at(x, y - arm), self.at(x, y + arm), 255, w)
        cv2.line(target, self.at(x - arm * 0.8, y + arm * 0.2), self.at(x + arm * 0.8, y + arm * 0.2), 255, w)


def _shapes(rng: np.random.Generator) -> dict[str, _Pen]:
    base, step = rng.uniform(0.22, 0.34), rng.uniform(0.05, 0.13)
    waist, collar = rng.uniform(0.07, 0.13), rng.uniform(0.12, 0.2)
    flare = rng.uniform(0.15, 0.26)
    thin = rng.uniform(0.008, 0.02)
    second_step = rng.random() < 0.6
    pens = {}

    def stand(neck: float, scale: float = 1.0) -> _Pen:
        """Base and stem up to the collar at height `neck`."""
        pen, b = _Pen(), base * scale
        low = step * (1.8 if second_step else 1.2)
        pen.body([(0, b), (step, b), (step, b * 0.85), (low, b * 0.7),
                  (low + (neck - low) * 0.4, waist * 1.25 * scale), (neck, waist * scale)])
        pen.body([(neck - 0.03, collar * scale), (neck + 0.015, collar * scale)])
        pen.line((-b, step), (b, step), thin)
        pen.line((-collar * scale, neck - 0.03), (collar * scale, neck - 0.03), thin)
        return pen

    # The knight: a horse's head looking left, on the same base as the others.
    knight, b = _Pen(), base
    knight.body([(0, b), (step, b), (step, b * 0.85), (step * 1.6, b * 0.72)])
    high, chest, back = rng.uniform(0.68, 0.88), rng.uniform(0.1, 0.2), rng.uniform(0.12, 0.24)
    nose, jaw = rng.uniform(0.17, 0.28), rng.uniform(0.08, 0.16)
    foot = step * 1.4
    chin = high - rng.uniform(0.3, 0.38)
    head = [(-b * 0.7, foot), (-chest * 0.6, foot + (chin - foot) * 0.55), (-0.02, chin + 0.04),
            (-nose + 0.05, chin), (-nose, chin + jaw * 0.5), (-nose + 0.03, chin + jaw),
            (-0.07, high - 0.08), (-0.05, high + rng.uniform(0, 0.06)), (0.0, high - 0.02),
            (back * 0.7, high - 0.1), (back, high - 0.3), (back * 0.9, foot + 0.1), (b * 0.7, foot)]
    head = [(x + rng.uniform(-0.012, 0.012), y + rng.uniform(-0.012, 0.012)) for x, y in head]
    cv2.fillPoly(knight.mask, [np.int32([knight.at(x, y) for x, y in head])], 255)
    eye = knight.at(-0.06, high - 0.15)
    cv2.circle(knight.lines, eye, int(rng.integers(2, 5)), 255, -1)
    if rng.random() < 0.5:  # mane
        knight.line((back * 0.45, high - 0.14), (back * 0.6, chin), thin)
    knight.line((-b, step), (b, step), thin)
    pens["n"] = knight

    tall = rng.uniform(0.82, 0.96)
    neck = tall * rng.uniform(0.5, 0.66)

    pawn_top, small = rng.uniform(0.55, 0.72), rng.uniform(0.75, 0.95)
    head = rng.uniform(0.09, 0.14)
    pens["p"] = stand(pawn_top - 1.7 * head, small)
    pens["p"].ball(0, pawn_top - head, head)

    top = rng.uniform(0.62, 0.8)
    wide = max(flare * rng.uniform(0.8, 1.1), waist * 1.6)
    rook = pens["r"] = stand(top - rng.uniform(0.16, 0.24), rng.uniform(0.9, 1.05))
    rook.body([(0.1, waist * 1.7), (top - 0.16, waist * 1.4), (top - 0.14, wide), (top, wide)])
    notches = int(rng.integers(2, 4))
    for k in range(notches):
        middle = wide * (2 * (k + 1) / (notches + 1) - 1)
        gap = wide * rng.uniform(0.14, 0.22)
        cv2.rectangle(rook.mask, rook.at(middle - gap, top + 0.02), rook.at(middle + gap, top - 0.055), 0, -1)
    rook.line((-wide, top - 0.09), (wide, top - 0.09), thin)

    bishop_top = tall * rng.uniform(0.85, 0.98)
    bishop = pens["b"] = stand(bishop_top - rng.uniform(0.28, 0.36))
    belly = rng.uniform(0.1, 0.15)
    middle = bishop_top - 0.19
    bishop.ball(0, middle, belly, 0.13)
    bishop.body([(middle, belly * 0.98), (middle + 0.09, belly * 0.62), (bishop_top - 0.03, 0.01)])
    bishop.ball(0, bishop_top - 0.025, rng.uniform(0.02, 0.04))
    if rng.random() < 0.7:
        cut = rng.uniform(0.01, 0.025)
        bishop.line((belly * 0.15, middle), (belly * 0.8, middle + 0.09), cut)
    elif rng.random() < 0.6:
        bishop.cross(0, middle, 0.05, thin, bishop.lines)

    queen = pens["q"] = stand(neck)
    edge = tall - rng.uniform(0.06, 0.12)
    queen.body([(neck, waist), (neck + (edge - neck) * 0.5, waist * 1.25), (edge, flare)])
    if rng.random() < 0.5:  # spiky crown
        points = int(rng.integers(3, 8))
        dots = rng.random() < 0.6
        for k in range(points):
            x = flare * (2 * k / (points - 1) - 1)
            half = flare / points
            tip = tall - 0.03 * abs(x / flare)
            queen.mask = cv2.fillPoly(queen.mask, [np.int32([
                queen.at(np.clip(x * 0.9 - half, -flare, flare), edge - 0.02), queen.at(x, tip),
                queen.at(np.clip(x * 0.9 + half, -flare, flare), edge - 0.02)])], 255)
            if dots:
                queen.ball(x, tip, rng.uniform(0.018, 0.03))
    else:  # low crown with a ball on top
        queen.body([(edge, flare), (edge + 0.03, flare * 0.55)])
        queen.ball(0, edge + 0.03, flare * 0.5, 0.035)
        queen.ball(0, tall - 0.02, rng.uniform(0.022, 0.035))
    queen.line((-flare * 0.85, edge - 0.045), (flare * 0.85, edge - 0.045), thin)

    king = pens["k"] = stand(neck)
    arm = rng.uniform(0.045, 0.075)
    edge = tall + 0.04 - 2 * arm
    king.body([(neck, waist), (neck + (edge - neck) * 0.5, waist * 1.3), (edge - 0.05, flare * 0.95),
               (edge, flare * rng.uniform(0.2, 0.8))])
    king.cross(0, edge + arm * 0.8, arm, rng.uniform(0.02, 0.04), king.mask)
    king.line((-flare * 0.9, edge - 0.06), (flare * 0.9, edge - 0.06), thin)
    return pens


def _paint(mask: np.ndarray, lines: np.ndarray, fill: np.ndarray, ink: np.ndarray,
           rim: int, light: float) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1))
    outer = cv2.dilate(mask, kernel)
    shade = np.linspace(1 + light, 1 - light, mask.shape[1])[None, :, None]
    colour = np.where((mask > 0)[..., None], np.clip(fill * shade, 0, 255), ink)
    colour = np.where(((lines > 0) & (mask > 0))[..., None], ink, colour)
    return np.dstack([colour, outer]).astype(np.uint8)


def invent_set(knights: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """knights: White's and Black's knight pictures (2 x h x w x 4) -> 12 x size x size x 4"""
    pens = _shapes(rng)
    rim = int(rng.integers(1, 8))
    light = rng.uniform(0, 0.15)
    white, black = rng.uniform(200, 255), rng.uniform(15, 95)
    tint = rng.uniform(0.75, 1.0, 3)
    white_ink = np.full(3, rng.uniform(0, 110))
    black_ink = np.full(3, rng.uniform(190, 255) if rng.random() < 0.35 else rng.uniform(0, 30))
    borrowed = rng.random() < 0.5
    pictures = []
    for side, (tone, ink) in enumerate(((white, white_ink), (black, black_ink))):
        for name in "pnbrqk":
            if name == "n" and borrowed:
                picture = cv2.resize(knights[side], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            else:
                picture = _paint(pens[name].mask, pens[name].lines, tone * tint, ink, rim, light)
            pictures.append(cv2.resize(picture, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(pictures)
