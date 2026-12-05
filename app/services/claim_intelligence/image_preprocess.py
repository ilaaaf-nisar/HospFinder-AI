"""Optional preprocessing with explicit inverse affine provenance."""
from dataclasses import dataclass
from math import ceil, cos, isfinite, radians, sin

from PIL import Image, ImageChops, ImageFilter, ImageOps

from app.schemas.document_extraction import Box, Preprocessing
from app.services.claim_intelligence.extraction_process import ExtractionError

IDENTITY = (1., 0., 0., 0., 1., 0.)
MAX_SIDE = 8000
MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class ImageOptions:
    grayscale: bool = True
    autocontrast: bool = False
    adaptive_threshold: bool = False
    median: bool = False
    deskew: bool = False
    deskew_angle_override: float | None = None
    orientation_degrees: int = 0
    scale: float = 1.
    crop_border: int = 0

    def __post_init__(self):
        if (
            self.orientation_degrees not in (0, 90, 180, 270)
            or not .5 <= self.scale <= 2
            or not 0 <= self.crop_border <= 50
            or (self.deskew_angle_override is not None and (not isfinite(self.deskew_angle_override) or abs(self.deskew_angle_override) > 5.0))
        ):
            raise ValueError("Invalid preprocessing configuration.")


def check_image(width, height):
    if not 0 < width <= MAX_SIDE or not 0 < height <= MAX_SIDE or width * height > MAX_PIXELS:
        raise ExtractionError("resource_limit")


def compose(outer, inner):
    a,b,c,d,e,f = outer
    u,v,w,x,y,z = inner
    return (a*u+b*x, a*v+b*y, a*w+b*z+c, d*u+e*x, d*v+e*y, d*w+e*z+f)


def transform_box(transform, bounds, width, height):
    a,b,c,d,e,f = transform
    x0,y0,x1,y1 = bounds
    points = [(a*x+b*y+c, d*x+e*y+f) for x in (x0,x1) for y in (y0,y1)]
    if not all(isfinite(v) for pair in points for v in pair):
        raise ExtractionError("invalid_ocr_output")
    xs, ys = zip(*points)
    values = (max(0., min(xs)), max(0., min(ys)), min(width, max(xs)), min(height, max(ys)))
    if values[2] <= values[0] or values[3] <= values[1]:
        return None
    return Box(x0=values[0], y0=values[1], x1=values[2], y1=values[3])


def rotation_inverse(w, h, angle):
    co, si = round(cos(radians(angle)), 12), round(sin(radians(angle)), 12)
    new_w, new_h = ceil(abs(co)*w + abs(si)*h), ceil(abs(si)*w + abs(co)*h)
    return (new_w,new_h), (co,-si,w/2-co*new_w/2+si*new_h/2,si,co,h/2-si*new_w/2-co*new_h/2)


def estimate_skew_angle(image, *, max_angle: float = 5.0) -> float:
    """Bounded coarse-to-fine horizontal projection variance skew estimator.

    Returns a float correction angle in [-max_angle, +max_angle] (degrees to pass to
    rotation_inverse/PIL rotate to straighten text lines), or 0.0 when directional
    evidence is weak so clean 0-degree pages are never unnecessarily resampled.
    """
    sample = ImageOps.grayscale(image)
    if max(sample.size) > 900:
        sample.thumbnail((900, 900), Image.Resampling.BILINEAR)
    lo, hi = sample.getextrema()
    if hi - lo <= 12:
        return 0.0
    # Adaptive ink threshold robust to low-contrast scans without erasing faint strokes.
    cutoff = min(215, max(120, int(hi - max(22, (hi - lo) * 0.25))))
    mask = sample.point(lambda p: 255 if p < cutoff else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return 0.0
    mask = mask.crop(bbox)
    w0, h0 = mask.size
    if w0 < 40 or h0 < 20:
        return 0.0

    try:
        import numpy as np

        def _score_angle(ang: float) -> float:
            rot = mask if ang == 0.0 else mask.rotate(ang, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
            arr = np.asarray(rot, dtype=np.uint32)
            row_sums = arr.sum(axis=1, dtype=np.uint64)
            return float(np.dot(row_sums, row_sums))
    except Exception:
        def _score_angle(ang: float) -> float:
            rot = mask if ang == 0.0 else mask.rotate(ang, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
            rw, rh = rot.size
            data = rot.tobytes()
            return float(sum(sum(data[y * rw:(y + 1) * rw]) ** 2 for y in range(rh)))

    base_score = _score_angle(0.0)
    if base_score <= 0.0:
        return 0.0

    coarse_steps = int(round(max_angle / 0.5))
    coarse_angles = [round(i * 0.5, 2) for i in range(-coarse_steps, coarse_steps + 1)]
    coarse_scores = {a: (base_score if a == 0.0 else _score_angle(a)) for a in coarse_angles}
    best_coarse = max(coarse_scores, key=lambda a: (coarse_scores[a], -abs(a)))

    # Fine pass (+/- 0.6 deg in 0.2 deg steps) around coarse winner.
    fine_scores = dict(coarse_scores)
    for delta in (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6):
        cand = round(best_coarse + delta, 2)
        if abs(cand) <= max_angle and cand not in fine_scores:
            fine_scores[cand] = _score_angle(cand)

    best = max(fine_scores, key=lambda a: (fine_scores[a], -abs(a)))
    if abs(best) < 0.4 or fine_scores[best] <= 1.04 * base_score:
        return 0.0
    return float(best)


def deskew_angle(image):
    """Backward-compatible entry point returning bounded fractional deskew angle (0.0 if none)."""
    return estimate_skew_angle(image, max_angle=5.0)


def preprocess(image, options, raster_to_page=IDENTITY, dpi=None):
    width,height = image.size
    check_image(width,height)
    work, inverse, used = image.copy(), raster_to_page, []
    parameters = {}
    if options.grayscale or options.adaptive_threshold:
        work = ImageOps.grayscale(work)
        used.append("grayscale")
    if options.crop_border:
        b = options.crop_border
        if min(work.size) <= 2*b:
            raise ExtractionError("resource_limit")
        work = work.crop((b,b,work.width-b,work.height-b))
        inverse = compose(inverse,(1,0,b,0,1,b))
        used.append("crop_border")
        parameters["border_pixels"] = float(b)
    total_angle = 0
    for name in ("orientation", "deskew"):
        angle = (
            options.orientation_degrees
            if name == "orientation"
            else (
                options.deskew_angle_override
                if (options.deskew and options.deskew_angle_override is not None)
                else deskew_angle(work) if options.deskew else 0
            )
        )
        if not angle:
            continue
        dimensions, mapping = rotation_inverse(*work.size, angle)
        check_image(*dimensions)
        fill = 255 if work.mode == "L" else "white"
        work = work.transform(dimensions, Image.Transform.AFFINE, mapping,
                              resample=Image.Resampling.BICUBIC, fillcolor=fill)
        inverse = compose(inverse, mapping)
        total_angle += angle
        used.append(name)
        parameters[name + "_degrees"] = float(angle)
    if options.scale != 1:
        w,h = work.size
        dimensions = (round(w*options.scale),round(h*options.scale))
        check_image(*dimensions)
        work = work.resize(dimensions, Image.Resampling.LANCZOS)
        inverse = compose(inverse,(w/dimensions[0],0,0,0,h/dimensions[1],0))
        used.append("resize")
        parameters["scale"] = options.scale
    if options.autocontrast:
        work = ImageOps.autocontrast(work)
        used.append("autocontrast")
    if options.median:
        work = work.filter(ImageFilter.MedianFilter(3))
        used.append("median")
        parameters["median_size"] = 3.
    if options.adaptive_threshold:
        blur = work.filter(ImageFilter.BoxBlur(12))
        work = ImageChops.subtract(work, blur, offset=128).point(lambda x: 0 if x < 118 else 255)
        used.append("adaptive_threshold")
        parameters.update(threshold_radius=12., threshold_offset=10.)
    info = Preprocessing(operations=used, parameters=parameters, original_width=width, original_height=height,
                         processed_width=work.width, processed_height=work.height, rotation_degrees=float(total_angle),
                         processed_to_page=tuple(float(x) for x in inverse), render_dpi=dpi)
    return work, info
