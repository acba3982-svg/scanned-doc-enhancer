#!/usr/bin/env python3
"""Enhance scanned PDF pages and raster images without OCR or text rewriting."""
from __future__ import annotations

import argparse
import io
import math
import shutil
import tempfile
from pathlib import Path

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin
from scipy import ndimage as ndi

EPS = 1e-3
SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DEFAULT_WORK_DPI = 400


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im.seek(0)
        return np.asarray(im.convert("RGB")).copy()


def page_rgb(doc: fitz.Document, page_number: int, dpi: int = DEFAULT_WORK_DPI):
    page = doc[page_number]
    imgs = page.get_images(full=True)
    if len(imgs) == 1:
        xref = imgs[0][0]
        boxes = page.get_image_rects(xref)
        if boxes and max((b & page.rect).get_area() for b in boxes) >= .97 * page.rect.get_area():
            pix = fitz.Pixmap(doc, xref)
            if pix.n != 3 or pix.alpha:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
            # Image pixel orientation can differ from page orientation.
            if abs(rgb.shape[1] / rgb.shape[0] - page.rect.width / page.rect.height) < .03:
                return rgb
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72), colorspace=fitz.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def work_size(rgb: np.ndarray, width_pt: float, height_pt: float):
    return (max(1, round(width_pt*DEFAULT_WORK_DPI/72)),
            max(1, round(height_pt*DEFAULT_WORK_DPI/72)))


def as_work_dpi(rgb: np.ndarray, width_pt: float, height_pt: float):
    size = work_size(rgb, width_pt, height_pt)
    if (rgb.shape[1], rgb.shape[0]) == size:
        return rgb
    mode = cv2.INTER_AREA if rgb.shape[1] > size[0] else cv2.INTER_LANCZOS4
    return cv2.resize(rgb, size, interpolation=mode)


def background_rgb(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    smooth = cv2.GaussianBlur(closed, (0, 0), 9)
    return cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def unmix(rgb: np.ndarray, faint_mode: int):
    bg = background_rgb(rgb)
    D = -np.log(np.clip(rgb.astype(np.float32) / np.maximum(bg, 1), EPS, 1.0))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = [rgb[:, :, c].astype(np.int16) for c in range(3)]
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 175))
           & (hsv[:, :, 1] > 45) & (r > g + 9) & (r > b + 5))
    blue = (((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 140) & (hsv[:, :, 1] > 20)
             & (b - np.maximum(r, g) > 6)))
    blue = cv2.dilate(blue.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pure_red = red & (hsv[:, :, 1] > 85) & (r > g + 35) & (D[:, :, 1] - D[:, :, 0] > 0.08)
    ratios = D[:, :, 0][pure_red] / np.maximum(D[:, :, 1][pure_red] - D[:, :, 0][pure_red], 1e-4)
    k = float(np.clip(np.median(ratios), 0.02, 0.45)) if ratios.size > 100 else 0.15
    D_black = np.clip(D[:, :, 0] - k * np.maximum(0, D[:, :, 1] - D[:, :, 0]), 0, 6)
    D_black[blue] = 0
    D_color = np.maximum(D - D_black[:, :, None], 0).astype(np.float16)
    gray = np.clip(255 * np.exp(-D_black), 0, 255).astype(np.uint8)
    return gray, D_color, red, blue, k, int(ratios.size)


def page_metrics(gray: np.ndarray, rgb: np.ndarray | None = None):
    h, w = gray.shape
    # Broad inner area excludes crop borders while retaining body text and form labels.
    ys, xs = slice(h // 8, h * 7 // 8), slice(w // 8, w * 7 // 8)
    crop = gray[ys, xs]
    if rgb is None:
        valid = np.ones(crop.shape, bool)
    else:
        lab = cv2.cvtColor(rgb[ys, xs], cv2.COLOR_RGB2LAB)
        chroma = np.maximum(abs(lab[:, :, 1].astype(np.int16) - 128),
                            abs(lab[:, :, 2].astype(np.int16) - 128))
        valid = chroma < 20
    white = float(np.percentile(crop[valid], 95))
    # Measure type on dark neutral components; colored stamps are excluded by valid.
    binary = ((crop < 160) & valid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    good = np.zeros(n, np.uint8)
    for j in range(1, n):
        area, bw, bh = stats[j, cv2.CC_STAT_AREA], stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT]
        if 5 <= area <= 5000 and bw <= 95 and bh <= 95:
            good[j] = 1
    mask = good[labels].astype(bool)
    values = crop[mask]
    core = float(np.percentile(values, 10)) if values.size else float("nan")
    # Euclidean distance transform on a skeleton approximated by medial ridges.
    dist = ndi.distance_transform_edt(mask)
    ridge = mask & (dist >= ndi.maximum_filter(dist, size=3) - 1e-6)
    widths = (2 * dist[ridge]).astype(np.float32)
    stroke = float(np.median(widths)) if widths.size else float("nan")
    gradx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3) / 8
    grady = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3) / 8
    grad = cv2.magnitude(gradx, grady)
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8)).astype(bool)
    sharpness = float(np.mean(grad[edge])) if np.any(edge) else float("nan")
    band = (crop > max(15, core + 15)) & (crop < 235) & cv2.dilate(edge.astype(np.uint8), np.ones((5,5), np.uint8)).astype(bool)
    transition = float(np.count_nonzero(band) / max(np.count_nonzero(edge), 1))
    return dict(white=white, black=core, stroke=stroke, edge=sharpness, transition=transition)


def richardson_lucy(img: np.ndarray, sigma: float = 1.35, iterations: int = 7):
    src = np.clip(img.astype(np.float32) / 255, 0.002, 1)
    estimate = src.copy()
    kernel = cv2.getGaussianKernel(9, sigma)
    psf = (kernel @ kernel.T).astype(np.float32)
    for _ in range(iterations):
        blurred = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        ratio = np.clip(src / np.maximum(blurred, 0.01), 0.6, 1.4)
        estimate *= cv2.filter2D(ratio, -1, psf, borderType=cv2.BORDER_REFLECT)
        np.clip(estimate, 0.002, 1, out=estimate)
    return estimate * 255


def sauvola_soft(gray: np.ndarray, bias: float, faint_mode: int, target_black: float):
    src = gray.astype(np.float32)
    mean = cv2.boxFilter(src, -1, (79, 79), borderType=cv2.BORDER_REFLECT)
    sqmean = cv2.boxFilter(src * src, -1, (79, 79), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sqmean - mean * mean, 0))
    # Faint scans have weak preprinted labels, so its local threshold is closer to paper white.
    kval = 0.034 if faint_mode else 0.065
    threshold = mean * (1 + kval * (std / 128 - 1)) + bias
    # Suppress nearly uniform paper pixels, but allow faint local letters.
    local_contrast = mean - src
    min_contrast = 6.0 if faint_mode else 4.5
    t = np.clip((threshold - src) / 3.0, -12, 12)
    ink = 1 / (1 + np.exp(-t))
    gate = np.clip((local_contrast - min_contrast) / (2.5 if faint_mode else 4.5), 0, 1)
    ink *= gate
    return np.clip(255 - ink * (255 - target_black), 0, 255).astype(np.uint8)


def reconstruct_tile(gray: np.ndarray, faint_mode: int, target_black: float, bias: float):
    up = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LANCZOS4)
    deconv = richardson_lucy(up)
    soft = sauvola_soft(deconv, bias, faint_mode, target_black)
    return soft


def trial_bias(gray: np.ndarray, faint_mode: int, target: float, target_black: float):
    h, w = gray.shape
    # Text-bearing central crop for a cheap closed-loop adjustment.
    crop = gray[h * 3 // 10:h * 6 // 10, w * 2 // 10:w * 6 // 10]
    sample = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LANCZOS4)
    deconv = richardson_lucy(sample)
    bias = 0.0
    history = []
    for _ in range(3):
        out = sauvola_soft(deconv, bias, faint_mode, target_black)
        down = cv2.resize(out, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)
        width = page_metrics(down)["stroke"]
        history.append((round(bias, 2), round(width, 3) if np.isfinite(width) else None))
        if not np.isfinite(width) or abs(width / target - 1) <= 0.12:
            break
        bias += 2.0 if width < target else -2.0
    return bias, history


def clean_isolated_dust(tile: np.ndarray):
    ink = (tile < 170).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n <= 1:
        return tile
    large = np.zeros(n, np.uint8)
    large[stats[:, cv2.CC_STAT_AREA] >= 50] = 1
    large[0] = 0
    near_large = cv2.dilate(large[labels], np.ones((45, 45), np.uint8)).astype(bool)
    small = np.zeros(n, np.uint8)
    small[stats[:, cv2.CC_STAT_AREA] <= 12] = 1
    small[0] = 0
    discard = small[labels].astype(bool) & ~near_large
    cleaned = tile.copy()
    cleaned[discard] = 255
    return cleaned


def match_stroke_width(gray: np.ndarray, target: float):
    history = []
    result = gray.copy()
    for _ in range(3):
        width = page_metrics(result)["stroke"]
        history.append(round(width, 3) if np.isfinite(width) else None)
        if not np.isfinite(width) or abs(width / target - 1) <= 0.12:
            break
        ink = 255 - result
        if width < target:
            ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
        else:
            ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
        result = 255 - ink
    return result, history

def rebuild_page(gray: np.ndarray, faint_mode: int, target_width: float, target_black: float):
    bias, history = trial_bias(gray, faint_mode, target_width, target_black)
    h, w = gray.shape
    out = np.empty((h, w), np.uint8)
    # Overlap prevents tile seams from box filtering and RL.
    tile_size, halo = 640, 72
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            y0, x0 = max(0, y - halo), max(0, x - halo)
            y1, x1 = min(h, y + tile_size + halo), min(w, x + tile_size + halo)
            patch = gray[y0:y1, x0:x1]
            high = reconstruct_tile(patch, faint_mode, target_black, bias)
            high = clean_isolated_dust(high)
            high = cv2.GaussianBlur(high, (0, 0), 0.6)
            low = cv2.resize(high, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_AREA)
            yy, xx = y - y0, x - x0
            th, tw = min(tile_size, h-y), min(tile_size, w-x)
            out[y:y+th, x:x+tw] = low[yy:yy+th, xx:xx+tw]
    out, width_history = match_stroke_width(out, target_width)
    return out, history + [("full_page", width_history)]



def spectral_layers(rgb: np.ndarray, color_od: np.ndarray,
                    red_seed: np.ndarray, blue_mask: np.ndarray):
    c = color_od.astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r,g,b = [rgb[:,:,k].astype(np.int16) for k in range(3)]
    red_evidence = (((hsv[:,:,0]<=16)|(hsv[:,:,0]>=155))&
                    (hsv[:,:,1]>5)&(r>g+2)&(r>b+1))
    red_conf = np.clip((r-g-2).astype(np.float32)/7,0,1)
    red_conf *= np.clip((hsv[:,:,1].astype(np.float32)-5)/7,0,1)
    red_conf *= red_evidence.astype(np.float32)
    red_conf = cv2.GaussianBlur(red_conf,(0,0),.65)
    red_conf = np.clip(red_conf,0,1)
    red_scalar = np.maximum(c[:,:,1]-c[:,:,0],0)*red_conf
    red_scalar = np.where(red_scalar>.004,red_scalar,0).astype(np.float32)

    # Differential absorption of blue ink: red channel absorbs more than blue.
    blue_scalar = np.maximum(c[:,:,0]-c[:,:,2],0)
    blue_scalar *= blue_mask.astype(np.float32)
    # Preserve local blue-ink texture and source hue by retaining its OD vector.
    blue_od = np.where(blue_mask[:,:,None],c,0).astype(np.float32)
    return red_scalar, blue_od, red_conf


def enhance_red(red: np.ndarray, conf: np.ndarray, gamma: float, gain: float):
    blur = cv2.GaussianBlur(red,(0,0),1.35)
    sharp = np.maximum(red + 1.05*(red-blur),0)
    # Limit edge overshoot to avoid ringing on fine stamp codes.
    sharp = np.minimum(sharp,np.maximum(red*1.45,red+.09))
    samples = red[(red>.02)&(conf>.35)]
    scale = float(np.percentile(samples,90)) if samples.size else .55
    scale = float(np.clip(scale,.22,1.1))
    norm = np.clip(sharp/scale,0,4)
    boosted = scale*gain*np.power(norm,gamma)
    boosted = np.minimum(boosted,1.72)
    boosted = np.minimum(boosted,np.maximum(red*2.35,red+.24))
    # Keep the natural subpixel variation instead of hard thresholding.
    return boosted.astype(np.float32),scale


def light_handwriting(od: np.ndarray, mask: np.ndarray):
    blur = cv2.GaussianBlur(od,(0,0),.9)
    boosted = np.clip(1.18*od + .18*(od-blur),0,6)
    return np.where(mask,boosted,0).astype(np.float32)




def detect_faint_mode(gray: np.ndarray) -> bool:
    dark = np.count_nonzero(gray < 100)
    weak = np.count_nonzero((gray >= 100) & (gray < 225))
    return bool(weak > max(3*dark, gray.size*.004))


def blue_mask_auto(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r,g,b = [rgb[:,:,i].astype(np.int16) for i in range(3)]
    seed = ((hsv[:,:,0]>=88)&(hsv[:,:,0]<=142)&(hsv[:,:,1]>10)&
            (b>np.maximum(r,g)+3))
    return cv2.dilate(seed.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)


def black_handwriting_auto(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Protect only large neutral connected strokes; avoid labeling ordinary type."""
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    chroma = np.maximum(abs(lab[:,:,1].astype(np.int16)-128),
                        abs(lab[:,:,2].astype(np.int16)-128))
    dark = ((gray<185)&(chroma<18)).astype(np.uint8)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(dark,8)
    chosen = np.zeros(n,np.uint8)
    for j in range(1,n):
        area = stats[j,cv2.CC_STAT_AREA]
        bw = stats[j,cv2.CC_STAT_WIDTH]
        bh = stats[j,cv2.CC_STAT_HEIGHT]
        if area>120 and (bw>110 or bh>110) and max(bw,bh)>2.4*max(1,min(bw,bh)):
            chosen[j]=1
    return cv2.dilate(chosen[labels],np.ones((3,3),np.uint8)).astype(bool)


def compose_layers(rgb: np.ndarray, gray: np.ndarray, rebuilt: np.ndarray,
                   color_od: np.ndarray, red_seed: np.ndarray, blue_seed: np.ndarray,
                   gamma: float, gain: float) -> tuple[np.ndarray, dict]:
    black_orig = -np.log(np.clip(gray.astype(np.float32)/255,EPS,1))
    black_new = -np.log(np.clip(rebuilt.astype(np.float32)/255,EPS,1))
    blue = blue_mask_auto(rgb) | blue_seed
    hand = black_handwriting_auto(rgb,gray) & ~blue
    red,blue_od,red_conf = spectral_layers(rgb,color_od,red_seed,blue)
    red_new,scale = enhance_red(red,red_conf,gamma,gain)
    # Suppress faint red residue in the black layer while keeping dark overprinted type.
    residual = np.clip((black_orig-.25)/.12,0,1)
    rr=rgb[:,:,0].astype(np.float32)
    gg=rgb[:,:,1].astype(np.float32)
    black_guard=np.clip((80-(rr-gg))/50,0,1)*np.clip((210-rr)/60,0,1)
    red_neighborhood = cv2.dilate((red_conf>.22).astype(np.uint8),
                                  np.ones((3,3),np.uint8)).astype(bool)
    black_new = np.where(red_neighborhood,black_new*residual*black_guard,black_new)
    red_only = red_conf*np.clip((rgb[:,:,0].astype(np.float32)-130)/50,0,1)
    black_new *= (1-red_only)
    black_new[blue] = 0
    black_new = np.where(hand,light_handwriting(black_orig,hand),black_new)
    red_vector = np.array([.065,1.065,.99],np.float32)
    d_red = red_new[:,:,None]*red_vector[None,None,:]
    d_blue = np.stack([light_handwriting(blue_od[:,:,c],blue) for c in range(3)],axis=2)
    other = color_od.astype(np.float32)
    other *= (1-red_conf)[:,:,None]*(~blue)[:,:,None]
    other[other<.018] = 0
    total = black_new[:,:,None] + d_red + d_blue + other
    out = np.clip(255*np.exp(-total),0,255).astype(np.uint8)
    out[np.all(out>=248,axis=2)] = 255
    return out, {"red_pixels":int(np.count_nonzero(red>.02)),
                 "blue_pixels":int(np.count_nonzero(blue)),
                 "hand_pixels":int(np.count_nonzero(hand)),
                 "red_scale":scale}


def enhance(rgb: np.ndarray, target_width: float, target_black: float,
            gamma: float, gain: float) -> tuple[np.ndarray, dict]:
    gray,color,red,blue,k,samples = unmix(rgb,False)
    faint = detect_faint_mode(gray)
    gray,color,red,blue,k,samples = unmix(rgb,faint)
    if faint:
        gray = cv2.bilateralFilter(gray,d=5,sigmaColor=8,sigmaSpace=2)
    rebuilt,history = rebuild_page(gray,faint,target_width,target_black)
    result,extra = compose_layers(rgb,gray,rebuilt,color,red,blue,gamma,gain)
    metrics = page_metrics(rebuilt)
    return result, {"faint_mode":faint,"k":k,"red_fit_samples":samples,
                    "black_p10":metrics["black"],"stroke_px":metrics["stroke"],
                    "loop":history,**extra}


def jpeg444(rgb: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf,format="JPEG",quality=quality,
                              subsampling=0,optimize=True)
    data=buf.getvalue()
    with Image.open(io.BytesIO(data)) as check:
        if JpegImagePlugin.get_sampling(check)!=0:
            raise AssertionError("JPEG must use 4:4:4 (subsampling=0)")
    return data


def parse_pages(value: str, count: int) -> set[int]:
    if value.lower()=="all":
        return set(range(count))
    selected=set()
    for part in value.split(","):
        if not part.strip().isdigit():
            raise ValueError("--pages must be 'all' or comma-separated 1-based numbers")
        number=int(part.strip())
        if number<1 or number>count:
            raise ValueError(f"Page {number} outside 1..{count}")
        selected.add(number-1)
    return selected


def preview_pair(before: np.ndarray, after: np.ndarray, output: Path) -> None:
    # Select a colored-ink or dense-text region from the actual image, not a fixed location.
    h,w=before.shape[:2]
    thumb=cv2.resize(before,(max(1,w//12),max(1,h//12)),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_RGB2HSV)
    red=((hsv[:,:,0]<18)|(hsv[:,:,0]>154))&(hsv[:,:,1]>25)
    if np.count_nonzero(red)>30:
        yy,xx=np.where(red)
        cx,cy=int(np.median(xx))*12,int(np.median(yy))*12
    else:
        gray=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY)
        ink=(gray<180).astype(np.float32)
        density=cv2.GaussianBlur(ink,(0,0),6)
        iy,ix=np.unravel_index(np.argmax(density),density.shape)
        cx,cy=int(ix)*12,int(iy)*12
    cw,ch=min(w,max(220,w//5)),min(h,max(180,h//7))
    x0=int(np.clip(cx-cw//2,0,w-cw))
    y0=int(np.clip(cy-ch//2,0,h-ch))
    a=before[y0:y0+ch,x0:x0+cw]
    b=after[y0:y0+ch,x0:x0+cw]
    a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    b=cv2.resize(b,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    sheet=Image.new("RGB",(a.shape[1]*2,a.shape[0]+30),"white")
    sheet.paste(Image.fromarray(a),(0,30))
    sheet.paste(Image.fromarray(b),(a.shape[1],30))
    draw=ImageDraw.Draw(sheet)
    draw.text((8,8),"ORIGINAL",fill="black")
    draw.text((a.shape[1]+8,8),"ENHANCED",fill="black")
    output.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(output)


def process_image(source: Path, output: Path, args) -> None:
    original=load_rgb(source)
    target_width,target_black=4.0,1.0
    final,metrics=enhance(original,target_width,target_black,args.stamp_gamma,args.stamp_gain)
    output.parent.mkdir(parents=True,exist_ok=True)
    suffix = output.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        output.write_bytes(jpeg444(final,95))
    elif suffix in {".tif", ".tiff"}:
        Image.fromarray(final).save(output,format="TIFF",compression="tiff_lzw")
    elif suffix == ".png":
        Image.fromarray(final).save(output,format="PNG",optimize=True)
    else:
        raise ValueError("Image output must end in .png, .jpg, .jpeg, .tif, or .tiff")
    if args.preview:
        preview_pair(original,final,output.parent/(output.stem+"_preview.png"))
    print(f"{source} -> {output} | {original.shape[1]}x{original.shape[0]} | "
          f"black P10={metrics['black_p10']:.1f}, stroke={metrics['stroke_px']:.2f}px")


def process_pdf(source: Path, output: Path, args) -> None:
    with fitz.open(source) as doc:
        count=len(doc)
        chosen=parse_pages(args.pages,count)
        ref=(args.ref_page-1) if args.ref_page is not None else None
        if ref is not None and not 0<=ref<count:
            raise ValueError(f"--ref-page outside 1..{count}")
        if ref is not None:
            chosen.discard(ref)
            ref_page=doc[ref]
            ref_rgb=as_work_dpi(page_rgb(doc,ref),ref_page.rect.width,ref_page.rect.height)
            ref_metrics=page_metrics(cv2.cvtColor(ref_rgb,cv2.COLOR_RGB2GRAY),ref_rgb)
            target_width=ref_metrics["stroke"]
            target_black=ref_metrics["black"]
            if not np.isfinite(target_width) or not np.isfinite(target_black):
                raise ValueError("Reference page has no measurable black printed text")
            target_black=float(np.clip(target_black,0,15))
            print(f"Reference page {ref+1}: P10={target_black:.1f}, stroke={target_width:.2f}px")
        else:
            target_width,target_black=4.0,1.0
        final={}
        originals={}
        for i in sorted(chosen):
            page=doc[i]
            rgb=as_work_dpi(page_rgb(doc,i),page.rect.width,page.rect.height)
            fixed,metrics=enhance(rgb,target_width,target_black,args.stamp_gamma,args.stamp_gain)
            size=(max(1,round(page.rect.width*args.dpi/72)),
                  max(1,round(page.rect.height*args.dpi/72)))
            final[i]=cv2.resize(fixed,size,interpolation=cv2.INTER_AREA)
            if args.preview:
                originals[i]=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
            print(f"Page {i+1}: {rgb.shape[1]}x{rgb.shape[0]} at 400 DPI -> "
                  f"{size[0]}x{size[1]} at {args.dpi} DPI; "
                  f"black P10={metrics['black_p10']:.1f}, "
                  f"stroke={metrics['stroke_px']:.2f}px; "
                  f"red pixels={metrics['red_pixels']}",flush=True)
        if not final:
            raise ValueError("No pages selected for enhancement")
        limit=int(args.max_mb*1_000_000)
        output.parent.mkdir(parents=True,exist_ok=True)
        selected_quality=None
        for quality in (92,90,88,85,82):
            encoded={i:jpeg444(rgb,quality) for i,rgb in final.items()}
            candidate=fitz.open()
            try:
                for i in range(count):
                    page=doc[i]
                    if i in encoded:
                        p=candidate.new_page(width=page.rect.width,height=page.rect.height)
                        p.insert_image(p.rect,stream=encoded[i],keep_proportion=False)
                    else:
                        candidate.insert_pdf(doc,from_page=i,to_page=i,
                                             links=True,annots=True)
                temp=output.with_name(output.stem+".tmp.pdf")
                candidate.save(temp,garbage=4,deflate=True)
            finally:
                candidate.close()
            size=temp.stat().st_size
            print(f"JPEG {quality} 4:4:4 -> {size:,} bytes",flush=True)
            if size<=limit:
                temp.replace(output)
                selected_quality=quality
                break
            temp.unlink()
        if selected_quality is None:
            raise RuntimeError(f"Target {args.max_mb} MB cannot be met at JPEG quality >=82")
        if ref is not None:
            with fitz.open(output) as check:
                src_streams=[doc.xref_stream(x[0]) for x in doc[ref].get_images(full=True)]
                out_streams=[check.xref_stream(x[0]) for x in check[ref].get_images(full=True)]
                if src_streams!=out_streams or doc[ref].read_contents()!=check[ref].read_contents():
                    raise AssertionError("Reference page streams changed")
        if args.preview:
            for i in sorted(final):
                preview_pair(originals[i],final[i],
                             output.parent/(output.stem+"_preview")/f"page_{i+1}.png")
        print(f"PDF: {output} | {output.stat().st_size/1_000_000:.2f} MB | "
              f"{count} pages | quality={selected_quality} | 4:4:4")


def default_output(source: Path) -> Path:
    ext = source.suffix.lower()
    out_ext = ".pdf" if ext==".pdf" else ".jpg" if ext in {".jpg",".jpeg"} else ".png"
    return source.with_name(source.stem+"_高清版"+out_ext)


def main() -> None:
    p=argparse.ArgumentParser(description="Enhance scanned PDF or images without OCR.")
    p.add_argument("input",type=Path,help="PDF/image file or a folder")
    p.add_argument("-o","--output",type=Path,help="Output file, or output folder in batch mode")
    p.add_argument("--pages",default="all",help="PDF pages, e.g. 1,3,5 or all")
    p.add_argument("--ref-page",type=int,help="1-based reference page; copied unchanged")
    p.add_argument("--dpi",type=int,default=300,help="Output PDF resolution (default 300)")
    p.add_argument("--stamp-gamma",type=float,default=.67)
    p.add_argument("--stamp-gain",type=float,default=1.22)
    p.add_argument("--max-mb",type=float,default=15.0)
    p.add_argument("--preview",action="store_true",help="Save 200%% comparison crops")
    args=p.parse_args()
    if not 150<=args.dpi<=600 or not .3<=args.stamp_gamma<=1.2 or not .5<=args.stamp_gain<=2 or args.max_mb<=0:
        p.error("Invalid dpi, stamp gamma/gain, or max-mb")
    source=args.input.expanduser().resolve()
    if not source.exists():
        p.error(f"Input not found: {source}")
    if source.is_dir():
        outdir=(args.output or source.with_name(source.name+"_高清版")).expanduser().resolve()
        if outdir==source or source in outdir.parents:
            p.error("Batch output must be outside the input folder")
        files=sorted(x for x in source.iterdir() if x.is_file() and x.suffix.lower() in SUPPORTED)
        if not files:
            p.error("No supported files in input folder")
        outdir.mkdir(parents=True,exist_ok=True)
        failures=[]
        for item in files:
            out=outdir/default_output(item).name
            try:
                (process_pdf if item.suffix.lower()==".pdf" else process_image)(item,out,args)
            except Exception as exc:
                failures.append((item.name,str(exc)))
                print(f"FAILED {item.name}: {exc}",flush=True)
        if failures:
            raise SystemExit(f"{len(failures)} of {len(files)} files failed")
    elif source.suffix.lower() in SUPPORTED:
        output=(args.output or default_output(source)).expanduser().resolve()
        if output==source:
            p.error("Output must differ from input")
        (process_pdf if source.suffix.lower()==".pdf" else process_image)(source,output,args)
    else:
        p.error("Supported: PDF, PNG, JPG, JPEG, TIFF")


if __name__=="__main__":
    main()
