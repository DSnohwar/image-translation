import argparse
import json
import os
import shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError
import time
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from io import BytesIO


# ----------------------------
# Image preprocessing helpers
# ----------------------------

def parse_crop_string(crop_str: str, crop_mode: str = "xyxy") -> Tuple[int, int, int, int]:
    """Parse crop string into (x1, y1, x2, y2) coordinates.
    
    Args:
        crop_str: Comma-separated coordinates "x1,y1,x2,y2" or "x,y,w,h"
        crop_mode: "xyxy" for absolute coordinates or "xywh" for x,y,width,height
    
    Returns:
        Tuple of (x1, y1, x2, y2) absolute coordinates
    """
    try:
        coords = [int(x.strip()) for x in crop_str.split(',')]
        if len(coords) != 4:
            raise ValueError(f"Expected 4 coordinates, got {len(coords)}")
        
        if crop_mode == "xyxy":
            x1, y1, x2, y2 = coords
        elif crop_mode == "xywh":
            x, y, w, h = coords
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            raise ValueError(f"Unknown crop_mode: {crop_mode}")
        
        # Ensure x1 <= x2 and y1 <= y2
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        return x1, y1, x2, y2
    except (ValueError, IndexError) as e:
        raise ValueError(f"Invalid crop string '{crop_str}': {e}")


def crop_image(image_path: str, crop_coords: Tuple[int, int, int, int], output_path: Optional[str] = None) -> str:
    """Crop an image to specified coordinates and save to output path.
    
    Args:
        image_path: Path to input image
        crop_coords: (x1, y1, x2, y2) crop coordinates 
        output_path: Path to save cropped image (optional, defaults to temp file)
    
    Returns:
        Path to cropped image file
    """
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    x1, y1, x2, y2 = crop_coords
    
    # Clamp coordinates to image bounds
    x1 = max(0, min(x1, W))
    y1 = max(0, min(y1, H))
    x2 = max(x1, min(x2, W))
    y2 = max(y1, min(y2, H))
    
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid crop region: ({x1},{y1},{x2},{y2}) on {W}x{H} image")
    
    print(f"[INFO] Cropping image from {W}x{H} to region ({x1},{y1},{x2},{y2}) = {x2-x1}x{y2-y1}")
    
    cropped = img.crop((x1, y1, x2, y2))
    
    if output_path is None:
        base_name = Path(image_path).stem
        output_path = f"crop_{base_name}_{x1}_{y1}_{x2}_{y2}.png"
    
    cropped.save(output_path)
    return output_path


def place_crop_on_original(
    original_image_path: str,
    translated_crop_path: str,
    crop_coords: Tuple[int, int, int, int],
    output_path: str
) -> str:
    """Place a translated crop back onto the original image.
    
    Args:
        original_image_path: Path to original full image
        translated_crop_path: Path to translated crop image
        crop_coords: (x1, y1, x2, y2) coordinates where crop was taken from
        output_path: Path to save final composite image
    
    Returns:
        Path to final composite image
    """
    print(f"[INFO] Compositing translated crop back onto original image...")
    
    original = Image.open(original_image_path).convert("RGB")
    crop_translated = Image.open(translated_crop_path).convert("RGB")
    
    # Create copy of original to modify
    result = original.copy()
    
    x1, y1, x2, y2 = crop_coords
    expected_crop_size = (x2 - x1, y2 - y1)
    
    # Ensure crop image matches expected size
    if crop_translated.size != expected_crop_size:
        print(f"[INFO] Resizing translated crop from {crop_translated.size} to {expected_crop_size}")
        crop_translated = crop_translated.resize(expected_crop_size, Image.Resampling.LANCZOS)
    
    # Paste the translated crop back onto the original
    result.paste(crop_translated, (x1, y1))
    result.save(output_path)
    
    print(f"[OK] Saved final composite image: {output_path}")
    return output_path


def adjust_boxes_for_crop(boxes_data: List[Dict], crop_coords: Tuple[int, int, int, int]) -> List[Dict]:
    """Adjust bounding box coordinates after cropping.
    
    This function is designed for boxes that have already been scaled to pixel coordinates.
    Boxes that fall outside the crop region are filtered out.
    Remaining boxes have their coordinates adjusted relative to the crop origin.
    
    Args:
        boxes_data: List of dicts with 'box_2d' key containing [ymin,xmin,ymax,xmax] in pixels
        crop_coords: (x1, y1, x2, y2) crop coordinates used
    
    Returns:
        Filtered and adjusted list of boxes
    """
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_coords
    adjusted_boxes = []
    
    for item in boxes_data:
        box_2d = item.get('box_2d')
        if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
            continue
            
        ymin, xmin, ymax, xmax = box_2d
        
        # Check if box intersects with crop region
        if xmax <= crop_x1 or xmin >= crop_x2 or ymax <= crop_y1 or ymin >= crop_y2:
            # Box is completely outside crop region
            continue
        
        # Adjust coordinates relative to crop origin
        adj_ymin = ymin - crop_y1
        adj_xmin = xmin - crop_x1  
        adj_ymax = ymax - crop_y1
        adj_xmax = xmax - crop_x1
        
        # Clamp to crop bounds
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        adj_ymin = max(0, adj_ymin)
        adj_xmin = max(0, adj_xmin)
        adj_ymax = min(crop_h, adj_ymax)
        adj_xmax = min(crop_w, adj_xmax)
        
        # Skip boxes that become too small after clipping
        if adj_xmax - adj_xmin < 2 or adj_ymax - adj_ymin < 2:
            continue
            
        # Create adjusted item
        adjusted_item = item.copy()
        adjusted_item['box_2d'] = [adj_ymin, adj_xmin, adj_ymax, adj_xmax]
        
        # Also adjust the 'box' field if present (for pixel coordinates [x1,y1,x2,y2])
        if 'box' in item and isinstance(item['box'], (list, tuple)) and len(item['box']) == 4:
            orig_x1, orig_y1, orig_x2, orig_y2 = item['box']
            new_x1 = max(0, orig_x1 - crop_x1)
            new_y1 = max(0, orig_y1 - crop_y1)
            new_x2 = min(crop_w, orig_x2 - crop_x1)
            new_y2 = min(crop_h, orig_y2 - crop_y1)
            adjusted_item['box'] = [new_x1, new_y1, new_x2, new_y2]
        
        adjusted_boxes.append(adjusted_item)
    
    print(f"[INFO] Crop adjustment: {len(boxes_data)} original boxes -> {len(adjusted_boxes)} boxes in crop region")
    return adjusted_boxes


# ----------------------------
# Gemini client + configuration
# ----------------------------

def get_gemini_client() -> genai.Client:
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("gemini_api_key")
        or os.getenv("GEMINI_KEY")
    )
    if not api_key:
        raise RuntimeError("Gemini API key not found. Set GEMINI_API_KEY in .env")
    return genai.Client(api_key=api_key)


# ----------------------------
# Geometry helpers (debug notebook compatible)
# ----------------------------

def _scale_box2d_to_pixels(box2d: Sequence[float | int], W: int, H: int) -> Tuple[int, int, int, int, int, int, int, int]:
    """Scale [ymin,xmin,ymax,xmax] that may be in [0..1], [0..100], or [0..1000] to pixel [x1,y1,x2,y2].
    Returns (abs_x1,abs_y1,abs_x2,abs_y2,ymin,xmin,ymax,xmax) with the last four ints clamped to [0..1000].
    Matches the logic used in the debug notebook.
    """
    ymin, xmin, ymax, xmax = box2d
    maxv = max(float(ymin), float(xmin), float(ymax), float(xmax))
    if maxv <= 1.0:
        scale = 1.0
    elif maxv <= 100.0:
        scale = 100.0
    else:
        scale = 1000.0
    abs_y1 = int(round((float(ymin) / scale) * H))
    abs_x1 = int(round((float(xmin) / scale) * W))
    abs_y2 = int(round((float(ymax) / scale) * H))
    abs_x2 = int(round((float(xmax) / scale) * W))

    def clamp1000(v: float) -> int:
        return int(max(0, min(1000, round(v if scale == 1000.0 else (v / scale) * 1000))))

    ymin_i = clamp1000(float(ymin))
    xmin_i = clamp1000(float(xmin))
    ymax_i = clamp1000(float(ymax))
    xmax_i = clamp1000(float(xmax))
    return abs_x1, abs_y1, abs_x2, abs_y2, ymin_i, xmin_i, ymax_i, xmax_i


def clamp_box(x1: int, y1: int, x2: int, y2: int, W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(W - 1, x1))
    y1 = max(0, min(H - 1, y1))
    x2 = max(0, min(W - 1, x2))
    y2 = max(0, min(H - 1, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def expand_box(x1: int, y1: int, x2: int, y2: int, px: int, W: int, H: int) -> Tuple[int, int, int, int]:
    return clamp_box(x1 - px, y1 - px, x2 + px, y2 + px, W, H)


def paint_mask_for_boxes(boxes: List[Tuple[int, int, int, int]], size: Tuple[int, int]) -> Image.Image:
    mask = Image.new('L', size, 0)
    draw_m = ImageDraw.Draw(mask)
    for (x1, y1, x2, y2) in boxes:
        draw_m.rectangle([x1, y1, x2, y2], fill=255)
    return mask


def inpaint_like_fill(src: Image.Image, mask: Image.Image) -> Image.Image:
    """Simple local cleaning: blur the source and composite under masked text regions."""
    blurred = src.filter(ImageFilter.GaussianBlur(radius=8))
    # Use mask as the region to replace
    result = Image.composite(blurred, src, mask)
    return result


# ----------------------------
# Fonts and drawing helpers
# ----------------------------

def _try_load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and Path(font_path).exists():
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
    # Fallbacks
    for name in [
        "NotoSans-Regular.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
        "Arial.ttf",
    ]:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def resolve_font_for_language(lang: str, fonts_dir: Optional[str]) -> Optional[str]:
    """Resolve a usable font path for the target language.
    Searches recursively in --fonts_dir, ./fonts, then Windows Fonts. Prefers Noto; falls back to OS fonts.
    """
    candidates_by_lang: Dict[str, List[str]] = {
        # Hindi and Marathi (Devanagari) - match your folder structure
        "hi": [
            "NotoSansDevanagari-Regular.ttf",
            "NotoSansDevanagari-VariableFont_wdth,wght.ttf",
            "NotoSerifDevanagari-Regular.ttf",
        ],
        "mr": [
            "NotoSansDevanagari-Regular.ttf", 
            "NotoSansDevanagari-VariableFont_wdth,wght.ttf",
            "NotoSerifDevanagari-Regular.ttf",
        ],
        # Gujarati
        "gu": [
            "NotoSansGujarati-Regular.ttf",
            "NotoSansGujarati-VariableFont_wdth,wght.ttf",
        ],
        # Telugu
        "tel": [
            "NotoSansTelugu-Regular.ttf",
            "NotoSansTelugu-VariableFont_wdth,wght.ttf",
        ],
    }
    local_dirs: List[Path] = []
    if fonts_dir:
        local_dirs.append(Path(fonts_dir))
    local_dirs.append(Path("fonts"))
    win_fonts = Path(os.environ.get("WINDIR", r"C:\\Windows")) / "Fonts"

    names = candidates_by_lang.get(lang, [])
    # Phase 1: direct names in local dirs only
    for base in [p for p in local_dirs if p.exists()]:
        for name in names:
            p = base / name
            if p.exists():
                return str(p)
    # Phase 2: recursive exact filename search in local dirs
    for base in [p for p in local_dirs if p.exists()]:
        try:
            for root, _, files in os.walk(base):
                for name in names:
                    if name in files:
                        return str(Path(root) / name)
        except Exception:
            pass
    # Phase 3: heuristic search by substrings in local dirs (prefer static subfolders)
    substrings_by_lang: Dict[str, List[str]] = {
        "hi": ["devanagari", "notosansdevanagari"],
        "mr": ["devanagari", "notosansdevanagari"], 
        "gu": ["gujarati", "notosansgujarati"],
        "tel": ["telugu", "notosanstelugu"],
    }
    subs = [s.lower() for s in substrings_by_lang.get(lang, [])]
    for base in [p for p in local_dirs if p.exists()]:
        try:
            static_candidate = None
            any_candidate = None
            for root, _, files in os.walk(base):
                lroot = root.lower()
                for fn in files:
                    lfn = fn.lower()
                    if not lfn.endswith('.ttf'):
                        continue
                    if any(s in lfn for s in subs):
                        candidate_path = str(Path(root) / fn)
                        any_candidate = any_candidate or candidate_path
                        if 'static' in lroot:
                            static_candidate = static_candidate or candidate_path
            if static_candidate:
                return static_candidate
            if any_candidate:
                return any_candidate
        except Exception:
            pass
    # Phase 4: fallback to Windows fonts folder
    for name in names:
        p = win_fonts / name
        if p.exists():
            return str(p)
    return None


def _measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    w = int(box[2] - box[0])
    h = int(box[3] - box[1])
    return w, h


def fit_font_size_height_only(text: str, font_path: Optional[str], box_h: int, start_size: Optional[int] = None) -> Tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, int, Tuple[int, int]]:
    """Fit font size based only on height constraint, ignoring width.
    
    This ensures consistent font sizes for text with similar bbox heights,
    regardless of bbox width variations.
    """
    img = Image.new("RGB", (1000, max(10, box_h)), (0, 0, 0))  # Large width to avoid width constraints
    draw = ImageDraw.Draw(img)
    max_size = int(max(8, box_h))
    size = min(max_size, start_size or max_size)
    
    while size >= 6:
        font = _try_load_font(font_path, size)
        w, h = _measure_text(draw, text, font)
        if h <= (box_h):  # Only check height constraint
            return font, size, (w, h)
        size -= 1
    
    # Fallback to minimum size
    font = _try_load_font(font_path, 6)
    w, h = _measure_text(draw, text, font)
    return font, 6, (w, h)


def _estimate_font_size_from_bbox_height(bbox_height: int) -> int:
    """Estimate font size based on bounding box height with ranges shifted towards larger fonts.
    
    Maps bbox heights to standard font sizes (8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 48, 60, 72)
    with overlapping ranges adjusted so that a given bbox height is more likely to be classified as a larger font size.
    
    Args:
        bbox_height: Height of the bounding box in pixels
        
    Returns:
        Standard font size (int)
    """
    # Standard font sizes
    standard_sizes = [8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 48, 60, 72]
    
    # Shifted height ranges towards larger fonts
    size_ranges = [
        (0, 11, 12),      # Tiny text treated as small text
        (10, 16, 14),     # Small text treated as slightly bigger
        (15, 21, 16),     # Normal text treated as slightly bigger
        (20, 26, 18),     # Normal text treated as larger
        (25, 32, 20),     # Medium text treated as bigger
        (30, 38, 24),     # Large text treated as even bigger
        (36, 45, 28),     # Larger text
        (44, 54, 32),     # Headers treated as bigger
        (52, 64, 36),     # Large headers treated as bigger
        (60, 74, 48),     # Very large headers treated as huge
        (70, 88, 60),     # Huge text treated as very huge
        (85, 110, 72),    # Display text treated as max size
        (105, 140, 84),   # Extra-large display treated as above max
    ]
    
    # Match bbox height to a larger font size where applicable
    for min_height, max_height, font_size in size_ranges:
        if min_height <= bbox_height <= max_height:
            return font_size
    
    # Fallbacks
    if bbox_height > 140:
        return 72
    return 8


def _group_similar_bbox_heights(dets_pixels: List[Dict], height_tolerance: int = 2) -> Dict[int, int]:
    """Group bounding boxes with similar heights and assign them standard font sizes.
    
    This helps handle inconsistency in LLM-detected bbox heights by clustering
    similar heights together and assigning them the same font size.
    
    Args:
        dets_pixels: List of detection dictionaries with 'box' key
        height_tolerance: Tolerance in pixels for grouping similar heights
        
    Returns:
        Dictionary mapping bbox_height -> standard_font_size
    """
    from collections import defaultdict
    
    # Extract all bbox heights
    heights = []
    for d in dets_pixels:
        box = d.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x1, y1, x2, y2 = [int(v) for v in box]
            height = abs(y2 - y1)
            if height > 0:
                heights.append(height)
    
    if not heights:
        return {}
    
    # Group similar heights together
    height_groups = []
    heights_sorted = sorted(set(heights))
    
    current_group = [heights_sorted[0]]
    for i in range(1, len(heights_sorted)):
        if heights_sorted[i] - current_group[-1] <= height_tolerance:
            current_group.append(heights_sorted[i])
        else:
            height_groups.append(current_group)
            current_group = [heights_sorted[i]]
    height_groups.append(current_group)
    
    # Assign standard font sizes to each group
    height_to_font_size = {}
    for group in height_groups:
        # Use the median height of the group to determine font size
        median_height = group[len(group) // 2]
        standard_font_size = _estimate_font_size_from_bbox_height(median_height)
        
        # Assign this font size to all heights in the group
        for height in group:
            height_to_font_size[height] = standard_font_size
    
    return height_to_font_size


def _get_text_color_from_edges(img: Image.Image, box: List[int]) -> Tuple[int, int, int]:
    """Extract text color by analyzing edge pixels which are more likely to be text."""
    from collections import Counter
    
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)
    
    crop = img.crop((x1, y1, x2, y2))
    if crop.mode != 'RGB':
        crop = crop.convert('RGB')
    
    # Get edge pixels (border pixels are more likely to be text)
    width, height = crop.size
    edge_pixels = []
    
    # Sample from center area to avoid pure background
    center_x_start = width // 4
    center_x_end = 3 * width // 4
    center_y_start = height // 4
    center_y_end = 3 * height // 4
    
    for y in range(center_y_start, center_y_end):
        for x in range(center_x_start, center_x_end):
            if 0 <= x < width and 0 <= y < height:
                pixel = crop.getpixel((x, y))
                if isinstance(pixel, tuple) and len(pixel) >= 3:
                    edge_pixels.append(pixel)
    
    if not edge_pixels:
        return (0, 0, 0)
    
    # Quantize colors and find the darkest common color
    def quantize_color(rgb: Tuple[int, int, int], factor: int = 32) -> Tuple[int, int, int]:
        r, g, b = rgb
        return ((r // factor) * factor, (g // factor) * factor, (b // factor) * factor)
    
    quantized_pixels = [quantize_color(px) for px in edge_pixels]
    color_counts = Counter(quantized_pixels)
    most_common = color_counts.most_common(3)
    
    # Find the darkest color among the most common
    darkest_color = min(most_common, key=lambda x: 0.2126 * x[0][0] + 0.7152 * x[0][1] + 0.0722 * x[0][2])
    return darkest_color[0]


def _get_majority_color(img: Image.Image, box: List[int]) -> Tuple[int, int, int]:
    from collections import Counter

    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)

    crop = img.crop((x1, y1, x2, y2))
    if crop.mode != 'RGB':
        crop = crop.convert('RGB')
    pixels = list(crop.getdata())
    if len(pixels) <= 1:
        px = pixels[0] if pixels else (0, 0, 0)
        return px

    def quantize_color(rgb, factor=32):
        r, g, b = rgb
        return ((r // factor) * factor, (g // factor) * factor, (b // factor) * factor)

    quantized_pixels = [quantize_color(px) for px in pixels if isinstance(px, tuple) and len(px) >= 3]
    color_counts = Counter(quantized_pixels)
    most_common = color_counts.most_common(5)
    return most_common[0][0]

def save_boxes_debug_vis(image_path: str, dets: List[Dict], out_path: str) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for idx, d in enumerate(dets):
        b = d.get("box")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        try:
            x1, y1, x2, y2 = [int(v) for v in b]
        except Exception:
            continue
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        try:
            draw.text((x1 + 2, y1 + 2), str(idx + 1), fill=(255, 0, 0))
        except Exception:
            pass
    img.save(out_path)


# ----------------------------
# OCR, style estimation, and translation (text-only with numeral consistency)
# ----------------------------

def gemini_ocr_with_boxes(client: genai.Client, image_path: str, model_name: str) -> List[Dict]:
    """Return [{text, box_2d:[ymin,xmin,ymax,xmax]}], normalized ideally to 0..1000 grid."""
    img = Image.open(image_path)
    prompt = (
        "Extract all visible printed natural-language text and numeric labels from this image.\n"
        "Exclude mathematical symbols/operators and equations entirely (e.g., +, -, ×, ÷, =, %, <, >, ^, √, ∑, π).\n"
        "For each remaining item, return only JSON: a list like\n"
        "[ {\\\"text\\\": string, \\\"box_2d\\\": [ymin,xmin,ymax,xmax]} , ... ]."
    )
    config = types.GenerateContentConfig(response_mime_type="application/json")
    resp = client.models.generate_content(model=model_name, contents=[img, prompt], config=config)
    raw = getattr(resp, "text", "").strip()
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("Expected a list")
    except Exception:
        # Fallback to empty list if parsing fails
        items = []
    return items


def gemini_ocr_with_boxes_style(client: genai.Client, image_path: str, model_name: str) -> List[Dict]:
    """Return list of {text, box_2d:[ymin,xmin,ymax,xmax], style{font_size_px:int,color_rgb:[r,g,b]}} on 0..1000 grid."""
    img = Image.open(image_path)
    prompt = (
        "Extract all visible printed natural-language text and numeric labels from this image.\n"
        "Exclude mathematical symbols/operators and equations entirely (e.g., +, -, ×, ÷, =, %, <, >, ^, √, ∑, π).\n"
        "For each remaining item, return ONLY JSON: a list like\n"
        "[{\\\"text\\\": string, \\\"box_2d\\\": [ymin,xmin,ymax,xmax], \\\"style\\\": {\\\"font_size_px\\\": int, \\\"color_rgb\\\": [r,g,b]}} , ...].\n"
        "All coordinates in box_2d must be normalized to the 0–1000 grid (integers)."
    )
    config = types.GenerateContentConfig(response_mime_type="application/json")
    resp = client.models.generate_content(model=model_name, contents=[img, prompt], config=config)
    raw = getattr(resp, "text", "").strip()
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("Expected a list")
    except Exception:
        items = []
    return items

def rescale_boxes_to_pixels(items: List[Dict], image_path: str) -> List[Dict]:
    img = Image.open(image_path)
    W, H = img.size
    out: List[Dict] = []
    for it in items:
        text = str(it.get("text", "")).strip()
        box2d = it.get("box_2d")
        if not text or not isinstance(box2d, (list, tuple)) or len(box2d) != 4:
            continue
        abs_x1, abs_y1, abs_x2, abs_y2, ymin, xmin, ymax, xmax = _scale_box2d_to_pixels(box2d, W, H)
        abs_x1, abs_y1, abs_x2, abs_y2 = clamp_box(abs_x1, abs_y1, abs_x2, abs_y2, W, H)
        if abs_x2 <= abs_x1 or abs_y2 <= abs_y1:
            continue
        out.append({
            "text": text,
            "box": [abs_x1, abs_y1, abs_x2, abs_y2],
            "box_2d": [ymin, xmin, ymax, xmax],
        })
    return out


def gemini_estimate_styles(
    client: genai.Client,
    image_path: str,
    items_1000: List[Dict],
    model_name: str,
) -> List[Dict]:
    """Ask Gemini to estimate style (font_size_px, color_rgb) for each OCR item. Returns list aligned to input order.
    Does NOT translate text.
    
    NOTE: This function is only used when --llm_color flag is specified.
    By default, the system uses programmatic majority color detection via _get_majority_color().
    """
    img = Image.open(image_path)
    minimal = []
    for it in items_1000:
        t = str(it.get("text", "")).strip()
        b2d = it.get("box_2d")
        if not t or not isinstance(b2d, (list, tuple)) or len(b2d) != 4:
            continue
        minimal.append({"text": t, "box_2d": b2d})
    if not minimal:
        return []
    meta_json = json.dumps(minimal, ensure_ascii=False)
    json_part = types.Part.from_bytes(data=meta_json.encode("utf-8"), mime_type="application/json")
    prompt = (
        "For each item, estimate typography style from the image. Return ONLY JSON: a list matching input order with objects:\n"
        "{\"box_2d\": [ymin,xmin,ymax,xmax], \"style\": {\"font_size_px\": int, \"color_rgb\": [r,g,b]}}\n"
        "Use integer font_size_px approximating the original visual size."
    )
    config = types.GenerateContentConfig(response_mime_type="application/json")
    try:
        resp = client.models.generate_content(model=model_name, contents=[img, json_part, prompt], config=config)
        raw = getattr(resp, "text", "").strip()
        items = json.loads(raw)
        if not isinstance(items, list):
            return []
        return items
    except Exception:
        return []


def _digit_map_for_lang(lang: str) -> Dict[str, str]:
    maps = {
        # Devanagari (Hindi/Marathi)
        "hi": "०१२३४५६७८९",
        "mr": "०१२३४५६७८९",
        # Gujarati
        "gu": "૦૧૨૩૪૫૬૭૮૯",
        # Telugu
        "tel": "౦౧౨౩౪౫౬౭౮౯",
    }
    s = maps.get(lang)
    if not s:
        return {}
    return {str(i): s[i] for i in range(10)}


def _convert_ascii_digits(text: str, lang: str) -> str:
    table = _digit_map_for_lang(lang)
    if not table:
        return text
    return "".join(table.get(ch, ch) for ch in text)


def _translate_texts_textonly(client: genai.Client, items_1000: List[Dict], target_lang: str, model_name: str) -> List[Dict]:
    outputs: List[Dict] = []
    for it in items_1000:
        src = (it.get("text") or "").strip()
        b2d = it.get("box_2d")
        if not isinstance(b2d, (list, tuple)) or len(b2d) != 4:
            continue
        prompt = (
            f"Translate the following to language code '{target_lang}'.\n"
            "Rules:\n"
            "- Return ONLY the translation (no quotes, no extra words).\n"
            "- Use the target language numeral system for all digits (no Latin digits).\n"
            "- Do NOT use number words; for numbers use digits in the target script.\n"
            "- Do NOT transliterate Latin letters; translate words into the target script.\n"
            f"Text: {src}"
        )
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            translated = getattr(resp, "text", "").strip() or src
        except Exception:
            translated = src
        # Ensure digits are in the target script (consistency pass)
        translated = _convert_ascii_digits(translated, target_lang)
        outputs.append({
            "box_2d": b2d,
            "translated_text": translated,
        })
    return outputs


def gemini_translate_text_only(client: genai.Client, items_1000: List[Dict], target_lang: str, model_name: str) -> List[Dict]:
    return _translate_texts_textonly(client, items_1000, target_lang, model_name)


# ----------------------------
# Cleaning and placement
# ----------------------------

def _to_image_part(image_path: str) -> Tuple[types.Part, str]:
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    ext = Path(image_path).suffix.lower()
    mime = "image/png" if ext in (".png",) else "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    image_part = types.Part.from_bytes(data=img_bytes, mime_type=mime)
    return image_part, mime

def clean_image_with_boxes(image_path: str, dets_pixels: List[Dict], out_path: str, client: genai.Client, image_model: str) -> Optional[str]:
    image_part, _ = _to_image_part(image_path)
    lines = [
        "Remove ONLY the text and numbers within the specified bounding boxes.",
        "Do NOT remove or alter any mathematical symbols, operators, or equations (e.g., +, -, ×, ÷, =, %, <, >, ^, √, ∑, π).",
        "Do NOT change any other pixels. Preserve all shapes, icons, grid lines, and colors outside boxes.",
        "Within each box, inpaint/reconstruct the background to look natural and continuous.",
        "Do not add any new text in this step.",
        "Return the edited image at the EXACT SAME resolution as the input; do NOT crop, pad, or rescale.",
        "Boxes (x1,y1,x2,y2):",
    ]
    for d in dets_pixels:
        b = d.get("box")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in b]
        lines.append(f"- [{x1},{y1},{x2},{y2}]")
    instruction = "\n".join(lines)

    try:
        resp = client.models.generate_content(model=image_model, contents=[image_part, instruction])
        img_out_bytes = None
        for cand in getattr(resp, "candidates", []):
            for part in getattr(cand.content, "parts", []):
                if getattr(part, "inline_data", None) and str(part.inline_data.mime_type).startswith("image/"):
                    img_out_bytes = part.inline_data.data
                    break
            if img_out_bytes:
                break
        if not img_out_bytes:
            return None
        out_img = Image.open(BytesIO(img_out_bytes))
        out_img.save(out_path)
        return out_path
    except Exception:
        return None


def place_translations_programmatically(
    original_image_path: str,
    cleaned_image_path: str,
    dets_pixels: List[Dict],
    translated_items: List[Dict],
    out_path: str,
    *,
    font_ttf: Optional[str] = None,
    target_lang: str,
    fonts_dir: Optional[str] = None,
    use_programmatic_font_size: bool = True,
) -> str:
    base = Image.open(cleaned_image_path).convert("RGBA")
    orig = Image.open(original_image_path).convert("RGB")
    # Ensure same resolution for placement to avoid misalignment
    if base.size != orig.size:
        print(f"[WARN] Clean image size {base.size} differs from original {orig.size}; resizing clean to original for alignment")
        base = base.resize(orig.size, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(base)
    draw = ImageDraw.Draw(base)
    W, H = base.size

    language_font_path = resolve_font_for_language(target_lang, fonts_dir) if not font_ttf else None
    if font_ttf:
        print(f"[INFO] Using override font_ttf: {font_ttf}")
    elif language_font_path:
        print(f"[INFO] Resolved language font for '{target_lang}': {language_font_path}")
    else:
        print(f"[WARN] No language-specific font found for '{target_lang}'; falling back to default fonts")

    # Build dict by normalized box_2d to look up style/translation
    def key_b2d(b2d: Sequence[int | float]) -> Tuple[int, int, int, int]:
        return (int(b2d[0]), int(b2d[1]), int(b2d[2]), int(b2d[3]))

    style_by_b2d: Dict[Tuple[int, int, int, int], Dict] = {}
    text_by_b2d: Dict[Tuple[int, int, int, int], str] = {}
    for t in translated_items:
        b2d = t.get("box_2d")
        if isinstance(b2d, (list, tuple)) and len(b2d) == 4:
            style_by_b2d[key_b2d(b2d)] = t.get("style") or {}
            text_by_b2d[key_b2d(b2d)] = str(t.get("translated_text") or "").strip()
    
    # Pre-compute font size mapping if using programmatic font sizing
    height_to_font_size = {}
    if use_programmatic_font_size:
        height_to_font_size = _group_similar_bbox_heights(dets_pixels)

    for d in dets_pixels:
        b2d = d.get("box_2d")
        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not isinstance(b2d, (list, tuple)):
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, W, H)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        translated_text = text_by_b2d.get(key_b2d(b2d), "")
        if not translated_text:
            continue

        style = style_by_b2d.get(key_b2d(b2d), {})
        
        # Determine font size hint
        font_size_hint = None
        if use_programmatic_font_size:
            # Use programmatic font size estimation based on bbox height
            bbox_height = abs(y2 - y1)
            font_size_hint = height_to_font_size.get(bbox_height)
            if font_size_hint is None:
                # Fallback to individual height estimation if not in group
                font_size_hint = _estimate_font_size_from_bbox_height(bbox_height)
        else:
            # Use LLM-provided font size hint if available
            font_size_hint = style.get("font_size_px") if isinstance(style, dict) else None
        
        # Always use programmatic color detection from the original image
        majority_color = _get_majority_color(orig, [x1, y1, x2, y2])
        color = majority_color

        # Fit font based only on height for consistent sizing
        font, used_size, (tw, th) = fit_font_size_height_only(
            translated_text,
            font_ttf or language_font_path,
            bh,  # Only pass height, not width
            start_size=int(font_size_hint) if isinstance(font_size_hint, (int, float)) else None,
        )

        # Center text in box (both axes). Prefer anchor "mm" for exact centering.
        cx, cy = x1 + bw // 2, y1 + bh // 2
        try:
            draw.text((cx, cy), translated_text, font=font, fill=color, anchor="mm", stroke_width=1.5, stroke_fill=(0, 0, 0))
        except TypeError:
            # Fallback when Pillow doesn't support anchor
            # Recompute tight bbox to derive top-left that centers inside box
            bbox = draw.textbbox((0, 0), translated_text, font=font)
            tw2 = int(bbox[2] - bbox[0])
            th2 = int(bbox[3] - bbox[1])
            tx = int(x1 + (bw - tw2) / 2)
            ty = int(y1 + (bh - th2) / 2)
            try:
                draw.text((tx, ty), translated_text, font=font, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
            except TypeError:
                draw.text((tx, ty), translated_text, font=font, fill=color)

    base = base.convert("RGB")
    base.save(out_path)
    return out_path


# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="OCR -> scale boxes -> translate with style -> clean -> programmatic placement")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--target_lang", choices=["hi", "mr", "gu", "tel"], required=True, help="Target language code")
    parser.add_argument("--crop", help="Crop region as 'x1,y1,x2,y2' (xyxy mode) or 'x,y,w,h' (xywh mode)")
    parser.add_argument("--crop_mode", choices=["xyxy", "xywh"], default="xyxy", 
                        help="Crop coordinate format: xyxy=[x1,y1,x2,y2] absolute, xywh=[x,y,width,height]")
    parser.add_argument("--ocr_model", default=os.getenv("GEMINI_OCR_MODEL", "gemini-2.5-flash"), help="Gemini model for OCR")
    parser.add_argument("--translate_model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), help="Gemini model for translation+style")
    parser.add_argument("--outputs", default="output", help="Directory to save outputs")
    parser.add_argument("--fonts_dir", default=os.getenv("FONTS_DIR", ""), help="Directory containing NotoSans* fonts")
    parser.add_argument("--font_ttf", default=os.getenv("FONT_TTF", ""), help="Override: path to specific .ttf font to use for placement")
    parser.add_argument("--no_style", action="store_true", help="Force text-only translation fallback (skip multimodal style request)")
    parser.add_argument("--programmatic_color", action="store_true", default=True, help="Use programmatic majority color detection instead of LLM-based color estimation (default: True)")
    parser.add_argument("--llm_color", action="store_true", help="Use LLM-based color estimation instead of programmatic detection")
    parser.add_argument("--programmatic_font_size", action="store_true", default=True, help="Use programmatic font size estimation based on bbox height with standard font grouping (default: True)")
    parser.add_argument("--llm_font_size", action="store_true", help="Use LLM-based font size estimation instead of programmatic estimation")
    args = parser.parse_args()

    load_dotenv()
    client = get_gemini_client()

    image_path = args.image
    outputs_dir = Path(args.outputs)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Input image: {image_path}")
    print(f"[INFO] Outputs directory: {outputs_dir}")

    # Handle cropping if specified
    crop_coords = None
    original_image_path = image_path  # Keep reference to original
    if args.crop:
        try:
            crop_coords = parse_crop_string(args.crop, args.crop_mode)
            crop_output_path = str(outputs_dir / f"cropped_{Path(image_path).stem}.png")
            image_path = crop_image(image_path, crop_coords, crop_output_path)
            print(f"[INFO] Using cropped image: {image_path}")
        except ValueError as e:
            print(f"[ERROR] Invalid crop specification: {e}")
            return

    # 1) OCR (normalized boxes) - text + boxes only, no styles
    print("[STEP] OCR with normalized boxes (text + box_2d only)...")
    items_1000 = gemini_ocr_with_boxes(client, image_path, args.ocr_model)
    ocr_json_path = str(outputs_dir / "ocr_1000.json")
    with open(ocr_json_path, "w", encoding="utf-8") as f:
        json.dump(items_1000, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved: {ocr_json_path}")

    # 2) Rescale to pixels (for cleaning and record)
    print("[STEP] Rescaling boxes to image pixels...")
    dets_pixels = rescale_boxes_to_pixels(items_1000, image_path)
    ocr_pixels_json_path = str(outputs_dir / "ocr_pixels.json")
    with open(ocr_pixels_json_path, "w", encoding="utf-8") as f:
        json.dump(dets_pixels, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved: {ocr_pixels_json_path}")

    # Debug visualization on original image
    vis_path = str(outputs_dir / "vis_boxes.png")
    try:
        save_boxes_debug_vis(image_path, dets_pixels, vis_path)
        print(f"[OK] Saved box visualization: {vis_path}")
    except Exception as e:
        print(f"[WARN] Failed to save visualization: {e}")

    # 3) Style estimation (font size, color) - conditional based on flags
    use_llm_style = args.llm_color and not args.no_style
    if use_llm_style:
        print("[STEP] Estimating font size and color per box using LLM...")
    styles = gemini_estimate_styles(client, image_path, items_1000, args.ocr_model)
    # Join styles onto pixel detections by normalized box_2d
    def key_b2d(b2d: Sequence[int | float]) -> Tuple[int, int, int, int]:
        return (int(b2d[0]), int(b2d[1]), int(b2d[2]), int(b2d[3]))
    style_map: Dict[Tuple[int, int, int, int], Dict] = {}
    for s in styles:
        b2d = s.get("box_2d")
        st = s.get("style")
        if isinstance(b2d, (list, tuple)) and len(b2d) == 4 and isinstance(st, dict):
            style_map[key_b2d(b2d)] = st
    for d in dets_pixels:
        b2d = d.get("box_2d")
        if isinstance(b2d, (list, tuple)) and len(b2d) == 4 and key_b2d(b2d) in style_map:
            d["style"] = style_map[key_b2d(b2d)]
    else:
        print("[STEP] Using programmatic majority color detection (skipping LLM style estimation)...")
        # No LLM-based style estimation - colors will be detected programmatically

    # 4) Translation (text-only, strict numeral rules)
    print("[STEP] Translating text only with strict numeral rules...")
    tr_items = gemini_translate_text_only(client, dets_pixels, args.target_lang, args.translate_model)
    translations_json_path = str(outputs_dir / "translations_with_style.json")
    with open(translations_json_path, "w", encoding="utf-8") as f:
        json.dump(tr_items, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved: {translations_json_path}")

    # Persist OCR pixels enriched with style for debugging
    ocr_pixels_with_style_path = str(outputs_dir / "ocr_pixels_with_style.json")
    try:
        with open(ocr_pixels_with_style_path, "w", encoding="utf-8") as f:
            json.dump(dets_pixels, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved OCR pixels with style: {ocr_pixels_with_style_path}")
    except Exception as e:
        print(f"[WARN] Failed to save OCR pixels with style: {e}")

    # 5) Clean image via Gemini; ensure we align sizes
    print("[STEP] Cleaning text via Gemini image editing model...")
    clean_path = str(outputs_dir / "clean.png")
    cleaned = clean_image_with_boxes(image_path, dets_pixels, clean_path, client=client, image_model=os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image-preview"))
    if not cleaned:
        print("[WARN] Gemini cleaning failed; falling back to local blur composite")
        # Fallback to local cleaning
        src = Image.open(image_path).convert("RGB")
        W, H = src.size
        boxes = []
        for d in dets_pixels:
            b = d.get("box")
            if not isinstance(b, (list, tuple)) or len(b) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            boxes.append(expand_box(x1, y1, x2, y2, px=4, W=W, H=H))
        mask = paint_mask_for_boxes(boxes, (W, H))
        clean = inpaint_like_fill(src, mask)
        clean.save(clean_path)
        cleaned = clean_path
    print(f"[OK] Saved cleaned image: {clean_path}")

    # Clean image visualization with dets_pixels boxes
    try:
        orig_sz = Image.open(image_path).size
        clean_img = Image.open(clean_path).convert("RGB")
        if clean_img.size != orig_sz:
            clean_viz = clean_img.resize(orig_sz, Image.Resampling.LANCZOS)
        else:
            clean_viz = clean_img.copy()
        draw_clean = ImageDraw.Draw(clean_viz)
        for d in dets_pixels:
            b = d.get("box")
            if isinstance(b, (list, tuple)) and len(b) == 4:
                x1, y1, x2, y2 = [int(v) for v in b]
                draw_clean.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        clean_viz_path = str(outputs_dir / "clean_with_boxes.png")
        clean_viz.save(clean_viz_path)
        print(f"[OK] Saved clean-with-boxes visualization: {clean_viz_path}")
    except Exception as e:
        print(f"[WARN] Failed to save clean-with-boxes visualization: {e}")

    # 6) Programmatic placement using pixel boxes and Noto fonts
    use_programmatic_font_size = args.programmatic_font_size and not args.llm_font_size
    font_size_method = "programmatic" if use_programmatic_font_size else "LLM-based"
    print(f"[STEP] Placing translated text programmatically using pixel boxes (font sizing: {font_size_method})...")
    
    # Use different output path for crop vs full image
    crop_translated_path = str(outputs_dir / "translated_crop.png") if crop_coords else str(outputs_dir / "translated.png")
    
    place_translations_programmatically(
        original_image_path=image_path,  # This is the cropped image if cropping was used
        cleaned_image_path=cleaned,
        dets_pixels=dets_pixels,
        translated_items=tr_items,
        out_path=crop_translated_path,
        font_ttf=args.font_ttf or None,
        target_lang=args.target_lang,
        fonts_dir=args.fonts_dir or None,
        use_programmatic_font_size=use_programmatic_font_size,
    )
    print(f"[OK] Saved translated {'crop' if crop_coords else 'image'}: {crop_translated_path}")

    # If we used cropping, composite the translated crop back onto the original image
    final_output_path = str(outputs_dir / "translated.png")
    if crop_coords:
        place_crop_on_original(
            original_image_path=original_image_path,  # Original full image
            translated_crop_path=crop_translated_path,
            crop_coords=crop_coords,
            output_path=final_output_path
        )
        # Also create visualization of the crop region on original
        crop_vis_path = str(outputs_dir / "crop_region_vis.png")
        try:
            orig_vis = Image.open(original_image_path).convert("RGB")
            draw_orig = ImageDraw.Draw(orig_vis)
            x1, y1, x2, y2 = crop_coords
            draw_orig.rectangle([x1, y1, x2, y2], outline="red", width=3)
            orig_vis.save(crop_vis_path)
            print(f"[OK] Saved crop region visualization: {crop_vis_path}")
        except Exception as e:
            print(f"[WARN] Failed to save crop visualization: {e}")
    else:
        # No cropping, just use the existing output
        final_output_path = crop_translated_path
    
    print(f"[OK] Final translated image: {final_output_path}")

    # Translated image visualization with dets_pixels boxes (on the crop if cropping was used)
    try:
        # Use the crop image for visualization since that's where the boxes are valid
        vis_image_path = image_path  # This is the cropped image if cropping was used
        orig_sz = Image.open(vis_image_path).size
        trans_img = Image.open(crop_translated_path).convert("RGB")
        if trans_img.size != orig_sz:
            trans_viz = trans_img.resize(orig_sz, Image.Resampling.LANCZOS)
        else:
            trans_viz = trans_img.copy()
        draw_trans = ImageDraw.Draw(trans_viz)
        for d in dets_pixels:
            b = d.get("box")
            if isinstance(b, (list, tuple)) and len(b) == 4:
                x1, y1, x2, y2 = [int(v) for v in b]
                draw_trans.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        trans_viz_path = str(outputs_dir / "translated_with_boxes.png")
        trans_viz.save(trans_viz_path)
        print(f"[OK] Saved translated-with-boxes visualization: {trans_viz_path}")
    except Exception as e:
        print(f"[WARN] Failed to save translated-with-boxes visualization: {e}")


if __name__ == "__main__":
    main()


