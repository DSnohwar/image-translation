# Image Crop Support in Gemini OCR Pipeline

## Overview

The Gemini multimodal OCR pipeline now supports processing only a specific crop region of an image. This is useful when you want to translate text in a particular area without processing the entire image, which can improve accuracy and reduce processing time.

## How It Works

1. **Crop Input Image**: Extract the specified region from the original image
2. **Process Crop**: Run OCR, translation, and text placement on the cropped region
3. **Composite Result**: Place the translated crop back onto the original image at the correct position

## Usage

### Basic Crop with Absolute Coordinates (xyxy mode)

```bash
python gemini_multimodal_ocr.py image.png --target_lang hi --crop "100,50,400,300"
```

This crops the region from (100,50) to (400,300) in pixel coordinates.

### Crop with Width/Height (xywh mode)

```bash
python gemini_multimodal_ocr.py image.png --target_lang hi --crop "100,50,300,250" --crop_mode xywh
```

This crops starting at (100,50) with width=300 and height=250.

## Command Line Arguments

- `--crop`: Crop region specification as comma-separated coordinates
- `--crop_mode`: Coordinate format
  - `xyxy` (default): `"x1,y1,x2,y2"` - absolute corner coordinates
  - `xywh`: `"x,y,width,height"` - position and dimensions

## Examples

### Example 1: Crop a text region in the center

```bash
python gemini_multimodal_ocr.py textbook_page.png --target_lang gu --crop "200,150,600,400"
```

### Example 2: Crop using width/height format

```bash
python gemini_multimodal_ocr.py document.png --target_lang tel --crop "0,0,800,600" --crop_mode xywh
```

### Example 3: Crop with custom font

```bash
python gemini_multimodal_ocr.py poster.png --target_lang hi --crop "100,100,500,300" --font_ttf "fonts/custom.ttf"
```

## Output Files

When using crop mode, the pipeline generates additional files:

- `cropped_[filename].png`: The extracted crop region
- `translated_crop.png`: The translated crop before compositing
- `translated.png`: Final result with translated crop placed back on original
- `crop_region_vis.png`: Visualization showing the crop region on the original image

## Coordinate System

- Coordinates are in pixels relative to the original image
- Origin (0,0) is at the top-left corner
- Coordinates are automatically clamped to image boundaries
- Invalid regions (zero width/height) will cause an error

## Benefits

1. **Faster Processing**: Only process the region of interest
2. **Better Accuracy**: Reduce noise from irrelevant parts of the image
3. **Selective Translation**: Translate specific sections while preserving the rest
4. **Memory Efficiency**: Work with smaller image regions

## Tips

1. **Finding Coordinates**: Use image viewers that show pixel coordinates, or tools like GIMP/Photoshop
2. **Testing Crops**: Start with larger regions and refine as needed
3. **Text Boundaries**: Ensure crops include complete text lines/words for better OCR accuracy
4. **Margin**: Add a small margin around text regions for better results

## Integration Example

```python
# Process a specific region programmatically
crop_coords = parse_crop_string("150,100,450,200", "xyxy")
cropped_path = crop_image("input.png", crop_coords, "temp_crop.png")

# Run pipeline on crop
# ... normal OCR/translation pipeline ...

# Composite back to original
final_result = place_crop_on_original(
    "input.png",
    "translated_crop.png",
    crop_coords,
    "final_result.png"
)
```

This crop feature seamlessly integrates with all existing pipeline features including custom fonts, different target languages, and both programmatic and LLM-based text styling.
