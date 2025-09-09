# Gemini OCR Service Integration Example

## Quick Setup

1. **Install Dependencies**

```bash
pip install google-generativeai pillow python-dotenv fastapi uvicorn
```

2. **Configure Environment**

```bash
cp .env.template .env
# Edit .env with your GEMINI_API_KEY
```

3. **Test the Script**

```bash
python gemini_multimodal_ocr.py example.png --target_lang hi
```

4. **Start Service** (if using API integration)

```bash
uvicorn service.main:app --reload
```

## Service Architecture

```
┌─────────────────────┐
│   API Gateway       │
└─────────┬───────────┘
          │
┌─────────▼───────────┐
│   OCR Service       │
│  ┌───────────────┐  │
│  │ Image Upload  │  │
│  │ Validation    │  │
│  └───────┬───────┘  │
│          │          │
│  ┌───────▼───────┐  │
│  │ Gemini OCR    │  │
│  │ Pipeline      │  │
│  └───────┬───────┘  │
│          │          │
│  ┌───────▼───────┐  │
│  │ Translation   │  │
│  │ & Placement   │  │
│  └───────┬───────┘  │
│          │          │
│  ┌───────▼───────┐  │
│  │ Result        │  │
│  │ Processing    │  │
│  └───────────────┘  │
└─────────────────────┘
```

## Core Functions

### 1. OCR Processing

```python
def extract_text_with_boxes(image_path: str) -> List[Dict]:
    """Extract text and bounding boxes from image"""
    # Returns: [{"text": str, "box": [x1,y1,x2,y2], "box_2d": [ymin,xmin,ymax,xmax]}]
```

### 2. Translation

```python
def translate_extracted_text(items: List[Dict], target_lang: str) -> List[str]:
    """Translate extracted text to target language"""
    # Supports: hi (Hindi), gu (Gujarati), mr (Marathi), tel (Telugu)
```

### 3. Image Processing

```python
def clean_and_place_text(image_path: str, translations: List[str],
                        boxes: List[Dict], mode: str = "model") -> str:
    """Clean original text and place translations"""
    # mode: "model" (Gemini) or "programmatic" (Pillow)
```

## Usage Examples

### Basic CLI Usage

```bash
# Hindi translation with model placement
python gemini_multimodal_ocr.py image.png --target_lang hi

# Gujarati with programmatic placement and style hints
python gemini_multimodal_ocr.py image.png --target_lang gu \
  --place_mode programmatic --use_llm_style

# Custom font path
python gemini_multimodal_ocr.py image.png --target_lang hi \
  --font_ttf "./fonts/NotoSansDevanagari-Regular.ttf"
```

### Python API Usage

```python
from gemini_multimodal_ocr import main
import sys

# Programmatic usage
sys.argv = [
    'gemini_multimodal_ocr.py',
    'image.png',
    '--target_lang', 'hi',
    '--place_mode', 'programmatic',
    '--out_image', 'result.png'
]

main()
```

### Service Integration

```python
from service.ocr_service import GeminiOCRService
from config.ocr_config import OCRConfig

# Initialize service
config = OCRConfig.load_config()
ocr_service = GeminiOCRService(config)

# Process image
result = ocr_service.process_image(
    image_path="input.png",
    target_language="hi",
    placement_mode="programmatic"
)

print(f"Translated image: {result.translated_image_path}")
print(f"OCR results: {len(result.ocr_results)} items found")
```

## Output Files Description

| File                   | Description                        | Format                                         |
| ---------------------- | ---------------------------------- | ---------------------------------------------- |
| `ocr_bbox.json`        | OCR results with pixel coordinates | `[{"text": str, "box": [x1,y1,x2,y2], ...}]`   |
| `translated.json`      | OCR + translations                 | `[{"text": str, "translated_text": str, ...}]` |
| `place.json`           | Placement coordinates              | `[{"text": str, "bbox": [x1,y1,x2,y2]}]`       |
| `clean_image.png`      | Image with original text removed   | PNG image                                      |
| `translated_image.png` | Final result with translated text  | PNG image                                      |

## Configuration Options

### Model Selection

- **OCR Model**: `gemini-2.5-flash` (fast) or `gemini-2.5-pro` (accurate)
- **Text Model**: `gemini-2.5-flash` for translation
- **Image Model**: `gemini-2.5-flash-image-preview` for text placement

### Placement Modes

- **Model**: Uses Gemini image model (better for complex layouts)
- **Programmatic**: Uses Pillow (better control, requires fonts)

### Font Support

- **Auto-detection**: Finds system fonts by language
- **Custom fonts**: Specify path with `--font_ttf`
- **Font directory**: Search in `--fonts_dir`

## Performance Tips

1. **Image Size**: Resize large images to 1024px max width
2. **Batch Processing**: Process multiple images in parallel
3. **Font Caching**: Pre-load fonts to avoid repeated loading
4. **API Limits**: Implement rate limiting and retries

## Common Issues

### 1. Font Rendering Issues

```bash
# Download Noto fonts
mkdir fonts
# Place font files in fonts/ directory
python gemini_multimodal_ocr.py --fonts_dir ./fonts
```

### 2. API Key Errors

```bash
# Set in environment
export GEMINI_API_KEY="your_key_here"
# Or in .env file
echo "GEMINI_API_KEY=your_key_here" > .env
```

### 3. Large Image Processing

```python
from PIL import Image

# Resize before processing
img = Image.open("large_image.png")
if img.width > 1024:
    ratio = 1024 / img.width
    new_size = (1024, int(img.height * ratio))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    img.save("resized_image.png")
```

### 4. Box Alignment Issues

- Use `gemini_multimodal_ocr_debug.ipynb` to visualize boxes
- Check if Gemini returns [0..1], [0..100], or [0..1000] ranges
- Verify image dimensions match expected scaling

## Production Deployment

### Docker Setup

```dockerfile
FROM python:3.11-slim

# Install system fonts
RUN apt-get update && apt-get install -y \
    fonts-noto-devanagari fonts-noto-gujarati fonts-noto-telugu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "gemini_multimodal_ocr.py"]
```

### Kubernetes ConfigMap

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: ocr-config
data:
  GEMINI_OCR_MODEL: 'gemini-2.5-flash'
  FONTS_DIR: '/usr/share/fonts/truetype/noto'
  SUPPORTED_LANGUAGES: 'hi,gu,mr,tel'
```

This quickstart guide provides everything needed to use and integrate the Gemini OCR pipeline into existing services or applications.
