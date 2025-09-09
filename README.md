# Gemini Multimodal OCR - README & Integration Guide

## Overview

This module provides an end-to-end pipeline for extracting text from images, translating it to Indic languages, and generating translated images with proper text placement. It uses Google's Gemini multimodal models for OCR, translation, and image editing.

## Features

- **Multimodal OCR**: Extract text with bounding boxes using Gemini 2.5 Flash
- **Smart Scaling**: Handle normalized coordinates ([0..1], [0..100], [0..1000]) automatically
- **Translation**: Support for Hindi (hi), Gujarati (gu), Marathi (mr), and Telugu (tel)
- **Image Cropping**: Process only specific regions for faster and more accurate results
- **Dual Placement Modes**:
  - **Model-based**: Use Gemini image model for text placement
  - **Programmatic**: Use Pillow with Indic font support for precise control
- **Math Symbol Preservation**: Excludes mathematical symbols from OCR and cleaning
- **Font Support**: Automatic detection of system fonts for Indic scripts

## Pipeline Architecture

```
Input Image
    ↓
1. Gemini OCR → Extract text + normalized bounding boxes [0..1000]
    ↓
2. Box Scaling → Convert to pixel coordinates based on image dimensions
    ↓
3. Translation → Gemini text model translates extracted text
    ↓
4. Image Cleaning → Gemini image model removes original text (preserves math symbols)
    ↓
5. Text Placement → Either:
   - Gemini image model places translated text
   - Programmatic placement with Pillow + Indic fonts
    ↓
Output: Translated Image + JSON metadata
```

## Quick Start

### Prerequisites

```bash
pip install google-generativeai pillow python-dotenv
```

### Environment Setup

Create a `.env` file in your project root:

```bash
# Required
GEMINI_API_KEY=your_gemini_api_key_here

# Optional - Model Overrides
GEMINI_OCR_MODEL=gemini-2.5-flash
GEMINI_MODEL=gemini-2.5-flash
GEMINI_IMAGE_MODEL=gemini-2.5-flash-image-preview

# Optional - Font Configuration
DEFAULT_FONT_TTF=C:\Windows\Fonts\NotoSansDevanagari-Regular.ttf
FONTS_DIR=.\fonts
```

### Basic Usage

```bash
# Model-based placement (default)
python gemini_multimodal_ocr.py image.png --target_lang hi

# Programmatic placement with style hints
python gemini_multimodal_ocr.py image.png --target_lang hi --place_mode programmatic --use_llm_style

# With custom font
python gemini_multimodal_ocr.py image.png --target_lang gu --place_mode programmatic --font_ttf ".\fonts\NotoSansGujarati-Regular.ttf"

# Process only a specific region (crop)
python gemini_multimodal_ocr.py image.png --target_lang hi --crop "100,50,400,300"

# Crop using width/height format
python gemini_multimodal_ocr.py image.png --target_lang tel --crop "0,0,800,600" --crop_mode xywh
```

## Command Line Options

| Option              | Description                               | Default                |
| ------------------- | ----------------------------------------- | ---------------------- |
| `image`             | Input image path                          | `ex.png`               |
| `--target_lang`     | Translation target (hi/gu/mr/tel)         | Required               |
| `--crop`            | Crop region as 'x1,y1,x2,y2' or 'x,y,w,h' | None                   |
| `--crop_mode`       | Coordinate format (xyxy/xywh)             | `xyxy`                 |
| `--place_mode`      | Placement method (model/programmatic)     | `model`                |
| `--use_llm_style`   | Ask LLM for font style estimates          | `False`                |
| `--font_ttf`        | Specific font file path                   | Auto-detect            |
| `--fonts_dir`       | Directory to search for fonts             | `fonts/`               |
| `--ocr_json`        | OCR output file                           | `ocr_bbox.json`        |
| `--translated_json` | Translation output file                   | `translated.json`      |
| `--place_json`      | Placement coordinates file                | `place.json`           |
| `--clean_image`     | Cleaned image output                      | `clean_image.png`      |
| `--out_image`       | Final translated image                    | `translated_image.png` |

## Output Files

### OCR Results (`ocr_bbox.json`)

```json
[
  {
    "text": "Hello",
    "box": [10, 20, 80, 40],
    "box_2d": [20, 10, 40, 80],
    "text_type": "line"
  }
]
```

### Translations (`translated.json`)

```json
[
  {
    "text": "Hello",
    "box": [10, 20, 80, 40],
    "box_2d": [20, 10, 40, 80],
    "text_type": "line",
    "translated_text": "नमस्ते"
  }
]
```

### Placement Coordinates (`place.json`)

```json
[
  {
    "text": "नमस्ते",
    "bbox": [10, 20, 80, 40]
  }
]
```

## Font Configuration

### Windows System Fonts

The script automatically detects these fonts by language:

- **Hindi/Marathi**: Nirmala UI, Mangal, Kokila, Aparajita
- **Gujarati**: Shruti, Nirmala UI
- **Telugu**: Gautami, Nirmala UI

### Custom Fonts

For better quality, download and use Noto fonts:

```bash
# Create fonts directory
mkdir fonts

# Download from Google Fonts:
# - Noto Sans Devanagari (Hindi/Marathi)
# - Noto Sans Gujarati
# - Noto Sans Telugu

# Example structure:
fonts/
├── Noto_Sans_Devanagari/
│   ├── NotoSansDevanagari-Regular.ttf
│   └── static/...
├── Noto_Sans_Gujarati/
│   └── NotoSansGujarati-Regular.ttf
└── Noto_Sans_Telugu/
    └── NotoSansTelugu-Regular.ttf
```

## Integration Guide for AI Service Module

### Service Layer Architecture

```python
# service/ocr_service.py
from dataclasses import dataclass
from typing import List, Dict, Optional
import os
from pathlib import Path

@dataclass
class OCRResult:
    text: str
    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float = 1.0

@dataclass
class TranslationRequest:
    image_path: str
    target_language: str
    placement_mode: str = "model"  # "model" or "programmatic"
    use_style_hints: bool = False
    custom_font_path: Optional[str] = None

@dataclass
class TranslationResponse:
    translated_image_path: str
    ocr_results: List[OCRResult]
    translations: List[str]
    metadata: Dict
```

### Service Implementation

```python
class GeminiOCRService:
    def __init__(self, config: Dict):
        self.api_key = config.get('GEMINI_API_KEY')
        self.models = {
            'ocr': config.get('GEMINI_OCR_MODEL', 'gemini-2.5-flash'),
            'text': config.get('GEMINI_MODEL', 'gemini-2.5-flash'),
            'image': config.get('GEMINI_IMAGE_MODEL', 'gemini-2.5-flash-image-preview')
        }
        self.fonts_dir = config.get('FONTS_DIR', './fonts')

    def process_image(self, request: TranslationRequest) -> TranslationResponse:
        """Main entry point for image translation"""
        # Implementation calls gemini_multimodal_ocr.py functions
        pass

    def extract_text(self, image_path: str) -> List[OCRResult]:
        """OCR only - for text extraction use cases"""
        pass

    def translate_text(self, texts: List[str], target_lang: str) -> List[str]:
        """Translation only - for text-only use cases"""
        pass
```

### Environment Configuration

```python
# config/ocr_config.py
import os
from typing import Dict

class OCRConfig:
    @staticmethod
    def load_config() -> Dict:
        return {
            'GEMINI_API_KEY': os.environ.get('GEMINI_API_KEY'),
            'GEMINI_OCR_MODEL': os.environ.get('GEMINI_OCR_MODEL', 'gemini-2.5-flash'),
            'GEMINI_MODEL': os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash'),
            'GEMINI_IMAGE_MODEL': os.environ.get('GEMINI_IMAGE_MODEL', 'gemini-2.5-flash-image-preview'),
            'FONTS_DIR': os.environ.get('FONTS_DIR', './fonts'),
            'DEFAULT_FONT_TTF': os.environ.get('DEFAULT_FONT_TTF', ''),
            'SUPPORTED_LANGUAGES': ['hi', 'gu', 'mr', 'tel'],
            'MAX_IMAGE_SIZE': 10 * 1024 * 1024,  # 10MB
            'SUPPORTED_FORMATS': ['.png', '.jpg', '.jpeg'],
        }
```

### API Endpoint Example

```python
# api/endpoints/ocr.py
from fastapi import APIRouter, UploadFile, HTTPException
from service.ocr_service import GeminiOCRService, TranslationRequest

router = APIRouter()
ocr_service = GeminiOCRService(OCRConfig.load_config())

@router.post("/translate-image")
async def translate_image(
    file: UploadFile,
    target_language: str,
    placement_mode: str = "model",
    use_style_hints: bool = False
):
    # Validate file type and size
    if file.content_type not in ['image/png', 'image/jpeg']:
        raise HTTPException(400, "Unsupported file type")

    # Save uploaded file
    temp_path = f"temp/{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    # Process translation
    request = TranslationRequest(
        image_path=temp_path,
        target_language=target_language,
        placement_mode=placement_mode,
        use_style_hints=use_style_hints
    )

    result = ocr_service.process_image(request)

    return {
        "translated_image_url": f"/images/{result.translated_image_path}",
        "ocr_results": result.ocr_results,
        "translations": result.translations,
        "metadata": result.metadata
    }
```

### Docker Configuration

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for fonts
RUN apt-get update && apt-get install -y \
    fonts-noto-devanagari \
    fonts-noto-gujarati \
    fonts-noto-telugu \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

ENV PYTHONPATH=/app
ENV FONTS_DIR=/usr/share/fonts/truetype/noto

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Testing

```python
# tests/test_ocr_service.py
import pytest
from service.ocr_service import GeminiOCRService, TranslationRequest

@pytest.fixture
def ocr_service():
    config = {'GEMINI_API_KEY': 'test_key'}
    return GeminiOCRService(config)

def test_extract_text(ocr_service):
    result = ocr_service.extract_text('test_image.png')
    assert isinstance(result, list)
    assert all(hasattr(r, 'text') for r in result)

def test_translate_image(ocr_service):
    request = TranslationRequest(
        image_path='test_image.png',
        target_language='hi'
    )
    result = ocr_service.process_image(request)
    assert result.translated_image_path
    assert result.ocr_results
```

## Error Handling

Common issues and solutions:

1. **API Key Error**: Ensure `GEMINI_API_KEY` is set correctly
2. **Font Missing**: Install Noto fonts or specify `--font_ttf`
3. **Large Images**: Gemini has size limits; resize if needed
4. **JSON Parse Error**: LLM may return markdown; script handles extraction
5. **Empty OCR**: Image quality or text visibility issues

## Performance Considerations

- **Image Size**: Resize large images (>2048px) for faster processing
- **Batch Processing**: Process multiple images in parallel with async calls
- **Caching**: Cache font lookups and translation results
- **Rate Limits**: Implement exponential backoff for API calls

## Security Notes

- Validate image types and sizes before processing
- Sanitize file paths and names
- Use environment variables for API keys
- Implement request rate limiting
- Log processing activities for debugging

## Troubleshooting

### Debug Mode

Use the notebook version (`gemini_multimodal_ocr_debug.ipynb`) to inspect:

- Raw OCR output from Gemini
- Box scaling accuracy
- Translation quality
- Font rendering issues

### Logging

Add logging to track processing steps:

```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Log key steps
logger.info(f"Processing image: {image_path}")
logger.info(f"OCR found {len(items)} text items")
logger.info(f"Translation completed for {target_lang}")
```

This guide provides everything needed to integrate the Gemini OCR pipeline into a production AI service with proper error handling, configuration management, and scalability considerations.
