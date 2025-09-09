#!/usr/bin/env python3
"""
Test script for the crop functionality in gemini_multimodal_ocr.py

This script validates that the crop parsing and image cropping functions work correctly.
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path to import our module
sys.path.insert(0, str(Path(__file__).parent))

from gemini_multimodal_ocr import parse_crop_string, crop_image
from PIL import Image, ImageDraw, ImageFont

def create_test_image(path: str, width: int = 800, height: int = 600):
    """Create a test image with text in different regions."""
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw some colored rectangles with text
    draw.rectangle([50, 50, 200, 150], fill='lightblue', outline='blue')
    draw.text((60, 80), "Top Left\nText Region", fill='black')
    
    draw.rectangle([300, 200, 500, 300], fill='lightgreen', outline='green')
    draw.text((320, 230), "Center\nText Area", fill='black')
    
    draw.rectangle([600, 400, 750, 550], fill='lightcoral', outline='red')
    draw.text((620, 460), "Bottom Right\nRegion", fill='black')
    
    # Add coordinate guides
    draw.text((10, 10), f"0,0", fill='red')
    draw.text((width-50, height-30), f"{width},{height}", fill='red')
    
    img.save(path)
    print(f"Created test image: {path}")
    return path

def test_crop_parsing():
    """Test the crop string parsing functionality."""
    print("Testing crop string parsing...")
    
    # Test xyxy mode
    coords = parse_crop_string("100,50,400,300", "xyxy")
    assert coords == (100, 50, 400, 300), f"xyxy test failed: {coords}"
    print("✓ xyxy mode parsing works")
    
    # Test xywh mode
    coords = parse_crop_string("100,50,300,250", "xywh")
    assert coords == (100, 50, 400, 300), f"xywh test failed: {coords}"
    print("✓ xywh mode parsing works")
    
    # Test coordinate swapping
    coords = parse_crop_string("400,300,100,50", "xyxy")  # Swapped coordinates
    assert coords == (100, 50, 400, 300), f"coordinate swapping failed: {coords}"
    print("✓ coordinate swapping works")
    
    # Test error handling
    try:
        parse_crop_string("100,50,200", "xyxy")  # Too few coordinates
        assert False, "Should have raised ValueError"
    except ValueError:
        print("✓ error handling works")

def test_image_cropping():
    """Test the image cropping functionality."""
    print("\nTesting image cropping...")
    
    # Create test image
    test_img_path = "test_input.png"
    create_test_image(test_img_path)
    
    # Test basic cropping
    crop_coords = (250, 150, 550, 350)  # Should capture the center region
    cropped_path = crop_image(test_img_path, crop_coords, "test_cropped.png")
    
    # Verify crop was created
    assert os.path.exists(cropped_path), "Cropped image was not created"
    
    # Verify crop dimensions
    cropped_img = Image.open(cropped_path)
    expected_width = crop_coords[2] - crop_coords[0]  # 300
    expected_height = crop_coords[3] - crop_coords[1]  # 200
    assert cropped_img.size == (expected_width, expected_height), f"Wrong crop size: {cropped_img.size}"
    
    print(f"✓ image cropping works - created {expected_width}x{expected_height} crop")
    
    # Test boundary clamping
    extreme_coords = (-50, -50, 1000, 1000)  # Goes beyond image bounds
    cropped_path2 = crop_image(test_img_path, extreme_coords, "test_cropped_clamped.png")
    cropped_img2 = Image.open(cropped_path2)
    original_img = Image.open(test_img_path)
    assert cropped_img2.size == original_img.size, "Boundary clamping failed"
    print("✓ boundary clamping works")
    
    # Cleanup
    for file in [test_img_path, cropped_path, cropped_path2]:
        if os.path.exists(file):
            os.remove(file)
    print("✓ cleanup completed")

def demo_crop_coordinates():
    """Show how to find crop coordinates for different use cases."""
    print("\nCrop coordinate examples:")
    print("1. Top-left quadrant: --crop '0,0,400,300'")
    print("2. Center region: --crop '200,150,600,450'") 
    print("3. Bottom-right: --crop '400,300,800,600'")
    print("4. Narrow horizontal strip: --crop '0,200,800,300'")
    print("5. Using xywh mode: --crop '100,100,400,200' --crop_mode xywh")

if __name__ == "__main__":
    print("🧪 Testing Gemini OCR Crop Functionality\n")
    
    try:
        test_crop_parsing()
        test_image_cropping()
        demo_crop_coordinates()
        print("\n✅ All tests passed! Crop functionality is working correctly.")
        
        print("\n📝 Usage example:")
        print("python gemini_multimodal_ocr.py image.png --target_lang hi --crop '100,50,400,300'")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
