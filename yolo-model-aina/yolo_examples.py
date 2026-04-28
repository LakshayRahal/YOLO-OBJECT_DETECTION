"""
YOLOv26 Quick Start Examples
Run these directly to get started with object detection and segmentation
"""

# =====================================================
# EXAMPLE 1: Simple Object Detection
# =====================================================

def example_1_simple_detection():
    """Detect objects in an image"""
    from ultralytics import YOLO
    
    # Load model
    model = YOLO("yolo26n.pt")  # nano model (lightweight)
    
    # Run detection
    results = model.predict(source="image.jpg", conf=0.45)
    
    # Show results
    results[0].show()
    
    # Print detections
    for box in results[0].boxes:
        print(f"Class: {model.names[int(box.cls)]}, Confidence: {box.conf:.2f}")


# =====================================================
# EXAMPLE 2: Instance Segmentation
# =====================================================

def example_2_segmentation():
    """Detect and segment objects"""
    from ultralytics import YOLO
    
    # Load segmentation model
    model = YOLO("yolo26n-seg.pt")  # segmentation model
    
    # Run segmentation
    results = model.predict(source="image.jpg", conf=0.45)
    
    # Access masks
    if results[0].masks:
        masks = results[0].masks.xy  # Get mask coordinates
        print(f"Found {len(masks)} segmented objects")
    
    # Show results
    results[0].show()


# =====================================================
# EXAMPLE 3: Open-Vocabulary Detection (YOLOE-26)
# =====================================================

def example_3_open_vocabulary():
    """Detect ANY custom objects without training"""
    from ultralytics import YOLO
    
    # Load open-vocabulary model
    model = YOLO("yoloe-26n-seg.pt")  # open-vocabulary model
    
    # Set custom classes to detect
    custom_classes = ["person", "bus", "motorcycle"]
    model.set_classes(custom_classes)
    
    # Run detection
    results = model.predict(source="image.jpg", conf=0.45)
    
    # Show results
    results[0].show()
    
    # Print detections with class names
    for box in results[0].boxes:
        class_id = int(box.cls)
        class_name = custom_classes[class_id] if class_id < len(custom_classes) else "Unknown"
        print(f"{class_name}: {box.conf:.2%}")


# =====================================================
# EXAMPLE 4: Video Processing
# =====================================================

def example_4_video_detection():
    """Process video file"""
    from ultralytics import YOLO
    
    model = YOLO("yolo26n.pt")
    
    # Process video and save results
    results = model.predict(
        source="video.mp4",
        conf=0.45,
        save=True,  # Save with annotations
        device=0    # Use GPU (device 0)
    )


# =====================================================
# EXAMPLE 5: Webcam Real-Time Detection
# =====================================================

def example_5_webcam():
    """Real-time detection from webcam"""
    from ultralytics import YOLO
    import cv2
    
    model = YOLO("yolo26n.pt")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model.predict(source=frame, conf=0.45, verbose=False)
        
        # Draw annotations
        annotated_frame = results[0].plot()
        
        # Display
        cv2.imshow('YOLOv26 Detection', annotated_frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


# =====================================================
# EXAMPLE 6: Batch Processing Multiple Images
# =====================================================

def example_6_batch_processing():
    """Process all images in a folder"""
    from ultralytics import YOLO
    from pathlib import Path
    
    model = YOLO("yolo26n.pt")
    
    # Get all images in folder
    image_folder = "path/to/images"
    image_files = list(Path(image_folder).glob("*.jpg"))
    
    for img_path in image_files:
        results = model.predict(source=str(img_path), conf=0.45)
        print(f"Processed {img_path}: {len(results[0].boxes)} objects found")


# =====================================================
# EXAMPLE 7: Detailed Detection Analysis
# =====================================================

def example_7_detailed_analysis():
    """Extract detailed information from detections"""
    from ultralytics import YOLO
    import cv2
    
    model = YOLO("yolo26n.pt")
    
    # Run detection
    results = model.predict(source="image.jpg", conf=0.45)
    result = results[0]
    
    # Extract information
    boxes = result.boxes
    image = cv2.imread("image.jpg")
    
    for i, box in enumerate(boxes):
        # Get box coordinates (x1, y1, x2, y2)
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        
        # Get class and confidence
        class_id = int(box.cls)
        class_name = model.names[class_id]
        confidence = float(box.conf)
        
        # Get center point
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        
        print(f"\nObject {i+1}:")
        print(f"  Class: {class_name}")
        print(f"  Confidence: {confidence:.2%}")
        print(f"  Box: ({x1:.0f}, {y1:.0f}) to ({x2:.0f}, {y2:.0f})")
        print(f"  Center: ({cx}, {cy})")
        print(f"  Width x Height: {x2-x1:.0f} x {y2-y1:.0f}")
        
        # Draw on image
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(image, f"{class_name} {confidence:.2f}", (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Save annotated image
    cv2.imwrite("annotated_image.jpg", image)
    print("\n✓ Annotated image saved as annotated_image.jpg")


# =====================================================
# EXAMPLE 8: Model Comparison (Speed vs Accuracy)
# =====================================================

def example_8_model_comparison():
    """Compare different model sizes"""
    from ultralytics import YOLO
    import time
    
    sizes = ['n', 's', 'm', 'l', 'x']
    
    print("\nModel Size Comparison:")
    print("-" * 60)
    
    for size in sizes:
        model = YOLO(f"yolo26{size}.pt")
        
        # Time the inference
        start = time.time()
        results = model.predict(source="image.jpg", conf=0.45, verbose=False)
        inference_time = time.time() - start
        
        detections = len(results[0].boxes)
        
        print(f"yolo26{size}: {inference_time*1000:.1f}ms - {detections} objects")


# =====================================================
# EXAMPLE 9: Using GPU (Faster Inference)
# =====================================================

def example_9_gpu_acceleration():
    """Use GPU for faster processing"""
    from ultralytics import YOLO
    import torch
    
    # Check if GPU is available
    if torch.cuda.is_available():
        print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
        device = 0  # Use first GPU
    else:
        print("❌ GPU not available, using CPU")
        device = 'cpu'
    
    # Load model and specify device
    model = YOLO("yolo26m.pt")
    
    # Run detection on GPU
    results = model.predict(source="image.jpg", conf=0.45, device=device)
    results[0].show()


# =====================================================
# EXAMPLE 10: Segmentation with Mask Extraction
# =====================================================

def example_10_mask_extraction():
    """Extract and save segmentation masks"""
    from ultralytics import YOLO
    import numpy as np
    import cv2
    
    model = YOLO("yolo26n-seg.pt")
    
    # Run segmentation
    results = model.predict(source="image.jpg", conf=0.45)
    result = results[0]
    
    if result.masks is not None:
        # Get image
        image = cv2.imread("image.jpg")
        h, w = image.shape[:2]
        
        # Get masks
        masks = result.masks.data  # torch tensor
        
        # Convert to numpy
        masks_np = masks.cpu().numpy()
        
        # Create colored mask overlay
        colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        for i, mask in enumerate(masks_np):
            # Resize mask to match image
            mask_resized = cv2.resize(mask, (w, h))
            
            # Convert binary mask to 3D for coloring
            mask_3d = np.stack([mask_resized]*3, axis=2)
            
            # Random color for each object
            color = np.random.randint(0, 256, 3)
            
            # Apply mask
            colored_mask[mask_resized > 0.5] = color
        
        # Blend with original image
        result_image = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)
        
        # Save
        cv2.imwrite("segmentation_result.jpg", result_image)
        print("✓ Segmentation mask saved as segmentation_result.jpg")


# =====================================================
# SETUP INSTRUCTIONS
# =====================================================

def setup_instructions():
    """Print setup instructions"""
    print("""
    ============================================
    YOLOv26 Setup for Python 3.11
    ============================================
    
    1. Install ultralytics library:
       pip install ultralytics opencv-python torch
    
    2. For GPU acceleration (optional):
       pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    
    3. Run examples:
       python yolo_examples.py
    
    4. Replace "image.jpg", "video.mp4" with your own files
    
    5. Available models:
       - yolo26n.pt (nano, fastest)
       - yolo26s.pt (small)
       - yolo26m.pt (medium)
       - yolo26l.pt (large)
       - yolo26x.pt (xlarge, most accurate)
       
       Add "-seg" for segmentation: yolo26n-seg.pt
       Add open-vocab: yoloe-26n-seg.pt
    
    ============================================
    """)


if __name__ == "__main__":
    # Run any example below:
    
    # example_1_simple_detection()
    # example_2_segmentation()
    # example_3_open_vocabulary()
    # example_4_video_detection()
    # example_5_webcam()
    # example_6_batch_processing()
    # example_7_detailed_analysis()
    # example_8_model_comparison()
    # example_9_gpu_acceleration()
    # example_10_mask_extraction()
    
    setup_instructions()
