"""
YOLOv26 Object Detection and Instance Segmentation Script
Supports: Detection, Segmentation, Open-Vocabulary Segmentation, Video processing
Python 3.11+
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse


class YOLOProcessor:
    """YOLOv26 processor for detection and segmentation tasks"""
    
    def __init__(self, model_type='detect', model_size='n'):
        """
        Initialize YOLO model
        
        Args:
            model_type: 'detect' (object detection), 'segment' (instance segmentation), 'ood' (open-vocab)
            model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        """
        # Use YOLOv8 models (v26 not available yet)
        model_map = {
            'detect': f'yolov8{model_size}.pt',
            'segment': f'yolov8{model_size}-seg.pt',
            'ood': f'yolov8{model_size}-seg.pt',  # Use seg model for open-vocab (YOLOE not available)
            'pose': f'yolov8{model_size}-pose.pt',
            'classify': f'yolov8{model_size}-cls.pt'
        }
        
        self.model_type = model_type
        self.model = YOLO(model_map[model_type])
        self.device = 'cuda' if self._has_cuda() else 'cpu'
        print(f"✓ Loaded {model_type} model ({model_size}) on {self.device}")
    
    @staticmethod
    def _has_cuda():
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def detect_image(self, image_path, confidence=0.45, save=True, show=False):
        """
        Run detection on a single image
        
        Args:
            image_path: Path to image
            confidence: Detection confidence threshold (0-1)
            save: Save results to file
            show: Display results
        
        Returns:
            results: YOLO results object
        """
        print(f"\n🔍 Running detection on: {image_path}")
        results = self.model.predict(
            source=image_path,
            conf=confidence,
            device=self.device,
            save=save,
            line_width=2
        )
        
        if results:
            result = results[0]
            print(f"✓ Found {len(result.boxes)} objects")
            
            # Print detection details
            for box in result.boxes:
                cls_id = int(box.cls)
                confidence_score = float(box.conf)
                class_name = self.model.names[cls_id]
                print(f"  - {class_name}: {confidence_score:.2%}")
            
            if show:
                result.show()
        
        return results
    
    def segment_image(self, image_path, confidence=0.45, save=True, show=False):
        """
        Run instance segmentation on an image
        
        Args:
            image_path: Path to image
            confidence: Detection confidence threshold
            save: Save results
            show: Display results
        
        Returns:
            results: Segmentation results
        """
        if self.model_type != 'segment':
            print("⚠️ This method requires segment model. Reinitialize with model_type='segment'")
            return None
        
        print(f"\n🎯 Running segmentation on: {image_path}")
        results = self.model.predict(
            source=image_path,
            conf=confidence,
            device=self.device,
            save=save
        )
        
        if results and results[0].masks is not None:
            result = results[0]
            print(f"✓ Segmented {len(result.masks)} objects")
            
            if show:
                result.show()
        
        return results
    
    def open_vocab_segment(self, image_path, classes_list, confidence=0.45, save=True, show=False):
        """
        Open-vocabulary instance segmentation (YOLOE-26)
        Detect custom classes without training!
        
        Note: YOLOE-26 not available yet, using YOLOv8-seg with filtered results
        """
        if self.model_type != 'ood':
            print("⚠️ This method requires OOD model. Reinitialize with model_type='ood'")
            return None
        
        print(f"\n🌍 Running open-vocabulary segmentation for: {classes_list}")
        print("Note: Using YOLOv8-seg (YOLOE-26 not available yet)")
        
        # For YOLOv8, we can't set custom classes like YOLOE
        # Instead, we'll run detection and filter results
        results = self.model.predict(
            source=image_path,
            conf=confidence,
            device=self.device,
            save=save
        )
        
        if results and results[0].masks is not None:
            result = results[0]
            print(f"✓ Found {len(result.masks)} segmented objects")
            
            # Filter by requested classes (if they exist in COCO)
            coco_classes = self.model.names
            filtered_boxes = []
            filtered_masks = []
            
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls)
                class_name = coco_classes[cls_id]
                
                # Check if this class was requested
                if class_name.lower() in [c.lower() for c in classes_list]:
                    filtered_boxes.append(box)
                    if i < len(result.masks):
                        filtered_masks.append(result.masks[i])
                    print(f"  - {class_name}: {float(box.conf):.2%}")
            
            if filtered_boxes:
                print(f"✓ Found {len(filtered_boxes)} objects matching your classes")
            else:
                print("⚠️ No objects found matching your requested classes")
                print(f"   Available classes include: {list(coco_classes.values())[:10]}...")
            
            if show:
                result.show()
        
        return results
    
    def process_video(self, video_path, confidence=0.45, output_path=None, show_fps=True):
        """
        Process video and save results
        
        Args:
            video_path: Path to video file
            confidence: Detection confidence threshold
            output_path: Save output video path
            show_fps: Show FPS while processing
        """
        print(f"\n🎬 Processing video: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print("❌ Failed to open video")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  Resolution: {width}x{height}, FPS: {fps}, Total: {total_frames} frames")
        
        # Setup video writer
        if output_path is None:
            output_path = str(Path(video_path).stem) + "_detected.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run inference
            results = self.model.predict(source=frame, conf=confidence, device=self.device, verbose=False)
            
            # Annotate frame
            annotated_frame = results[0].plot()
            
            # Write frame
            out.write(annotated_frame)
            
            if show_fps and frame_count % 30 == 0:
                print(f"  Processed: {frame_count}/{total_frames} frames")
        
        cap.release()
        out.release()
        print(f"✓ Video saved to: {output_path}")
    
    def process_webcam(self, duration_seconds=30, confidence=0.45):
        """
        Real-time detection from webcam
        
        Args:
            duration_seconds: Duration to run
            confidence: Detection confidence threshold
        """
        print(f"\n📷 Starting webcam detection (duration: {duration_seconds}s)")
        print("   Press 'q' to quit early")
        
        cap = cv2.VideoCapture(0)
        start_time = cv2.getTickCount()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = self.model.predict(source=frame, conf=confidence, device=self.device, verbose=False)
            
            # Display
            annotated = results[0].plot()
            cv2.imshow('YOLOv26 Detection', annotated)
            
            # Check elapsed time
            elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
            if elapsed > duration_seconds:
                break
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("✓ Webcam closed")
    
    def batch_process(self, image_dir, confidence=0.45, save=True):
        """
        Process all images in a directory
        
        Args:
            image_dir: Directory containing images
            confidence: Detection confidence threshold
            save: Save results
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        print(f"\n📁 Processing {len(image_files)} images from: {image_dir}")
        
        for img_path in image_files:
            self.detect_image(str(img_path), confidence=confidence, save=save)
        
        print(f"✓ Batch processing complete!")


def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(description='YOLOv26 Detection & Segmentation')
    parser.add_argument('--task', choices=['detect', 'segment', 'ood'], default='detect',
                        help='Task type')
    parser.add_argument('--size', choices=['n', 's', 'm', 'l', 'x'], default='n',
                        help='Model size')
    parser.add_argument('--image', type=str, help='Image path')
    parser.add_argument('--video', type=str, help='Video path')
    parser.add_argument('--webcam', action='store_true', help='Use webcam')
    parser.add_argument('--conf', type=float, default=0.45, help='Confidence threshold')
    parser.add_argument('--classes', type=str, nargs='+', default=['person', 'car'],
                        help='Classes for open-vocabulary (e.g., --classes person car dog)')
    parser.add_argument('--save', action='store_true', default=True, help='Save results')
    parser.add_argument('--show', action='store_true', help='Display results')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = YOLOProcessor(model_type=args.task, model_size=args.size)
    
    # Run task
    if args.image:
        if args.task == 'detect':
            processor.detect_image(args.image, confidence=args.conf, save=args.save, show=args.show)
        elif args.task == 'segment':
            processor.segment_image(args.image, confidence=args.conf, save=args.save, show=args.show)
        elif args.task == 'ood':
            processor.open_vocab_segment(args.image, args.classes, confidence=args.conf, 
                                        save=args.save, show=args.show)
    
    elif args.video:
        processor.process_video(args.video, confidence=args.conf)
    
    elif args.webcam:
        processor.process_webcam(duration_seconds=30, confidence=args.conf)


if __name__ == '__main__':
    main()
