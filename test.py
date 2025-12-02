import cv2
import os
from ultralytics import YOLO
from IPython.display import Video
import glob

def predict_video_with_detection(video_path, model_path="yawning_best.pt", 
                                 output_folder="output", font_size=0.5, line_width=2):
    """
    Fungsi untuk testing deteksi Yawn dan eyesleep dengan anotasi
    
    Args:
        video_path: Path ke video input
        model_path: Path ke model .pt
        output_folder: Folder output untuk menyimpan hasil
        font_size: Ukuran font untuk label
        line_width: Ketebalan garis bounding box
    """
    
    # Buat folder output jika belum ada
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Load model
    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Get class names from model
    class_names = model.names
    print(f"✓ Model loaded! Classes: {class_names}")
    
    # Deteksi index class berdasarkan nama
    eyesleep_idx = None
    yawn_idx = None
    
    for idx, name in class_names.items():
        if 'eyesleep' in name.lower():
            eyesleep_idx = idx
        elif 'yawn' in name.lower():
            yawn_idx = idx
    
    print(f"   Detected class indices:")
    print(f"   - eyesleep: class {eyesleep_idx}")
    print(f"   - Yawn: class {yawn_idx}")
    
    if eyesleep_idx is None or yawn_idx is None:
        print("⚠️ Warning: Tidak dapat menemukan class 'eyesleep' atau 'Yawn'")
        print(f"   Available classes: {class_names}")
    
    # Baca video input
    print(f"\n📹 Processing video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Tidak dapat membuka video {video_path}")
        return None
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   FPS: {fps}")
    print(f"   Resolution: {width}x{height}")
    print(f"   Total Frames: {total_frames}")
    
    # Setup output path
    video_name = os.path.basename(video_path)
    video_name_no_ext = os.path.splitext(video_name)[0]
    output_path = os.path.join(output_folder, f"{video_name_no_ext}_annotated.mp4")
    
    # Siapkan video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\n⚙️ Processing frames...")
    frame_count = 0
    
    # Statistics
    stats = {
        'eyesleep_count': 0,
        'yawn_count': 0,
        'both_count': 0,
        'eyesleep_frames': 0,
        'yawn_frames': 0,
        'both_frames': 0
    }
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Progress indicator
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"\r   Progress: {progress:.1f}% ({frame_count}/{total_frames})", end='')
        
        # Prediksi YOLO pada frame
        results = model.predict(frame, verbose=False, conf=0.5)[0]
        
        # Check detections
        eyesleep_detected = False
        yawn_detected = False
        
        for box in results.boxes:
            cls = int(box.cls[0])
            
            # Check berdasarkan index yang sudah terdeteksi
            if cls == eyesleep_idx:
                eyesleep_detected = True
                stats['eyesleep_count'] += 1
            elif cls == yawn_idx:
                yawn_detected = True
                stats['yawn_count'] += 1
        
        # Count frames dengan deteksi
        if eyesleep_detected:
            stats['eyesleep_frames'] += 1
        if yawn_detected:
            stats['yawn_frames'] += 1
        if eyesleep_detected and yawn_detected:
            stats['both_count'] += 1
            stats['both_frames'] += 1
        
        # Plot hasil deteksi dengan anotasi
        annotated_frame = results.plot(line_width=line_width, font_size=font_size)
        
        # Simpan ke output video
        out.write(annotated_frame)
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n\n✓ Video processing complete!")
    print(f"📁 Output saved to: {output_path}")
    print(f"\n📊 Detection Statistics:")
    print(f"   Eyesleep detections: {stats['eyesleep_count']} (in {stats['eyesleep_frames']} frames)")
    print(f"   Yawn detections: {stats['yawn_count']} (in {stats['yawn_frames']} frames)")
    print(f"   Both in same frame: {stats['both_count']} times ({stats['both_frames']} frames)")
    print(f"   Detection rate: {(stats['both_frames']/frame_count)*100:.2f}% frames had both detections")
    
    return output_path


def process_all_videos_in_folder(input_folder="input", model_path="yawning_best.pt", 
                                 output_folder="output"):
    """
    Proses semua video di folder input
    """
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(input_folder, ext)))
    
    if not video_files:
        print(f"❌ Tidak ada video ditemukan di folder '{input_folder}'")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(video_files)} video(s) to process")
    print(f"{'='*60}\n")
    
    results = []
    
    for idx, video_path in enumerate(video_files, 1):
        print(f"\n[{idx}/{len(video_files)}] Processing: {os.path.basename(video_path)}")
        print("-" * 60)
        
        output_path = predict_video_with_detection(
            video_path, 
            model_path=model_path,
            output_folder=output_folder
        )
        
        if output_path:
            results.append(output_path)
    
    print(f"\n{'='*60}")
    print(f"✓ ALL VIDEOS PROCESSED!")
    print(f"Total: {len(results)} videos")
    print(f"{'='*60}\n")
    
    return results


# ============================================
# USAGE EXAMPLES
# ============================================

def test_single_video():
    """
    Test dengan satu video
    """
    video_path = "input/02_65_6501_00_060509270000023c0201250703182524.mp4"
    model_path = "yawning_best.pt"
    
    output_path = predict_video_with_detection(
        video_path, 
        model_path=model_path,
        output_folder="output",
        font_size=0.4,
        line_width=2
    )
    
    # Display di Colab (untuk environment Colab)
    if output_path:
        print("\n🎬 Displaying result video...")
        try:
            return Video(output_path, embed=True)
        except:
            print("Note: Video display hanya berfungsi di Jupyter/Colab environment")
            return output_path


def test_batch_processing():
    """
    Test batch processing dari folder input
    """
    results = process_all_videos_in_folder(
        input_folder="input",
        model_path="yawning_best.pt",
        output_folder="output"
    )
    
    # Display hasil pertama di Colab
    if results:
        print(f"\n🎬 Displaying first result: {results[0]}")
        try:
            return Video(results[0], embed=True)
        except:
            print("Note: Video display hanya berfungsi di Jupyter/Colab environment")
            return results


def quick_test(video_path, model_path="yawning_best.pt"):
    """
    Quick test dengan parameter minimal
    """
    output = predict_video_with_detection(video_path, model_path)
    try:
        return Video(output, embed=True) if output else None
    except:
        return output


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    # Pilih salah satu mode:
    
    # Mode 1: Single video test
    print("Mode: Single Video Test")
    test_single_video()
    
    # Mode 2: Batch processing (uncomment untuk pakai)
    # print("Mode: Batch Processing")
    # test_batch_processing()
    
    # Mode 3: Quick test (uncomment untuk pakai)
    # quick_test("input/video.mp4")