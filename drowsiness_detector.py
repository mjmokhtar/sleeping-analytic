import cv2
import numpy as np
from ultralytics import YOLO
import time
import pygame
import json
from datetime import datetime
import os

# Inisialisasi pygame untuk alarm
pygame.mixer.init()

class DrowsinessDetector:
    def __init__(self, model_path='yawning_best.pt'):
        """
        Inisialisasi detector dengan model YOLO
        """
        self.model = YOLO(model_path)
        
        # Counter untuk deteksi
        self.eye_closed_frames = 0
        self.yawning_frames = 0
        
        # Threshold frames (sesuaikan dengan FPS kamera)
        self.EYE_CLOSED_THRESHOLD = 15  # ~0.5 detik pada 30 FPS
        self.YAWNING_THRESHOLD = 10     # ~0.3 detik pada 30 FPS
        self.SLEEPING_WINDOW_FRAMES = 90  # 3 detik pada 30 FPS
        
        # Status alarm
        self.eye_alarm_active = False
        self.yawn_alarm_active = False
        self.sleeping_alarm_active = False
        
        # Buffer untuk tracking deteksi bersamaan dalam 3 detik
        self.detection_buffer = []  # Menyimpan (frame_num, eye_detected, yawn_detected)
        
        # Riwayat deteksi untuk analitik
        self.analytics = {
            'eye_closed_events': 0,
            'yawning_events': 0,
            'sleeping_events': 0,
            'total_frames': 0,
            'start_time': time.time()
        }
        
        # Log frame-by-frame untuk JSON
        self.frame_logs = []
        self.current_frame_num = 0
        
    def create_alarm_sound(self, frequency, duration=0.5):
        """
        Generate alarm sound dengan frekuensi tertentu
        """
        sample_rate = 22050
        samples = int(sample_rate * duration)
        wave = np.sin(2 * np.pi * frequency * np.arange(samples) / sample_rate)
        wave = (wave * 32767).astype(np.int16)
        stereo_wave = np.column_stack((wave, wave))
        sound = pygame.sndarray.make_sound(stereo_wave)
        return sound
    
    def play_alarm(self, alarm_type):
        """
        Mainkan alarm sesuai tipe
        """
        if alarm_type == 'eye':
            # Alarm frekuensi sedang untuk mata tertutup
            sound = self.create_alarm_sound(800, 0.3)
            sound.play()
        elif alarm_type == 'yawn':
            # Alarm frekuensi rendah untuk menguap
            sound = self.create_alarm_sound(600, 0.3)
            sound.play()
        elif alarm_type == 'sleeping':
            # Alarm frekuensi tinggi dan lebih lama untuk sleeping
            sound = self.create_alarm_sound(1200, 1.0)
            sound.play()
    
    def process_frame(self, frame):
        """
        Proses frame untuk deteksi mata tertutup dan menguap
        """
        self.analytics['total_frames'] += 1
        self.current_frame_num += 1
        
        # Inference dengan model
        results = self.model(frame, verbose=False)
        
        eye_closed_detected = False
        yawning_detected = False
        detections = []
        
        # Parse hasil deteksi
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Ambil koordinat bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Asumsikan class 0 = eye_closed, class 1 = yawning
                # Sesuaikan dengan label model Anda
                if cls == 1 and conf > 0.2:  # Eye closed
                    eye_closed_detected = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f'Eye Closed: {conf:.2f}', (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    detections.append({
                        'type': 'eye_closed',
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
                
                elif cls == 0 and conf > 0.2:  # Yawning
                    yawning_detected = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(frame, f'Yawning: {conf:.2f}', (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    detections.append({
                        'type': 'yawning',
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
        
        # Update counter
        if eye_closed_detected:
            self.eye_closed_frames += 1
        else:
            self.eye_closed_frames = 0
            self.eye_alarm_active = False
        
        if yawning_detected:
            self.yawning_frames += 1
        else:
            self.yawning_frames = 0
            self.yawn_alarm_active = False
        
        # Logika alarm
        # Alarm 1: Mata tertutup
        if self.eye_closed_frames >= self.EYE_CLOSED_THRESHOLD and not self.eye_alarm_active:
            self.eye_alarm_active = True
            self.analytics['eye_closed_events'] += 1
            self.play_alarm('eye')
            print("⚠️ ALARM: Mata tertutup terdeteksi!")
        
        # Alarm 2: Menguap
        if self.yawning_frames >= self.YAWNING_THRESHOLD and not self.yawn_alarm_active:
            self.yawn_alarm_active = True
            self.analytics['yawning_events'] += 1
            self.play_alarm('yawn')
            print("⚠️ ALARM: Menguap terdeteksi!")
        
        # ALARM SLEEPING: Jika kedua alarm aktif
        sleeping_status = False
        if self.eye_alarm_active and self.yawn_alarm_active:
            sleeping_status = True
            if not self.sleeping_alarm_active:
                self.sleeping_alarm_active = True
                self.analytics['sleeping_events'] += 1
                self.play_alarm('sleeping')
                print("🚨 ALARM SLEEPING: Pengemudi terdeteksi mengantuk berbahaya!")
        
        # Reset sleeping alarm jika salah satu kondisi tidak terpenuhi
        if not (self.eye_alarm_active and self.yawn_alarm_active):
            self.sleeping_alarm_active = False
        
        # Log frame detail untuk JSON
        frame_log = {
            'frame_number': self.current_frame_num,
            'timestamp': self.analytics['total_frames'] / 30.0,  # Asumsikan 30 FPS
            'eye_closed_detected': eye_closed_detected,
            'yawning_detected': yawning_detected,
            'eye_alarm_active': self.eye_alarm_active,
            'yawn_alarm_active': self.yawn_alarm_active,
            'sleeping_detected': sleeping_status,  # TRUE jika kedua alarm aktif
            'detections': detections
        }
        self.frame_logs.append(frame_log)
        
        # Tampilkan status
        self.draw_status(frame)
        
        return frame
    
    def draw_status(self, frame):
        """
        Tampilkan status deteksi dan analitik di frame
        """
        h, w = frame.shape[:2]
        
        # Background untuk status
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Status teks
        y_offset = 35
        cv2.putText(frame, "STATUS DETEKSI", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 30
        eye_status = "AKTIF" if self.eye_alarm_active else "Normal"
        eye_color = (0, 0, 255) if self.eye_alarm_active else (0, 255, 0)
        cv2.putText(frame, f"Mata: {eye_status} ({self.eye_closed_frames}f)", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, eye_color, 2)
        
        y_offset += 30
        yawn_status = "AKTIF" if self.yawn_alarm_active else "Normal"
        yawn_color = (0, 255, 255) if self.yawn_alarm_active else (0, 255, 0)
        cv2.putText(frame, f"Menguap: {yawn_status} ({self.yawning_frames}f)", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, yawn_color, 2)
        
        y_offset += 30
        sleep_status = "BAHAYA!" if self.sleeping_alarm_active else "Aman"
        sleep_color = (0, 0, 255) if self.sleeping_alarm_active else (0, 255, 0)
        cv2.putText(frame, f"Sleeping: {sleep_status}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, sleep_color, 2)
        
        # Analitik
        y_offset += 40
        cv2.putText(frame, "ANALITIK:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 25
        elapsed_time = time.time() - self.analytics['start_time']
        cv2.putText(frame, f"Waktu: {elapsed_time:.1f}s", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Statistik di pojok kanan
        stats_x = w - 250
        cv2.putText(frame, f"Events - Mata: {self.analytics['eye_closed_events']}", 
                   (stats_x, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Events - Menguap: {self.analytics['yawning_events']}", 
                   (stats_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Events - Sleeping: {self.analytics['sleeping_events']}", 
                   (stats_x, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def get_analytics_report(self):
        """
        Dapatkan laporan analitik
        """
        elapsed_time = time.time() - self.analytics['start_time']
        return {
            'duration_seconds': elapsed_time,
            'total_frames': self.analytics['total_frames'],
            'eye_closed_events': self.analytics['eye_closed_events'],
            'yawning_events': self.analytics['yawning_events'],
            'sleeping_events': self.analytics['sleeping_events'],
            'fps': self.analytics['total_frames'] / elapsed_time if elapsed_time > 0 else 0
        }
    
    def save_json_log(self, output_path):
        """
        Simpan log detail ke JSON
        """
        report = self.get_analytics_report()
        
        output_data = {
            'video_info': {
                'total_frames': self.analytics['total_frames'],
                'duration_seconds': report['duration_seconds'],
                'processed_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            'summary': {
                'eye_closed_events': self.analytics['eye_closed_events'],
                'yawning_events': self.analytics['yawning_events'],
                'sleeping_events': self.analytics['sleeping_events']
            },
            'frame_details': self.frame_logs
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\n✓ JSON log disimpan: {output_path}")


def main(video_path=None, save_output=True, show_window=True):
    """
    Fungsi utama untuk menjalankan deteksi
    Args:
        video_path: Path ke file video (None untuk webcam)
        save_output: True untuk menyimpan video dan JSON hasil
        show_window: True untuk menampilkan window preview
    """
    # Inisialisasi detector
    detector = DrowsinessDetector('yawning_best.pt')
    
    # Buka video file atau webcam
    if video_path:
        cap = cv2.VideoCapture(video_path)
        print(f"=== Memproses Video: {video_path} ===")
    else:
        cap = cv2.VideoCapture(0)
        print("=== Menggunakan Webcam ===")
        save_output = False  # Tidak save untuk webcam
    
    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera/video")
        return
    
    # Dapatkan info video
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if video_path:
        print(f"FPS: {fps} | Total Frames: {total_frames} | Resolusi: {width}x{height}")
    
    # Setup video writer jika save_output aktif
    video_writer = None
    output_video_path = None
    output_json_path = None
    
    if save_output and video_path:
        # Buat folder output jika belum ada
        output_folder = 'output'
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        # Generate output filename
        video_name = os.path.basename(video_path)
        video_name_no_ext = os.path.splitext(video_name)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        output_video_path = os.path.join(output_folder, f"{video_name_no_ext}_annotated_{timestamp}.mp4")
        output_json_path = os.path.join(output_folder, f"{video_name_no_ext}_log_{timestamp}.json")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        print(f"Output video: {output_video_path}")
        print(f"Output JSON: {output_json_path}")
    
    print("Tekan 'q' untuk keluar")
    print("Tekan 's' untuk melihat statistik")
    if show_window:
        print("Tekan 'p' untuk pause/resume")
    
    paused = False
    frame_count = 0
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\nVideo selesai atau tidak dapat membaca frame")
                break
            
            frame_count += 1
            
            # Tampilkan progress untuk video file
            if video_path and total_frames > 0:
                progress = (frame_count / total_frames) * 100
                print(f"\rProgress: {progress:.1f}% ({frame_count}/{total_frames})", end='')
            
            # Proses frame
            processed_frame = detector.process_frame(frame)
            
            # Simpan ke video output
            if video_writer is not None:
                video_writer.write(processed_frame)
        
        # Tampilkan hasil jika show_window aktif
        if show_window:
            cv2.imshow('Drowsiness Detection System', processed_frame)
        
        # Handle keyboard input (hanya jika window ditampilkan)
        if show_window:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                report = detector.get_analytics_report()
                print("\n=== LAPORAN ANALITIK ===")
                print(f"Durasi: {report['duration_seconds']:.2f} detik")
                print(f"Total Frames: {report['total_frames']}")
                print(f"FPS: {report['fps']:.2f}")
                print(f"Eye Closed Events: {report['eye_closed_events']}")
                print(f"Yawning Events: {report['yawning_events']}")
                print(f"Sleeping Events: {report['sleeping_events']}")
                print("========================\n")
            elif key == ord('p'):
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"\n{status}")
        elif not show_window and frame_count % 30 == 0:
            # Auto continue tanpa input jika window tidak ditampilkan
            pass
    
    # Cleanup
    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"\n✓ Video annotated disimpan: {output_video_path}")
    
    if show_window:
        cv2.destroyAllWindows()
    
    # Simpan JSON log
    if save_output and output_json_path:
        detector.save_json_log(output_json_path)
    
    # Tampilkan laporan akhir
    final_report = detector.get_analytics_report()
    print("\n\n=== LAPORAN AKHIR ===")
    print(f"Durasi Total: {final_report['duration_seconds']:.2f} detik")
    print(f"Total Frames Diproses: {final_report['total_frames']}")
    print(f"Rata-rata FPS: {final_report['fps']:.2f}")
    print(f"Total Eye Closed Events: {final_report['eye_closed_events']}")
    print(f"Total Yawning Events: {final_report['yawning_events']}")
    print(f"Total Sleeping Events: {final_report['sleeping_events']}")
    print("=====================\n")


def select_video_from_folder(folder_path='input'):
    """
    Tampilkan menu untuk memilih video dari folder
    """
    import os
    
    # Buat folder input jika belum ada
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' dibuat. Silakan masukkan file video ke folder tersebut.")
        return None
    
    # Ekstensi video yang didukung
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm')
    
    # Ambil semua file video dari folder
    video_files = [f for f in os.listdir(folder_path) 
                   if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"Tidak ada file video di folder '{folder_path}'")
        print(f"Ekstensi yang didukung: {', '.join(video_extensions)}")
        return None
    
    # Tampilkan menu
    print("\n" + "="*50)
    print(f"VIDEO TERSEDIA DI FOLDER '{folder_path}':")
    print("="*50)
    
    for idx, video in enumerate(video_files, 1):
        file_path = os.path.join(folder_path, video)
        file_size = os.path.getsize(file_path) / (1024*1024)  # MB
        print(f"{idx}. {video} ({file_size:.2f} MB)")
    
    print(f"{len(video_files) + 1}. Gunakan Webcam")
    print("0. Keluar")
    print("="*50)
    
    # Input pilihan
    while True:
        try:
            choice = input("\nPilih nomor video (atau 0 untuk keluar): ").strip()
            choice = int(choice)
            
            if choice == 0:
                print("Program dibatalkan.")
                return None
            elif choice == len(video_files) + 1:
                print("Menggunakan webcam...")
                return "webcam"
            elif 1 <= choice <= len(video_files):
                selected_video = os.path.join(folder_path, video_files[choice - 1])
                print(f"\n✓ Dipilih: {video_files[choice - 1]}")
                return selected_video
            else:
                print(f"Pilihan tidak valid. Masukkan angka 0-{len(video_files) + 1}")
        except ValueError:
            print("Masukkan angka yang valid!")
        except KeyboardInterrupt:
            print("\n\nProgram dibatalkan.")
            return None


def process_all_videos(folder_path='input', output_folder='output'):
    """
    Proses semua video di folder secara otomatis
    """
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm')
    video_files = [f for f in os.listdir(folder_path) 
                   if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"Tidak ada file video di folder '{folder_path}'")
        return
    
    # Buat folder output jika belum ada
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    print(f"\n{'='*50}")
    print(f"BATCH PROCESSING: {len(video_files)} video akan diproses")
    print(f"{'='*50}\n")
    
    all_results = []
    
    for idx, video_file in enumerate(video_files, 1):
        print(f"\n[{idx}/{len(video_files)}] Memproses: {video_file}")
        print("-" * 50)
        
        video_path = os.path.join(folder_path, video_file)
        
        # Proses video dengan save output, tanpa window
        main(video_path=video_path, save_output=True, show_window=False)
        
        print(f"✓ Selesai memproses {video_file}\n")
    
    print(f"\n{'='*50}")
    print(f"✓ BATCH PROCESSING SELESAI!")
    print(f"Semua hasil disimpan di folder: {output_folder}/")
    print(f"{'='*50}\n")
    
    # Tampilkan ringkasan
    print("RINGKASAN:")
    for result in all_results:
        print(f"- {result['video_name']}: {result['sleeping_events']} sleeping events")    
    # Tampilkan ringkasan
    print("RINGKASAN:")
    for result in all_results:
        print(f"- {result['video_name']}: {result['sleeping_events']} sleeping events")


if __name__ == "__main__":
    import sys
    
    print("\n" + "="*50)
    print("SISTEM DETEKSI KANTUK - DROWSINESS DETECTOR")
    print("="*50)
    
    # Cek apakah ada argument
    if len(sys.argv) > 1:
        if sys.argv[1] == '--batch':
            # Mode batch: proses semua video
            process_all_videos()
        else:
            # Path video langsung dari argument
            main(video_path=sys.argv[1], save_output=True, show_window=True)
    else:
        # Mode interaktif: pilih dari menu
        selected = select_video_from_folder('input')
        
        if selected is None:
            pass  # User cancel
        elif selected == "webcam":
            main(save_output=False, show_window=True)  # Webcam mode
        else:
            main(video_path=selected, save_output=True, show_window=True)  # Video file