import tkinter as tk
import threading
import cv2
import mss
import numpy as np
import time

# --- KONFIGURASI PINTAR ---
EAR_THRESHOLD = 0.25      # Batas mata merem
CONSEC_FRAMES = 15        # Durasi merem (frame)
GESTURE_FRAMES = 15       # Durasi tangan nempel di dagu baru dianggap ngantuk
MAX_FACES = 200           # Deteksi wajah (Unlimited-ish)

class OverlayApp:
    def __init__(self, root):
        self.root = root
        self.is_running = False
        self.ai_ready = False
        
        # Dictionary untuk menyimpan status tiap wajah (biar stabil)
        self.face_tracking = {} 
        
        # Variabel untuk Dashboard
        self.summary = {'total': 0, 'fokus': 0, 'ngantuk': 0, 'gestur': 0}

        self.setup_ui()
        threading.Thread(target=self.init_ai, daemon=True).start()

    def setup_ui(self):
        self.root.title("Skripsi Dashboard Monitoring")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        self.root.geometry(f"{screen_width}x{screen_height}+0+0")
        
        # Transparan & Overlay
        self.root.wm_attributes("-transparentcolor", "black")
        self.root.wm_attributes("-topmost", True)
        self.root.overrideredirect(True)
        self.root.configure(bg="black")

        self.canvas = tk.Canvas(self.root, width=screen_width, height=screen_height, 
                                bg="black", highlightthickness=0)
        self.canvas.pack()

        # --- TOMBOL KONTROL ---
        self.btn_frame = tk.Frame(self.root, bg="#333333")
        self.btn_frame.place(x=10, y=10)
        
        self.lbl_status = tk.Label(self.btn_frame, text="LOADING...", fg="yellow", bg="#333333", font=("Segoe UI", 10))
        self.lbl_status.pack(side="left", padx=10)
        
        self.btn_start = tk.Button(self.btn_frame, text="START MONITORING", command=self.toggle_app, 
                                   bg="#007acc", fg="white", font=("Segoe UI", 10, "bold"), relief="flat")
        self.btn_start.pack(side="left", padx=5, pady=5)
        
        self.btn_exit = tk.Button(self.btn_frame, text="X", command=self.root.destroy, 
                                  bg="#d32f2f", fg="white", font=("Segoe UI", 10, "bold"), relief="flat")
        self.btn_exit.pack(side="left", padx=5, pady=5)

    def init_ai(self):
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=MAX_FACES,     # Unlimited (sampai 100)
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                max_num_hands=MAX_FACES * 2, # Asumsi tangan banyak
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            self.ai_ready = True
            self.root.after(0, lambda: self.lbl_status.config(text="SIAP", fg="white"))
        except Exception as e:
            print(f"Error AI: {e}")
            self.root.after(0, lambda: self.lbl_status.config(text="AI GAGAL", fg="red"))

    def toggle_app(self):
        if not self.is_running:
            self.is_running = True
            self.btn_start.config(text="STOP MONITORING", bg="orange")
            threading.Thread(target=self.process_screen, daemon=True).start()
        else:
            self.is_running = False
            self.btn_start.config(text="START MONITORING", bg="#007acc")
            self.canvas.delete("all")

    def dist_euc(self, p1, p2):
        return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5

    def calculate_ear(self, face_landmarks, indices):
        p = [face_landmarks.landmark[i] for i in indices]
        return (self.dist_euc(p[1], p[5]) + self.dist_euc(p[2], p[4])) / (2.0 * self.dist_euc(p[0], p[3]))

    def process_screen(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            LEFT_EYE = [33, 160, 158, 133, 153, 144]
            RIGHT_EYE = [362, 385, 387, 266, 373, 380]
            
            # Titik Kunci Wajah untuk Gestur
            CHIN_IDX = 152  # Dagu Bawah
            NOSE_IDX = 1    # Ujung Hidung
            EYE_LEVEL_IDX = 10 # Jidat/Mata (buat batas atas)

            while self.is_running:
                if not self.ai_ready: break
                
                screenshot = np.array(sct.grab(monitor))
                frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
                h, w, _ = frame.shape
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                results_face = self.face_mesh.process(frame_rgb)
                results_hands = self.hands.process(frame_rgb)
                
                faces_to_draw = []
                
                # Reset Summary Counter
                current_summary = {'total': 0, 'fokus': 0, 'ngantuk': 0, 'gestur': 0}

                # 1. Analisis Tangan (Cari lokasi semua tangan dulu)
                hand_positions = []
                if results_hands.multi_hand_landmarks:
                    for hand_lm in results_hands.multi_hand_landmarks:
                        # PERBAIKAN: Ambil banyak titik perwakilan agar deteksi 2 tangan lebih sensitif
                        # 0: Pergelangan, 4: Ujung Jempol, 8: Ujung Telunjuk, 9: Pangkal Jari, 12: Ujung Jari Tengah
                        for pt_idx in [0, 4, 8, 9, 12]:
                            hand_positions.append(hand_lm.landmark[pt_idx])

                if results_face.multi_face_landmarks:
                    current_summary['total'] = len(results_face.multi_face_landmarks)
                    
                    for i, face_landmarks in enumerate(results_face.multi_face_landmarks):
                        # Init Tracking
                        if i not in self.face_tracking:
                            self.face_tracking[i] = {'blink_counter': 0, 'gesture_counter': 0}

                        # A. Cek EAR (Mata)
                        avg_ear = (self.calculate_ear(face_landmarks, LEFT_EYE) + 
                                   self.calculate_ear(face_landmarks, RIGHT_EYE)) / 2.0

                        # B. Cek Gestur Pintar (Smart Hand Detection)
                        is_gesture_bad = False
                        chin = face_landmarks.landmark[CHIN_IDX]
                        nose = face_landmarks.landmark[NOSE_IDX]
                        forehead = face_landmarks.landmark[EYE_LEVEL_IDX]
                        
                        for hand_pt in hand_positions:
                            # Hitung jarak tangan ke Dagu
                            dist_to_chin = ((hand_pt.x - chin.x)**2 + (hand_pt.y - chin.y)**2)**0.5
                            
                            # LOGIKA BARU:
                            # 1. Tangan harus DEKAT dengan Dagu/Mulut (Jarak dilonggarkan < 0.18 untuk 2 tangan)
                            # 2. Tangan harus DI BAWAH Mata/Hidung (y > nose.y). 
                            if dist_to_chin < 0.18 and hand_pt.y > nose.y:
                                is_gesture_bad = True
                                break
                        
                        # C. Tentukan Status
                        status = "FOKUS"
                        color = "#00FF00"

                        # PRIORITAS 1: Mata Merem (Ngantuk - Bahaya Tertinggi)
                        if avg_ear < EAR_THRESHOLD:
                            self.face_tracking[i]['blink_counter'] += 1
                            self.face_tracking[i]['gesture_counter'] = 0 # Reset gestur karena ngantuk dominan
                            
                            if self.face_tracking[i]['blink_counter'] > CONSEC_FRAMES:
                                status = "MENGANTUK!"
                                color = "red"
                                current_summary['ngantuk'] += 1
                            else:
                                current_summary['fokus'] += 1
                                
                        # PRIORITAS 2: Mata Melek, tapi Bertopang Dagu (Bosan)
                        elif is_gesture_bad:
                            self.face_tracking[i]['gesture_counter'] += 1
                            self.face_tracking[i]['blink_counter'] = 0 # Reset blink
                            
                            if self.face_tracking[i]['gesture_counter'] > GESTURE_FRAMES:
                                status = "GESTUR (BOSAN)"
                                color = "yellow"
                                current_summary['gestur'] += 1
                            else:
                                current_summary['fokus'] += 1
                                
                        # PRIORITAS 3: Mata Melek & Tangan Bebas (Fokus)
                        else:
                            self.face_tracking[i]['blink_counter'] = 0
                            self.face_tracking[i]['gesture_counter'] = 0
                            current_summary['fokus'] += 1

                        # D. Simpan Koordinat untuk Digambar
                        x_min, y_min = w, h
                        x_max, y_max = 0, 0
                        for id_lm in [10, 454, 234, 152]: # Batas wajah
                            lm = face_landmarks.landmark[id_lm]
                            cx, cy = int(lm.x * w), int(lm.y * h)
                            if cx < x_min: x_min = cx
                            if cx > x_max: x_max = cx
                            if cy < y_min: y_min = cy
                            if cy > y_max: y_max = cy
                        
                        faces_to_draw.append({
                            'rect': (x_min-10, y_min-40, x_max+10, y_max+10),
                            'text': f"{status}",
                            'color': color
                        })

                self.summary = current_summary
                self.root.after(0, lambda f=faces_to_draw: self.draw_canvas(f))
                time.sleep(0.03)

    def draw_canvas(self, faces):
        self.canvas.delete("all")
        
        # 1. GAMBAR DASHBOARD DOSEN (Scoreboard)
        # Kotak Background Dashboard
        dash_w, dash_h = 400, 40
        cx = self.root.winfo_screenwidth() // 2
        self.canvas.create_rectangle(cx - 200, 10, cx + 200, 50, fill="#222222", outline="white", width=2)
        
        # Teks Dashboard
        summ = self.summary
        text_dash = f"TOTAL: {summ['total']}   |   FOKUS: {summ['fokus']}   |   GESTUR: {summ['gestur']}   |   NGANTUK: {summ['ngantuk']}"
        self.canvas.create_text(cx, 30, text=text_dash, fill="white", font=("Segoe UI", 11, "bold"))
        
        # 2. GAMBAR KOTAK WAJAH
        for f in faces:
            x1, y1, x2, y2 = f['rect']
            color = f['color']
            # Kotak
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
            # Label
            self.canvas.create_text(x1, y1-10, text=f['text'], fill=color, anchor="w", font=("Segoe UI", 9, "bold"))

if __name__ == "__main__":
    root = tk.Tk()
    app = OverlayApp(root)
    root.mainloop()