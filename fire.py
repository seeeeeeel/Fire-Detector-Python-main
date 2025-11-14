import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
import cv2
from PIL import Image, ImageTk
import threading
import time
import os

class FireDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔥 Fire Detection")
        self.root.geometry("420x360")  # small window
        self.root.configure(bg="#1a1a1a")
        self.root.resizable(False, False)

        self.model = None
        self.cap = None
        self.running = False
        self.video_label = None
        self.dots_index = 0

        self.create_loading_screen()

    # ========== LOADING SCREEN ==========
    def create_loading_screen(self):
        self.loading_label = tk.Label(
            self.root, text="🔥 Initializing Fire Detection...",
            fg="#00FFD1", bg="#1a1a1a", font=("Segoe UI", 14, "bold")
        )
        self.loading_label.pack(pady=50)

        self.progress = tk.Label(self.root, text="⏳ Loading", fg="#FF6A00", bg="#1a1a1a", font=("Segoe UI", 12))
        self.progress.pack(pady=10)

        self.root.after(100, self.animate_loading)
        threading.Thread(target=self.load_model, daemon=True).start()

    def animate_loading(self):
        dots = [".", "..", "..."]
        self.progress.config(text=f"⏳ Loading{dots[self.dots_index]}")
        self.dots_index = (self.dots_index + 1) % 3
        self.root.after(500, self.animate_loading)

    # ========== LOAD YOLO MODEL ==========
    def load_model(self):
        time.sleep(1)
        try:
            if os.path.exists("fire1.pt"):
                self.model = YOLO("fire1.pt")
            else:
                self.model = YOLO("yolov8n.pt")
            self.show_main_menu()
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Error loading model:\n{str(e)}")
            self.root.destroy()

    # ========== MAIN MENU ==========
    def show_main_menu(self):
        for widget in self.root.winfo_children():
            widget.destroy()

        tk.Label(self.root, text="🔥 Fire Detection", fg="#00FFD1", bg="#1a1a1a",
                 font=("Segoe UI", 16, "bold")).pack(pady=15)

        # Button helper
        def make_button(text, command):
            btn = tk.Button(
                self.root, 
                text=text, 
                font=("Segoe UI", 14, "bold"),  # larger font
                width=28,                        # larger width
                height=2,                        # bigger height
                bg="#222", 
                fg="#FF6A00", 
                activebackground="#00FFD1",
                activeforeground="#1a1a1a", 
                bd=0, 
                relief="flat", 
                command=command
            )
            btn.pack(pady=8)
            btn.bind("<Enter>", lambda e: btn.configure(bg="#333"))
            btn.bind("<Leave>", lambda e: btn.configure(bg="#222"))
            return btn

        make_button("🎥 Choose Video", self.choose_video)
        make_button("📷 Use Webcam", self.use_webcam)

        # Exit button at bottom
        exit_btn = tk.Button(
            self.root, text="❌ Exit", font=("Segoe UI", 12, "bold"), width=20,
            bg="#111", fg="white", activebackground="#FF0000", activeforeground="#fff",
            bd=0, relief="flat", command=self.exit_app
        )
        exit_btn.pack(side="bottom", pady=15)

    # ========== FILE CHOOSER ==========
    def choose_video(self):
        path = filedialog.askopenfilename(title="Select Video",
                                          filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if path:
            self.start_detection(path)

    def use_webcam(self):
        self.start_detection(0)

    # ========== DETECTION LOGIC ==========
    def start_detection(self, source):
        for widget in self.root.winfo_children():
            widget.destroy()

        self.video_label = tk.Label(self.root)
        self.video_label.pack(pady=5)

        self.running = True
        self.cap = cv2.VideoCapture(source)
        self.update_frame()

        stop_btn = tk.Button(self.root, text="❌ Stop Detection", font=("Segoe UI", 12, "bold"), width=22,
                             bg="#111", fg="white", activebackground="#FF0000", activeforeground="#fff",
                             bd=0, relief="flat", command=self.stop_detection)
        stop_btn.pack(pady=8)

    def update_frame(self):
        if self.running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (400, 300))  # fit window
                results = self.model(frame, stream=True)

                for info in results:
                    boxes = info.boxes
                    for idx, box in enumerate(boxes):
                        conf = float(box.conf[0])
                        Class = int(box.cls[0])
                        x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]

                        # FIRE DETECTION (red)
                        if Class == 0 and conf > 0.5:  # assuming 0 = fire
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            label = f"fire {conf:.2f}"  # smaller text
                            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            text_x = x1 + 2
                            text_y = y1 + h + 2 if y1 + h + 2 < y2 else y2 - 2
                            cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                        # PERSON DETECTION (blue)
                        elif Class == 1 and conf > 0.5:  # assuming 1 = person
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                            label = f"person {conf:.2f}"
                            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            text_x = x1 + 2
                            text_y = y1 + h + 2 if y1 + h + 2 < y2 else y2 - 2
                            cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)

            self.root.after(10, self.update_frame)
        else:
            if self.cap:
                self.cap.release()
            self.show_main_menu()

    def stop_detection(self):
        self.running = False

    def exit_app(self):
        self.running = False
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FireDetectorApp(root)
    root.mainloop()
