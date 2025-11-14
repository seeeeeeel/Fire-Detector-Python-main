# futuristic_fire_gui.py
import sys
import cv2
import math
from PyQt6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, 
                             QVBoxLayout, QHBoxLayout, QProgressBar, QFileDialog)
from PyQt6.QtGui import QPixmap, QImage, QFont
from PyQt6.QtCore import QTimer, Qt, QPropertyAnimation, QRect
from ultralytics import YOLO
import cvzone

# --- YOLO model ---
model = YOLO("fire1.pt")
classnames = ['fire']

# --- Splash/Loading Screen ---
class SplashScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔥 Fire Detection Pro 🔥")
        self.setGeometry(400, 200, 500, 300)
        self.setStyleSheet("background-color: #1E1E1E;")
        
        layout = QVBoxLayout()
        self.label = QLabel("Initializing Fire Detection System...")
        self.label.setStyleSheet("color: white;")
        self.label.setFont(QFont("Segoe UI", 12))
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.progress = QProgressBar()
        self.progress.setStyleSheet("""
            QProgressBar {
                border: 2px solid #FF4500;
                border-radius: 10px;
                text-align: center;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #FF4500;
                border-radius: 10px;
            }
        """)
        self.progress.setMaximum(100)
        
        layout.addStretch()
        layout.addWidget(self.label)
        layout.addWidget(self.progress)
        layout.addStretch()
        self.setLayout(layout)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.loading)
        self.timer.start(30)
        self.value = 0

    def loading(self):
        self.value += 1
        self.progress.setValue(self.value)
        if self.value >= 100:
            self.timer.stop()
            self.close()
            self.main = MainWindow()
            self.main.show()

# --- Main Dashboard ---
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔥 Fire Detection Dashboard 🔥")
        self.setGeometry(300, 100, 800, 600)
        self.setStyleSheet("background-color: #121212; color: white; font-family: 'Segoe UI';")
        
        layout = QVBoxLayout()
        self.title = QLabel("Fire Detection System")
        self.title.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.select_btn = QPushButton("Select Video/Image")
        self.select_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF4500; color: white; border-radius: 10px;
                padding: 10px; font-size: 14px;
            }
            QPushButton:hover {
                background-color: #FF6347;
            }
        """)
        self.select_btn.clicked.connect(self.select_file)
        
        self.webcam_btn = QPushButton("Use Webcam")
        self.webcam_btn.setStyleSheet("""
            QPushButton {
                background-color: #00C853; color: white; border-radius: 10px;
                padding: 10px; font-size: 14px;
            }
            QPushButton:hover {
                background-color: #1DE9B6;
            }
        """)
        self.webcam_btn.clicked.connect(self.start_webcam)
        
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.select_btn)
        btn_layout.addWidget(self.webcam_btn)
        
        layout.addWidget(self.title)
        layout.addStretch()
        layout.addLayout(btn_layout)
        layout.addStretch()
        
        self.setLayout(layout)
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.detection_running = False

    # --- File selection ---
    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video/Image", "", 
                                              "Video Files (*.mp4 *.avi);;Image Files (*.jpg *.png)")
        if path:
            if path.endswith(('.mp4', '.avi')):
                self.cap = cv2.VideoCapture(path)
                self.detection_running = True
                self.timer.start(30)
            else:
                self.detect_image(path)
                
    # --- Webcam ---
    def start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        self.detection_running = True
        self.timer.start(30)
        
    # --- Detect video frames ---
    def update_frame(self):
        if self.detection_running and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.release()
                self.timer.stop()
                return
            frame = cv2.resize(frame, (640,480))
            result = model(frame, stream=True)
            
            for info in result:
                boxes = info.boxes
                for box in boxes:
                    confidence = math.ceil(box.conf[0]*100)
                    Class = int(box.cls[0])
                    if confidence > 50:
                        x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),5)
                        cvzone.putTextRect(frame, f'{classnames[Class]} {confidence}%', [x1 + 8, y1 + 100],
                                           scale=1.2, thickness=2)
            cv2.imshow("Fire Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.cap.release()
                self.timer.stop()
                cv2.destroyAllWindows()

    # --- Detect static image ---
    def detect_image(self, path):
        frame = cv2.imread(path)
        frame = cv2.resize(frame, (640,480))
        result = model(frame, stream=True)
        
        for info in result:
            boxes = info.boxes
            for box in boxes:
                confidence = math.ceil(box.conf[0]*100)
                Class = int(box.cls[0])
                if confidence > 50:
                    x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),5)
                    cvzone.putTextRect(frame, f'{classnames[Class]} {confidence}%', [x1 + 8, y1 + 100],
                                       scale=1.2, thickness=2)
        cv2.imshow("Fire Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        

# --- Run App ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    splash = SplashScreen()
    splash.show()
    sys.exit(app.exec())
