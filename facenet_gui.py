#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                           QPushButton, QLabel, QFileDialog, QSlider, QMessageBox, 
                           QTabWidget, QGroupBox, QFormLayout, QComboBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize

# Yardımcı modülü içe aktar
from face_utils import detect_face, extract_face, get_face_embedding, is_same_person

class FaceDetectionThread(QThread):
    """Arka planda yüz tespiti yapan thread"""
    detection_complete = pyqtSignal(object, object, object)
    
    def __init__(self, image):
        super().__init__()
        self.image = image
        
    def run(self):
        faces = detect_face(self.image)
            
        if not faces:
            self.detection_complete.emit(None, None, "Yüz bulunamadı!")
            return
            
        # İlk tespit edilen yüzü al
        face = faces[0]
        face_img = extract_face(self.image, face)
            
        # Yüz embedding vektörünü hesapla
        embedding = get_face_embedding(face_img)
        
        self.detection_complete.emit(face, embedding, None)

class CameraThread(QThread):
    """Kamera görüntüsü yakalama thread'i"""
    frame_captured = pyqtSignal(np.ndarray)
    
    def __init__(self, camera_id=0):
        super().__init__()
        self.camera_id = camera_id
        self.running = True
        
    def run(self):
        # Kamera açma
        cap = cv2.VideoCapture(self.camera_id)
        
        while self.running:
            ret, frame = cap.read()
            if ret:
                self.frame_captured.emit(frame)
                
        # Kaynakları temizle
        cap.release()
        
    def stop(self):
        """Kamera yakalamayı durdur"""
        self.running = False
        self.wait()

class FaceNetApp(QMainWindow):
    """FaceNet yüz karşılaştırma uygulaması"""
    
    def __init__(self):
        super().__init__()
        
        # Ana pencere ayarları
        self.setWindowTitle("FaceNet Yüz Karşılaştırma")
        self.setGeometry(100, 100, 1000, 700)
        
        # Değişkenler
        self.reference_image = None
        self.reference_embedding = None
        self.comparison_image = None
        self.comparison_embedding = None
        self.threshold = 0.7
        self.camera_thread = None
        self.camera_frame = None
        self.reference_face_img = None
        
        # UI kurulumu
        self.setup_ui()
        
    def setup_ui(self):
        """UI bileşenlerini oluşturur"""
        # Ana widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        
        # Sekme widget'ı
        tab_widget = QTabWidget()
        
        # Sekme 1: Resim karşılaştırma
        image_compare_tab = QWidget()
        image_layout = QVBoxLayout(image_compare_tab)
        
        # Resimler için alan
        images_layout = QHBoxLayout()
        
        # Referans resim grubu
        reference_group = QGroupBox("Referans Resim")
        reference_layout = QVBoxLayout(reference_group)
        
        self.reference_btn = QPushButton("Referans Resim Yükle")
        self.reference_btn.clicked.connect(self.load_reference)
        
        self.reference_label = QLabel()
        self.reference_label.setAlignment(Qt.AlignCenter)
        self.reference_label.setMinimumSize(320, 240)
        self.reference_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        self.reference_face_label = QLabel("Tespit Edilen Yüz")
        self.reference_face_label.setAlignment(Qt.AlignCenter)
        self.reference_face_label.setFixedSize(160, 160)
        self.reference_face_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        reference_layout.addWidget(self.reference_btn)
        reference_layout.addWidget(self.reference_label)
        reference_layout.addWidget(self.reference_face_label)
        
        # Karşılaştırma resim grubu
        comparison_group = QGroupBox("Karşılaştırma Resmi")
        comparison_layout = QVBoxLayout(comparison_group)
        
        self.comparison_btn = QPushButton("Karşılaştırma Resmi Yükle")
        self.comparison_btn.clicked.connect(self.load_comparison)
        
        self.comparison_label = QLabel()
        self.comparison_label.setAlignment(Qt.AlignCenter)
        self.comparison_label.setMinimumSize(320, 240)
        self.comparison_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        self.comparison_face_label = QLabel("Tespit Edilen Yüz")
        self.comparison_face_label.setAlignment(Qt.AlignCenter)
        self.comparison_face_label.setFixedSize(160, 160)
        self.comparison_face_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        comparison_layout.addWidget(self.comparison_btn)
        comparison_layout.addWidget(self.comparison_label)
        comparison_layout.addWidget(self.comparison_face_label)
        
        # Görüntüleri düzene ekle
        images_layout.addWidget(reference_group)
        images_layout.addWidget(comparison_group)
        
        # Kontrol paneli
        control_group = QGroupBox("Kontroller")
        control_layout = QVBoxLayout(control_group)
        
        # Benzerlik eşiği ayarı
        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel("Benzerlik Eşiği:"))
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(0)
        self.threshold_slider.setMaximum(100)
        self.threshold_slider.setValue(int(self.threshold * 100))
        self.threshold_slider.valueChanged.connect(self.update_threshold)
        self.threshold_label = QLabel(f"{self.threshold:.2f}")
        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_label)
        
        # Karşılaştır butonu
        self.compare_btn = QPushButton("Karşılaştır")
        self.compare_btn.clicked.connect(self.compare_faces)
        self.compare_btn.setEnabled(False)
        
        # Sonuçlar
        self.result_label = QLabel("Sonuç: -")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        self.similarity_label = QLabel("Benzerlik: -")
        self.similarity_label.setAlignment(Qt.AlignCenter)
        
        # Kontrolleri düzene ekle
        control_layout.addLayout(threshold_layout)
        control_layout.addWidget(self.compare_btn)
        control_layout.addWidget(self.result_label)
        control_layout.addWidget(self.similarity_label)
        control_layout.addStretch()
        
        # Tüm bileşenleri ana düzene ekle
        image_layout.addLayout(images_layout)
        image_layout.addWidget(control_group)
        
        # Sekme 2: Kamera karşılaştırma
        camera_tab = QWidget()
        camera_layout = QVBoxLayout(camera_tab)
        
        # Üst panel
        camera_top_layout = QHBoxLayout()
        
        # Referans resim alanı
        camera_ref_group = QGroupBox("Referans Yüz")
        camera_ref_layout = QVBoxLayout(camera_ref_group)
        
        self.camera_ref_btn = QPushButton("Referans Resim Yükle")
        self.camera_ref_btn.clicked.connect(self.load_camera_reference)
        
        self.camera_ref_img_label = QLabel()
        self.camera_ref_img_label.setAlignment(Qt.AlignCenter)
        self.camera_ref_img_label.setFixedSize(160, 160)
        self.camera_ref_img_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        camera_ref_layout.addWidget(self.camera_ref_btn)
        camera_ref_layout.addWidget(self.camera_ref_img_label)
        
        # Kamera kontrolleri
        camera_control_group = QGroupBox("Kamera Kontrolleri")
        camera_control_layout = QVBoxLayout(camera_control_group)
        
        # Kamera seçimi
        camera_select_layout = QHBoxLayout()
        camera_select_layout.addWidget(QLabel("Kamera:"))
        self.camera_combo = QComboBox()
        
        # Kullanılabilir kameraları ekle
        for i in range(4):  # 0-3 arası kameraları kontrol et
            self.camera_combo.addItem(f"Kamera {i}", i)
            
        camera_select_layout.addWidget(self.camera_combo)
        
        # Başlat/Durdur butonu
        self.camera_start_btn = QPushButton("Başlat")
        self.camera_start_btn.clicked.connect(self.toggle_camera)
        self.camera_start_btn.setEnabled(False)  # Referans yüklenmeden devre dışı
        
        # Eşik ayarı
        camera_threshold_layout = QHBoxLayout()
        camera_threshold_layout.addWidget(QLabel("Benzerlik Eşiği:"))
        self.camera_threshold_slider = QSlider(Qt.Horizontal)
        self.camera_threshold_slider.setMinimum(0)
        self.camera_threshold_slider.setMaximum(100)
        self.camera_threshold_slider.setValue(int(self.threshold * 100))
        self.camera_threshold_slider.valueChanged.connect(self.update_camera_threshold)
        self.camera_threshold_label = QLabel(f"{self.threshold:.2f}")
        camera_threshold_layout.addWidget(self.camera_threshold_slider)
        camera_threshold_layout.addWidget(self.camera_threshold_label)
        
        # Kontrolleri düzene ekle
        camera_control_layout.addLayout(camera_select_layout)
        camera_control_layout.addWidget(self.camera_start_btn)
        camera_control_layout.addLayout(camera_threshold_layout)
        camera_control_layout.addStretch()
        
        # Üst panele ekle
        camera_top_layout.addWidget(camera_ref_group)
        camera_top_layout.addWidget(camera_control_group)
        camera_top_layout.addStretch()
        
        # Kamera görüntü alanı
        self.camera_view_label = QLabel("Kamera bekleniyor...")
        self.camera_view_label.setAlignment(Qt.AlignCenter)
        self.camera_view_label.setMinimumSize(640, 480)
        self.camera_view_label.setStyleSheet("border: 1px solid black; background-color: #f0f0f0;")
        
        # Kamera sekmesine tüm bileşenleri ekle
        camera_layout.addLayout(camera_top_layout)
        camera_layout.addWidget(self.camera_view_label)
        
        # Sekmeleri ekle
        tab_widget.addTab(image_compare_tab, "Resim Karşılaştırma")
        tab_widget.addTab(camera_tab, "Kamera ile Karşılaştırma")
        
        # Ana düzene sekme widget'ını ekle
        main_layout.addWidget(tab_widget)
        
    def load_reference(self):
        """Referans resim yükleme"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Referans Resim Seç", "", 
                                                 "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        
        if not file_path:
            return
            
        # Resmi yükle
        image = cv2.imread(file_path)
        
        if image is None:
            QMessageBox.warning(self, "Hata", "Resim yüklenemedi!")
            return
            
        self.reference_image = image
        
        # Resmi göster
        pixmap = self.convert_cv_to_pixmap(image)
        self.reference_label.setPixmap(pixmap.scaled(
            self.reference_label.width(), self.reference_label.height(), 
            Qt.KeepAspectRatio
        ))
        
        # Yüz tespiti başlat
        self.detect_reference_face()
        
    def load_comparison(self):
        """Karşılaştırma resmi yükleme"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Karşılaştırma Resmi Seç", "", 
                                                 "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        
        if not file_path:
            return
            
        # Resmi yükle
        image = cv2.imread(file_path)
        
        if image is None:
            QMessageBox.warning(self, "Hata", "Resim yüklenemedi!")
            return
            
        self.comparison_image = image
        
        # Resmi göster
        pixmap = self.convert_cv_to_pixmap(image)
        self.comparison_label.setPixmap(pixmap.scaled(
            self.comparison_label.width(), self.comparison_label.height(), 
            Qt.KeepAspectRatio
        ))
        
        # Yüz tespiti başlat
        self.detect_comparison_face()
    
    def detect_reference_face(self):
        """Referans resimde yüz tespiti"""
        if self.reference_image is None:
            return
            
        # Face detection thread'i başlat
        self.detection_thread1 = FaceDetectionThread(self.reference_image)
        self.detection_thread1.detection_complete.connect(
            lambda face, embedding, error: self.handle_reference_detection(face, embedding, error)
        )
        self.detection_thread1.start()
        
    def detect_comparison_face(self):
        """Karşılaştırma resminde yüz tespiti"""
        if self.comparison_image is None:
            return
            
        # Face detection thread'i başlat
        self.detection_thread2 = FaceDetectionThread(self.comparison_image)
        self.detection_thread2.detection_complete.connect(
            lambda face, embedding, error: self.handle_comparison_detection(face, embedding, error)
        )
        self.detection_thread2.start()
        
    def handle_reference_detection(self, face, embedding, error):
        """Referans yüz tespiti sonuçlarını işle"""
        if error:
            QMessageBox.warning(self, "Uyarı", error)
            return
            
        # Yüz embedding'ini sakla
        self.reference_embedding = embedding
        
        # Yüz görüntüsünü çıkar ve göster
        face_img = extract_face(self.reference_image, face)
        self.reference_face_img = face_img
        
        # Yüz görüntüsünü göster
        pixmap = self.convert_cv_to_pixmap(face_img)
        self.reference_face_label.setPixmap(pixmap.scaled(
            self.reference_face_label.width(), self.reference_face_label.height(),
            Qt.KeepAspectRatio
        ))
        
        # Karşılaştır butonunu güncelle
        self.update_compare_button()
        
    def handle_comparison_detection(self, face, embedding, error):
        """Karşılaştırma yüz tespiti sonuçlarını işle"""
        if error:
            QMessageBox.warning(self, "Uyarı", error)
            return
            
        # Yüz embedding'ini sakla
        self.comparison_embedding = embedding
        
        # Yüz görüntüsünü çıkar ve göster
        face_img = extract_face(self.comparison_image, face)
        
        # Yüz görüntüsünü göster
        pixmap = self.convert_cv_to_pixmap(face_img)
        self.comparison_face_label.setPixmap(pixmap.scaled(
            self.comparison_face_label.width(), self.comparison_face_label.height(),
            Qt.KeepAspectRatio
        ))
        
        # Karşılaştır butonunu güncelle
        self.update_compare_button()
        
    def update_compare_button(self):
        """Karşılaştırma butonunun durumunu güncelle"""
        self.compare_btn.setEnabled(
            self.reference_embedding is not None and 
            self.comparison_embedding is not None
        )
        
    def update_threshold(self):
        """Benzerlik eşiğini güncelle"""
        self.threshold = self.threshold_slider.value() / 100
        self.threshold_label.setText(f"{self.threshold:.2f}")
        
    def compare_faces(self):
        """İki yüz arasında karşılaştırma yap"""
        if self.reference_embedding is None or self.comparison_embedding is None:
            QMessageBox.warning(self, "Uyarı", "Lütfen önce iki resim yükleyin ve yüzleri tespit edin!")
            return
            
        # Yüzleri karşılaştır
        is_match, similarity = is_same_person(
            self.reference_embedding, 
            self.comparison_embedding, 
            threshold=self.threshold
        )
        
        # Sonuçları göster
        if is_match:
            self.result_label.setText("Sonuç: AYNI KİŞİ")
            self.result_label.setStyleSheet("font-size: 16px; font-weight: bold; color: green;")
        else:
            self.result_label.setText("Sonuç: FARKLI KİŞİLER")
            self.result_label.setStyleSheet("font-size: 16px; font-weight: bold; color: red;")
            
        self.similarity_label.setText(f"Benzerlik: {similarity:.4f}")
        
    def load_camera_reference(self):
        """Kamera karşılaştırma sekmesi için referans resim yükle"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Referans Resim Seç", "", 
                                                 "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        
        if not file_path:
            return
            
        # Resmi yükle
        image = cv2.imread(file_path)
        
        if image is None:
            QMessageBox.warning(self, "Hata", "Resim yüklenemedi!")
            return
            
        try:
            # Yüz tespiti
            faces = detect_face(image)
            
            if not faces:
                QMessageBox.warning(self, "Uyarı", "Resimde yüz bulunamadı!")
                return
                
            # İlk yüzü al
            face = faces[0]
            
            # Yüz görüntüsünü çıkar ve sakla
            face_img = extract_face(image, face)
            self.reference_face_img = face_img
            
            # Embedding hesapla
            self.reference_embedding = get_face_embedding(face_img)
            
            # Referans yüz görüntüsünü göster
            pixmap = self.convert_cv_to_pixmap(face_img)
            self.camera_ref_img_label.setPixmap(pixmap.scaled(
                self.camera_ref_img_label.width(), self.camera_ref_img_label.height(),
                Qt.KeepAspectRatio
            ))
            
            # Kamera başlat butonunu etkinleştir
            self.camera_start_btn.setEnabled(True)
            
        except Exception as e:
            QMessageBox.warning(self, "Hata", f"Yüz tespiti sırasında bir hata oluştu: {e}")
    
    def update_camera_threshold(self):
        """Kamera modu için benzerlik eşiğini güncelle"""
        self.threshold = self.camera_threshold_slider.value() / 100
        self.camera_threshold_label.setText(f"{self.threshold:.2f}")
    
    def toggle_camera(self):
        """Kamerayı başlat/durdur"""
        if self.camera_thread is None or not self.camera_thread.isRunning():
            # Kamerayı başlat
            camera_id = self.camera_combo.currentData()
            self.camera_thread = CameraThread(camera_id)
            self.camera_thread.frame_captured.connect(self.process_camera_frame)
            self.camera_thread.start()
            self.camera_start_btn.setText("Durdur")
        else:
            # Kamerayı durdur
            self.camera_thread.stop()
            self.camera_start_btn.setText("Başlat")
    
    def process_camera_frame(self, frame):
        """Kameradan gelen görüntüyü işle ve görüntüle"""
        # Kare kopyasını sakla
        self.camera_frame = frame.copy()
        
        try:
            # Yüz tespiti yap
            faces = detect_face(frame)
            
            # Tespit edilen yüzleri işaretle ve karşılaştır
            for face in faces:
                x, y, w, h = face['box']
                
                # Yüzü çıkar
                face_img = extract_face(frame, face)
                
                # Yüz embedding'i hesapla
                face_embedding = get_face_embedding(face_img)
                
                # Referans yüz ile karşılaştır
                is_match, similarity = is_same_person(
                    self.reference_embedding, 
                    face_embedding, 
                    threshold=self.threshold
                )
                
                # Eşleşme durumuna göre renk belirle
                if is_match:
                    color = (0, 255, 0)  # Yeşil (BGR)
                    text = f"Eşleşme: {similarity:.2f}"
                else:
                    color = (0, 0, 255)  # Kırmızı (BGR)
                    text = f"Farklı: {similarity:.2f}"
                
                # Yüz çevresine dikdörtgen çiz
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Bilgi metni ekle
                cv2.putText(
                    frame, text, (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
            
        except Exception as e:
            print(f"Görüntü işleme hatası: {e}")
        
        # İşlenmiş kareyi göster
        pixmap = self.convert_cv_to_pixmap(frame)
        self.camera_view_label.setPixmap(pixmap.scaled(
            self.camera_view_label.width(), self.camera_view_label.height(),
            Qt.KeepAspectRatio
        ))
    
    def convert_cv_to_pixmap(self, cv_img):
        """OpenCV görüntüsünü QPixmap'e dönüştür"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_image)
    
    def closeEvent(self, event):
        """Uygulama kapatıldığında thread'leri temizle"""
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceNetApp()
    window.show()
    sys.exit(app.exec_()) 