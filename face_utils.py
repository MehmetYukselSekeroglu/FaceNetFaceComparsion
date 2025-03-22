import cv2
import numpy as np
import torch
from PIL import Image
from mtcnn import MTCNN
from facenet_pytorch import InceptionResnetV1

# MTCNN yüz detektörü
detector = MTCNN()

# FaceNet modeli
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
facenet_model = InceptionResnetV1(pretrained='vggface2').to(device).eval()


def detect_face(image):
    """MTCNN ile görüntüdeki yüzleri tespit eder"""
    if isinstance(image, np.ndarray):
        # OpenCV BGR formatından RGB'ye dönüştürme
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
        
    # MTCNN ile yüz tespiti
    faces = detector.detect_faces(image_rgb)
    return faces


def get_face_embedding(face_img):
    """FaceNet ile yüz gömme vektörü oluşturur"""
    # Yüz görüntüsünü önişleme
    face_img = cv2.resize(face_img, (160, 160))
    face_img = face_img.astype(np.float32) / 255.0
    
    # Tensor'a dönüştürme
    face_tensor = torch.from_numpy(np.transpose(face_img, (2, 0, 1))).float().to(device)
    face_tensor = face_tensor.unsqueeze(0)  # Batch boyutu ekleme
    
    # FaceNet modelinden embedding alma
    with torch.no_grad():
        embedding = facenet_model(face_tensor).cpu().numpy()[0]
    
    return embedding


def extract_face(image, face_location, margin=20):
    """Tespit edilen yüz konumundan yüz görüntüsünü çıkarır"""
    x, y, width, height = face_location['box']
    
    # Margin ekleyerek yüzü çıkarma
    x_min = max(x - margin, 0)
    y_min = max(y - margin, 0)
    x_max = min(x + width + margin, image.shape[1])
    y_max = min(y + height + margin, image.shape[0])
    
    face = image[y_min:y_max, x_min:x_max]
    return face


def compute_similarity(embedding1, embedding2):
    """İki yüz gömme vektörü arasındaki benzerliği hesaplar"""
    # Cosine benzerliği hesaplama
    similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
    return similarity


def is_same_person(embedding1, embedding2, threshold=0.7):
    """İki yüz gömme vektörünün aynı kişiye ait olup olmadığını kontrol eder"""
    similarity = compute_similarity(embedding1, embedding2)
    return similarity > threshold, similarity 