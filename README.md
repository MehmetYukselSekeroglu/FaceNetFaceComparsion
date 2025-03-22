# Yüz Karşılaştırma Uygulamaları

Bu proje, iki farklı teknoloji kullanarak yüz karşılaştırma yapan iki ayrı GUI uygulaması içerir:

1. **FaceNet Uygulaması**: Google FaceNet teknolojisini kullanarak yüz karşılaştırması yapan uygulama
2. **DeepStream Uygulaması**: NVIDIA DeepStream teknolojisini kullanarak yüz karşılaştırması yapan uygulama

Her iki uygulama da yüz tanıma ve karşılaştırma algoritmalarının doğruluğunu test etmek için geliştirilmiştir.

## FaceNet Uygulaması

FaceNet uygulaması, Google'ın geliştirdiği FaceNet modelini kullanarak yüz karşılaştırması yapar. FaceNet, yüzleri 128 boyutlu bir vektör uzayına dönüştürerek yüz tanıma işlemini gerçekleştirir.

### Özellikler:

- İki resim arasında yüz karşılaştırma
- Kamera ile gerçek zamanlı yüz karşılaştırma
- MTCNN yüz tespiti
- Benzerlik eşiği ayarı
- Eşleşme sonuçlarının görselleştirilmesi

## DeepStream Uygulaması

DeepStream uygulaması, NVIDIA'nın geliştirdiği DeepStream SDK'yı kullanarak yüz tespiti ve karşılaştırması yapar. DeepStream, yüksek performanslı video analizi için optimize edilmiş bir framework'tür.

### Özellikler:

- Kamera veya video dosyası üzerinde yüz tespiti
- Referans yüz ile gerçek zamanlı karşılaştırma
- DeepStream pipeline entegrasyonu
- Benzerlik eşiği ayarı
- Eşleşme sonuçlarının görselleştirilmesi

## Kurulum

### Önkoşullar

Her iki uygulama için farklı bağımlılıklar gereklidir:

#### FaceNet Uygulaması için:

- Python 3.7+
- PyQt5
- OpenCV
- TensorFlow
- FaceNet-PyTorch
- MTCNN

#### DeepStream Uygulaması için:

- Python 3.7+
- PyQt5
- OpenCV
- NVIDIA GPU (CUDA destekli)
- NVIDIA DeepStream SDK
- GStreamer

### Paketlerin Kurulumu

Her uygulama için gerekli paketleri kurmak için:

```bash
# FaceNet uygulaması için
cd face_comparison/facenet_app
pip install -r requirements.txt

# DeepStream uygulaması için
cd face_comparison/deepstream_app
pip install -r requirements.txt
```

### NVIDIA DeepStream SDK Kurulumu

DeepStream uygulamasını çalıştırmak için NVIDIA DeepStream SDK'nın kurulu olması gerekir. Kurulum için NVIDIA'nın resmi talimatlarını izleyin:

[DeepStream SDK Kurulum Kılavuzu](https://docs.nvidia.com/metropolis/deepstream/dev-guide/index.html)

## Kullanım

### FaceNet Uygulaması

```bash
cd face_comparison/facenet_app
python facenet_gui.py
```

FaceNet uygulaması iki sekme içerir:
1. **Resim Karşılaştırma**: İki resim arasında yüz karşılaştırması yapar
2. **Kamera Karşılaştırma**: Kamera görüntüsündeki yüzleri referans yüz ile karşılaştırır

### DeepStream Uygulaması

```bash
cd face_comparison/deepstream_app
python deepstream_gui.py
```

DeepStream uygulaması şu özelliklere sahiptir:
- Kamera veya video dosyası seçebilme
- Referans yüz yükleme
- Benzerlik eşiği ayarlama
- DeepStream görüntü işleme çıktısını gerçek zamanlı görüntüleme

## Teknik Detaylar

### FaceNet Uygulaması

FaceNet, yüzleri 128 boyutlu bir vektör uzayına dönüştüren derin öğrenme tabanlı bir modeldir. İki yüz arasındaki benzerlik, bu vektörler arasındaki kosinüs benzerliği hesaplanarak bulunur.

Uygulama, yüz tespiti için MTCNN (Multi-task Cascaded Convolutional Networks) kullanır ve tespit edilen yüzleri FaceNet modeliyle işleyerek yüz tanıma işlemini gerçekleştirir.

### DeepStream Uygulaması

DeepStream, yüksek performanslı video analizi için NVIDIA tarafından geliştirilmiş bir SDK'dır. GStreamer pipeline'ları kullanarak, GPU hızlandırmalı video işleme sağlar.

Uygulama, yüz tespiti için DeepStream'in sunduğu özelleştirilebilir pipeline'ları kullanır. Tespit edilen yüzler, daha sonra basit bir MSE (Mean Squared Error) yöntemiyle karşılaştırılır.

## Notlar

- DeepStream uygulaması, NVIDIA GPU gerektirirken, FaceNet uygulaması CPU üzerinde de çalışabilir (ancak GPU performansı daha iyidir).
- Gerçek projelerde, DeepStream uygulamasındaki yüz karşılaştırma işlemi daha gelişmiş bir model kullanılarak iyileştirilebilir.
- Her iki uygulama da, farklı yüz tanıma teknolojilerinin performansını ve doğruluğunu karşılaştırmak amacıyla geliştirilmiştir.

## Lisans

Bu proje açık kaynak olarak MIT lisansı altında dağıtılmaktadır. 