# FaceNet Yüz Karşılaştırma Uygulaması

**Geliştirici: Tengri Guard A.Ş.**

## Proje Açıklaması

FaceNet Yüz Karşılaştırma Uygulaması, Google'ın geliştirdiği FaceNet teknolojisini kullanarak insan yüzleri arasındaki benzerliği ölçen ve karşılaştıran bir görsel uygulamadır. Bu uygulama, yüz tanıma ve doğrulama işlemleri için modern derin öğrenme teknolojilerini kullanarak yüksek doğrulukta sonuçlar üretmektedir.

## Özellikler

- **İki resim arasında yüz karşılaştırma:** Farklı resimlerden iki yüzü karşılaştırarak benzerlik oranını hesaplar
- **Kamera ile gerçek zamanlı yüz karşılaştırma:** Referans bir yüz resmi ile kamera görüntüsündeki yüzleri gerçek zamanlı olarak karşılaştırır
- **MTCNN ile yüz tespiti:** Multi-task Cascaded Convolutional Networks algoritması ile hassas ve hızlı yüz tespiti
- **FaceNet ile yüz tanıma:** Google'ın FaceNet modeli kullanılarak yüzler 128 boyutlu vektörlere dönüştürülür
- **Ayarlanabilir benzerlik eşiği:** Uygulama arayüzünden benzerlik eşiği ayarlanabilir
- **Kullanıcı dostu arayüz:** PyQt5 ile geliştirilmiş, sezgisel kullanıma sahip modern arayüz

## Çalışma Prensibi

Uygulama temel olarak aşağıdaki adımları izler:

1. **Yüz Tespiti:** MTCNN algoritması ile resimlerden yüzler tespit edilir
2. **Yüz Ön İşleme:** Tespit edilen yüzler, FaceNet modeline uygun şekilde ön işleme tabi tutulur
3. **Yüz Vektör Çıkarımı:** FaceNet modeli, her yüz için benzersiz bir 128 boyutlu vektör (embedding) oluşturur
4. **Benzerlik Hesaplama:** İki yüz vektörü arasındaki kosinüs benzerliği hesaplanır
5. **Karar Verme:** Hesaplanan benzerlik, kullanıcı tarafından belirlenen eşik değeri ile karşılaştırılarak yüzlerin aynı kişiye ait olup olmadığı tespit edilir

## Teknik Detaylar

### Kullanılan Kütüphaneler ve Teknolojiler

- **PyQt5:** Grafiksel kullanıcı arayüzü
- **OpenCV:** Görüntü işleme işlemleri
- **TensorFlow:** Derin öğrenme modelleri için altyapı
- **FaceNet-PyTorch:** Yüz tanıma modeli
- **MTCNN:** Yüz tespiti için çoklu görev kaskad CNN modeli
- **NumPy:** Matematiksel işlemler ve vektör işlemleri
- **Pillow:** Görüntü işleme desteği

### Mimari

Uygulama üç ana modülden oluşmaktadır:

1. **face_utils.py:** Yüz tespit etme, yüz çıkarma ve yüz karşılaştırma işlevlerini içerir
2. **facenet_gui.py:** Kullanıcı arayüzü ve uygulama mantığını içerir
3. **requirements.txt:** Gerekli bağımlılıkları listeler

#### Arayüz Bileşenleri

- **Resim Karşılaştırma Sekmesi:** İki farklı resim arasında yüz karşılaştırma
- **Kamera Karşılaştırma Sekmesi:** Referans resim ile kamera görüntüsündeki yüzleri gerçek zamanlı karşılaştırma
- **Benzerlik Eşiği Sürgüsü:** Yüz eşleşme hassasiyetini ayarlama
- **Sonuç Göstergesi:** Benzerlik oranı ve eşleşme durumunu görsel olarak gösterir

## Kurulum

### Gereksinimler

- Python 3.7 veya üstü
- NVIDIA GPU (isteğe bağlı, GPU varsa daha hızlı çalışır)

### Kurulum Adımları

1. Projeyi indirin veya klonlayın:
```bash
git clone [repo_url]
cd FaceNetFaceComparsion
```

2. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

3. Uygulamayı başlatın:
```bash
python facenet_gui.py
```

## Kullanım Kılavuzu

### Resim Karşılaştırma

1. "Referans Resim Yükle" butonuna tıklayarak bir referans resim seçin
2. "Karşılaştırma Resmi Yükle" butonuna tıklayarak ikinci resmi seçin
3. Benzerlik eşiğini sürgü ile ayarlayın (varsayılan: 0.7)
4. "Karşılaştır" butonuna tıklayarak analizi başlatın
5. Sonuç ekranda gösterilecektir:
   - Benzerlik oranı (0-1 arası)
   - Eşleşme durumu (Aynı Kişi / Farklı Kişi)

### Kamera Karşılaştırma

1. "Referans Resim Yükle" butonuna tıklayarak bir referans resim seçin
2. "Kamera Başlat" butonuna tıklayarak kamera görüntüsünü açın
3. Benzerlik eşiğini sürgü ile ayarlayın
4. Kamera görüntüsündeki yüzler otomatik olarak referans yüz ile karşılaştırılacaktır
5. Eşleşen yüzler yeşil, eşleşmeyen yüzler kırmızı çerçeve ile gösterilecektir

## Performans ve Optimizasyon

- Uygulama, GPU varsa otomatik olarak kullanacak şekilde tasarlanmıştır (CUDA desteği)
- Gerçek zamanlı işlemler için çoklu iş parçacığı (multi-threading) kullanılmıştır
- Yüz tespiti ve karşılaştırma işlemleri ayrı thread'lerde çalışarak arayüzün donmasını engeller

## Kullanım Senaryoları

- **Güvenlik Sistemleri:** Yetkili kişilerin yüz doğrulaması
- **Personel Takibi:** Şirket çalışanlarının tanınması
- **Fotoğraf Organizasyonu:** Fotoğraf koleksiyonlarında kişileri tespit etme
- **Test ve Araştırma:** Yüz tanıma algoritmalarının doğruluğunu test etme

## Sınırlamalar

- Yüz karşılaştırma başarısı, resim kalitesi, açılar ve aydınlatma koşullarından etkilenebilir
- En iyi sonuçlar için, yüzün doğrudan kameraya baktığı, iyi aydınlatılmış görüntüler kullanın
- Sistem %100 doğruluk garantisi vermemektedir, belirli bir hata payı her zaman mevcuttur

## İletişim ve Destek

Bu proje Tengri Guard A.Ş. tarafından geliştirilmiştir. Sorularınız veya destek talepleriniz için:

- E-posta: info@tengriguard.com
- Web sitesi: www.tengriguard.com

## Lisans

Bu proje MIT lisansı altında açık kaynak olarak dağıtılmaktadır.

```
MIT Lisansı

Telif Hakkı (c) 2023 Tengri Guard A.Ş.

Bu yazılım ve ilişkili belgelendirme dosyaları ("Yazılım"), aşağıdaki koşullara tabi olarak 
kullanım, kopyalama, değiştirme, birleştirme, yayımlama, dağıtma, alt lisanslama ve/veya 
satma dahil ancak bunlarla sınırlı olmamak üzere, Yazılım'ın kopyalarını elinde 
bulunduran herhangi bir kişiye, herhangi bir kısıtlama olmaksızın erişim izni verilir:

Yukarıdaki telif hakkı bildirimi ve bu izin bildirimi, Yazılım'ın tüm kopyalarına 
veya önemli parçalarına eklenmelidir.

YAZILIM "OLDUĞU GİBİ" SAĞLANIR, HİÇBİR TÜRDE AÇIK VEYA ZIMNİ GARANTİ OLMAKSIZIN, 
TİCARİ ELVERİŞLİLİK, BELİRLİ BİR AMACA UYGUNLUK VE İHLAL DURUMU DAHİL ANCAK 
BUNLARLA SINIRLI OLMAMAK ÜZERE. YAZARLAR VEYA TELİF HAKKI SAHİPLERİ HİÇBİR DURUMDA, 
YAZILIMIN KULLANIMI VEYA DİĞER İŞLEMLERDEN KAYNAKLANAN VEYA BUNLARLA BAĞLANTILI 
OLARAK, HERHANGİ BİR TALEP, ZARAR VEYA DİĞER YÜKÜMLÜLÜKLERDEN SORUMLU DEĞİLDİR.
```

---

© 2023 Tengri Guard A.Ş. Proje MIT lisansı altında kullanıma sunulmuştur. 