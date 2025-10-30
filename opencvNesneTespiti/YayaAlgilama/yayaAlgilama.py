import cv2
import os
import matplotlib.pyplot as plt

print("=== YAYA (İNSAN) TESPİT PROGRAMI ===")
print("HOG (Histogram of Oriented Gradients) tanımlayıcısı kullanılarak yaya tespiti")
print("=" * 60)

# Mevcut dizindeki .jpg dosyalarını listele
files = os.listdir()
img_path_list = []

# İstenen resimleri seç
people_images = ['img1.jpg', 'img2.jpg', 'img3.jpg']  # Kullanılacak resimler

for f in files:
    if f.endswith(".jpg") and f in people_images:
        img_path_list.append(f)

print(f"İşlenecek resimler: {img_path_list}")

if not img_path_list:
    print("UYARI: Belirtilen resimler bulunamadı!")
    print("img1.jpg, img2.jpg ve img3.jpg dosyalarını kontrol edin.")
    exit()

# HOG tanımlayıcısı
hog = cv2.HOGDescriptor()
# Önceden eğitilmiş SVM ile insan tespiti
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
print("HOG tanımlayıcısı hazırlandı.")

# Her resim için yaya tespiti
plt.figure(figsize=(15, 8))
subplot_idx = 1

for imagePath in img_path_list:
    print(f"\nİşlenen resim: {imagePath}")
    
    # Resmi yükle
    image = cv2.imread(imagePath)
    if image is None:
        print(f"HATA: {imagePath} yüklenemedi!")
        continue
    
    # Yaya tespiti
    (rects, weights) = hog.detectMultiScale(image, 
                                           winStride=(4, 4),
                                           padding=(8, 8), 
                                           scale=1.05)
    
    print(f"   Tespit edilen yaya sayısı: {len(rects)}")
    print(f"   Güven skorları: {[f'{w:.2f}' for w in weights]}")
    
    # Tespit edilen yayanları işaretle
    result_image = image.copy()
    for i, (x, y, w, h) in enumerate(rects):
        cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(result_image, f'Yaya {i+1}', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(result_image, f'{weights[i]:.2f}', (x, y+h+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Matplotlib ile göster
    plt.subplot(1, len(img_path_list), subplot_idx)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"{imagePath}\n{len(rects)} yaya tespit edildi")
    plt.axis("off")
    subplot_idx += 1

plt.tight_layout()
plt.show()

print("\nYaya tespit işlemi tamamlandı!")
print("Yeşil dikdörtgenler tespit edilen yayanları gösteriyor.")
print("Sayılar güven skorlarını gösteriyor (yüksek = daha güvenilir tespit).")