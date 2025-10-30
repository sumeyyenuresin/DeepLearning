import cv2
import os
import matplotlib.pyplot as plt

# Mevcut dizindeki dosyaları listele
files = os.listdir()
print("Dizindeki tüm dosyalar:")
print(files)

# Sadece kedi resimlerini seç (.jpg dosyalarından)
img_path_list = []
excluded_files = ['barcelona.jpg', 'chocolates.jpg', 'einstein.jpg', 'london.jpg', 'nestle.jpg', 'sudoku.jpg', 'coins.jpg', 'contour.jpg']

for f in files:
    if f.endswith(".jpg") and f not in excluded_files: 
        img_path_list.append(f)

print(f"\nBulunan {len(img_path_list)} adet .jpg dosyası:")
print(img_path_list)

# Kedi yüzü tespit edici
detector = cv2.CascadeClassifier("haarcascade_frontalcatface.xml")
if detector.empty():
    print("HATA: Kedi yüzü cascade dosyası yüklenemedi!")
    exit()

# Her resim için kedi yüzü tespiti
plt.figure(figsize=(15, 10))
subplot_count = min(len(img_path_list), 6)  # En fazla 6 resim göster

for idx, j in enumerate(img_path_list[:6]):  # İlk 6 resmi işle
    print(f"\n{idx+1}. İşlenen resim: {j}")
    
    # Resmi yükle
    image = cv2.imread(j)
    if image is None:
        print(f"HATA: {j} dosyası yüklenemedi!")
        continue
        
    # Gri tonlamalıya çevir
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Kedi yüzlerini tespit et
    rects = detector.detectMultiScale(gray, 
                                     scaleFactor=1.045, 
                                     minNeighbors=2,
                                     minSize=(30, 30))
    
    print(f"   Tespit edilen kedi yüzü sayısı: {len(rects)}")
    
    # Tespit edilen yüzleri işaretle
    result_image = image.copy()
    for (i, (x, y, w, h)) in enumerate(rects):
        cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 255), 2)
        cv2.putText(result_image, f"Kedi {i+1}", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Matplotlib ile göster
    plt.subplot(2, 3, idx+1)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"{j} - {len(rects)} kedi yüzü")
    plt.axis("off")

plt.tight_layout()
plt.show()

print("\nKedi yüzü tanıma işlemi tamamlandı!")
print("Tüm pencereler kapatıldı.")