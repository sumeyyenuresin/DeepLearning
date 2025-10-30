# OpenCV kütüphanesini içe aktaralım
import cv2
import numpy as np
import matplotlib.pyplot as plt

print("=== ÇOKLU NESNE TESPİT PROGRAMI ===")
print("Bu program aynı resim üzerinde farklı tespit algoritmalarını uygular:")
print("1. Kenar Tespiti (Canny)")
print("2. Yüz Tespiti (Haar Cascade)")
print("3. İnsan Tespiti (HOG)")
print("=" * 60)

# Resmi siyah beyaz olarak içe aktaralım
original_image = cv2.imread("odev2.jpg", 0)
if original_image is None:
    print("HATA: odev2.jpg dosyası yüklenemedi!")
    exit()

print("Resim başarıyla yüklendi.")
print(f"Resim boyutu: {original_image.shape}")

# Matplotlib ile sonuçları göstermek için figure oluştur
plt.figure(figsize=(16, 12))

# 1. Orijinal resmi göster
plt.subplot(2, 3, 1)
plt.imshow(original_image, cmap='gray')
plt.title('Orijinal Resim')
plt.axis('off')

# 2. Kenar tespiti
edges = cv2.Canny(image=original_image, threshold1=200, threshold2=255)
plt.subplot(2, 3, 2)
plt.imshow(edges, cmap='gray')
plt.title('Kenar Tespiti (Canny)')
plt.axis('off')
print("Kenar tespiti tamamlandı.")

# 3. Yüz tespiti için haar cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if face_cascade.empty():
    print("HATA: Haar cascade dosyası yüklenemedi!")
    exit()

# Yüz tespiti için renkli kopya (işaretleme için)
image_faces = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
face_rect = face_cascade.detectMultiScale(original_image, scaleFactor=1.1, minNeighbors=5)

print(f"Tespit edilen yüz sayısı: {len(face_rect)}")

for i, (x, y, w, h) in enumerate(face_rect):
    cv2.rectangle(image_faces, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(image_faces, f'Yuz {i+1}', (x, y-10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

plt.subplot(2, 3, 3)
plt.imshow(image_faces)
plt.title(f'Yüz Tespiti ({len(face_rect)} yüz)')
plt.axis('off')

# initialize the HOG insan tespiti algoritmamızı çağıralım ve svm'i set edelim
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# resme insan tespiti algoritmamızı uygulayalım ve görselleştirelim
(rects, weights) = hog.detectMultiScale(image, padding=(8, 8), scale=1.05)

for (xA, yA, xB, yB) in rects:
    cv2.rectangle(image, (xA, yA), (xB, yB), (0, 0, 255), 2)
	
cv2.imshow("insan Tespiti", image)