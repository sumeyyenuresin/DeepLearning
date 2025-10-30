# Havza Algoritması
import cv2
import matplotlib.pyplot as plt
import numpy as np

# içe aktar
coin = cv2.imread("coins.jpg")
if coin is None:
    print("Resim (coins.jpg) yüklenemedi!")
    exit()

plt.figure(figsize=(15, 10))
plt.subplot(3, 4, 1)
plt.imshow(cv2.cvtColor(coin, cv2.COLOR_BGR2RGB))
plt.title("Orijinal Resim")
plt.axis("off")

# LPF: blurring
coin_blur = cv2.medianBlur(coin, 13)
plt.subplot(3, 4, 2)
plt.imshow(cv2.cvtColor(coin_blur, cv2.COLOR_BGR2RGB))
plt.title("Bulanıklaştırılmış")
plt.axis("off")

# grayscale
coin_gray = cv2.cvtColor(coin_blur, cv2.COLOR_BGR2GRAY)
plt.subplot(3, 4, 3)
plt.imshow(coin_gray, cmap="gray")
plt.title("Gri Tonlamalı")
plt.axis("off")

# binary threshold
ret, coin_thresh = cv2.threshold(coin_gray, 75, 255, cv2.THRESH_BINARY)
plt.subplot(3, 4, 4)
plt.imshow(coin_thresh, cmap="gray")
plt.title("İkili Eşikleme")
plt.axis("off")

# kontur
contours, hierarchy = cv2.findContours(coin_thresh.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

coin_contour = coin.copy()
for i in range(len(contours)):
    if hierarchy[0][i][3] == -1:
        cv2.drawContours(coin_contour, contours, i, (0, 255, 0), 3)

plt.subplot(3, 4, 5)
plt.imshow(cv2.cvtColor(coin_contour, cv2.COLOR_BGR2RGB))
plt.title("Basit Kontur Tespiti")
plt.axis("off")

# WATERSHED ALGORİTMASI

# Yeni resim yükle
coin_ws = cv2.imread("coins.jpg")

# LPF: blurring
coin_blur_ws = cv2.medianBlur(coin_ws, 13)

# grayscale
coin_gray_ws = cv2.cvtColor(coin_blur_ws, cv2.COLOR_BGR2GRAY)

# binary threshold (daha düşük threshold)
ret, coin_thresh_ws = cv2.threshold(coin_gray_ws, 65, 255, cv2.THRESH_BINARY)
plt.subplot(3, 4, 6)
plt.imshow(coin_thresh_ws, cmap="gray")
plt.title("Watershed İçin Eşikleme")
plt.axis("off")

# Morfolojik açılma
kernel = np.ones((3,3), np.uint8)
opening = cv2.morphologyEx(coin_thresh_ws, cv2.MORPH_OPEN, kernel, iterations=2)
plt.subplot(3, 4, 7)
plt.imshow(opening, cmap="gray")
plt.title("Morfolojik Açılma")
plt.axis("off")

# Distance transform
dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
plt.subplot(3, 4, 8)
plt.imshow(dist_transform, cmap="gray")
plt.title("Distance Transform")
plt.axis("off")

# Ön plan (sure foreground)
ret, sure_foreground = cv2.threshold(dist_transform, 0.4*np.max(dist_transform), 255, 0)
plt.subplot(3, 4, 9)
plt.imshow(sure_foreground, cmap="gray")
plt.title("Kesin Ön Plan")
plt.axis("off")

# Arka plan (sure background)
sure_background = cv2.dilate(opening, kernel, iterations=1)
sure_foreground = np.uint8(sure_foreground)
unknown = cv2.subtract(sure_background, sure_foreground)
plt.subplot(3, 4, 10)
plt.imshow(unknown, cmap="gray")
plt.title("Belirsiz Bölge")
plt.axis("off")

# Bağlantılı bileşenler
ret, marker = cv2.connectedComponents(sure_foreground)
marker = marker + 1
marker[unknown == 255] = 0
plt.subplot(3, 4, 11)
plt.imshow(marker, cmap="gray")
plt.title("Marker")
plt.axis("off")

# Watershed algoritması
marker = cv2.watershed(coin_ws, marker)

# Sonuç görselleştirme
coin_result = coin_ws.copy()
coin_result[marker == -1] = [255, 0, 0]  # Sınırları kırmızı yap

plt.subplot(3, 4, 12)
plt.imshow(cv2.cvtColor(coin_result, cv2.COLOR_BGR2RGB))
plt.title("Watershed Sonucu")
plt.axis("off")

plt.tight_layout()
plt.show()

print(f"Tespit edilen nesne sayısı: {ret-1}")
print("Watershed algoritması tamamlandı!")













        