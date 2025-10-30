import cv2
import matplotlib.pyplot as plt
import numpy as np

# resim içe aktar
img = cv2.imread("sudoku.jpg", 0)
img = np.float32(img)
print(f"Resim boyutu: {img.shape}")

# Orijinal resmi göster
plt.figure()
plt.imshow(img, cmap = "gray")
plt.title("Orijinal Resim")
plt.axis("off")

# Harris corner detection
dst = cv2.cornerHarris(img, 2, 3, 0.04)
plt.figure()
plt.imshow(dst, cmap = "gray")
plt.title("Harris Corner Detection")
plt.axis("off")

# Dilate işlemi ve eşikleme
dst = cv2.dilate(dst, None)
img_dst = dst > 0.2 * dst.max()
plt.figure()
plt.imshow(img_dst, cmap = "gray")
plt.title("Harris Corner Detection (Eşiklenmiş)")
plt.axis("off")

# Shi-Tomasi corner detection
img = cv2.imread("sudoku.jpg", 0)  # Dosya adındaki boşluk hatası düzeltildi
corners = cv2.goodFeaturesToTrack(img, 100, 0.01, 10)
corners = np.int64(corners)

print(f"Bulunan köşe sayısı: {len(corners)}")

# Köşeleri resimde işaretle
for i in corners:
    x, y = i.ravel()
    cv2.circle(img, (x, y), 3, (125, 125, 125), cv2.FILLED)

plt.figure()
plt.imshow(img, cmap="gray")
plt.title("Shi-Tomasi Corner Detection")
plt.axis("off")

# Tüm grafikleri göster
plt.show()