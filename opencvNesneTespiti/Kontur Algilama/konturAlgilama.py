import cv2
import matplotlib.pyplot as plt
import numpy as np

# resim içe aktar
img = cv2.imread("contour.jpg", 0)
plt.figure()
plt.imshow(img, cmap = "gray")
plt.title("Orijinal Resim")
plt.axis("off")

# Kontur bulma (yeni OpenCV versiyonu için)
contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

print(f"Bulunan kontur sayısı: {len(contours)}")

# Dış ve iç konturlar için boş resimler oluştur
external_contour = np.zeros(img.shape)
internal_contour = np.zeros(img.shape)

# Konturları ayır
for i in range(len(contours)):
    # Dış konturlar (parent'ı olmayan)
    if hierarchy[0][i][3] == -1:
        cv2.drawContours(external_contour, contours, i, 255, -1)
    else:
        # İç konturlar (parent'ı olan)
        cv2.drawContours(internal_contour, contours, i, 255, -1)

# Dış konturları göster
plt.figure()
plt.imshow(external_contour, cmap = "gray")
plt.title("Dış Konturlar")
plt.axis("off")

# İç konturları göster
plt.figure()
plt.imshow(internal_contour, cmap = "gray")
plt.title("İç Konturlar")
plt.axis("off")

# Tüm grafikleri göster
plt.show()