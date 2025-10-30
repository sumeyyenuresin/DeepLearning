import cv2
import matplotlib.pyplot as plt
import numpy as np

img = cv2.imread("london.jpg", 0)

# Orijinal resmi göster
plt.figure()
plt.imshow(img, cmap = "gray")
plt.title("Orijinal Resim")
plt.axis("off")

# İlk Canny kenar algılama (0-255 threshold)
edges = cv2.Canny(image = img, threshold1 = 0, threshold2 = 255)
plt.figure()
plt.imshow(edges, cmap = "gray")
plt.title("Canny Kenar Algılama (0-255)")
plt.axis("off")

# Otomatik threshold hesaplama
med_val = np.median(img)
print(f"Medyan değer: {med_val}")

low  = int(max(0, (1 - 0.33) * med_val))
high = int(min(255, (1 + 0.33) * med_val))

print(f"Alt threshold: {low}")
print(f"Üst threshold: {high}")

# Otomatik threshold ile Canny
edges = cv2.Canny(image = img, threshold1 = low, threshold2 = high)
plt.figure()
plt.imshow(edges, cmap = "gray")
plt.title("Canny Kenar Algılama (Otomatik Threshold)")
plt.axis("off")

# Blur uygulama
blurred_img = cv2.blur(img, ksize = (3,3))
plt.figure()
plt.imshow(blurred_img, cmap = "gray")
plt.title("Bulanıklaştırılmış Resim")
plt.axis("off")

# Bulanık resim için otomatik threshold hesaplama
med_val = np.median(blurred_img)
print(f"Bulanık resim medyan değeri: {med_val}")

low  = int(max(0, (1 - 0.33) * med_val))
high = int(min(255, (1 + 0.33) * med_val))

print(f"Bulanık resim alt threshold: {low}")
print(f"Bulanık resim üst threshold: {high}")

# Bulanık resimde Canny kenar algılama
edges = cv2.Canny(image = blurred_img, threshold1 = low, threshold2 = high)
plt.figure()
plt.imshow(edges, cmap = "gray")
plt.title("Canny Kenar Algılama (Bulanık Resim)")
plt.axis("off")

# Tüm grafikleri göster
plt.show()