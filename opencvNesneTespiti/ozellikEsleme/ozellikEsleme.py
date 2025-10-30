# Özellik Eşleştirme
import cv2
import matplotlib.pyplot as plt

# ana görüntüyü içe aktar
chos = cv2.imread("chocolates.jpg", 0)
if chos is None:
    print("Ana resim (chocolates.jpg) yüklenemedi!")
    exit()

plt.figure()
plt.imshow(chos, cmap = "gray")
plt.title("Ana Görüntü (Chocolates)")
plt.axis("off")

# aranacak olan görüntü
cho = cv2.imread("nestle.jpg", 0)
if cho is None:
    print("Aranacak resim (nestle.jpg) yüklenemedi!")
    exit()

plt.figure()
plt.imshow(cho, cmap = "gray")
plt.title("Aranacak Görüntü (Nestle)")
plt.axis("off")

# orb tanımlayıcı
# köşe-kenar gbi nesneye ait özellikler
orb = cv2.ORB_create()

# anahtar nokta tespiti
kp1, des1 = orb.detectAndCompute(cho, None)
kp2, des2 = orb.detectAndCompute(chos, None)

print(f"ORB anahtar noktaları - Nestle: {len(kp1)}, Chocolates: {len(kp2)}")

# BF matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
# noktaları eşleştir
matches = bf.match(des1, des2)

# mesafeye göre sırala
matches = sorted(matches, key = lambda x: x.distance)

print(f"Toplam eşleşme sayısı: {len(matches)}")

# eşleşen resimleri görselleştirelim
plt.figure()
img_match = cv2.drawMatches(cho, kp1, chos, kp2, matches[:20], None, flags = 2)
plt.imshow(img_match)
plt.axis("off")
plt.title("ORB Özellik Eşleştirme")

# SIFT tanımlayıcı (yeni syntax)
sift = cv2.SIFT_create()

# BF Matcher
bf = cv2.BFMatcher()

# anahtar nokta tespiti SIFT ile
kp1, des1 = sift.detectAndCompute(cho, None)
kp2, des2 = sift.detectAndCompute(chos, None)

print(f"ORB anahtar noktaları - Nestle: {len(kp1)}, Chocolates: {len(kp2)}")

matches = bf.knnMatch(des1, des2, k = 2)

guzel_eslesme = []

for match in matches:
    if len(match) == 2:  # İki eşleşme varsa
        match1, match2 = match
        if match1.distance < 0.75 * match2.distance:
            guzel_eslesme.append([match1])

print(f"İyi eşleşme sayısı: {len(guzel_eslesme)}")
    
plt.figure()
sift_matches = cv2.drawMatchesKnn(cho, kp1, chos, kp2, guzel_eslesme, None, flags = 2)
plt.imshow(sift_matches)
plt.axis("off")
plt.title("SIFT Özellik Eşleştirme")

# Tüm grafikleri göster
plt.show()































