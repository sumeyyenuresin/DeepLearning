import cv2
import matplotlib.pyplot as plt
import numpy as np

# template matching: sablon eşleme
img = cv2.imread("cat.jpg", 0)
if img is None:
    print("Ana resim yüklenemedi!")
    exit()
print(f"Ana resim boyutu: {img.shape}")

# Şablon olarak ana resimden bir bölge alalım (örnek)
# Ana resmin sol üst köşesinden 100x100 piksellik bir alan
template = img[50:150, 50:150]  # y:y+h, x:x+w formatında
print(f"Şablon boyutu: {template.shape}")
h, w = template.shape

methods = ['cv2.TM_CCOEFF', 'cv2.TM_CCOEFF_NORMED', 'cv2.TM_CCORR',
           'cv2.TM_CCORR_NORMED', 'cv2.TM_SQDIFF', 'cv2.TM_SQDIFF_NORMED']

for meth in methods:
    method = eval(meth)  # 'cv2.TM_CCOEFF' -> cv2.TM_CCOEFF

    res = cv2.matchTemplate(img, template, method)
    print(res.shape)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc

    bottom_right = (top_left[0] + w, top_left[1] + h)

    cv2.rectangle(img, top_left, bottom_right, 255, 2)

    plt.figure()
    plt.subplot(121), plt.imshow(res, cmap='gray')
    plt.title('Eşleme Sonucu'), plt.axis('off')
    plt.subplot(122), plt.imshow(img, cmap='gray')
    plt.title('Tespit Edilen Nokta'), plt.axis('off')   
    plt.suptitle(meth)

plt.show()