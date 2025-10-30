import cv2
import matplotlib.pyplot as plt

# Einstein resmi
einstein = cv2.imread("einstein.jpg", 0)
if einstein is None:
    print("Einstein resmi yüklenemedi!")
    exit()

plt.figure(figsize=(15, 8))
plt.subplot(2, 3, 1)
plt.imshow(einstein, cmap="gray")
plt.title("Einstein - Orijinal")
plt.axis("off")

# Haar Cascade sınıflandırıcı
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if face_cascade.empty():
    print("Haar cascade dosyası yüklenemedi!")
    exit()

# Einstein'da yüz tespiti
einstein_copy = einstein.copy()
face_rect = face_cascade.detectMultiScale(einstein_copy)

print(f"Einstein resminde {len(face_rect)} yüz tespit edildi")

for (x, y, w, h) in face_rect:
    cv2.rectangle(einstein_copy, (x, y), (x+w, y+h), (255, 255, 255), 3)

plt.subplot(2, 3, 2)
plt.imshow(einstein_copy, cmap="gray")
plt.title("Einstein - Yüz Tespiti")
plt.axis("off")

# Barcelona resmi
barce = cv2.imread("barcelona.jpg", 0)
if barce is None:
    print("Barcelona resmi yüklenemedi!")
    exit()

plt.subplot(2, 3, 3)
plt.imshow(barce, cmap="gray")
plt.title("Barcelona - Orijinal")
plt.axis("off")

# Barcelona'da yüz tespiti (daha hassas parametreler)
barce_copy = barce.copy()
face_rect = face_cascade.detectMultiScale(barce_copy, 
                                         scaleFactor=1.1,
                                         minNeighbors=7,
                                         minSize=(30, 30))

print(f"Barcelona resminde {len(face_rect)} yüz tespit edildi")

for (x, y, w, h) in face_rect:
    cv2.rectangle(barce_copy, (x, y), (x+w, y+h), (255, 255, 255), 2)

plt.subplot(2, 3, 4)
plt.imshow(barce_copy, cmap="gray")
plt.title("Barcelona - Yüz Tespiti")
plt.axis("off")

plt.tight_layout()
plt.show()

# Video kameradan yüz tespiti (isteğe bağlı)
print("\nVideo kameradan yüz tespiti yapmak istiyor musunuz? (y/n): ", end="")
choice = input().lower()

if choice == 'y' or choice == 'yes':
    print("Kamera açılıyor... 'q' tuşuna basarak çıkabilirsiniz.")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Kamera açılamadı!")
    else:
        while True:
            ret, frame = cap.read()
            
            if ret:
                # Yüz tespiti
                face_rect = face_cascade.detectMultiScale(frame, 
                                                         scaleFactor=1.1,
                                                         minNeighbors=7,
                                                         minSize=(30, 30))
                
                # Tespit edilen yüzleri çerçevele
                for (x, y, w, h) in face_rect:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                cv2.imshow("Yüz Tespiti (q ile çıkış)", frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Kamera kapatıldı.")
else:
    print("Video tespiti atlandı.")

print("Yüz tanıma işlemleri tamamlandı!")




























