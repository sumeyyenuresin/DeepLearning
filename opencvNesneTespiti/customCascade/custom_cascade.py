import cv2
import os

print("=== ÖZEL CASCADE CLASSIFIER İÇİN VERİ TOPLAMA ===")
print("Bu program kameradan görüntü alarak cascade classifier eğitimi için veri toplar.")
print("Her 5 frame'de bir resim kaydedilir.")
print("'q' tuşuna basarak çıkabilirsiniz.")
print("=" * 60)

# Resim depo klasörü
path = "images"

# Resim boyutu
imgWidth = 180
imgHeight = 120

# Video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("HATA: Kamera açılamadı!")
    print("Kamera bağlı olduğundan ve başka bir uygulama tarafından kullanılmadığından emin olun.")
    exit()

# Kamera ayarları
cap.set(3, 640)  # Genişlik
cap.set(4, 480)  # Yükseklik
cap.set(10, 180) # Parlaklık

print("Kamera başarıyla açıldı.")

global countFolder
def saveDataFunc():
    global countFolder
    countFolder = 0
    while os.path.exists(path + str(countFolder)):
        countFolder += 1
    os.makedirs(path + str(countFolder))
    print(f"Yeni klasör oluşturuldu: {path}{countFolder}")

saveDataFunc()

count = 0
countSave = 0
max_images = 100  # Maksimum kaydedilecek resim sayısı

print(f"Veri toplama başladı. Maksimum {max_images} resim kaydedilecek.")
print("Kameraya nesnenizi farklı açılardan gösterin...")

while True:
    success, img = cap.read()
    
    if success:
        # Resmi yeniden boyutlandır
        img_resized = cv2.resize(img, (imgWidth, imgHeight))
        
        # Her 5 frame'de bir kaydet
        if count % 5 == 0 and countSave < max_images:
            filename = f"{path}{countFolder}/{countSave:04d}.png"
            cv2.imwrite(filename, img_resized)
            countSave += 1
            print(f"Kaydedilen resim: {countSave}/{max_images}")
            
            # Maksimum sayıya ulaşıldığında dur
            if countSave >= max_images:
                print(f"\nMaksimum resim sayısına ({max_images}) ulaşıldı!")
                break
        
        count += 1
        
        # Bilgi metni ekle
        cv2.putText(img, f"Saved: {countSave}/{max_images}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, "Press 'q' to quit", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Custom Cascade Data Collection", img)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nVeri toplama tamamlandı!")
print(f"Toplam {countSave} resim kaydedildi.")
print(f"Resimler şu klasörde: {path}{countFolder}")
print("\nBu resimleri cascade classifier eğitimi için kullanabilirsiniz.")





















