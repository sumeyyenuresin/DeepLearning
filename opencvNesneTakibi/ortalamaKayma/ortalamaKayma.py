
import cv2
import numpy as np

# kamera aç
cap = cv2.VideoCapture(0)

# Kamera açılabildi mi kontrol et
if not cap.isOpened():
    print("Hata: Kamera açılamadı!")
    exit()

# detection
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")    

# Cascade dosyası yüklenebildi mi kontrol et
if face_cascade.empty():
    print("Hata: haarcascade_frontalface_default.xml dosyası bulunamadı!")
    cap.release()
    exit()

print("Yüz algılaması için kameraya bakın... 'q' ile çıkış")

# takip icin gerekli durdurma kriterleri
# count = hesaplanacak maksimum oge sayısı
# eps = degisiklik
term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5, 1)

# Yüz algılanana kadar bekle
track_window = None
roi_hist = None
tracking = False

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Frame okunamadı!")
        break
    
    if not tracking:
        # Henüz takip başlamamış, yüz ara
        face_rects = face_cascade.detectMultiScale(frame, 1.3, 5)
        
        if len(face_rects) > 0:
            print("Yüz algılandı! Takip başlıyor...")
            (face_x, face_y, w, h) = tuple(face_rects[0])
            track_window = (face_x, face_y, w, h)
            
            # İlk yüz için ROI ve histogram oluştur
            roi = frame[face_y:face_y + h, face_x : face_x + w]
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            roi_hist = cv2.calcHist([hsv_roi],[0],None,[180],[0,180])
            cv2.normalize(roi_hist , roi_hist ,0 ,255, cv2.NORM_MINMAX)
            
            tracking = True
            
            # İlk algılanan yüzü göster
            cv2.rectangle(frame, (face_x, face_y), (face_x + w, face_y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Yuz Algilandi!", (face_x, face_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            # Yüz arama durumunu göster
            cv2.putText(frame, "Yuz araniyor...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Yuz Takibi", frame)
    else:
        # Takip modunda, mean shift kullan
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dst = cv2.calcBackProject([hsv], [0], roi_hist, [0,180], 1)
        
        # Mean shift takibi
        ret_ms, track_window = cv2.meanShift(dst, track_window, term_crit)
        
        x, y, w, h = track_window
        
        # Takip edilen bölgeyi çiz
        img2 = cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(img2, "Takip Ediliyor", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        cv2.imshow("Yuz Takibi", img2)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
            
cap.release()
cv2.destroyAllWindows()
        

























