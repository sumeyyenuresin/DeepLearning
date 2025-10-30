import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

videoPath = "MOT17-04-DPM.mp4"
pathOut = "analiz_sonucu.mp4"

# Video dosyasını aç
cap = cv2.VideoCapture(videoPath)

# Video boyutlarını ve özelliklerini analiz et
print("=== KEŞİFSEL VERİ ANALİZİ ===")
print(f"Video dosyası: {videoPath}")

if not cap.isOpened():
    print("Hata: Video dosyası açılamadı!")
    exit()

# Video özelliklerini al
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration = frame_count / fps

print(f"Toplam frame sayısı: {frame_count}")
print(f"FPS: {fps}")
print(f"Video süresi: {duration:.2f} saniye")
print(f"Çözünürlük: {width}x{height}")
print(f"Toplam piksel sayısı per frame: {width * height}")

# İlk frame'i oku ve analiz et
ret, first_frame = cap.read()

if ret:
    print(f"\n=== İLK FRAME ANALİZİ ===")
    height, width, channels = first_frame.shape
    print(f"Kanal sayısı: {channels}")
    print(f"Görüntü tipi: {first_frame.dtype}")
    
    # Renk kanallarının ortalama değerleri
    print(f"Mavi kanal ortalama değer: {cv2.mean(first_frame[:,:,0])[0]:.2f}")
    print(f"Yeşil kanal ortalama değer: {cv2.mean(first_frame[:,:,1])[0]:.2f}")
    print(f"Kırmızı kanal ortalama değer: {cv2.mean(first_frame[:,:,2])[0]:.2f}")
    
    # Histogram analizi
    print("\n=== HİSTOGRAM ANALİZİ ===")
    
    # Histogram grafiği çiz
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.hist(first_frame[:,:,0].ravel(), 256, [0, 256], color='blue', alpha=0.7)
    plt.title('Mavi Kanal Histogramı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    
    plt.subplot(1, 3, 2)
    plt.hist(first_frame[:,:,1].ravel(), 256, [0, 256], color='green', alpha=0.7)
    plt.title('Yeşil Kanal Histogramı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    
    plt.subplot(1, 3, 3)
    plt.hist(first_frame[:,:,2].ravel(), 256, [0, 256], color='red', alpha=0.7)
    plt.title('Kırmızı Kanal Histogramı')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    
    plt.tight_layout()
    plt.show()
    
    # Videodan örnek frame'ler al
    print("\n=== ÖRNEK FRAME'LER ===")
    sample_frames = []
    frame_indices = [0, frame_count//4, frame_count//2, 3*frame_count//4, frame_count-1]
    
    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            sample_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            print(f"Frame {frame_idx} okunamadı")
    
    # Örnek frame'leri görselleştir
    if sample_frames:
        plt.figure(figsize=(15, 3))
        for i, frame in enumerate(sample_frames):
            plt.subplot(1, len(sample_frames), i+1)
            plt.imshow(frame)
            plt.title(f'Frame {frame_indices[i]}')
            plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    # Frame'ler arası farklılık analizi
    print("\n=== FRAME FARKLILIĞI ANALİZİ ===")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, prev_frame = cap.read()
    
    if ret:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        differences = []
        
        for i in range(min(100, frame_count-1)):  # İlk 100 frame'i analiz et
            ret, current_frame = cap.read()
            if ret:
                current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(prev_gray, current_gray)
                mean_diff = np.mean(diff)
                differences.append(mean_diff)
                prev_gray = current_gray
            
        if differences:
            print(f"Ortalama frame farklılığı: {np.mean(differences):.2f}")
            print(f"Maksimum frame farklılığı: {np.max(differences):.2f}")
            print(f"Minimum frame farklılığı: {np.min(differences):.2f}")
            
            # Frame farklılığı grafiği
            plt.figure(figsize=(12, 4))
            plt.plot(differences)
            plt.title('Frame\'ler Arası Farklılık')
            plt.xlabel('Frame Numarası')
            plt.ylabel('Ortalama Piksel Farklılığı')
            plt.show()
    
    print(f"\n=== SONUÇ ===")
    print(f"Video analizi tamamlandı!")
    print(f"Video dosya boyutu: {os.path.getsize(videoPath)} bytes")
    
else:
    print("Hata: İlk frame okunamadı")

cap.release()
print("Analiz tamamlandı.")
