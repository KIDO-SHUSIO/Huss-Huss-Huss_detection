# HUSS HUSS Detector (Dab Tracking)

โปรแกรม Python ตรวจจับท่า **Dab** และ **Half Dab (สะบัดแขน)** แบบเรียลไทม์ตามวีดีโอตัวอย่าง ใช้ **Google MediaPipe PoseLandmarker** + **OpenCV**

## ไฟล์หลัก
- `huss_detector.py` — โปรแกรมหลัก
- `sounds/` — (สร้างเพิ่มเองได้) วางไฟล์เสียง `.wav` เช่น `huss_1.wav`, `huss_2.wav` เพื่อให้เล่นเสียงสลับกันตอนทำท่าติด
- `models/pose_landmarker_full.task` — โปรแกรมจะดาวน์โหลดอัตโนมัติในครั้งแรกที่รัน

## วิธีใช้งาน
```bash
python huss_detector.py
```

## ปุ่มควบคุม
- `Q` หรือ `Esc` — ออกจากโปรแกรม
- `R` — รีเซ็ตตัวนับ
- `S` — เปิด/ปิดเสียง

## หมายเหตุ
- ถ้ามีกล้องหลายตัว สามารถเปลี่ยนกล้องได้ด้วย `CAMERA_INDEX=1 python huss_detector.py`
- ตอนใช้งานควรถอยให้เห็นไหล่และแขนทั้งสองข้างชัดเจน
# Huss-Huss-Huss_detection
