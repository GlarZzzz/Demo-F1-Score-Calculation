import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import os




LANE_COLOR_BGR = np.array([255, 0, 0])

# กำหนดค่าสีของเส้นเลนในภาพ Ground Truth 
GROUND_TRUTH_COLOR_BGR = np.array([255, 0, 0])


PREDICTED_IMAGE_PATH = 'C:/Documents/work4_1/Projec/Test Confusion Matrix/output.bmp' # <<-- แก้ไข path ตรงนี้
GROUND_TRUTH_PATH = 'C:/Documents/work4_1/Projec/Test Confusion Matrix/output_GT.bmp' # <<-- แก้ไข path ตรงนี้

# ==============================================================================

def analyze_confusion_matrix(predicted_path, ground_truth_path):
    """
    ฟังก์ชันสำหรับโหลดภาพ predicted และ ground truth, คำนวณ Confusion Matrix,
    และแสดงผลค่า Metrics ต่างๆ
    """
    # --- 2. โหลดรูปภาพ ---
    if not os.path.exists(predicted_path):
        print(f"ERROR: ไม่พบไฟล์ผลลัพธ์ที่: {predicted_path}")
        return
    if not os.path.exists(ground_truth_path):
        print(f"ERROR: ไม่พบไฟล์ Ground Truth ที่: {ground_truth_path}")
        return

    predicted_img = cv2.imread(predicted_path)
    ground_truth_img = cv2.imread(ground_truth_path)

    # ตรวจสอบว่าโหลดรูปภาพสำเร็จและมีขนาดเท่ากัน
    if predicted_img is None or ground_truth_img is None:
        print("ERROR: ไม่สามารถโหลดไฟล์รูปภาพได้ กรุณาตรวจสอบ Path")
        return
    if predicted_img.shape != ground_truth_img.shape:
        print("ERROR: รูปภาพผลลัพธ์และ Ground Truth มีขนาดไม่เท่ากัน")
        return

    # --- 3. แปลงรูปภาพให้เป็น Binary Array (1=Lane, 0=Not Lane) ---
    # y_pred: คือ Array ที่เก็บผลการทำนายของระบบ (1 ถ้าเป็นสีเส้นเลน, 0 ถ้าไม่ใช่)
    y_pred = np.all(predicted_img == LANE_COLOR_BGR, axis=-1).astype(np.uint8)

    # y_true: คือ Array ที่เก็บค่าความจริง (1 ถ้าเป็นสีเส้นเลนใน Ground Truth, 0 ถ้าไม่ใช่)
    y_true = np.all(ground_truth_img == GROUND_TRUTH_COLOR_BGR, axis=-1).astype(np.uint8)
    
    # แปลง Array 2 มิติให้เป็น 1 มิติ เพื่อใช้กับ scikit-learn
    y_pred_flat = y_pred.flatten()
    y_true_flat = y_true.flatten()

    # --- 4. คำนวณ Confusion Matrix และ Metrics ---
    # Scikit-learn จะคำนวณค่า TP, TN, FP, FN ให้โดยอัตโนมัติ
    tn, fp, fn, tp = confusion_matrix(y_true_flat, y_pred_flat, labels=[0, 1]).ravel()
    
    # คำนวณ Precision, Recall, F1-Score
    # zero_division=0 หมายความว่าถ้าตัวหารเป็น 0 ให้ผลลัพธ์เป็น 0 แทนที่จะ error
    precision = precision_score(y_true_flat, y_pred_flat, zero_division=0)
    recall = recall_score(y_true_flat, y_pred_flat, zero_division=0)
    f1 = f1_score(y_true_flat, y_pred_flat, zero_division=0)

    # --- 5. แสดงผลลัพธ์ ---
    print("="*30)
    print(f"ผลการวิเคราะห์สำหรับ: {os.path.basename(predicted_path)}")
    print("="*30)
    print(f"Confusion Matrix:")
    print(f"  - True Positives (TP):  {tp:10,d} (ตรวจจับเส้นเลนเจอถูกต้อง)")
    print(f"  - False Positives (FP): {fp:10,d} (ตรวจจับผิด คิดว่าไม่ใช่เส้นเลนเป็นเส้นเลน)")
    print(f"  - False Negatives (FN): {fn:10,d} (ตรวจจับเส้นเลนจริงพลาดไป)")
    print(f"  - True Negatives (TN):  {tn:10,d} (ระบุส่วนที่ไม่ใช่เส้นเลนได้ถูกต้อง)")
    print("-"*30)
    print("Performance Metrics:")
    print(f"  - Precision (ความเที่ยง): {precision:.4f} (ยิ่งสูงยิ่งดี - บอกว่าที่ทายว่าใช่เส้นเลน เชื่อถือได้แค่ไหน)")
    print(f"  - Recall (ความครอบคลุม): {recall:.4f} (ยิ่งสูงยิ่งดี - บอกว่าตรวจจับเส้นเลนจริงได้ครบถ้วนแค่ไหน)")
    print(f"  - F1-Score:             {f1:.4f} (ยิ่งสูงยิ่งดี - ค่าเฉลี่ยที่สมดุลระหว่าง Precision และ Recall)")
    print("="*30)

# --- เรียกใช้ฟังก์ชันเพื่อเริ่มการวิเคราะห์ ---
if __name__ == "__main__":
    analyze_confusion_matrix(PREDICTED_IMAGE_PATH, GROUND_TRUTH_PATH)