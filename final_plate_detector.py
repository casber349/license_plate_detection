import cv2
import numpy as np
import os

# --- 設定區域 ---
DEBUG_MODE = True
DEBUG_DIR = "debug_output"
# ---------------

def get_chars_from_roi(roi_gray, filename_prefix=""):
    """在候選區域中分割字元"""
    methods = [
        ("otsu", lambda g: cv2.threshold(cv2.GaussianBlur(g, (3,3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]),
        ("adaptive", lambda g: cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2))
    ]
    
    best_chars = []
    h, w = roi_gray.shape
    
    for method_name, method_func in methods:
        thresh = method_func(roi_gray)
        
        # [除錯] 儲存二值化結果
        if DEBUG_MODE and filename_prefix:
            if not os.path.exists(DEBUG_DIR): os.makedirs(DEBUG_DIR)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{filename_prefix}_thresh_{method_name}.jpg"), thresh)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        chars = []
        for c in contours:
            cx, cy, cw, ch = cv2.boundingRect(c)
            
            # 寬高比與面積過濾
            aspect_ratio = cw / ch
            if 0.15 < aspect_ratio < 0.9: # 稍微收緊寬高比
                if 0.45 * h < ch < 0.9 * h: # 稍微提高最小高度比例
                    if cw > 5 and cw > 0.02 * w: # 寬度不能太小，且需佔 ROI 一定比例
                        chars.append((cx, cy, cw, ch))
        
        # 垂直對齊與高度一致性過濾
        if len(chars) >= 2:
            median_y = np.median([cy + ch/2 for _, cy, _, ch in chars])
            median_h = np.median([ch for _, _, _, ch in chars])
            # 同時檢查中心點位移與高度落差
            chars = [c for c in chars if abs((c[1] + c[3]/2) - median_y) < h * 0.15 
                     and abs(c[3] - median_h) < median_h * 0.3]
            
            # 水平重疊過濾: 移除高度重疊的框，保留較高的
            chars.sort(key=lambda x: x[0])
            cleaned = []
            if chars:
                cleaned.append(chars[0])
                for next_c in chars[1:]:
                    prev_c = cleaned[-1]
                    overlap = min(prev_c[0] + prev_c[2], next_c[0] + next_c[2]) - max(prev_c[0], next_c[0])
                    if overlap > 0 and (overlap / min(prev_c[2], next_c[2]) > 0.4):
                        if next_c[3] > prev_c[3]:
                            cleaned[-1] = next_c
                    else:
                        cleaned.append(next_c)
            chars = cleaned

        if 4 <= len(chars) <= 8:
            if len(chars) > len(best_chars):
                best_chars = chars
                
    best_chars.sort(key=lambda x: x[0])
    return best_chars

def detect_plate_and_chars(img_path):
    """偵測整張影像中的車牌與字元"""
    filename = os.path.basename(img_path)
    img = cv2.imread(img_path)
    if img is None: return filename, []
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 預處理尋找車牌
    # 1. 使用 Sobel-X 強化垂直邊緣 (字元特徵)
    sobelx = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    _, thresh_sobel = cv2.threshold(sobelx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 2. 閉合運算連接字元
    # 增加核的寬度以應對高解析度影像
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    closed = cv2.morphologyEx(thresh_sobel, cv2.MORPH_CLOSE, rect_kernel)
    
    # 3. 排除過小或過細的雜訊
    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)
    
    cnts, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = sorted(cnts, key=cv2.contourArea, reverse=True)[:50]
    
    best_chars = []
    best_plate_box = None
    max_score = -1
    img_h, img_w = gray.shape
    
    for i, cnt in enumerate(candidates):
        x, y, w, h = cv2.boundingRect(cnt)
        
        # 排除尺寸不合理的區域
        if w < 60 or h < 20: continue
        if w > img_w * 0.6 or h > img_h * 0.4: continue
        
        aspect = w / h
        if not (1.5 < aspect < 6.5): continue
        
        # 車牌通常不會在影像的最邊緣
        if y < img_h * 0.05 or y + h > img_h * 0.95: continue
        
        roi = gray[y:y+h, x:x+w]
        chars = get_chars_from_roi(roi, filename_prefix=filename if DEBUG_MODE else "")
        
        if len(chars) >= 2:
            score = len(chars)
            if 6 <= len(chars) <= 8: score += 20
            
            if DEBUG_MODE:
                print(f"  Candidate {i}: rect=({x},{y},{w},{h}), aspect={aspect:.2f}, chars={len(chars)}, score={score}")

            if score > max_score:
                max_score = score
                best_chars = [(cx + x, cy + y, cw, ch) for (cx, cy, cw, ch) in chars]
                best_plate_box = (x, y, w, h)
    
    if DEBUG_MODE:
        if best_plate_box:
            print(f"  -> Best: {best_plate_box} with {len(best_chars)} chars (score {max_score})")
        else:
            print(f"  -> No plate found for {filename}")

    # [除錯] 儲存裁切區域與最終結果圖
    if DEBUG_MODE and best_plate_box:
        if not os.path.exists(DEBUG_DIR): os.makedirs(DEBUG_DIR)
        bx, by, bw, bh = best_plate_box
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{filename}_cropped.jpg"), gray[by:by+bh, bx:bx+bw])
        
        res_img = img.copy()
        cv2.rectangle(res_img, (bx, by), (bx+bw, by+bh), (255, 0, 0), 2) # 藍框: 車牌
        for (cx, cy, cw, ch) in best_chars:
            cv2.rectangle(res_img, (cx, cy), (cx+cw, cy+ch), (0, 255, 0), 2) # 綠框: 字元
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{filename}_final.jpg"), res_img)

    best_chars.sort(key=lambda c: c[0])
    return filename, best_chars

def main():
    # --- 請在此修改您的學號 ---
    student_id = "411285067" 
    # -----------------------
    
    sample_dir = "sample_images"
    output_file = f"{student_id}.txt"
    
    if not os.path.exists(sample_dir):
        print(f"找不到目錄: {sample_dir}")
        return

    files = [f for f in os.listdir(sample_dir) if f.lower().endswith('.jpg')]
    print(f"正在處理 {len(files)} 張影像...")
    
    with open(output_file, "w") as out:
        for f in sorted(files):
            fname_no_ext = os.path.splitext(f)[0]
            _, chars = detect_plate_and_chars(os.path.join(sample_dir, f))
            
            out.write(f"{fname_no_ext}\n")
            out.write(f"{len(chars)}\n")
            for x, y, w, h in chars:
                out.write(f"{x} {y} {w} {h}\n")
                
    print(f"處理完成！結果已儲存至 {output_file}，除錯圖檔位於 {DEBUG_DIR}/")

if __name__ == "__main__":
    main()
