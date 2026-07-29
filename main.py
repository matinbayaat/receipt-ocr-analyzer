import cv2
import numpy as np
import pytesseract
import re
from datetime import datetime
import json
from pathlib import Path
import logging
from typing import Dict, Optional, Tuple, List
import matplotlib.pyplot as plt

class InvoiceProcessor:
    def __init__(self, logo_template_path: Optional[str] = None):
        """
        پردازشگر فاکتور
        
        Args:
            logo_template_path: مسیر فایل الگوی لوگو (اختیاری)
        """
        self.logo_template = None
        if logo_template_path and Path(logo_template_path).exists():
            self.logo_template = cv2.imread(logo_template_path, cv2.IMREAD_GRAYSCALE)
        
        # تنظیمات OCR برای زبان فارسی و انگلیسی
        self.ocr_config = r'--oem 3 --psm 6 -l fas+eng'
        
        # الگوهای regex برای تشخیص اطلاعات
        self.patterns = {
            'invoice_number': [
                r'شماره فاکتور[:\s]*([\d\-]+)',
                r'شماره فاکتور[:\s]*([\d]+)',
                r'Invoice\s*(?:No|Number|#)[:\s]*([\d\-]+)',
                r'فاکتور شماره[:\s]*([\d\-]+)',
                r'INV[:\s]*([\d\-]+)',
                r'Invoice[:\s]*([\d\-]+)'
            ],
            'date': [
                r'تاریخ[:\s]*([\d]{4}[/\-][\d]{1,2}[/\-][\d]{1,2})',
                r'تاریخ[:\s]*([\d]{1,2}[/\-][\d]{1,2}[/\-][\d]{4})',
                r'Date[:\s]*([\d]{4}[/\-][\d]{1,2}[/\-][\d]{1,2})',
                r'Date[:\s]*([\d]{1,2}[/\-][\d]{1,2}[/\-][\d]{4})'
            ],
            'amount': [
                r'مبلغ[:\s]*([\d,]+)',
                r'مبلغ کل[:\s]*([\d,]+)',
                r'Total[:\s]*([\d,]+)',
                r'Amount[:\s]*([\d,]+)',
                r'Price[:\s]*([\d,]+)',
                r'Sum[:\s]*([\d,]+)'
            ]
        }
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        پیش‌پردازش تصویر برای بهبود OCR
        """
        # خواندن تصویر
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"تصویر در مسیر {image_path} یافت نشد")
        
        # تبدیل به خاکستری
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # افزایش کنتراست
        gray = cv2.equalizeHist(gray)
        
        # کاهش نویز
        gray = cv2.medianBlur(gray, 3)
        
        # آستانه‌گذاری تطبیقی
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # چرخش تصویر در صورت نیاز
        binary = self._deskew(binary)
        
        return binary
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """
        تصحیح چرخش تصویر
        """
        coords = np.column_stack(np.where(image > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            
            if abs(angle) > 0.5:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(
                    image, M, (w, h), 
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
        return image
    
    def detect_logo(self, image: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        """
        تشخیص لوگو با استفاده از Template Matching
        """
        if self.logo_template is None:
            return False, None
        
        # تبدیل به خاکستری
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # انجام Template Matching
        result = cv2.matchTemplate(gray, self.logo_template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # آستانه تشخیص
        threshold = 0.7
        if max_val >= threshold:
            h, w = self.logo_template.shape
            logo_location = (max_loc[0], max_loc[1], max_loc[0] + w, max_loc[1] + h)
            return True, logo_location
        
        return False, None
    
    def extract_text(self, image: np.ndarray) -> str:
        """
        استخراج متن از تصویر با استفاده از Tesseract OCR
        """
        # اطمینان از اینکه تصویر برای OCR آماده است
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # افزایش وضوح برای OCR بهتر
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        
        # انجام OCR
        text = pytesseract.image_to_string(gray, config=self.ocr_config)
        return text
    
    def extract_information(self, text: str) -> Dict[str, str]:
        """
        استخراج اطلاعات از متن با استفاده از regex
        """
        result = {
            'invoice_number': None,
            'date': None,
            'amount': None
        }
        
        # جستجوی شماره فاکتور
        for pattern in self.patterns['invoice_number']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result['invoice_number'] = match.group(1).strip()
                break
        
        # جستجوی تاریخ
        for pattern in self.patterns['date']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                # استانداردسازی فرمت تاریخ
                result['date'] = self._normalize_date(date_str)
                break
        
        # جستجوی مبلغ
        for pattern in self.patterns['amount']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                amount_str = match.group(1).strip()
                # حذف کاماها و استانداردسازی
                result['amount'] = amount_str.replace(',', '')
                break
        
        return result
    
    def _normalize_date(self, date_str: str) -> str:
        """
        استانداردسازی فرمت تاریخ به YYYY-MM-DD
        """
        try:
            # تلاش برای فرمت‌های مختلف
            for fmt in ['%Y/%m/%d', '%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y']:
                try:
                    date_obj = datetime.strptime(date_str, fmt)
                    return date_obj.strftime('%Y-%m-%d')
                except ValueError:
                    continue
            
            # اگر هیچ فرمتی مطابقت نداشت، همان را برگردان
            return date_str
        except:
            return date_str
    
    def process_invoice(self, image_path: str) -> Dict:
        """
        پردازش کامل فاکتور
        """
        result = {
            'success': False,
            'logo_detected': False,
            'logo_location': None,
            'text': '',
            'invoice_number': None,
            'date': None,
            'amount': None,
            'error': None
        }
        
        try:
            # 1. پیش‌پردازش
            processed_image = self.preprocess_image(image_path)
            
            # 2. تشخیص لوگو
            original_image = cv2.imread(image_path)
            logo_detected, logo_loc = self.detect_logo(original_image)
            result['logo_detected'] = logo_detected
            result['logo_location'] = logo_loc
            
            # 3. استخراج متن
            text = self.extract_text(processed_image)
            result['text'] = text
            
            # 4. استخراج اطلاعات
            info = self.extract_information(text)
            result.update(info)
            
            result['success'] = True
            
        except Exception as e:
            result['error'] = str(e)
            logging.error(f"Error processing invoice: {e}")
        
        return result
    
    def save_result(self, result: Dict, output_path: str):
        """
        ذخیره نتایج به صورت JSON
        """
        # حذف فیلدهای غیرضروری برای خروجی نهایی
        output = {
            'invoice_number': result.get('invoice_number'),
            'date': result.get('date'),
            'amount': result.get('amount')
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
    
    def visualize_result(self, image_path: str, result: Dict):
        """
        نمایش تصویر با نتایج
        """
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(img_rgb)
        
        # نمایش لوگو
        if result['logo_detected'] and result['logo_location']:
            x1, y1, x2, y2 = result['logo_location']
            plt.gca().add_patch(plt.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                fill=False, edgecolor='red', linewidth=2
            ))
            plt.text(x1, y1-10, 'Logo Detected', color='red', fontsize=12)
        
        # نمایش اطلاعات
        info_text = []
        if result['invoice_number']:
            info_text.append(f"شماره: {result['invoice_number']}")
        if result['date']:
            info_text.append(f"تاریخ: {result['date']}")
        if result['amount']:
            info_text.append(f"مبلغ: {result['amount']}")
        
        plt.title('\n'.join(info_text), fontsize=14, pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

# مثال استفاده
def main():
    # راه‌اندازی پردازشگر
    processor = InvoiceProcessor(logo_template_path="logo_template.jpg")
    
    # پردازش فاکتور
    image_path = "invoice_sample.jpg"
    result = processor.process_invoice(image_path)
    
    # نمایش نتایج
    print("نتایج استخراج:")
    print(f"✅ شماره فاکتور: {result['invoice_number']}")
    print(f"✅ تاریخ: {result['date']}")
    print(f"✅ مبلغ: {result['amount']}")
    print(f"✅ لوگو شناسایی شد: {result['logo_detected']}")
    
    # ذخیره خروجی
    processor.save_result(result, "output.json")
    
    # نمایش تصویر
    processor.visualize_result(image_path, result)

if __name__ == "__main__":
    main()