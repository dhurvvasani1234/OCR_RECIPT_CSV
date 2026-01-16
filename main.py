import cv2
import pytesseract
import pandas as pd
import numpy as np
import re
from datetime import datetime
import csv
import os
import argparse
from PIL import Image, ImageEnhance, ImageFilter
import warnings
warnings.filterwarnings('ignore')

class AutoEnhancedReceiptOCR:
    def __init__(self, tesseract_path=None):
        """
        Initialize Auto-Enhanced Receipt OCR Processor
        """
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Store patterns
        self.store_patterns = {
            'Walmart': r'walmart|wal-mart|ST#\s*\d+|STORE\s*\d+',
            'Target': r'target',
            'Costco': r'costco|COSTCO',
            'Safeway': r'safeway',
            'Amazon Fresh': r'amazon fresh',
            'Whole Foods': r'whole foods',
        }
        
        # Common grocery item keywords for better categorization
        self.item_keywords = {
            'produce': ['apple', 'banana', 'orange', 'lettuce', 'tomato', 'potato', 'onion', 
                       'carrot', 'broccoli', 'spinach', 'cucumber', 'pepper', 'grape', 'melon'],
            'dairy': ['milk', 'cheese', 'yogurt', 'butter', 'cream', 'egg', 'sour cream', 'cottage'],
            'meat': ['chicken', 'beef', 'pork', 'steak', 'bacon', 'sausage', 'ham', 'turkey', 'fish'],
            'bakery': ['bread', 'cake', 'cookie', 'croissant', 'muffin', 'bagel', 'roll', 'donut'],
            'beverages': ['water', 'soda', 'juice', 'coffee', 'tea', 'beer', 'wine', 'milk'],
            'frozen': ['ice cream', 'pizza', 'frozen', 'vegetable'],
            'snacks': ['chip', 'cracker', 'popcorn', 'nut', 'chocolate', 'candy', 'cookie'],
            'canned': ['soup', 'bean', 'tuna', 'sauce', 'tomato'],
            'household': ['paper', 'towel', 'soap', 'detergent', 'cleaner', 'trash', 'bag'],
            'personal': ['shampoo', 'toothpaste', 'deodorant', 'razor', 'lotion']
        }
    
    def auto_enhance_image(self, image_path, save_enhanced=False):
        """
        Automatically enhance receipt image for better OCR
        """
        print(f"Enhancing image: {os.path.basename(image_path)}")
        
        try:
            # Read image
            img = Image.open(image_path)
            
            # Convert to RGB if needed
            if img.mode not in ['RGB', 'L']:
                img = img.convert('RGB')
            
            # Convert to grayscale for receipt processing
            if img.mode != 'L':
                gray = img.convert('L')
            else:
                gray = img.copy()
            
            # Increase resolution if too small
            min_width = 1200
            if gray.width < min_width:
                ratio = min_width / gray.width
                new_height = int(gray.height * ratio)
                gray = gray.resize((min_width, new_height), Image.Resampling.LANCZOS)
            
            # Apply multiple enhancements
            # 1. Contrast enhancement
            enhancer = ImageEnhance.Contrast(gray)
            enhanced = enhancer.enhance(2.5)
            
            # 2. Sharpness enhancement
            enhancer = ImageEnhance.Sharpness(enhanced)
            enhanced = enhancer.enhance(2.0)
            
            # 3. Brightness adjustment
            enhancer = ImageEnhance.Brightness(enhanced)
            enhanced = enhancer.enhance(1.1)
            
            # Convert to numpy for OpenCV processing
            img_array = np.array(enhanced)
            
            # Apply adaptive thresholding
            if len(img_array.shape) == 2:
                gray_cv = img_array
            else:
                gray_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Use adaptive threshold for receipts
            thresh = cv2.adaptiveThreshold(gray_cv, 255, 
                                         cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
            
            # Apply mild denoising
            denoised = cv2.medianBlur(thresh, 3)
            
            # Optional: Save enhanced image
            if save_enhanced:
                enhanced_dir = "enhanced_receipts"
                os.makedirs(enhanced_dir, exist_ok=True)
                base_name = os.path.basename(image_path)
                name, ext = os.path.splitext(base_name)
                enhanced_path = os.path.join(enhanced_dir, f"{name}_enhanced{ext}")
                cv2.imwrite(enhanced_path, denoised)
                print(f"Enhanced image saved to: {enhanced_path}")
            
            return denoised
            
        except Exception as e:
            print(f"Warning: Image enhancement failed: {e}")
            img = cv2.imread(image_path)
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    def extract_text_from_image(self, image_path):
        """
        Extract text from automatically enhanced image
        """
        enhanced_img = self.auto_enhance_image(image_path, save_enhanced=True)
        
        # Use image_to_data to get structured text with coordinates
        data = pytesseract.image_to_data(enhanced_img, 
                                        config='--oem 3 --psm 6 -c preserve_interword_spaces=1',
                                        output_type=pytesseract.Output.DICT)
        
        # Reconstruct lines based on vertical positions
        lines = {}
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 60:  # Good confidence
                text = data['text'][i].strip()
                if text:
                    top = data['top'][i]
                    # Group by vertical position (within 5 pixels)
                    found_line = False
                    for line_top in lines:
                        if abs(top - line_top) < 5:
                            lines[line_top].append(text)
                            found_line = True
                            break
                    if not found_line:
                        lines[top] = [text]
        
        # Sort by vertical position and join words
        sorted_tops = sorted(lines.keys())
        ocr_text_lines = []
        for top in sorted_tops:
            line_text = ' '.join(lines[top])
            ocr_text_lines.append(line_text)
        
        ocr_text = '\n'.join(ocr_text_lines)
        
        # Also get simple string for fallback
        simple_text = pytesseract.image_to_string(enhanced_img, 
                                                 config='--oem 3 --psm 6')
        
        return ocr_text, simple_text, enhanced_img
    
    def categorize_item(self, item_name):
        """
        Categorize item based on keywords
        """
        item_lower = item_name.lower()
        
        for category, keywords in self.item_keywords.items():
            for keyword in keywords:
                if keyword in item_lower:
                    return category
        
        return 'other'
    
    def extract_items_improved(self, ocr_text):
        """
        IMPROVED: Extract items with better pattern matching
        """
        items = []
        item_number = 1
        
        # Split into lines
        lines = [line.strip() for line in ocr_text.split('\n') if line.strip()]
        
        # Patterns for different receipt formats
        patterns = [
            # Pattern 1: UPC/EAN code + description + price
            r'(\d{12,13})\s+(.+?)\s+([\d,]+\.\d{2})',
            
            # Pattern 2: Description + price (common format)
            r'([A-Z][A-Z\s]{3,}?[a-z])\s+([\d,]+\.\d{2})\b',
            
            # Pattern 3: Quantity × Description + price
            r'(\d+)\s*[xX@]\s*(.+?)\s+([\d,]+\.\d{2})',
            
            # Pattern 4: Description (with mixed case) + price
            r'([A-Z][A-Za-z\s]{2,}?)\s+\$?([\d,]+\.\d{2})',
            
            # Pattern 5: Any text ending with price
            r'(.+?)\s+([\d,]+\.\d{2})\s*$'
        ]
        
        # Try each pattern on each line
        for line in lines:
            line_clean = line.strip()
            
            # Skip if line contains summary keywords
            summary_keywords = ['TOTAL', 'SUBTOTAL', 'TAX', 'CHANGE', 'AMOUNT', 'BALANCE', 
                               'CASH', 'CARD', 'PAYMENT', 'THANK', 'RECEIPT', 'STORE', 
                               'CHANGE DUE', 'AMOUNT DUE', 'BALANCE DUE']
            
            if any(keyword in line_clean.upper() for keyword in summary_keywords):
                continue
            
            # Skip very short lines or lines that are just numbers
            if len(line_clean) < 3 or line_clean.replace('.', '').replace(',', '').isdigit():
                continue
            
            # Try patterns
            for pattern_idx, pattern in enumerate(patterns):
                match = re.search(pattern, line_clean)
                if match:
                    if pattern_idx == 0:  # UPC pattern
                        upc, description, price_str = match.groups()
                        price = float(price_str.replace(',', ''))
                        quantity = 1
                        product_code = upc
                    elif pattern_idx == 2:  # Quantity pattern
                        quantity, description, price_str = match.groups()
                        quantity = int(quantity)
                        price = float(price_str.replace(',', ''))
                        product_code = ''
                    else:  # Other patterns
                        if len(match.groups()) == 2:
                            description, price_str = match.groups()
                            quantity = 1
                            product_code = ''
                        else:
                            continue
                        price = float(price_str.replace(',', ''))
                    
                    # Clean up description
                    description = re.sub(r'\s+', ' ', description).strip()
                    description = re.sub(r'[^\w\s\-\.\']', '', description)  # Remove special chars
                    
                    # Skip if description is too short or looks like noise
                    if len(description) < 2 or description.isdigit():
                        continue
                    
                    # Calculate unit price
                    unit_price = round(price / quantity, 2) if quantity > 1 else price
                    
                    # Categorize item
                    category = self.categorize_item(description)
                    
                    items.append({
                        'item_no': item_number,
                        'item_name': description,
                        'category': category,
                        'product_code': product_code,
                        'quantity': quantity,
                        'unit_price': unit_price,
                        'price': price,
                        'raw_line': line_clean
                    })
                    
                    item_number += 1
                    break  # Stop after first successful pattern match
        
        # If no items found with patterns, try alternative method
        if not items:
            items = self.extract_items_fallback(ocr_text)
        
        return items
    
    def extract_items_fallback(self, ocr_text):
        """
        Fallback method for item extraction when patterns fail
        """
        items = []
        item_number = 1
        
        lines = [line.strip() for line in ocr_text.split('\n') if line.strip()]
        
        # Find all price occurrences
        for i, line in enumerate(lines):
            # Find all prices in line
            price_matches = re.findall(r'([\d,]+\.\d{2})', line)
            
            if price_matches:
                # Get the last price in the line (usually item price)
                price_str = price_matches[-1]
                price = float(price_str.replace(',', ''))
                
                # Skip if price is likely a total/subtotal
                if price > 50 or any(keyword in line.upper() for keyword in 
                                   ['TOTAL', 'SUBTOTAL', 'TAX', 'CHANGE']):
                    continue
                
                # Extract description (everything before the price)
                price_pos = line.rfind(price_str)
                if price_pos > 0:
                    description = line[:price_pos].strip()
                    
                    # Clean description
                    description = re.sub(r'[\$\*\#]', '', description)
                    description = re.sub(r'\s+', ' ', description).strip()
                    
                    # Skip if description is too short
                    if len(description) < 2:
                        continue
                    
                    # Look for quantity
                    quantity = 1
                    qty_match = re.match(r'(\d+)\s*[xX@]', description)
                    if qty_match:
                        quantity = int(qty_match.group(1))
                        description = description[qty_match.end():].strip()
                    
                    # Categorize
                    category = self.categorize_item(description)
                    
                    items.append({
                        'item_no': item_number,
                        'item_name': description,
                        'category': category,
                        'product_code': '',
                        'quantity': quantity,
                        'unit_price': round(price / quantity, 2) if quantity > 1 else price,
                        'price': price,
                        'raw_line': line
                    })
                    
                    item_number += 1
        
        return items
    
    def parse_receipt_data(self, ocr_text, simple_text):
        """
        Parse structured data from OCR text
        """
        # Use simple_text for metadata extraction (often cleaner)
        metadata_text = simple_text
        
        # Initialize results
        result = {
            'store_name': 'Unknown',
            'date': '',
            'time': '',
            'subtotal': 0.0,
            'tax': 0.0,
            'total': 0.0,
            'payment_method': 'Unknown',
            'items': [],
            'raw_text': ocr_text,
            'simple_text': simple_text
        }
        
        full_text_lower = metadata_text.lower()
        
        # 1. Identify Store
        if 'walmart' in full_text_lower:
            result['store_name'] = 'Walmart'
            store_match = re.search(r'ST#?\s*(\d{3,5})|STORE\s*(\d{3,5})', metadata_text, re.IGNORECASE)
            if store_match:
                store_num = store_match.group(1) or store_match.group(2)
                result['store_name'] = f'Walmart #{store_num}'
        elif 'target' in full_text_lower:
            result['store_name'] = 'Target'
        elif 'costco' in full_text_lower or 'COSTCO' in metadata_text:
            result['store_name'] = 'Costco'
        
        # 2. Extract Date and Time
        date_match = re.search(r'(\d{2}[/\-\.]\d{2}[/\-\.]\d{2,4})', metadata_text)
        if date_match:
            result['date'] = date_match.group(1)
        
        time_match = re.search(r'(\d{1,2}:\d{2}:\d{2})|(\d{1,2}:\d{2}\s*[AP]M)', metadata_text, re.IGNORECASE)
        if time_match:
            result['time'] = time_match.group(1) or time_match.group(2)
        
        # 3. Extract Financial Information
        # Find all dollar amounts in the text
        amounts = re.findall(r'\$?\s*([\d,]+\.\d{2})', metadata_text)
        dollar_values = [float(a.replace(',', '')) for a in amounts if float(a.replace(',', '')) > 0]
        
        if dollar_values:
            # Last amount is usually total
            result['total'] = dollar_values[-1]
            
            # Second last might be subtotal
            if len(dollar_values) >= 2:
                result['subtotal'] = dollar_values[-2]
            else:
                result['subtotal'] = dollar_values[-1]
            
            # Look for tax specifically
            tax_patterns = [
                r'TAX[^\d]*\$?\s*([\d,]+\.\d{2})',
                r'GST/HST[^\d]*\$?\s*([\d,]+\.\d{2})',
                r'HST[^\d]*\$?\s*([\d,]+\.\d{2})'
            ]
            
            for pattern in tax_patterns:
                tax_match = re.search(pattern, metadata_text, re.IGNORECASE)
                if tax_match:
                    result['tax'] = float(tax_match.group(1).replace(',', ''))
                    break
        
        # 4. Extract Payment Method
        if 'amex' in full_text_lower or 'american express' in full_text_lower:
            result['payment_method'] = 'American Express'
        elif 'visa' in full_text_lower:
            result['payment_method'] = 'VISA'
        elif 'mastercard' in full_text_lower or 'master card' in full_text_lower:
            result['payment_method'] = 'MasterCard'
        elif 'debit' in full_text_lower:
            result['payment_method'] = 'Debit Card'
        elif 'cash' in full_text_lower:
            result['payment_method'] = 'Cash'
        
        # 5. Extract Items using IMPROVED method
        print("🔍 Extracting items with improved categorization...")
        items = self.extract_items_improved(ocr_text)
        result['items'] = items
        
        return result
    
    def display_results(self, result):
        """
        Display extracted results
        """
        print(f"\n{'='*60}")
        print("RECEIPT EXTRACTION RESULTS")
        print(f"{'='*60}")
        
        print(f"\n📋 Store: {result['store_name']}")
        print(f"📅 Date: {result['date']}")
        print(f"⏰ Time: {result['time']}")
        print(f"💰 Subtotal: ${result['subtotal']:.2f}")
        print(f"💸 Tax: ${result['tax']:.2f}")
        print(f"💳 Total: ${result['total']:.2f}")
        print(f"💳 Payment: {result['payment_method']}")
        print(f"🛒 Items Found: {len(result['items'])}")
        
        if result['items']:
            print(f"\n{'='*60}")
            print("🛍️  EXTRACTED ITEMS (with Categories)")
            print(f"{'='*60}")
            
            # Group items by category for better display
            items_by_category = {}
            for item in result['items']:
                category = item['category']
                if category not in items_by_category:
                    items_by_category[category] = []
                items_by_category[category].append(item)
            
            # Display by category
            for category, category_items in items_by_category.items():
                print(f"\n📁 {category.upper()}:")
                print("-" * 40)
                for item in category_items:
                    if item['quantity'] > 1:
                        print(f"  {item['item_no']:2d}. {item['item_name']}")
                        print(f"     ✖ {item['quantity']} × ${item['unit_price']:.2f} = ${item['price']:.2f}")
                    else:
                        print(f"  {item['item_no']:2d}. {item['item_name']} - ${item['price']:.2f}")
                    
                    if item['product_code']:
                        print(f"     📦 UPC: {item['product_code']}")
        else:
            print("\n⚠️  No items could be extracted.")
            print("Raw text preview:")
            print("-" * 40)
            print(result['raw_text'][:500] + "..." if len(result['raw_text']) > 500 else result['raw_text'])
    
    def export_to_csv(self, result, filename_prefix=None):
        """
        Export results to CSV files
        """
        output_dir = "receipt_exports"
        os.makedirs(output_dir, exist_ok=True)
        
        if not filename_prefix:
            store_clean = re.sub(r'[^\w\s-]', '', result['store_name']).replace(' ', '_')[:20]
            date_str = result['date'].replace('/', '-') if result['date'] else datetime.now().strftime('%Y%m%d')
            filename_prefix = f"{store_clean}_{date_str}"
        
        timestamp = datetime.now().strftime('%H%M%S')
        
        # 1. Export Summary
        summary_data = {
            'store': result['store_name'],
            'date': result['date'],
            'time': result['time'],
            'subtotal': f"${result['subtotal']:.2f}",
            'tax': f"${result['tax']:.2f}",
            'total': f"${result['total']:.2f}",
            'payment_method': result['payment_method'],
            'items_count': len(result['items'])
        }
        
        summary_path = os.path.join(output_dir, f"{filename_prefix}_summary_{timestamp}.csv")
        with open(summary_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=summary_data.keys())
            writer.writeheader()
            writer.writerow(summary_data)
        
        # 2. Export Items (if any)
        if result['items']:
            items_path = os.path.join(output_dir, f"{filename_prefix}_items_{timestamp}.csv")
            items_data = []
            for item in result['items']:
                items_data.append({
                    'item_no': item['item_no'],
                    'item_name': item['item_name'],
                    'category': item['category'],
                    'product_code': item['product_code'],
                    'quantity': item['quantity'],
                    'unit_price': f"${item['unit_price']:.2f}",
                    'total_price': f"${item['price']:.2f}",
                    'raw_line': item.get('raw_line', '')
                })
            
            with open(items_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=items_data[0].keys())
                writer.writeheader()
                writer.writerows(items_data)
            
            items_exported = items_path
        else:
            items_exported = None
        
        # 3. Save raw OCR text
        text_path = os.path.join(output_dir, f"{filename_prefix}_rawtext_{timestamp}.txt")
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write("=== STRUCTURED OCR TEXT ===\n")
            f.write(result['raw_text'])
            f.write("\n\n=== SIMPLE OCR TEXT ===\n")
            f.write(result['simple_text'])
        
        print(f"\n{'='*50}")
        print("📁 EXPORT COMPLETE")
        print(f"{'='*50}")
        print(f"📋 Summary: {summary_path}")
        if items_exported:
            print(f"🛒 Items: {items_exported}")
        else:
            print("🛒 Items: No items found to export")
        print(f"📝 Raw Text: {text_path}")
        
        return summary_path, items_exported, text_path
    
    def process(self, image_path, export_csv=True):
        """
        Main processing pipeline
        """
        print(f"\n🔍 Processing: {os.path.basename(image_path)}")
        print(f"{'='*50}")
        
        # Step 1: Extract text with auto-enhancement
        print("🖼️  Auto-enhancing image...")
        ocr_text, simple_text, enhanced_img = self.extract_text_from_image(image_path)
        
        # Step 2: Parse receipt data
        print("📊 Parsing receipt information...")
        result = self.parse_receipt_data(ocr_text, simple_text)
        
        # Step 3: Display results
        self.display_results(result)
        
        # Step 4: Export to CSV
        if export_csv:
            print("\n💾 Exporting to CSV files...")
            self.export_to_csv(result)
        
        return result


def main():
    """
    Main function with clean command-line interface
    """
    parser = argparse.ArgumentParser(
        description='Auto-Enhanced Receipt OCR Extractor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s receipt.jpg                    # Process single receipt
  %(prog)s receipt.png --tesseract "C:\\Path\\To\\tesseract.exe"
  %(prog)s folder/ --batch                # Process all images in folder
        """
    )
    
    parser.add_argument('input', help='Path to receipt image or folder')
    parser.add_argument('--tesseract', help='Path to Tesseract executable (if not in PATH)')
    parser.add_argument('--batch', action='store_true', help='Process all images in a folder')
    parser.add_argument('--no-export', action='store_true', help='Skip CSV export (display only)')
    parser.add_argument('--debug', action='store_true', help='Show debug information')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = AutoEnhancedReceiptOCR(args.tesseract)
    
    try:
        if args.batch or os.path.isdir(args.input):
            # Batch processing
            print(f"📂 Batch processing folder: {args.input}")
            
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif']
            
            all_results = []
            for filename in os.listdir(args.input):
                if any(filename.lower().endswith(ext) for ext in extensions):
                    image_path = os.path.join(args.input, filename)
                    print(f"\n{'='*60}")
                    print(f"Processing: {filename}")
                    
                    try:
                        result = processor.process(image_path, export_csv=not args.no_export)
                        all_results.append(result)
                    except Exception as e:
                        print(f"❌ Error processing {filename}: {str(e)}")
                        continue
            
            print(f"\n✅ Batch processing complete!")
            print(f"📊 Processed {len(all_results)} receipts successfully.")
            
        else:
            # Single image processing
            if not os.path.exists(args.input):
                print(f"❌ Error: File '{args.input}' not found!")
                return
            
            result = processor.process(args.input, export_csv=not args.no_export)
            
            if args.debug:
                print(f"\n{'='*60}")
                print("DEBUG INFORMATION")
                print(f"{'='*60}")
                print("\nRaw OCR Text (first 1000 chars):")
                print("-" * 40)
                print(result['raw_text'][:1000] if len(result['raw_text']) > 1000 else result['raw_text'])
                
                print("\n\nSimple OCR Text (first 500 chars):")
                print("-" * 40)
                print(result['simple_text'][:500] if len(result['simple_text']) > 500 else result['simple_text'])
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\n💡 Troubleshooting Tips:")
        print("1. Ensure Tesseract OCR is installed")
        print("2. Specify Tesseract path: --tesseract 'C:\\Path\\To\\tesseract.exe'")
        print("3. Check image is clear and readable")
        print("4. Try --debug flag to see what OCR is capturing")


if __name__ == "__main__":
    main()