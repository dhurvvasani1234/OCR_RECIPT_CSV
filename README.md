# Receipt OCR Extractor

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A powerful Python tool for extracting text from grocery receipts and bills using OCR (Optical Character Recognition) and exporting to structured CSV files.

## ✨ Features

- 🖼️ **Auto-image enhancement** for better OCR accuracy
- 🛒 **Smart item categorization** (produce, dairy, meat, etc.)
- 📊 **Multiple export formats** (CSV, JSON, Excel)
- 🔄 **Batch processing** for multiple receipts
- 🏪 **Store recognition** (Walmart, Target, Costco, etc.)
- 💳 **Payment method detection**
- 📁 **Automatic organization** of extracted data

## 📸 Supported Image Formats

- JPEG/JPG
- PNG
- BMP
- TIFF

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/receipt-ocr-extractor.git
cd main.py

# Install dependencies
pip install -r requirements.txt

# Install Tesseract OCR
# Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
# Mac: brew install tesseract
# Linux: sudo apt-get install tesseract-ocr
