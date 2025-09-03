# # This script extracts text from an image using OCR and detects individual letters
# #  to save them as separate images.

import cv2
import pytesseract
import numpy as np
import os
import re  # Para filtrar caracteres

def preprocess_image(image_path):
    """Preprocess the image to enhance grid and letter detection.""" 
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    return image, thresh  # Devolver tanto la imagen original como la procesada

def detect_grid(image):
    """Detect the grid and extract cell contours."""
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cells = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50]
    cells = sorted(cells, key=lambda b: (b[1], b[0]))
    return cells

def extract_letters(original_image, processed_image, cells, output_dir="isolated_letters"):
    """Extract letters from each detected cell and apply OCR."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for idx, (x, y, w, h) in enumerate(cells):
        # Recortar la imagen original en lugar de la preprocesada
        cell_image = original_image[y:y+h, x:x+w]

        # Aplicar OCR sobre la imagen preprocesada
        ocr_image = processed_image[y:y+h, x:x+w]
        letter = pytesseract.image_to_string(ocr_image, config='--psm 6', lang='eng').strip()

        # Validar que sea una única letra (A-Z, a-z)
        if re.match(r'^[A-Za-z]$', letter):
            letter_image_path = os.path.join(output_dir, f"letter_{idx}.png")
            cv2.imwrite(letter_image_path, cell_image)  # Guardar la imagen original recortada
            print(f"Cell {idx} detected as: {letter} (Saved as {letter_image_path})")
        else:
            print(f"Cell {idx} ignored (Detected as: '{letter}')")  # Mensaje de depuración

def main(image_path):
    """Main function to process the image and extract letters."""
    if not os.path.exists(image_path):
        print("Error: Image file not found at the specified path")
        return

    original_image, processed_image = preprocess_image(image_path)  # Obtener ambas imágenes
    cells = detect_grid(processed_image)  # Detectar celdas en la imagen procesada
    extract_letters(original_image, processed_image, cells)  # Extraer letras desde la original

if __name__ == "__main__":
    image_path = "/home/jcperez/Sergio/maribor/intelligent_systems/img_pr2/img1.jpg"
    main(image_path)

