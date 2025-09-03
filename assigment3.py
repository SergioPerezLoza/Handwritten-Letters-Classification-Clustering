import cv2
import numpy as np
import csv
import os
import pytesseract

def guess_letter_with_ocr(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"[OCR] Could not load image: {image_path}")
        return ""
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    ocr_ready = cv2.bitwise_not(binary)
    config = '--psm 10 -c tessedit_char_whitelist=abcdefghijklmnopqrstuvwxyz'
    text = pytesseract.image_to_string(ocr_ready, config=config)
    return text.strip()

def extract_features(image_path, divisions=(4, 4), label=None):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

    height, width = binary.shape
    n_rows, n_cols = divisions
    row_step = height // n_rows
    col_step = width // n_cols

    features = []

    for i in range(n_rows):
        for j in range(n_cols):
            y_start = i * row_step
            y_end = (i + 1) * row_step
            x_start = j * col_step
            x_end = (j + 1) * col_step

            quadrant = binary[y_start:y_end, x_start:x_end]

            total_pixels = quadrant.size
            dark_pixels = cv2.countNonZero(quadrant)
            light_pixels = total_pixels - dark_pixels
            dark_ratio = dark_pixels / total_pixels

            features.extend([dark_pixels, light_pixels, dark_ratio])

    if label is not None:
        features.insert(0, label)

    return features

def process_images_in_folder(folder_path):
    divisions_list = [(2, 2), (3, 3), (4, 4), (5, 5)]
    # Crear un diccionario para almacenar los datos de todas las letras por cada división
    data_by_division = {div: [] for div in divisions_list}

    # Recorrer las subcarpetas
    for letter_folder in os.listdir(folder_path):
        letter_folder_path = os.path.join(folder_path, letter_folder)
        if os.path.isdir(letter_folder_path):
            label_txt_path = os.path.join(letter_folder_path, 'label.txt')
            if os.path.exists(label_txt_path):
                # Leer la etiqueta desde el archivo 'label.txt'
                with open(label_txt_path, 'r') as label_file:
                    label = label_file.read().strip()
                print(f"Processing folder for letter: {label} ({letter_folder})")

                # Procesar imágenes dentro de la subcarpeta
                for divisions in divisions_list:
                    for image_name in os.listdir(letter_folder_path):
                        image_path = os.path.join(letter_folder_path, image_name)
                        if image_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                            print(f"Processing image: {image_path}")
                            features = extract_features(image_path, divisions, label)
                            data_by_division[divisions].append(features)

    # Guardar los resultados en 4 CSV, uno por cada división
    for divisions, data in data_by_division.items():
        output_csv = f'features_{divisions[0]}x{divisions[1]}.csv'
        with open(output_csv, mode='w', newline='') as file:
            writer = csv.writer(file)
            # Escribir el encabezado
            header = ['label']
            for i in range(divisions[0] * divisions[1]):
                header.extend([
                    f'quad_{i}_dark_pixels',
                    f'quad_{i}_light_pixels',
                    f'quad_{i}_dark_ratio'
                ])
            writer.writerow(header)
            # Escribir las filas de las características
            for row in data:
                writer.writerow(row)

        print(f"Features for {divisions[0]}x{divisions[1]} saved to {output_csv}")

def main():
    folder_path = "/home/jcperez/Sergio/maribor/intelligent_systems/img_pr3"  # Ruta de la carpeta principal
    process_images_in_folder(folder_path)

if __name__ == '__main__':
    main()
