from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from paddleocr import PaddleOCR

import cv2
import shutil
import re
import uuid
import os

app = FastAPI()

# -------------------------
# CREATE OUTPUT FOLDER
# -------------------------

os.makedirs("outputs", exist_ok=True)

# -------------------------
# SERVE OUTPUT IMAGES
# -------------------------

app.mount(
    "/outputs",
    StaticFiles(directory="outputs"),
    name="outputs"
)

# -------------------------
# CORS
# -------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# LOAD OCR MODEL
# -------------------------

ocr = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    use_gpu=False,
    show_log=False
)

# -------------------------
# DRESS KEYWORDS
# -------------------------

dress_types = [
    "shirt",
    "kurta",
    "dress",
    "hoodie",
    "jeans",
    "jacket",
    "top",
    "tshirt",
    "saree",
    "pant",
    "shorts",
    "sweater"
]

# -------------------------
# ROOT ENDPOINT
# -------------------------

@app.get("/")
def home():

    return {
        "message": "OCR API WORKING"
    }

# -------------------------
# OCR ENDPOINT
# -------------------------

@app.post("/predict-tag")
async def predict_tag(
    file: UploadFile = File(...)
):

    # Temporary uploaded image name
    filename = f"{uuid.uuid4()}.jpg"

    # Save uploaded image
    with open(filename, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    try:

        # -------------------------
        # RUN OCR
        # -------------------------

        result = ocr.ocr(filename)

        text = ""

        detections = []

        boxes = []

        if result and result[0]:

            for line in result[0]:

                # Bounding box
                bbox = line[0]

                # OCR text
                detected_text = line[1][0]

                # Confidence
                confidence = line[1][1]

                text += detected_text + " "

                detections.append({

                    "text": detected_text,

                    "confidence": float(confidence),

                    "bounding_box": bbox
                })

                boxes.append(bbox)

        print("\nOCR TEXT:")
        print(text)

        # -------------------------
        # DRAW OCR BOXES
        # -------------------------

        image = cv2.imread(filename)

        for box in boxes:

            # Convert coordinates to integers
            pts = [(int(x), int(y)) for x, y in box]

            # Draw rectangle lines
            for i in range(4):

                pt1 = pts[i]

                pt2 = pts[(i + 1) % 4]

                cv2.line(
                    image,
                    pt1,
                    pt2,
                    (0, 255, 0),
                    2
                )

        # Save annotated image
        output_image_name = f"{uuid.uuid4()}.jpg"

        output_path = f"outputs/{output_image_name}"

        cv2.imwrite(output_path, image)

        # -------------------------
        # PRICE EXTRACTION
        # -------------------------

        price = None

        price_patterns = [

            r'MRP[^0-9]{0,20}(\d[\d,]*(?:\.\d{1,2})?)',

            r'PRICE[^0-9]{0,20}(\d[\d,]*(?:\.\d{1,2})?)',

            r'RS[^0-9]{0,10}(\d[\d,]*(?:\.\d{1,2})?)',

            r'INR[^0-9]{0,10}(\d[\d,]*(?:\.\d{1,2})?)'
        ]

        for pattern in price_patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:

                price = float(
                    match.group(1).replace(",", "")
                )

                break

        # -------------------------
        # FALLBACK PRICE EXTRACTION
        # -------------------------

        if price is None:

            prices = re.findall(
                r'\d[\d,]*(?:\.\d{1,2})?',
                text
            )

            filtered_prices = []

            for p in prices:

                try:

                    value = float(
                        p.replace(",", "")
                    )

                    # Ignore unrealistic values
                    if 50 <= value <= 50000:

                        filtered_prices.append(value)

                except:
                    pass

            if filtered_prices:

                price = min(filtered_prices)

        # -------------------------
        # DRESS TYPE EXTRACTION
        # -------------------------

        detected_dress = None

        for dress in dress_types:

            if dress.lower() in text.lower():

                detected_dress = dress

                break

        # -------------------------
        # FINAL RESPONSE
        # -------------------------

        return {

            "success": True,

            "ocr_text": text,

            "price": price,

            "dress_type": detected_dress,

            "detections": detections,

            "annotated_image_url":
                f"http://127.0.0.1:8000/outputs/{output_image_name}"
        }

    except Exception as e:

        return {

            "success": False,

            "error": str(e)
        }

    finally:

        # Delete temporary uploaded image

        if os.path.exists(filename):

            os.remove(filename)