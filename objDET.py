import requests
from PIL import Image
from io import BytesIO
from config import AP_API_KEY as key

# URLs for the models
IMAGE_GEN_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-3-medium-diffusers"
OBJECT_DETECT_URL = "https://api-inference.huggingface.co/models/facebook/detr-resnet-50"

def generate_image(prompt):
    """Generate an image using Stable Diffusion"""
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "image/png"
    }
    payload = {"inputs": prompt}

    try:
        response = requests.post(IMAGE_GEN_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()

        if "image" in response.headers.get("Content-Type", ""):
            img = Image.open(BytesIO(response.content))
            img.show()
            print("✅ Image generated successfully!")
            return img
        else:
            print("❌ Response did not return an image.")
            print(response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ Request failed: {e}")
        return None


def detect_objects(image):
    """Detect objects in the generated image using DETR"""
    headers = {"Authorization": f"Bearer {key}"}

    # Convert PIL image to bytes
    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    try:
        response = requests.post(OBJECT_DETECT_URL, headers=headers, data=buf.getvalue(), timeout=60)
        response.raise_for_status()
        results = response.json()

        if isinstance(results, list):
            print("\n🎯 Detected Objects:")
            for obj in results:
                label = obj.get("label")
                score = obj.get("score")
                box = obj.get("box")
                print(f"- {label} ({score*100:.1f}%) at {box}")
        else:
            print("⚠️ Unexpected response format:")
            print(results)

    except requests.exceptions.RequestException as e:
        print(f"⚠️ Object detection failed: {e}")


# MAIN
prompt = input("What do you want to generate? ").strip().lower()
generated_img = generate_image(prompt)

if generated_img:
    detect_objects(generated_img)
