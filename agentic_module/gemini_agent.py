import google.generativeai as genai
from PIL import Image
import cv2
import os
from dotenv import load_dotenv
import sys

# Model configuration
DEFAULT_MODEL = 'gemini-2.5-flash'


class GeminiVisionAPI:
    """Handles Gemini API interactions"""
    
    def __init__(self, api_key=None, model_name=DEFAULT_MODEL):
        """Initialize Gemini API"""
        if api_key is None:
            load_dotenv()
            api_key = os.getenv('GEMINI_API_KEY')
        
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found. Set it in .env file or pass as parameter.")
        
        genai.configure(api_key=api_key)
        self.model_name = model_name
    
    def query(self, prompt, image_path=None, image=None, system_prompt=None):
        """
        Send image and prompt to Gemini and get response
        
        Args:
            image_path: Path to the image file
            prompt: Your question or instruction about the image
            system_prompt: Optional system instructions for the model
        
        Returns:
            Response text from Gemini API
        """
        # Load image

        if image_path is None and image is None:
            print("Both image and image_path cannot be None")
            sys.exit(0)

        
        frame = None

        if image_path is not None:

            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"Failed to load image from {image_path}")
        
        if image is not None:
            frame = image.copy()
        
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Initialize model
        if system_prompt:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_prompt
            )
        else:
            model = genai.GenerativeModel(self.model_name)
        
        # Get response
        response = model.generate_content([prompt, img])
        return response.text


if __name__ == "__main__":
    # Initialize API
    gemini = GeminiVisionAPI()
    
    # Your image path
    IMAGE_PATH = "/home/anirudh97/Downloads/RAS/frame.jpeg"
    
    # Your prompt
    PROMPT = "Return the bounding box for the maze grid present in the image. Do not have ``` json  ``` in your response"
    
    # Get response
    response = gemini.query(IMAGE_PATH, PROMPT)
    
    print(response)