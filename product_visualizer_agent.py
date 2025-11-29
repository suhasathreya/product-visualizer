import os
import json
import requests
import time
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO

class ProductVisualizerAgent:
    """
    Core Agent class responsible for orchestrating Q2 (LLM Analysis) 
    and Q3 (Diffusion Generation) steps using the Gemini API.
    """
    def __init__(self, gemini_client):
        self.gemini_client = gemini_client

    def run_q2_llm_analysis(self, raw_text: str, status_callback):
        """
        Agent Step 1: Uses Gemini Flash for fast, structured attribute extraction (Q2).
        Accepts a single raw text dump containing name, description, and reviews.
        """
        status_callback("Analyzing Text (Q2): Defining the Extraction Schema...", state="running")
        
        # 1. Define the specific prompt structure and JSON schema
        json_schema = {
            "type": "OBJECT",
            "properties": {
                "colors": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Primary and secondary colors."},
                "materials": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Key materials like plastic, metal, leather."},
                "shapes": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Descriptive shapes and forms (e.g., rounded, sleek, tapered stem)."},
                "size_descriptions": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Descriptive size terms (e.g., compact, lightweight, fits small ears)."},
                "notable_elements": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Unique, non-color/material features (e.g., quick-press controls, USB-C port)."},
                "summary": {"type": "STRING", "description": "A 1-2 sentence comprehensive summary of the product's overall appearance and form factor."}
            },
            "required": ["colors", "materials", "shapes", "size_descriptions", "notable_elements", "summary"]
        }
        
        # Few-shot prompt for instruction clarity
        P3_FEWSHOT = """
You are an expert assistant that extracts detailed visual attributes for use in image generation.

Follow these steps:
1. Identify all visual elements explicitly mentioned.
2. Summarize them into bullet points.

Example:
Input: "The product is black, sleek, metal body."
Output:
- Colors: black
- Materials: metal
- Shapes: sleek rectangular body
- Size Descriptions: compact
- Notable Elements: smooth surface

Now process the following text and generate the JSON structure based on the provided schema:
{content}
"""
        
        # We simply pass the raw text dump to the model
        user_prompt = P3_FEWSHOT.replace("{content}", raw_text)

        status_callback("Analyzing Text (Q2): Sending data to Gemini Flash...", state="running")

        # 2. Call the Gemini API for structured output (gemini-2.5-flash)
        try:
            response = self.gemini_client.models.generate_content(
                model='gemini-2.5-flash-preview-09-2025',
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=json_schema
                )
            )
            
            json_text = response.text
            analyzed_json = json.loads(json_text)
            
            status_callback("✅ Step 1/3: Analysis Complete (Q2)", state="complete")
            return analyzed_json
            
        except Exception as e:
            status_callback("🚨 Step 1/3: Analysis Failed", state="error")
            raise Exception(f"LLM Analysis Error (Q2): {e}")

    def generate_image_prompt(self, analyzed_json: dict) -> str:
        """
        Agent Step 2: Tool to convert Structured JSON into a descriptive prompt (Q3).
        This leverages all extracted details for a high-quality image without assuming defaults.
        """
        data = analyzed_json
        summary = data.get('summary', 'A sleek modern product')
        
        # Extract attributes with empty list defaults to avoid hallucinating details
        materials = ", ".join(data.get('materials', []))
        colors = ", ".join(data.get('colors', []))
        shapes = ", ".join(data.get('shapes', []))
        size_details = ", ".join(data.get('size_descriptions', []))
        notable_elements = ", ".join(data.get('notable_elements', []))
        
        # Construct the prompt dynamically to avoid empty sections
        prompt_parts = [f"High-end product photography of {summary}."]
        
        if shapes: prompt_parts.append(f"Shape: {shapes}.")
        if size_details: prompt_parts.append(f"Size: {size_details}.")
        if notable_elements: prompt_parts.append(f"Notable features: {notable_elements}.")
        if materials: prompt_parts.append(f"Material details: {materials}.")
        if colors: prompt_parts.append(f"Color palette: {colors}.")
            
        prompt_parts.append("Style: Commercial studio lighting, 8k resolution, ultra-realistic, minimalist background, soft shadows, macro lens close-up.")
        
        return " ".join(prompt_parts)

    def generate_gemini_image(self, prompt: str, status_callback):
        """
        Diffusion Agent 1: Gemini/Imagen 4 (Q3).
        """
        status_callback("Generating Image (Q3): Crafting Visuals from Prompt...", state="running")
        try:
            # Gemini/Imagen Generation Call
            # NOTE: We use imagen-4.0-generate-001 as 3.0 is deprecated/not found
            response = self.gemini_client.models.generate_images(
                model='imagen-4.0-generate-001',
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="1:1" # Square aspect ratio
                )
            )
            
            status_callback("Generating Image (Q3): Rendering complete. Processing image data...", state="running")
            
            # Process the returned image bytes
            generated_image = response.generated_images[0]
            image = Image.open(BytesIO(generated_image.image.image_bytes))
            
            status_callback("✅ Step 3/3: Image Generation Complete (Q3)", state="complete")
            return image

        except Exception as e:
            status_callback("🚨 Step 3/3: Image Generation Failed", state="error")
            raise Exception(f"Gemini/Imagen Error: {e}")