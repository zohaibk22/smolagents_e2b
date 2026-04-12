from PIL import Image

from smolagents import AgentImage, CodeAgent, InferenceClientModel, Tool, tool
from dotenv import load_dotenv
from huggingface_hub import list_models

load_dotenv()

@tool
def model_download_tool(task: str) -> str:
    """
    This is a tool that returns the most downloaded model of a given task on the Hugging Face Hub. it returns the name of the checkpoint.

    Args:
        task: The task for which to get the download count
    """ 
    most_downloaded_model = next(iter(list_models(filter=task, sort="downloads", direction=-1, limit=1)))
    return most_downloaded_model.id



class TextToImageTool(Tool):
    descripiton = "This tool creates an image according to the text prompt, which is the text description of the image."
    name = "image_generator"
    inputs = {
        "prompt": {
            "type":"string",
            "description": "The image generator prompt. Dont hesistate to add details in the prompt to make the image look better. Use a natural language prompt."
        },
        "model": {
            "type":"string",
            "description": "The Hugging face model ID to use for image generation. if not provided, will use the default model."
        }
    }

    outputs = "image"
    current_model ="black-forest-labs/FLUX.1-schnell"

    def forward(self, prompt: str, model: str = None) -> Image.Image:
        if model:
            if model != self.current_model:
                self.current_model = model
                self.model = InferenceClientModel(model=model)
        if not self.client:
            self.client = InferenceClientModel(self.current_model)

        image= self.client.text_to_image(prompt=prompt)
        image.save("image.png")

        return f"Successfully generated image for prompt: {prompt}"

def main():
    

    image_generator = TextToImageTool()
    agent = CodeAgent(tools=[model_download_tool, image_generator], model=InferenceClientModel())
    agent.run("""
    Improve this prompt, then generate an image of it. Prompt: A cat wearing a hazmat suit in a contaminated environment. get the latest model foe text to image the hugging face hub. 
    """)
    print(agent.get_response())
    


if __name__ == "__main__":
    main()