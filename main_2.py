from smolagents import CodeAgent, InferenceClientModel, tool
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


def main():
    agent = CodeAgent(tools=[model_download_tool], model=InferenceClientModel())
    agent.run("""
    give me the most downloaded model for text-generation on the Hugging Face Hub.
    """)
    print(agent.get_response())


if __name__ == "__main__":
    main()