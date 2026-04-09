from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool
from dotenv import load_dotenv

load_dotenv()

def main():
    agent = CodeAgent(
        tools=[DuckDuckGoSearchTool()],
        model=InferenceClientModel(),
        additional_authorized_imports=["requests", "markdownify"],
        executor_type="e2b",
    )
    agent.run("""
   What is Ab Lincoln's preferred pet?
    """)
    print(agent.get_response())


if __name__ == "__main__":
    main()
