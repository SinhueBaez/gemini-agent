import os
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage


chat_client = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

system_prompt = (
    "Tú enseñas ingeniería de software."
    "Explica los conceptos claramente, asume que el lector"
    "sabe escribir código y manten las respuestas breves"
)

agent = create_agent(
    name = "EngineeringTutor",
    model = chat_client,
    system_prompt = system_prompt,
    checkpointer = InMemorySaver(),
)

conversation_config = {
    "configurable": {
        "thread_id": "demo-tutor-ingeniería-software"
    }
}

result = agent.invoke(
    {
        "messages": [
            HumanMessage(content="Explica que es una API")
        ]
    },
    config = conversation_config,
)

print(result["messages"][-1].text)

result = agent.invoke(
    {
        "messages": [
            HumanMessage(content = "Dame un ejemplo breve en Python")
        ]
    },
    config = conversation_config,
)

print(result["messages"][-1].text)