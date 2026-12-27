import os
from tool import get_current_utc_time, multiply
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

chat_client = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

system_prompt = (
    "Tú enseñas ingeniería de software."
    "Explica los conceptos claramente, asume que el lector "
    "sabe escribir código y manten las respuestas breves"
)

messages = [
    SystemMessage(content = system_prompt),
    HumanMessage(content = "Explica la inyección de dependencias"),
]


tool_instructions = system_prompt + (
    " Usa las herramientas disponibles para multiplicación"
    "y para la hora actual UTC."
    " Basa tus respuestas en los resultados que estas retornan."
)

agent = create_agent(
    name = "EngineeringTutor",
    model = chat_client,
    system_prompt = tool_instructions,
    tools = [multiply, get_current_utc_time],
    checkpointer = InMemorySaver(),
)

conversation_config = {
    "configurable": {
        "thread_id": "enginering-tutor-tools-demo"
    }
}

result = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content = (
                    "¿cuál es la hora UTC actual y cuantos documentos "
                    " hay en 37 lotes de 128 documentos cada uno?"                    
                )
            )
        ]
    },
    config = conversation_config,    
)

print(f"\n")
print(result["messages"][-1].text)
 