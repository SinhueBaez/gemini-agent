import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

# hello world example
""" llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")  # use a current model from AI Studio  | gemini-3.8-flash
print(llm.invoke("Explain what an AI agent is in two sentences.").content)
"""

chat_client = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

system_prompt = (
    "Tú enseñas ingeniería de software."
    "Explica los conceptos claramente, asume que el lector"
    "sabe escribir código y manten las respuestas breves"
)

messages = [
    SystemMessage(content = system_prompt),
    HumanMessage(content = "Explica la inyección de dependencias"),
]

response = chat_client.invoke(messages)

print (response.text)

# continue the conversation
messages.append(response)
messages.append(HumanMessage(content="Muestrame un pequeño ejemplo en .NET"))

response = chat_client.invoke(messages)
print(response.text)