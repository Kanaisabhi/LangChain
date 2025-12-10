import os
from typing import TypedDict 
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage , AIMessage
from langchain_ollama import OllamaLLM
#from dotenv import load_dotenv 
# load_dotenv()  # Load environment variables from a .env file

class AgentState(TypedDict):
  messages : list[HumanMessage | AIMessage]

llm = OllamaLLM(model="dolphin3", temperature=0.8)

def process(state : AgentState) -> AgentState:
  """this node will solve the problem you input"""
  response = llm.invoke(state['messages'])

  state['messages'].append(AIMessage(content=response))
  print(f"\n AI Response : {response}")
  return state

graph = StateGraph(AgentState)

graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile() 

conversation_history = [] #this is going to be our brain for recent chats 
user_input = input("Insert your message: ")

max_conversation_length = 10  # Limit the conversation history to the last 10 messages
while user_input.lower() != "exit":
  conversation_history.append(HumanMessage(content=user_input))

  if len(conversation_history) > max_conversation_length:
    conversation_history.pop(0)  # Remove the oldest message if we exceed the limit


  response = agent.invoke({"messages": conversation_history})
  conversation_history = response["messages"]

  if len(conversation_history) > max_conversation_length:
    conversation_history.pop(0)  # Remove the oldest message if we exceed the limit
  user_input = input("\nInsert your message: ")


#now for major problem is that if i exit the program and run it again, it will not remember the previous chats, so we need to save the conversation history to a file and load it when the program starts again.so to do that
with open("logging.txt","w") as file:
  file.write("Your conversation history:\n")
  for messages in conversation_history:
    if isinstance(messages, HumanMessage):
      file.write(f"User: {messages.content}\n")
    elif isinstance(messages, AIMessage):
      file.write(f"AI: {messages.content}\n")
  file.write("\nEnd of conversation.\n")
print("Conversation history saved to logging.txt")