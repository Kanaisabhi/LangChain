from typing import TypedDict
from langgraph.graph import StateGraph, START , END
from langchain_core.messages import HumanMessage
from langchain_ollama import OllamaLLM


#from dotenv import load_dotenv (i dont have my own API key, so I will not use this so i am gonna use the opensource LLM Dolphin3);
#load_dotenv()

class AgentState(TypedDict):
    """State of the agent."""
    messages: list[HumanMessage]
    """Messages exchanged with the LLM."""

llm = OllamaLLM(model="dolphin3", temperature=0.8)

def process(state: AgentState) -> AgentState:
    """Process the state and return a response."""
    response = llm.invoke(state['messages'])
    print(f"\nAI Response: {response}")
    
    return state


graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()

user_input = input("Insert your message: ")
while user_input != "exit":
  agent.invoke({"messages": [HumanMessage(content=user_input)]})
  user_input = input("\n Insert your message: ")