# Import necessary modules and classes
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langchain_ollama import OllamaLLM
import gradio as gr

# Define the state (this is a dictionary storing the conversation)
class AgentState(TypedDict):
    messages: list[HumanMessage]

# Initialize the Dolphin3 model
llm = OllamaLLM(model="dolphin3", temperature=0.8)

# This function handles generating a response using the model
def process(state: AgentState) -> AgentState:
    # Ask the LLM to respond to the user's messages
    response = llm.invoke(state['messages'])
    return {"messages": [HumanMessage(content=response)]}

# Create the LangGraph that defines the flow of conversation
graph = StateGraph(AgentState)
graph.add_node("process", process)   # Node called 'process' which calls your function
graph.add_edge(START, "process")     # Start -> Process
graph.add_edge("process", END)       # Process -> End

# Compile the graph into an 'agent'
agent = graph.compile()

# Gradio chat function: takes the message, sends it to agent, returns reply
def chat_fn(message, history):
    result = agent.invoke({"messages": [HumanMessage(content=message)]})
    reply = result["messages"][0].content
    return reply

# Create Gradio Chat Interface
iface = gr.ChatInterface(
    fn=chat_fn,
    title="🐬 Dolphin3 LangGraph Chatbot",
    description="A simple conversational AI powered by Dolphin3 and LangGraph.\n\n_Developed by Abhishek Sharma_",
    theme="soft"
)

# Launch the Gradio app
iface.launch()
