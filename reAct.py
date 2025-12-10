from typing import Annotated, TypedDict 
from collections.abc import Sequence
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages #reducer function : 
#i) tells us how to merge new data into current state 
#ii) without a reducer updates would have replaced the existing value entirely 
#iii)rules that control how updates from nodes are combined with the existing state 
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage , SystemMessage , ToolMessage , AIMessage , HumanMessage
from langchain_core.tools import tool
from langchain_ollama import OllamaLLM
#from dotenv import load_dotenv
# load_dotenv()  # Load environment variables from a .env file if needed according to setup 
# basemessage is the foundational class for every type of message in langgraph
# SystemMessage is message for providing instructions to the LLM
#toolMessage is message passes data back to the LLM after it calls a toolsuch as the content and tool_call_id
# annotated : providing external context without affecting the type itself
# sequence : to automatically handles the state update for seuence such as by adding new messages to the chat history

class AgentState(TypedDict):
  messages : Annotated[Sequence[BaseMessage], "add_messages"]

@tool
def add(a : int , b : int):
    """Adds two numbers together."""  #docstring's are actually used to generate the tool's description to llm 
    return a + b

@tool
def subtract(a : int , b : int):
    """Subtraction function."""
    return a - b

@tool
def multiply(a : int , b : int):
    """Multiplication function."""
    return a * b

tools = [add , subtract , multiply]
llm = OllamaLLM(model="dolphin3", temperature=0.8)#{.bind_tools(tools)} for -> Bind the tools to the LLM so it can call them when needed



def model_call(state:AgentState) -> AgentState:
   system_prompt = SystemMessage(content = "You are a my helpful assistant , please answer my query to the best of your ability.You can use the tools provieded as per your need.")
   response = llm.invoke([system_prompt] + state["messages"]) #passing the system prompt and the current messages to the LLM
   return {"messages": state["messages"] + [AIMessage(content = response)]} #returning the updated state with the new AI message

def should_continue(state:AgentState):
   messages = state["messages"]
   last_message = messages[-1] 
   if not last_message.tool_calls:
      return "end"
   else:
      return "continue"
   

graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)

tool_node = ToolNode(tools = tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
   "our_agent",
   should_continue,{
      "continue" : "tools",
      "end" : END
   },
)

graph.add_edge("tools" , "our_agent")

app = graph.compile()


def print_stream(stream):
   for i in stream:
      message = i["messages"][-1]
      if isinstance(message, tuple):          
         print(message)
      else:
         message.pretty_print()

inputs = {"messages":[HumanMessage(content = "Add 50 + 12 + 10 and then multiply the result by -2. Also tell me a joke")]}
print_stream(app.stream(inputs , stream_mode="values"))  # Using stream_mode="values" to get the raw values from the stream