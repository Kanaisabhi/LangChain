from typing import TypedDict, Annotated
from collections.abc import Sequence
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage , AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool 
from langchain_groq import ChatGroq
# from dotenv import load_dotenv
# load_dotenv()  # Load environment variables from a .env file if needed according to setup

document_content = "" # Initialize the global variable to store document content
class AgentState(TypedDict):
  messages : Annotated[Sequence[BaseMessage] , "add_messages"]
  document_content: str
  

@tool
def update(content: str , state : AgentState) -> AgentState:
    """Updates the document content with the provided text."""
    # state["document_content"] = content
    # print(f"\n📃 Current document content:\n{state['document_content']}")
    state ["document_content"] = content
    return state

@tool
def save(filename: str , state: AgentState) -> str:
    """Saves the current document content to a file and finish the process."""
    content = state["document_content"]
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"
    try:
        with open(filename, "w") as file:
            file.write(content)
        print(f"📃Document saved to the file: {filename}")
    except Exception as e:
        print(f"Error saving document: {str(e)}")
    return state

# @tool
# def update(content: str) -> str:
#     """Updates the document content with the provided text."""
#     global document_content
#     document_content = content
#     print(f"\n📃 Current document content:\n{document_content}")
#     return f"Document updated with content: {document_content}"


# @tool
# def save(filename: str) -> str:
#     """Saves the current document content to a file and finish the process.

#     Args:
#         filename: name for text file
#     """
#     global document_content
#     if not filename.endswith(".txt"):
#         filename = f"{filename}.txt"

#     try:
#         with open(filename, "w") as file:
#            file.write(document_content)
#         print(f"📃Document saved to the file: {filename}")
#         return f"Document saved successfully to the file: {filename}"
#     except Exception as e:
#       print(f"Error saving document: {str(e)}")
        
      
tools = [update , save]
model = ChatGroq(
    api_key="PUT_YOUR_API_KEY_HERE",
    model_name="llama3-70b-8192"
    
).bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
      document_content = state.get("document_content" , "")  # <-- Use state, not global cause global not working directly
      system_prompt = SystemMessage(
    content = f"""You are drafter, a helpful writing assistant.
- If the user wants to change the document, ALWAYS use the 'update' tool with the full new content as the argument.
- If the user wants to finish, use the 'save' tool.
- Do not just reply; always use a tool.
- When using the 'update' tool, pass the entire new document content as the argument.

Current document content: {document_content}
"""
)
      
      if not document_content.strip():
         print("\n🤖 AI : Your document is empty !!")
         user_input = input("I am ready to help you update your document. What would you like to do? ")
         user_message = HumanMessage(content=user_input)

      else:
          print(f"\n📄 Current document content:\n{document_content}")
          user_input = input("What would you like to do to this document ? ")
          print(f"\n👤 USER: {user_input}")
          user_message = HumanMessage(content = user_input)
      all_messages = [system_prompt] + list(state["messages"]) + [user_message]

      print(f"\n🤖 AI is thinking...")
      response = model.invoke(all_messages)

      if hasattr(response, "tool_calls") and response.tool_calls:
       print(f"\n🛠️ Using Tools: {[tc['name']for tc in response.tool_calls]}")

       #always return the updated messages
      return {
    "messages": list(state["messages"]) + [user_message, response],
    "document_content": state["document_content"]  # Add this
}



def should_continue(state : AgentState) -> AgentState:
   """check if agent has to continue or end"""         

   messages = state["messages"]

   if not messages:
      return "continue"
   
   for message in reversed(messages):
      if(isinstance (messages, ToolMessage) and
         "saved" in message.content.lower() and
         "Document" in message.content.lower()):

         return "end"
          
      return "continue"
   

def print_messages(messages):
    """function i made to print messages in readble form"""
    if not messages:
        return
    for message in messages[-5:]:  # Show last 5 for more context
        if isinstance(message, HumanMessage):
            print(f"\n👤 USER: {message.content}")
        elif isinstance(message, AIMessage):
            print(f"\n🤖 AI: {message.content}")
        elif isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL: {message.content}")


graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools" ,ToolNode(tools))
graph.set_entry_point("agent")
graph.add_edge("agent" , "tools")

graph.add_conditional_edges(
   "tools",
   should_continue,
   {
      "continue" : "agent",
      "end" : END
   }
)

app = graph.compile()

def run_the_program():
    print("\n ===================== DRAfter Agent ====================")

    state = {
    "messages": [],
    "document_content": "Hi"  # Initialize the document content
}


    for step in app.stream(state , stream_mode = "values"):
        if "messages" in step:
            print_messages(step["messages"])  
            if "document_content" in step:
                print(f"\n📃 Current document content:\n{step['document_content']}")
        print("DEBUG STATE:", step)  # Add this to see the full state after each step

    print("\n ===================== DRAfter finished ====================")

if __name__ == "__main__":
    run_the_program()
