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

document_content = ""  # Initialize the global variable to store document content
class AgentState(TypedDict):
  messages : Annotated[Sequence[BaseMessage], "add_messages"]

@tool
def update(content:str) -> str:
    """Updates the document content with the provided text."""
    global document_content
    document_content = content
    return f"Document updated with content: {document_content}"

@tool
def save(filename:str)-> str:
   """Saves the current document content to a file and finish the process.
   
   Args:
   filename:name for text file"""
   global document_content

   if not filename.endswith('.txt'):
      filename = f"{filename}.txt"
   
   try:
      with open(filename, 'w')as file:
         file.write(document_content)
         print(f"📃Document saved to the file: {filename}")
         return f"Document saved successfully to the file: {filename}"
   except Exception as e:
      print(f"Error saving document: {str(e)}")

tools = [update, save]
model = OllamaLLM(model="dolphin3", temperature=0.8)

def our_agent(state:AgentState) -> AgentState:
   system_prompt = SystemMessage(
      content = f"""You are drafter, a helpful writting assistant. You are gonna help the user to update and modify a document.
      - if the user wants to update or modify content, use the 'update' tool with the complete update content.
      - if the user wants to save and finish the document, you need to use the 'save' tool.
      - make sure to always show the currrent document state after modification

      the current document content is: {document_content} 
   """)
   if not document_content.strip():
      print("\n🤖 AI : Your current document is empty")
      user_input = input("I am ready to help you update a document. What would you like to create?\n")
      user_message = HumanMessage(content=user_input)
        # You need to define all_messages and response here as well!
        #all_messages = [system_prompt, user_message]
   else:
        user_input = input("\n what would you like to do with the document?")
        print(f"\n👤 User : {user_input}")
        user_message = HumanMessage(content=user_input)
   all_messages = [system_prompt] + list(state["messages"]) + [user_message]

   #get LLM response as text
   print(f"\n🤖 AI is thinking...")
   response = model.invoke(all_messages)
   #print(f"\n🤖 AI : {response}")

   #these can only be used if the LLM supports tool calling
   #if hasattr(response, "tool_calls") and response.tool_calls:
      #print(f"\n🛠️ Using Tools: {[tc['name']for tc in response.tool_calls]}")


   #simple tool call parsing
   tool_message = None
   if response.lower().startswith("update"):
       content = response[len("update"):].strip()
       tool_result = update(content)
       tool_message = ToolMessage(content = tool_result , tool_call_id = "update")
   elif response.lower().startswith("save"):
       filename = response[len("save"):].strip()
       tool_result = save(filename)
       tool_message = ToolMessage(content= tool_result , tool_call_id="save")

       #build the new message with the tool result
   new_message = state["messages"] + [user_message, AIMessage(content = response)]
   if tool_message:
       new_message.append(tool_message)

   return {"messages": new_message}

def should_continue(state:AgentState) -> AgentState:
      """Check if the agent should continue or end."""

      messages = state["messages"]
      if not messages:
          return "continue"
      
      #this looks for the recent tool message
      for message in reversed(messages):
          #...and this is a ToolMessage resulting from save
          if (isinstance(message, ToolMessage) and
          "saved" in message.content.lower() and
          "document" in message.content.lower()):
              return "end" # goes to the end state which leads to the end point;
      
      return "continue" # If no tool message found, continue the process

def print_messages(messages):
    """Prints all messages in a readable format."""
    for message in messages:
        if isinstance(message, HumanMessage):
            print(f"\n👤 User: {message.content}")
        elif isinstance(message, AIMessage):
            print(f"\n🤖 AI: {message.content}")
        elif isinstance(message, ToolMessage):
            print(f"\n🛠️ Tool: {message.content}")


graph = StateGraph(AgentState)

graph.add_node("agent" , our_agent)
graph.set_entry_point("agent")
graph.add_node("tools" , ToolNode(tools))
graph.add_edge("agent" , "tools")
graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue" : "agent",
        "end" : END
    }
)

graph.set_entry_point("agent")

app = graph.compile()

def run_the_program():
    print("\n ===================== DRAfter Agent ====================")

    state = {"messages" : []} # Initialize the messages in the state
    first = True #program is looping through the messages, so we need to keep track of the first message

    for step in app.stream(state , stream_mode = "values"):
        if "messages" in step:
            if first and not step["messages"]:
                #skip printing the empty initial state
                first = False
                continue
            print_messages(step["messages"])
            # Update state so next step sees the conversation history
            state = {"messages": step["messages"]}

    print("\n ===================== DRAfter finished ====================")

if __name__ == "__main__":
    run_the_program()
    # You can also run the app directly with `app.run()`, but this way allows for more control over the state.