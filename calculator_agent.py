
# ============================================================
# 1. IMPORTING THE REQUIRED LIBRARIES
# ============================================================

import pyautogui
import pygetwindow as gw

import ast
import operator
import subprocess
import datetime
import os
import platform
import psutil

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    SystemMessage
)

print("All libraries imported successfully!")


# ============================================================
# 2. INITIALIZING THE LLM
# ============================================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

print("LLM initialized successfully!")


# ============================================================
# 3. CREATING THE CALCULATOR TOOL
# ============================================================

@tool
def calculator(expression: str) -> str:
    """
    Performs mathematical calculations.
    Accepts expressions such as 25 * 4 or 100 / 5.
    Opens Windows Calculator and performs the calculation.
    """

    # Define allowed mathematical operations
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv
    }

    # Evaluate the mathematical expression
    def calculate(node):

        if isinstance(node, ast.Expression):
            return calculate(node.body)

        elif isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float)
        ):
            return node.value

        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            left = calculate(node.left)
            right = calculate(node.right)

            return operations[type(node.op)](left, right)

        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            value = calculate(node.operand)

            return value if isinstance(node.op, ast.UAdd) else -value

        else:
            raise ValueError("Invalid mathematical expression")

    # Calculate the result
    result = calculate(ast.parse(expression, mode="eval"))

    # Open Windows Calculator
    subprocess.Popen("calc.exe")

    pyautogui.sleep(2)

    # Find and activate Calculator window
    windows = gw.getWindowsWithTitle("Calculator")

    if windows:
        windows[0].activate()
        pyautogui.sleep(1)

    # Enter the expression
    pyautogui.write(expression)
    pyautogui.press("enter")

    # Return the answer
    return f"The answer is {result}"


# ============================================================
# 4. CREATING THE DATE AND TIME TOOL
# ============================================================

@tool
def get_current_datetime() -> str:
    """
    Retrieves the current date and time from the computer.
    """

    # Get current date and time
    current_datetime = datetime.datetime.now()

    # Format the date and time
    formatted_datetime = current_datetime.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    return f"The current date and time is {formatted_datetime}"


# ============================================================
# 5. CREATING THE NOTEPAD TOOL
# ============================================================

@tool
def open_notepad(text: str) -> str:
    """
    Opens Windows Notepad and writes the user-provided text.
    """

    # Open Windows Notepad
    subprocess.Popen("notepad.exe")

    # Wait for Notepad to open
    pyautogui.sleep(2)

    # Find the Notepad window
    windows = gw.getWindowsWithTitle("Notepad")

    # Activate the Notepad window
    if windows:
        windows[0].activate()
        pyautogui.sleep(1)

    # Type the user-provided text
    pyautogui.write(text, interval=0.05)

    return f"Successfully wrote the following text in Notepad: {text}"


# ============================================================
# 6. CREATING THE FILE SEARCH TOOL
# ============================================================

@tool
def search_files(extension: str) -> str:
    """
    Searches for files with a specified extension
    in the lecture slides directory and its subfolders.
    """

    # Specify the actual directory to search
    folder_path = r"C:\Users\hesar\OneDrive - NSBM\AI Machine_learning\lec_slides"

    # Check whether the folder exists
    if not os.path.exists(folder_path):
        return f"The folder {folder_path} does not exist."

    # Store matching files
    matching_files = []

    # Search through the folder and its subfolders
    for root, directories, files in os.walk(folder_path):

        for file in files:

            if file.lower().endswith(extension.lower()):

                matching_files.append(
                    os.path.join(root, file)
                )

    # Return the search results
    if matching_files:

        return "Found files:\n" + "\n".join(matching_files)

    else:

        return f"No {extension} files were found in {folder_path}."


# ============================================================
# 7. CREATING THE FILE CREATION TOOL
# ============================================================

@tool
def create_file(filename: str, content: str) -> str:
    """
    Creates a text file with the specified filename
    and user-provided content in the lecture slides directory.
    """

    # Specify the directory
    folder_path = r"C:\Users\hesar\OneDrive - NSBM\AI Machine_learning\lec_slides"

    # Ensure only a filename is provided
    if os.path.basename(filename) != filename:
        return "Please provide a filename only, without a folder path."

    # Create the complete file path
    file_path = os.path.join(folder_path, filename)

    # Create the file and write the content
    try:

        with open(file_path, "w", encoding="utf-8") as file:
            file.write(content)

        return f"File created successfully: {file_path}"

    except Exception as e:

        return f"Could not create the file: {e}"


# ============================================================
# 8. CREATING THE SYSTEM INFORMATION TOOL
# ============================================================

@tool
def get_system_info() -> str:
    """
    Retrieves the computer's operating system,
    processor and memory information.
    """

    # Get operating system information
    operating_system = platform.system()
    os_version = platform.version()

    # Get processor information
    processor = platform.processor()

    # Get RAM information
    memory = psutil.virtual_memory()

    total_ram = round(memory.total / (1024 ** 3), 2)
    available_ram = round(memory.available / (1024 ** 3), 2)

    # Prepare the system information
    system_information = (
        f"Operating System: {operating_system}\n"
        f"OS Version: {os_version}\n"
        f"Processor: {processor}\n"
        f"Total RAM: {total_ram} GB\n"
        f"Available RAM: {available_ram} GB"
    )

    return system_information


# ============================================================
# 9. REGISTERING ALL AVAILABLE TOOLS WITH THE LLM
# ============================================================

tools = [
    calculator,
    get_current_datetime,
    open_notepad,
    search_files,
    create_file,
    get_system_info
]

llm_with_tools = llm.bind_tools(tools)

print("All six tools registered successfully!")


# Create a dictionary to identify available tools

available_tools = {
    "calculator": calculator,
    "get_current_datetime": get_current_datetime,
    "open_notepad": open_notepad,
    "search_files": search_files,
    "create_file": create_file,
    "get_system_info": get_system_info
}


# ============================================================
# 10. IMPLEMENTING THE AGENT EXECUTION LOOP
# ============================================================

def run_agent(user_input):

    # Store conversation messages
    messages = [
        SystemMessage(
            content="You are a helpful AI assistant. "

                    "Use the calculator tool for mathematical questions. "

                    "Use the get_current_datetime tool when asked about "
                    "the current date or time. "

                    "Use the open_notepad tool when the user asks you "
                    "to open Notepad and write text. "

                    "Use the search_files tool when the user asks to "
                    "find files by name or extension in the lecture "
                    "slides directory. "
                    "For PDF files, use the extension .pdf. "

                    "Use the create_file tool when the user asks to "
                    "create a text file with a specific filename "
                    "and content. "

                    "Use the get_system_info tool when the user asks "
                    "about computer specifications, operating system, "
                    "processor or RAM. "

                    "Always use the appropriate tool when required. "

                    "Never guess the current date or time."
        ),

        HumanMessage(content=user_input)
    ]

    # Ask the LLM to process the question
    response = llm_with_tools.invoke(messages)

    # Store the LLM response
    messages.append(response)

    # Check whether the LLM requested any tools
    while response.tool_calls:

        for tool_call in response.tool_calls:

            print("\n[TOOL SELECTED]", tool_call["name"])

            print("[TOOL ARGUMENTS]", tool_call["args"])

            # Identify the selected tool
            tool_name = tool_call["name"]

            # Retrieve the corresponding tool
            selected_tool = available_tools.get(tool_name)

            if selected_tool is None:
                raise ValueError(f"Unknown tool: {tool_name}")

            # Execute the selected tool
            result = selected_tool.invoke(tool_call["args"])

            print("[TOOL RESULT]", result)

            # Send the tool result back to the LLM
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

        # Ask the LLM to generate its final response
        response = llm_with_tools.invoke(messages)

        messages.append(response)

    return response.content


# ============================================================
# 11. INTERACTIVE AI AGENT
# ============================================================

print("\n===================================")
print("       AI ASSISTANT AGENT")
print("===================================")

print("Available tools:")
print("1. Calculator")
print("2. Date and Time")
print("3. Notepad")
print("4. File Search")
print("5. File Creation")
print("6. System Information")

print("\nAsk me anything!")
print("Type 'exit' to stop.\n")


while True:

    # Get user input
    user_input = input("You: ")

    # Exit the program
    if user_input.lower() == "exit":
        print("Agent: Goodbye!")
        break

    try:

        # Run the AI agent
        answer = run_agent(user_input)

        # Display the final answer
        print("\nAgent:", answer)

    except Exception as e:

        print("\nError:", e)
