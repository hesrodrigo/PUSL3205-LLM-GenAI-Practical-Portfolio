
# ============================================================
# 1. IMPORTING REQUIRED LIBRARIES
# ============================================================

import subprocess
import datetime
import os
import platform
import ast
import operator
from pathlib import Path

import pyautogui
import pygetwindow as gw
import psutil

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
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


# Folder used for file search and file creation
BASE_DIR = Path(__file__).resolve().parent / "agent_files"
BASE_DIR.mkdir(exist_ok=True)


# ============================================================
# 3. CREATING THE CALCULATOR TOOL
# ============================================================

@tool
def calculator(expression: str) -> str:
    """Performs mathematical calculations and opens Windows Calculator."""

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv
    }

    def calculate(node):
        if isinstance(node, ast.Expression):
            return calculate(node.body)

        elif isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float)
        ):
            return node.value

        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                calculate(node.left),
                calculate(node.right)
            )

        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            value = calculate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        else:
            raise ValueError("Invalid mathematical expression")

    result = calculate(ast.parse(expression, mode="eval"))

    subprocess.Popen("calc.exe")
    pyautogui.sleep(2)

    windows = gw.getWindowsWithTitle("Calculator")

    if windows:
        windows[0].activate()
        pyautogui.sleep(1)
        pyautogui.write(expression)
        pyautogui.press("enter")

    return f"The answer is {result}"


# ============================================================
# 4. CREATING THE DATE AND TIME TOOL
# ============================================================

@tool
def get_current_datetime() -> str:
    """Retrieves the current date and time."""

    current_datetime = datetime.datetime.now()

    return current_datetime.strftime("%Y-%m-%d %H:%M:%S")


# ============================================================
# 5. CREATING THE NOTEPAD TOOL
# ============================================================

@tool
def open_notepad(text: str) -> str:
    """Opens Windows Notepad and writes the provided text."""

    subprocess.Popen("notepad.exe")

    pyautogui.sleep(2)

    windows = gw.getWindowsWithTitle("Notepad")

    if windows:
        windows[0].activate()
        pyautogui.sleep(1)

    pyautogui.write(text, interval=0.05)

    return f"Successfully wrote the text in Notepad: {text}"


# ============================================================
# 6. CREATING THE FILE SEARCH TOOL
# ============================================================

@tool
def search_files(extension: str) -> str:
    """Searches for files by extension in the agent_files directory."""

    extension = extension.strip()

    if not extension.startswith("."):
        extension = "." + extension

    matching_files = []

    for root, directories, files in os.walk(BASE_DIR):
        for filename in files:
            if filename.lower().endswith(extension.lower()):
                matching_files.append(
                    os.path.join(root, filename)
                )

    if matching_files:
        return "Found files:\n" + "\n".join(matching_files)

    return f"No {extension} files were found in {BASE_DIR}."


# ============================================================
# 7. CREATING THE FILE CREATION TOOL
# ============================================================

@tool
def create_file(filename: str, content: str) -> str:
    """Creates a text file with the specified filename and content."""

    if Path(filename).name != filename or filename in (".", ".."):
        return "Please provide a filename only, without a folder path."

    file_path = BASE_DIR / filename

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
    """Retrieves operating system, processor and memory information."""

    operating_system = platform.system()
    os_version = platform.version()
    processor = platform.processor()

    memory = psutil.virtual_memory()

    total_ram = round(memory.total / (1024 ** 3), 2)
    available_ram = round(memory.available / (1024 ** 3), 2)

    return (
        f"Operating System: {operating_system}\n"
        f"OS Version: {os_version}\n"
        f"Processor: {processor}\n"
        f"Total RAM: {total_ram} GB\n"
        f"Available RAM: {available_ram} GB"
    )


# ============================================================
# 9. REGISTERING ALL SIX TOOLS WITH THE LLM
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


available_tools = {
    tool.name: tool for tool in tools
}


# ============================================================
# 10. IMPLEMENTING THE AGENT EXECUTION LOOP
# ============================================================

def run_agent(user_input):

    messages = [
        SystemMessage(
            content="""
            You are a helpful desktop AI assistant.

            Use the calculator tool for mathematical questions.
            Use the get_current_datetime tool for date and time questions.
            Use the open_notepad tool when asked to write text in Notepad.
            Use the search_files tool to search for files by extension.
            Use the create_file tool to create files with given content.
            Use the get_system_info tool for computer specifications.

            Always use the appropriate tool when required.
            Never guess the current date or time.
            """
        ),

        HumanMessage(content=user_input)
    ]

    response = llm_with_tools.invoke(messages)
    messages.append(response)

    while response.tool_calls:

        for tool_call in response.tool_calls:

            print("\n[TOOL SELECTED]", tool_call["name"])
            print("[TOOL ARGUMENTS]", tool_call["args"])

            selected_tool = available_tools.get(tool_call["name"])

            if selected_tool is None:
                raise ValueError("Unknown tool selected.")

            result = selected_tool.invoke(tool_call["args"])

            print("[TOOL RESULT]", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

        response = llm_with_tools.invoke(messages)
        messages.append(response)

    return response.content


# ============================================================
# 11. INTERACTIVE AI AGENT
# ============================================================

print("\n===================================")
print("       MULTI-TOOL AI AGENT")
print("===================================")

print("\nAvailable tools:")
print("1. Calculator")
print("2. Date and Time")
print("3. Notepad")
print("4. File Search")
print("5. File Creation")
print("6. System Information")

print("\nAsk me anything!")
print("Type 'exit' to stop.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Agent: Goodbye!")
        break

    try:
        answer = run_agent(user_input)
        print("\nAgent:", answer)

    except Exception as e:
        print("\nError:", e)
