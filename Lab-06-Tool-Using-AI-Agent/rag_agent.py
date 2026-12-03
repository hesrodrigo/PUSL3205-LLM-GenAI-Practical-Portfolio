
import os
import sys
import sqlite3
import ast
import operator

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

# ==========================================
# 1. CONNECT TO LAB 05 RAG PIPELINE
# ==========================================

LAB05_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Lab-05-RAG-Pipeline"
)

sys.path.insert(0, LAB05_PATH)

from rag_pipeline import ask_university


# ==========================================
# 2. SQLITE MEMORY DATABASE
# ==========================================

DB_NAME = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "student_memory.db"
)


def initialise_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            information TEXT UNIQUE
        )
    """)

    conn.commit()
    conn.close()


def save_memory(information):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "INSERT OR IGNORE INTO memories (information) VALUES (?)",
        (information,)
    )

    conn.commit()
    conn.close()


# ==========================================
# 3. CALCULATOR TOOL
# ==========================================

operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod
}


def calculate_expression(node):

    if isinstance(node, ast.Expression):
        return calculate_expression(node.body)

    if isinstance(node, ast.Constant) and isinstance(
        node.value, (int, float)
    ):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in operators:
        left = calculate_expression(node.left)
        right = calculate_expression(node.right)
        return operators[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        value = calculate_expression(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value

    raise ValueError("Unsupported mathematical expression")


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression such as 25 * 4."""

    try:
        tree = ast.parse(expression, mode="eval")
        result = calculate_expression(tree)
        return str(result)

    except Exception as e:
        return f"Calculation error: {e}"


# ==========================================
# 4. MEMORY SEARCH TOOL
# ==========================================

@tool
def search_student_memory(query: str) -> str:
    """Search previously saved information about the user."""

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT information FROM memories WHERE information LIKE ?",
        (f"%{query}%",)
    )

    results = cursor.fetchall()
    conn.close()

    if results:
        return "\n".join([item[0] for item in results])

    return "No matching memories found."


# ==========================================
# 5. RAG SEARCH TOOL
# ==========================================

@tool
def search_university_knowledge(query: str) -> str:
    """Search university documents for information about courses,
    modules, programmes, policies and university-related questions."""

    try:
        result = ask_university(query, mode="baseline")

        answer = result.get("answer", "No answer found.")
        sources = result.get("sources", [])

        source_text = "\n".join(
            [
                f"- Document: {source.get('document')}, "
                f"Page: {source.get('page')}"
                for source in sources
            ]
        )

        return f"Answer:\n{answer}\n\nSources:\n{source_text}"

    except Exception as e:
        return f"RAG search error: {e}"


# ==========================================
# 6. INITIALISE THE AI MODEL
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    calculator,
    search_student_memory,
    search_university_knowledge
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {t.name: t for t in tools}


# ==========================================
# 7. INITIALISE DATABASE AND AGENT
# ==========================================

initialise_database()

messages = [
    SystemMessage(content="""
    You are an intelligent University AI Assistant.

    You have access to three tools:

    1. Calculator:
       Use it for mathematical calculations.

    2. Memory Search:
       Use it to retrieve previously stored personal
       information about the user.

    3. University RAG Search:
       Use it to answer questions about university
       courses, programmes, modules and documents.

    Choose the appropriate tool based on the user's question.

    Do not invent university information.
    Use retrieved document evidence when answering
    university-related questions.

    Be friendly, accurate and clear.
    """)
]


# ==========================================
# 8. AGENT EXECUTION LOOP
# ==========================================

print("=" * 50)
print("       RAG-POWERED UNIVERSITY AI AGENT")
print("=" * 50)
print("Available tools:")
print("1. Calculator")
print("2. Memory Search")
print("3. University RAG Search")
print("\nType 'exit' to stop.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Agent: Goodbye!")
        break

    # Extract personal facts and save them to memory
    memory_instruction = [
        SystemMessage(content="""
        Extract personal facts explicitly stated by the user.

        Examples:
        My name is Alex. -> The user's name is Alex.
        I study Data Science. -> The user studies Data Science.

        Return only the extracted fact.
        If there is no personal fact, return exactly NONE.
        Do not invent information.
        """),
        HumanMessage(content=user_input)
    ]

    extracted_memory = llm.invoke(
        memory_instruction
    ).content.strip()

    if extracted_memory and extracted_memory.upper() != "NONE":
        save_memory(extracted_memory)
        print("[MEMORY] Saved:", extracted_memory)

    messages.append(HumanMessage(content=user_input))

    response = llm_with_tools.invoke(messages)

    # Execute tools selected by the model
    while response.tool_calls:

        messages.append(response)

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"\n[TOOL SELECTED] {tool_name}")
            print("[TOOL ARGUMENTS]", tool_args)

            result = tool_map[tool_name].invoke(tool_args)

            print("[TOOL RESULT]", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

        response = llm_with_tools.invoke(messages)

    messages.append(response)

    print("\nAgent:", response.content)
    print()
