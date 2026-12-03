
import sqlite3
import ast
import operator
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# ==========================================
# 1. SQLITE MEMORY DATABASE
# ==========================================

DB_NAME = "student_memory.db"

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
# 2. CALCULATOR TOOL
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

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in operators:
        left = calculate_expression(node.left)
        right = calculate_expression(node.right)
        return operators[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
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
# 3. MEMORY SEARCH TOOL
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
# 4. INITIALISE THE AI MODEL
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [calculator, search_student_memory]
llm_with_tools = llm.bind_tools(tools)

tool_map = {tool.name: tool for tool in tools}


# ==========================================
# 5. AGENT EXECUTION
# ==========================================

initialise_database()

messages = [
    SystemMessage(content="""
    You are an intelligent student assistant.

    You can use a calculator and search the user's stored memories.

    Remember useful personal information the user shares, such as their
    name, course, university and preferences.

    When answering questions about previously shared information,
    use the search_student_memory tool.

    Use the calculator tool for mathematical calculations.

    Be friendly and provide clear answers.
    """)
]

print("=" * 45)
print("       INTELLIGENT STUDENT AI AGENT")
print("       SQLITE LONG-TERM MEMORY")
print("=" * 45)
print("Type 'exit' to stop.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Agent: Goodbye!")
        break

    # Save useful user information in SQLite.
    # The LLM can identify information worth remembering.
  
    # Save useful user information in SQLite
    memory_instruction = [
        SystemMessage(content="""
        Extract personal facts explicitly stated by the user.

        Examples:
        - My name is Alex. -> The user's name is Alex.
        - I am studying Data Science. -> The user is studying Data Science.
        - I study at NSBM. -> The user studies at NSBM.

        Return only the extracted fact.
        If there is no personal fact, return exactly NONE.
        Do not invent information.
        """),
        HumanMessage(content=user_input)
    ]

    extracted_memory = llm.invoke(memory_instruction).content.strip()

    if extracted_memory and extracted_memory.upper() != "NONE":
        save_memory(extracted_memory)
        print("[MEMORY] Saved:", extracted_memory)


    messages.append(HumanMessage(content=user_input))

    response = llm_with_tools.invoke(messages)

    # Execute any tools selected by the model.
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
