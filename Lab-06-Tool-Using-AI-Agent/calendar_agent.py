import os
import time
import pyautogui
import pyperclip
import subprocess
import pygetwindow as gw
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import re

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from google.auth.exceptions import RefreshError


cred_file = "credentials.json"
token_file= "token.json"
scopes=["https://www.googleapis.com/auth/calendar"]
tz= ZoneInfo("Asia/Colombo")


def get_calendar():
    cred=None
    if os.path.exists(token_file):
        cred= Credentials.from_authorized_user_file(token_file, scopes)

        if  not cred.has_scopes(scopes):
            cred= None
    if cred and cred.expired and cred.refresh_token:
        try:
            cred.refresh(Request())
        except ReferenceError as e:
            if "invalid_grant" in str(e):
                print("Old refrsh token invalid.Reauthenticate")
                cred=None
            else:
                raise

    if not cred or not cred.valid:
        if not os.path.exists(cred_file):
            raise FileNotFoundError(
                    "credentials.json was not found. try downloading OAuth credentials"
                )
        flow=InstalledAppFlow.from_client_secrets_file(
                cred_file, scopes
            )

        cred= flow.run_local_server(port=0)

    with open(token_file, "w") as token:
            token.write(cred.to_json())

    service=build("calendar", "v3", credentials=cred)

    return service



@tool
def calculator(expression: str) -> str:
    "Calculator operating.."

    # Validate expression
    if not re.fullmatch(r"[0-9+\-*/().% ]+", expression):
        return "Invalid mathematical expression"

    try:
        print("Opening Calculator...")
        subprocess.Popen("calc.exe")
        time.sleep(3)

        print("Finding Calculator window...")
        windows = gw.getWindowsWithTitle("Calculator")

        if not windows:
            return "Calculator window not found"

        print("Activating Calculator...")
        windows[0].restore()
        windows[0].activate()
        time.sleep(1)

        print("Entering expression:", expression)

        pyautogui.press("esc")
        pyautogui.write(expression, interval=0.05)

        print("Calculating...")
        pyautogui.press("enter")
        time.sleep(1)

        print("Reading result...")
        pyautogui.hotkey("ctrl", "c")
        time.sleep(1)

        result = pyperclip.paste().strip()

        print("Retrieved result:", result)

        if not result:
            return "Could not retrieve result"

        return f"{expression} = {result}"
        

    except Exception as e:
        return str(e)



@tool
def current_dt() -> str:
    "Retriving current date and time"

    now=datetime.now(tz)
    return now.strftime("Today is %A, %d %B %Y. Cureent time: %I:%M %p")



@tool
def creat_event(title: str, start_t: str, duration_min: int) -> str:
    "Creating event in google calendar"

    try:
        if duration_min <=0:
            return "Must be more than 0 mins"

        if duration_min > 1440:
            return "Duration can not exceed 24hrs"

        service= get_calendar()
        start=datetime.fromisoformat(start_t)
        if start.tzinfo is None:
            start=start.replace(tzinfo=tz)

        else:
            start= start.astimezone(tz)

        end= start + timedelta(minutes=duration_min)
        event={"summary": title, "start":{"dateTime": start.isoformat(), "timezone": "Asia/Colombo"},
               "end":{"dateTime": end.isoformat(), "timezone": "Asia/Colombo"} }

        created_event=service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return(
            "Calendar event created successfully\n"
            f"Title: {title}\n"
            f"Date: {start.strftime('%d %B %Y')}\n"
            f"Start time: {start.strftime('%I:%M %p')}\n"
            f"End time: {end.strftime('%I:%M %p')}\n"
            f"Event link: {created_event.get('htmlLink')}"
        )

    except Exception as e:
        return str(e)


    
@tool
def check_tdy()-> str:
    "Fetching all events scheduled for today"

    try:
        service=get_calendar()
        now=datetime.now(tz)
        day_start=now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start+timedelta(days=1)

        event_result= service.events().list(
            calendarId="primary",
            timeMin=day_start.isoformat(),
            timeMax=day_end.isoformat(),
            maxResults=100,
            singleEvents=True,
            orderBy="startTime"
        ).execute()


        events=event_result.get("items",[])
        if not events:
            return "No events scheduled"

        schedule=[]
        for event in events:
            title=event.get("summary", "Untitled event")
            start=event.get("start",{})
            if "dateTime" in start:
                event_start=datetime.fromisoformat(
                    start["dateTime"].replace("z", "+00:00")
                )

                event_start=event_start.astimezone(tz)
                event_time=event_start.strftime("%I:%M %p")

            else:
                event_time= "All day"

            schedule.append(f"{event_time} - {title}")

        return f"Your schedule for {now.strftime('%d %B %Y')}:\n" + "\n".join(schedule)

    except Exception as e:
        return str(e)
    




llm=ChatOllama(model="llama3.2:3b", temperature=0)
print("Llama 3.2 initialized")

tools=[
    calculator, current_dt, creat_event, check_tdy
]
tool_map={
    item.name: item for item in tools
}
llm_tools= llm.bind_tools(tools)


def run_agent(inp):

    tdy=datetime.now(tz).strftime("%A, %d %B %Y")

    msg=[SystemMessage(content=f"""
You are a helpful AI assistant with access to multiple tools.

Today's date is {tdy}.
The current timezone is Asia/Colombo.

You have following tools:
1. calculator:
    use for all mathematical calculations.
    Always use actual tool results.

2. current_dt:
    use whenver the user ask for current date and time.

3. creat_event:
    use when user wants to add a event to Google Calendar.
    extract event title, date, time and durations.
    convert relative dates such as tomorrow into the correct date.
    use ISO date/time format: YYYY-MM-DDTHH:MM:SS.
    assume Asia/COlombo timezone.
    if important event details are missing, ask the user
    never claim an event was created unless the tool confirms it.

4. check_tdy
    use when user asks about today's calendar or schedule.


IMPORTANT:
- Select appropraite tool based on user's request
- Never invent tool results
- If tool is required, call it before answering
- Do not create calendar events without sufficient information
- Clearly report tool failure
- If a tool returns an error, report the error exactly.
- Never generate or assume calendar events when the tool fails.
- Only answer using the tool output.
- If tool output contains an exception or error message, tell the user the tool failed.
"""), HumanMessage(content=inp)]

    for s in range(5):
        response = llm_tools.invoke(msg)

        msg.append(response)
        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            tool= call["name"]
            if tool not in tool_map:
                result="Unknown tool" + tool
            else:
                args= call["args"]
                if tool == "calculator":
                    if "calculation" in args and "expression" not in args:
                        args["expression"] = args.pop("calculation")

                result= tool_map[tool].invoke(args)
                print(f"\nCalling tool: {tool}")
                print("Tool result:", result)


            msg.append(ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            ))

    return "Max agent execution steps reached!!!!!"



if __name__== "__main__":
    print("\nGoogle calendar agent")
    print("="*70)

    print("Type 'exit' to stop..")
    while True:
        inp=input("\nYou: ")
        if inp.lower().strip() == "exit":
            print("Agent stopped")
            break
        ans=run_agent(inp)
        print("\nAI agent:")
        print(ans)


    