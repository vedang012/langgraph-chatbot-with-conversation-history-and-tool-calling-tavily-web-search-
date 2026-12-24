import os
import json

from groq import Groq 
from langgraph.graph import START, END, StateGraph
from typing import TypedDict
from dotenv import load_dotenv

from tavily import TavilyClient

class State(TypedDict):
    user_prompt: str
    conversation: list[dict[str, str]]
    search_query: str
    search_result: str


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

groq_client = Groq(api_key=groq_api_key)
tavily_client = TavilyClient(tavily_api_key)

def generate_llm_response(state: State) -> State:

    conversation = state.get("conversation", [])
    user_prompt = state.get("user_prompt", "")

    prompt = [
        {
            "role": "system",
            "content": 
                """                        
                    You are a helpful conversational AI.

                    You have access to a web search tool.
                    Use it whenever the user's question requires
                    current, recent, or externally verifiable information.

                    For general knowledge and simple conversations,
                    answer directly without searching.
                """
        }
    ]

    for message in conversation:
        prompt.append({
            "role": "user",
            "content": message["user"]
        })
        prompt.append({
            "role": "assistant",
            "content": message["assistant"]
        })

    prompt.append({
        "role": "user",
        "content": user_prompt
    })

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        max_tokens=150,
        temperature=0.7,
        tools=tools,
        tool_choice="auto"
    )

    response_message = response.choices[0].message

    if response_message.tool_calls:

        prompt.append(response_message)

        for tool_call in response_message.tool_calls:

            function_name = tool_call.function.name

            arguments = json.loads(
                tool_call.function.arguments
            )

            if function_name == "tavily_web_search":

                print("\nSearching the web...")

                result = tavily_web_search(
                    arguments["query"]
                )

                # Send tool result back to LLM
                prompt.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

        # Generate final response using search results
        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=prompt,
            max_tokens=500,
            tool_choice="none"
        )

    answer = response.choices[0].message.content

    print("\nAssistant:", answer)

    conversation.append({
        "user": user_prompt,
        "assistant": answer
    })

    return {"conversation": conversation}

def user_prompt_node(state: State) -> State:
    user_prompt = input("User: ")
    state["user_prompt"] = user_prompt
    return state


# tools 

def tavily_web_search(query: str):

    search_results = tavily_client.search(
        query=query,
        search_depth='basic',
        max_results=5
    )

    return json.dumps(search_results["results"])

tools = [
    {
        "type": "function",
        "function": {
            "name": "tavily_web_search",
            "description": "searches the web for current information, events, news or facts that require external information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "the search query"
                    }
                },
                "required": ["query"]
            }
        }
    }
]



builder = StateGraph(State)

builder.add_node("user_prompt_node", user_prompt_node)
builder.add_node("generate_llm_response", generate_llm_response)

builder.add_edge(START, "user_prompt_node")
builder.add_edge("user_prompt_node", "generate_llm_response")
builder.add_edge("generate_llm_response", "user_prompt_node")

graph =builder.compile()

if __name__ == "__main__":
    state = {"conversation": []}
    try:
        while True:
            state = graph.invoke(state)

    except KeyboardInterrupt:
        print("\n Goodbye!")