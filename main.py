
import os
import json
import requests
from dotenv import load_dotenv
from groq import Groq

# -------------------------------
# 1. Setup
# -------------------------------
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-20b"


# -------------------------------
# 2. Weather Tool (Python function)
# -------------------------------
def get_weather(city: str):
    """Fetch current weather for a city using Open-Meteo."""

    # A. Convert city name into coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        },
        timeout=15
    )
    geo_response.raise_for_status()

    geo_data = geo_response.json()
    results = geo_data.get("results")

    if not results:
        return {"error": f"City '{city}' not found."}

    location = results[0]
    latitude = location["latitude"]
    longitude = location["longitude"]
    city_name = location["name"]
    country = location.get("country", "")

    # B. Fetch current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "apparent_temperature,"
                "wind_speed_10m,"
                "weather_code"
            ),
            "timezone": "auto"
        },
        timeout=15
    )
    weather_response.raise_for_status()

    weather_data = weather_response.json()
    current = weather_data.get("current", {})

    # C. Convert weather code into readable condition
    weather_codes = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Light rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Light snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Heavy rain showers",
        95: "Thunderstorm"
    }

    code = current.get("weather_code")

    return {
        "city": city_name,
        "country": country,
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "condition": weather_codes.get(code, "Unknown condition"),
        "observation_time": current.get("time")
    }


# -------------------------------
# 3. Tell LLM about available tools
# -------------------------------
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city. Use this for questions about current weather, temperature, humidity, wind, or conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Name of the city, e.g. Patiala or Mumbai"
                    }
                },
                "required": ["city"]
            }
        }
    }
]


# -------------------------------
# 4. Agent instructions
# -------------------------------
system_message = {
    "role": "system",
    "content": (
        "You are a helpful weather assistant. "
        "When the user asks for current weather, you MUST use the get_weather tool. "
        "Never invent live weather information. "
        "Use the tool result to answer clearly. "
        "If the user asks unrelated questions, answer normally."
    )
}


# -------------------------------
# 5. Agent loop
# -------------------------------
def run_agent(user_input):

    messages = [
        system_message,
        {"role": "user", "content": user_input}
    ]

    # Allow several tool-calling rounds
    for _ in range(5):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_tokens=700
        )

        assistant_message = response.choices[0].message

        # Add LLM response to conversation
        messages.append(assistant_message)

        # If no tool requested, return final response
        if not assistant_message.tool_calls:
            return assistant_message.content or "I couldn't generate a response."

        # Execute requested tools
        for tool_call in assistant_message.tool_calls:

            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            if tool_name == "get_weather":
                result = get_weather(**arguments)
            else:
                result = {"error": f"Unknown tool: {tool_name}"}

            # Send tool output back to the LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_name,
                "content": json.dumps(result)
            })

    return "I reached the maximum tool-calling steps. Please try again."


# -------------------------------
# 6. Run chatbot
# -------------------------------
if __name__ == "__main__":
    print("🌦️ Weather Agent started!")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower().strip() in ["exit", "quit"]:
            print("Agent: Goodbye!")
            break

        try:
            answer = run_agent(user_input)
            print("\nAgent:", answer, "\n")

        except requests.RequestException as e:
            print("\nWeather API error:", e, "\n")

        except Exception as e:
            print("\nError:", e, "\n")
