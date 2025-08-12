import os
import requests
import json
import argparse
import tqdm

parser = argparse.ArgumentParser(description="Run Ollama prompt from a file.")
parser.add_argument("--path", type=str, required=True, default="prompt.txt", help="Path to the prompt .txt file")
args = parser.parse_args()

def read_prompt():
        with open(args.path, "r", encoding="utf-8") as file:
            return file.read().strip()


url = "http://localhost:11434/api/generate"
data = {
    # "model": "deepseek-r1:8b",
    "model": "aga/OLMoE:7b",
    "prompt": read_prompt(),
    "stream": False,
    "options": {
        "stop": ["<<<END"],
        "temperature": 0.92  # encourage variety
    }
}

def run_llm_via_ollama(url, data, output_path='./output/', samples=10):
    
    def trim_result(response:str) -> str:
        # Removes everything before the start token >>>START
        start_token = ">>>START"
        trimmed_response = (response.split(start_token, 1)[-1]).strip()
        return trimmed_response

    # Create output directory if it doesn't exist
    os.makedirs(output_path, exist_ok=True)

    for i in tqdm.tqdm(range(samples), desc="Generating samples"):
        # Use a context manager so the connection is closed automatically
        with requests.post(url, json=data, stream=True, timeout=60) as resp:
            if resp.status_code != 200:
                print("Request failed:", resp.status_code, resp.text)
            else:
                try:
                    # decode_unicode=True makes iter_lines() yield str instead of bytes when possible
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue  # skip keep-alive / empty lines

                        # line might be str or bytes; normalize to str
                        if isinstance(line, bytes):
                            text = line.decode("utf-8", errors="replace")
                        else:
                            text = line

                        # handle Server-Sent-Events style: "data: {...}"
                        if text.startswith("data:"):
                            text = text[len("data:"):].strip()

                        # Try to parse JSON; if it fails, skip (or print for debugging)
                        try:
                            message = json.loads(text)
                        except json.JSONDecodeError:
                            # Uncomment the next line to debug unexpected chunks:
                            # print("Non-JSON chunk:", repr(text))
                            continue

                        # adapt to the actual structure Ollama returns for streaming
                        if "response" in message:
                            # print(message["response"], end="", flush=True)
                            result = trim_result(message["response"])
                            print(result)
                            # save result
                            with open(f"{output_path}/output_{i}.txt", "w", encoding="utf-8") as f:
                                f.write(result)
                        # elif "token" in message:
                        #     print(message["token"], end="", flush=True)
                        # elif "message" in message and isinstance(message["message"], dict):
                        #     content = message["message"].get("content")
                        #     if content:
                        #         print(content, end="", flush=True)
                finally:
                    resp.close()


run_llm_via_ollama(url, data, samples=100)