# 다른 터미널에서 먼저 실행: python final_assistant.py
"""Final Project 2/2: 장면이 들어오면 음성으로 질문을 받아 Gemma의 답을 음성으로 말한다."""
import base64
import json
import os
import subprocess
import time

from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler


GEMMA_MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
MMPROJ_PATH = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"
JSON_PATH = "src/output/final_scene.json"
IMAGE_PATH = "src/output/final_scene.jpg"

MIC_DEVICE = "plughw:CARD=Audio,DEV=0"   # arecord -l 로 확인한 card, device 번호로 바꾼다
INPUT_AUDIO = "src/audio/input.wav"
OUTPUT_AUDIO = "src/audio/response.wav"
RECORD_SECONDS = 5

WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"

CONTEXT_WINDOW = 2048
MAX_TOKENS = 150


def detections_to_text(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        vision_data = json.load(file)

    objects = vision_data["objects"]

    if len(objects) == 0:
        return "현재 탐지된 객체가 없습니다."

    sentences = []

    for index, obj in enumerate(objects, start=1):
        sentences.append(f"{index}번 객체는 {obj['class']}이며, confidence는 {obj['confidence']:.2f}입니다.")

    return "\n".join(sentences)


def speech_to_text():
    subprocess.run(
        ["pasuspender", "--", "arecord", "-D", MIC_DEVICE, "-f", "S16_LE", "-r", "16000",
         "-c", "1", "-d", str(RECORD_SECONDS), INPUT_AUDIO],
        check=True,
    )
    result = subprocess.run(
        [WHISPER_PATH, "-m", WHISPER_MODEL, "-f", INPUT_AUDIO, "-l", "ko", "--no-timestamps"],
        text=True, capture_output=True, check=True,
    )
    return result.stdout.strip()


def text_to_speech(text):
    subprocess.run([PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL, "-f", OUTPUT_AUDIO, "--", text], check=True)
    subprocess.run(["aplay", OUTPUT_AUDIO], check=True)


def ask_gemma(question):
    with open(IMAGE_PATH, "rb") as file:
        image_data = "data:image/jpeg;base64," + base64.b64encode(file.read()).decode("utf-8")

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": """
Instruction:
카메라 이미지와 객체 탐지 정보를 바탕으로 사용자의 질문에 답하시오.

Constraint:
이미지와 탐지 정보에서 확인되지 않는 내용은 추측하지 말고 모른다고 답하시오.
소리로 읽을 문장이므로 기호, 목록, 이모지, 신뢰도 숫자를 쓰지 마시오.

Output Format:
한국어 두 문장 이내.
""",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Context:\n{detections_to_text(JSON_PATH)}\n\n질문: {question}"},
                    {"type": "image_url", "image_url": {"url": image_data}},
                ],
            },
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.2,
    )
    return response["choices"][0]["message"]["content"].strip()


def image_time():
    return os.path.getmtime(IMAGE_PATH) if os.path.exists(IMAGE_PATH) else 0


chat_handler = Gemma4ChatHandler(clip_model_path=MMPROJ_PATH)

llm = Llama(
    model_path=GEMMA_MODEL_PATH,
    chat_handler=chat_handler,
    n_gpu_layers=-1,
    n_ctx=CONTEXT_WINDOW,
    n_batch=32,
    n_ubatch=32,
    verbose=False,
)

print("장면 입력 대기 중... (종료: Ctrl+C)")
last_modified = image_time()

while True:
    if image_time() != last_modified:
        text_to_speech("안녕하세요. 무엇이 궁금하신가요?")
        print(f"\n[{RECORD_SECONDS}초 동안 말씀해 주세요]")
        question = speech_to_text()

        if question:
            print("[질문]", question)
            answer = ask_gemma(question)
        else:
            answer = "잘 듣지 못했습니다. 다시 불러 주세요."

        print("[Gemma]", answer)
        text_to_speech(answer)

        # 대답하는 동안 새로 들어온 장면은 건너뛴다
        last_modified = image_time()

    time.sleep(0.1)
