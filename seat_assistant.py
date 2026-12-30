"""자리 찾기 2/2: 자리 상태를 보고 음성 질문에 음성으로 대답한다."""
import json
import os
import subprocess
import time

from llama_cpp import Llama


GEMMA_MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
JSON_PATH = "src/output/seat_data.json"

LONG_MINUTES = 30    # 이 시간(분)을 넘으면 오래 비운 자리로 본다 (시연할 때는 1로 바꾼다)
USE_SPEAKER = True   # False로 바꾸면 소리 없이 글로만 답한다

MIC_DEVICE = "plughw:CARD=Audio,DEV=0"
INPUT_AUDIO = "src/audio/input.wav"
OUTPUT_AUDIO = "src/audio/response.wav"
RECORD_SECONDS = 5

WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"

SYSTEM_PROMPT = """
Instruction:
당신은 강의실 자리 안내원이다. 자리 상태를 보고 사용자의 질문에 답하시오.

Constraint:
자리 상태에 적힌 자리 번호와 시간만 말하시오. 없는 내용은 지어내지 마시오.
짐만 있는 자리를 말할 때는 사람이 없는 시간도 함께 말하시오.
짐만 있는 자리는 주인이 돌아올 수 있으므로 앉으라고 권하지 마시오.
소리로 읽을 문장이므로 기호, 목록, 이모지를 쓰지 마시오.

Output Format:
한국어 두 문장 이내.
"""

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
    if not USE_SPEAKER:
        return

    subprocess.run([PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL, "-f", OUTPUT_AUDIO, "--", text], check=True)
    subprocess.run(["aplay", OUTPUT_AUDIO], check=True)


# 6일차의 detections_to_text처럼 JSON을 문장으로 바꾼다. 숫자는 여기서 정하고 Gemma는 말로만 바꾼다
def seats_to_text(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        seats = json.load(file)["seats"]

    if len(seats) == 0:
        return "현재 보이는 자리가 없습니다."

    sentences = []
    empty_seats = []

    for seat in seats:
        if seat["status"] == "used":
            sentence = f"{seat['number']}번 자리: 사람이 앉아 있음."
        elif seat["status"] == "bag":
            minutes = seat["bag_seconds"] // 60
            time_text = f"{minutes}분" if minutes > 0 else "1분이 안 됨"
            sentence = f"{seat['number']}번 자리: 짐만 있음({', '.join(seat['items'])}). 사람이 없는 시간: {time_text}."

            if minutes >= LONG_MINUTES:
                sentence += " 오래 비운 자리."
        else:
            sentence = f"{seat['number']}번 자리: 비어 있음. 앉을 수 있음."
            empty_seats.append(f"{seat['number']}번")

        sentences.append(sentence)

    sentences.append(f"지금 앉을 수 있는 자리: {', '.join(empty_seats) if empty_seats else '없음'}.")
    return "\n".join(sentences)


def camera_is_running():
    return os.path.exists(JSON_PATH) and time.time() - os.path.getmtime(JSON_PATH) < 5


def ask_gemma(seat_text, question):
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"자리 상태:\n{seat_text}\n\n질문: {question}"},
        ],
        max_tokens=120,
        temperature=0.2,
    )
    return response["choices"][0]["message"]["content"].strip()


llm = Llama(
    model_path=GEMMA_MODEL_PATH,
    n_gpu_layers=-1,
    n_ctx=2048,
    n_batch=32,
    n_ubatch=32,
    verbose=False,
)

print("Enter: 말로 질문하기 / 글을 쓰고 Enter: 글로 질문하기 / q: 종료")

while True:
    question = input("\n> ").strip()

    if question == "q":
        break

    if not question:
        print(f"[{RECORD_SECONDS}초 동안 말씀해 주세요]")
        question = speech_to_text()
        print("[질문]", question)

    if not camera_is_running():
        answer = "카메라 프로그램이 꺼져 있습니다. 먼저 켜 주세요."
    elif not question:
        answer = "잘 듣지 못했습니다. 다시 말씀해 주세요."
    else:
        seat_text = seats_to_text(JSON_PATH)
        print(seat_text)
        answer = ask_gemma(seat_text, question)

    print("[Gemma]", answer)
    text_to_speech(answer)
