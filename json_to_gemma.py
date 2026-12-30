import json
import os
import time

from llama_cpp import Llama


GEMMA_MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
JSON_PATH = "src/output/vision_data.json"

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


llm = Llama(
    model_path=GEMMA_MODEL_PATH,
    n_gpu_layers=-1,
    n_ctx=CONTEXT_WINDOW,
    n_batch=32,
    n_ubatch=32,
    verbose=False,
)

print("Vision JSON 입력 대기 중... (종료: Ctrl+C)")

# 파일이 마지막으로 수정된 시간 저장
last_modified = os.path.getmtime(JSON_PATH) if os.path.exists(JSON_PATH) else 0

while True:
    current_modified = os.path.getmtime(JSON_PATH) if os.path.exists(JSON_PATH) else 0

    # JSON 파일이 수정되었는지 확인
    if current_modified != last_modified:
        last_modified = current_modified

        # 1. JSON 파일 → Natural Language 변환
        vision_text = detections_to_text(JSON_PATH)

        # 2. 탐지 결과를 Gemma에 Context로 전달
        response = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": """
Instruction:
주어진 객체 탐지 정보를 바탕으로 현재 상황을 설명하시오.

Constraint:
탐지 결과에 없는 객체를 추측하지 마시오.

Output Format:
한국어 두 문장 이내.
""",
                },
                {"role": "user", "content": f"Context:\n{vision_text}"},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.2,
        )
        answer = response["choices"][0]["message"]["content"].strip()

        print("\n[Gemma]")
        print(answer)

    # CPU를 불필요하게 계속 사용하지 않도록 잠시 대기
    time.sleep(0.1)
