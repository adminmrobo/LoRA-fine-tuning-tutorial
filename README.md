# 하루의 실험실 : 얼려 두고 덧붙이는 LoRA

**AHNBOAT LAB · 조수 하루의 3차원 실험실 · EP.02** — 랩타운 2층 실험 방의 실험대 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

실험조수 하루가 LoRA 실험을 직접 다시 돌리고, 숫자와 그림, 3D 좌표로 설명합니다.

- 페이지: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/
- 연구실 홈: https://www.ahnboat.xyz/

## 무엇을 하나

숫자 읽는 망(256 → 128 → 10, ReLU)을 바른 숫자로 학습한 뒤, 거꾸로(180도) 뒤집은 숫자를 새로 가르칩니다. 두 가지 방법을 비교했습니다.

- **전체 미세조정**: 가중치 34,186개를 모두 다시 학습합니다.
- **LoRA**: 첫 층 W(128×256 = 32,768개)는 얼려 두고, 얇은 행렬 B(128×r)와 A(r×256)만 학습합니다. 망에는 W + B·A가 들어가고, B·A를 빼면(어댑터 끔) 처음 망으로 돌아갑니다.

두 방법 모두 Adam(lr 0.009)으로 뒤집은 학습 숫자를 32장씩 1,200스텝 학습했습니다. 시드는 7입니다.

| | 처음 망 | 전체 미세조정 | LoRA rank 4 (켬) | LoRA rank 4 (끔) |
|---|---:|---:|---:|---:|
| 학습하는 가중치 | – | 34,186 | 1,536 (W의 4.7%) | – |
| 뒤집은 숫자 (시험 450장) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 바른 숫자 (시험 450장) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 전체 미세조정 뒤 W의 73.5 %가 바뀌었습니다. LoRA는 W를 하나도 바꾸지 않습니다.
- rank별 뒤집은 숫자 점수(LoRA 켬): rank 1 62.2 % (384개) · rank 2 88.0 % (768개) · rank 4 91.8 % (1,536개) · rank 8 94.9 % (3,072개) · rank 16 96.2 % (6,144개).

핵심 숫자 3개: **1,536개(W의 4.7%) · 91.8 % · 97.1 %**

재현 코드가 출력하는 원래 값(반올림 전): 처음 망 0.97111 · 0.40889, 전체 미세조정 0.4533 · 0.9667(소수 넷째 자리로 기록), LoRA rank 4 켬 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W 변경 비율 0.7354.

## 페이지 구성 (10개 파트, 대사 39개)

1. 인트로 · 2. 얼리고 덧붙이기 · 3. 전체 미세조정 · 4. B·A의 모양 (3D) · 5. 학습하는 동안 · 6. 학습 뒤: 스위치 · 7. Hu et al., 2021 (3D) · 8. 코드: 핵심 줄 · 9. 결과: rank별 점수 · 10. 정리와 대가

3D 장면(4·7번 파트)은 three.js r128로 그립니다. 바닥은 얼린 W, 위 곡면은 학습이 끝난 A·B를 페이지 안에서 곱한 B·A입니다(128×256을 4×4씩 평균한 32×64 점). 축 색은 x 주황빨강, y 초록, z 파랑입니다. 3D가 열리지 않으면 같은 내용을 평면 그림과 한 줄 글로 보여 줍니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `index.html` | 완성 페이지 (한 파일, three.js 외 외부 요청 없음) |
| `data/lora_run.json` | 실험 기록: 점수 곡선, rank별 결과, A·B, W와 변화량 축소판, 시험 숫자 4장 |
| `data/haru_lines.json` | 하루의 대사 (화면용) |
| `data/haru_sprites.json` | 하루 표정 7장 (WebP, 216px) |
| `tools/experiment.py` | 실험 재현 (numpy + scikit-learn, 시드 7) |
| `tools/haru_sprites.py` | 캐릭터 팩에서 표정 그림 만들기 |
| `tools/page_template.html` | 페이지 틀 |
| `tools/build_page.py` | `page_template.html` + 데이터 → `index.html` |

다시 만들기 (저장소 맨 위 폴더에서):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 출처

- 실험 아이디어: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 릴. 원본 영상·소리·그림은 쓰지 않았고, 같은 실험을 직접 다시 짜서 돌린 결과로 장면을 새로 그렸습니다. 숫자는 모두 이 저장소의 재현 코드가 낸 값입니다.
- LoRA 논문: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- 데이터: scikit-learn에 들어 있는 손글씨 숫자 1,797장(UCI Optical Recognition of Handwritten Digits, 8×8)을 16×16으로 키워 썼습니다(scikit-learn 1.x `load_digits`, 2026-11-26 사용). 학습 1,347장 · 시험 450장.
- 하루 그림: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 캐릭터 팩. 쓴 표정은 E07 설명, E01 기쁨, E08 안내, E04 놀람, E09 생각, E12 응원, E10 확인입니다.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0
