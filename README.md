**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 하루의 실험실 : 얼려 두고 덧붙이는 LoRA

**AHNBOAT LAB · 조수 하루의 3차원 실험실 · EP.02** — 랩타운 2층 실험 방의 실험대 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

실험조수 하루가 LoRA 실험을 직접 다시 돌리고, 숫자와 그림, 3D 좌표로 설명합니다.

- 페이지: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/
- 연구실 홈: https://www.ahnboat.xyz/

## 언어

이 시리즈는 한국어 원본과 외국어판 6개로 볼 수 있다.

- 고르는 방법: 화면 최상단 메뉴의 🌐 언어 선택 상자나 오른쪽 아래 🌐 배너에서 고른다. 고른 언어는 브라우저에 기억된다.
- 자동 전환: 한국어 페이지에 처음 들어오면, 브라우저 언어가 지원 언어일 때 그 언어판으로 옮겨 간다. 번역판 주소로 들어오면 그대로 연다.
- 주소 끝에 `?lang=en`처럼 붙이면 그 언어로 바로 연다.
- 언어판 파일은 `이름.언어코드.html` 꼴이다.

<!-- i18n:langtable -->
| 언어 | 파일 이름 | 바로 보기 |
|---|---|---|
| 한국어 | `index.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [바로 보기](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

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

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="en"></a>

# Haru's Lab: LoRA, Frozen Base Plus Add-On

**AHNBOAT LAB · Assistant Haru's 3D Lab · EP.02** — Bench (16, 0, 4) in the 2nd-floor lab of Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Assistant Haru reruns the LoRA experiment and explains it with numbers, drawings, and 3D coordinates.

- Page: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html
- Lab home: https://www.ahnboat.xyz/

## Language

This series is available in the Korean original and six translations.

- How to choose: pick from the 🌐 language selector in the top menu or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, it moves you to that language's version. Opening a translated URL opens it as is.
- Add `?lang=en` (or similar) to the end of the URL to open that language directly.
- Translated files are named `name.langcode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## What it does

A digit-reading network (256 → 128 → 10, ReLU) is trained on correct digits, then taught new flipped digits (rotated 180°). Two methods were compared.

- **Full fine-tuning**: retrain all 34,186 weights.
- **LoRA**: the first-layer W (128×256 = 32,768) stays frozen, and only the thin matrices B (128×r) and A (r×256) are trained. The network uses W + B·A; turning off the adapter (dropping B·A) returns it to the original network.

Both methods trained on the flipped digit images for 1,200 steps with Adam (lr 0.009), 32 images per batch. Seed is 7.

| | Original net | Full fine-tuning | LoRA rank 4 (on) | LoRA rank 4 (off) |
|---|---:|---:|---:|---:|
| Weights learned | – | 34,186 | 1,536 (4.7% of W) | – |
| Flipped digits (450 test) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Correct digits (450 test) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- After full fine-tuning, 73.5% of W changed. LoRA does not change W at all.
- Flipped-digit accuracy by rank (LoRA on): rank 1 62.2% (384 weights) · rank 2 88.0% (768) · rank 4 91.8% (1,536) · rank 8 94.9% (3,072) · rank 16 96.2% (6,144).

Three key numbers: **1,536 weights (4.7% of W) · 91.8% · 97.1%**

Raw values printed by the reproduction code (before rounding): original net 0.97111 · 0.40889, full fine-tuning 0.4533 · 0.9667 (recorded to four decimals), LoRA rank 4 on 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, fraction of W changed 0.7354.

## Page structure (10 parts, 39 lines)

1. Intro · 2. Freeze and add on · 3. Full fine-tuning · 4. The shape of B·A (3D) · 5. While learning · 6. After training: the switch · 7. Hu et al., 2021 (3D) · 8. Code: key lines · 9. Result: score by rank · 10. Summary and the cost

The 3D scenes (parts 4 and 7) are drawn with three.js r128. The floor is the frozen W, and the surface above is B·A, computed on the page from the trained A and B (128×256 averaged in 4×4 blocks into 32×64 points). Axis colors: x orange-red, y green, z blue. If 3D doesn't open, the same content is shown as a flat diagram and a one-line caption.

## Folder

| Path | Content |
|---|---|
| `index.html` | Finished page (one file, no external requests besides three.js) |
| `data/lora_run.json` | Experiment record: score curves, results by rank, A·B, shrunken W and change, four test digit images |
| `data/haru_lines.json` | Haru's lines (for the screen) |
| `data/haru_sprites.json` | Haru expression set, 7 images (WebP, 216px) |
| `tools/experiment.py` | Experiment reproduction (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Making expression images from the character pack |
| `tools/page_template.html` | Page template |
| `tools/build_page.py` | `page_template.html` + data → `index.html` |

To rebuild (from the top folder of the repo):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Sources

- Experiment idea: the reel "AI Foundations from Scratch, Part 35: Fine-tuning and LoRA". The original video, sound, and images were not used. The same experiment was rewritten and rerun from scratch, and the scenes were newly drawn from the results. All numbers are values produced by this repo's reproduction code.
- LoRA paper: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Data: 1,797 handwritten digit images bundled with scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), upscaled to 16×16 (scikit-learn 1.x `load_digits`, used 2026-11-26). Training 1,347 · test 450.
- Haru drawings: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) character pack. The expressions used are E07 explain, E01 joy, E08 guide, E04 surprise, E09 think, E12 cheer, E10 confirm.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="zh"></a>

# 哈鲁的实验室：冻结并追加的 LoRA

**AHNBOAT LAB · 哈鲁的三维实验室 · EP.02** — 镇上二层实验室中的实验台 (16, 0, 4)：https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

实验助手哈鲁直接重新运行 LoRA 实验，并用数字、图片和 3D 坐标来讲解。

- 页面：https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html
- 实验室主页：https://www.ahnboat.xyz/

## 语言

本系列有韩语原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩语页面时，如果浏览器语言是受支持的语言，就会切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html` 的形式。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接打开 |
|---|---|---|
| 한국어 | `index.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接打开](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 做什么

用数字识别网络（256 → 128 → 10，ReLU）先以正确数字训练，然后再教它把数字倒转（180 度）后的样子。比较了两种方法。

- **全量微调**：将全部34,186个权重重新训练。
- **LoRA**：第一层W（128×256 = 32,768个）保持冻结，只学习较小的矩阵B（128×r）和A（r×256）。网络中使用W + B·A，去掉B·A（关闭适配器）即回到原始网络。

两种方法都使用Adam（lr 0.009），以每批32张的翻转手写数字训练1,200步。随机种子为7。

| | 原始网络 | 全量微调 | LoRA rank 4（开启） | LoRA rank 4（关闭） |
|---|---:|---:|---:|---:|
| 学习的权重 | – | 34,186 | 1,536（W 的 4.7%） | – |
| 翻转数字（测试 450 张） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正确数字（测试 450 张） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全量微调后 W 的 73.5% 发生了变化。LoRA 完全没有改变 W。
- 各rank的翻转数字得分（开启LoRA）：rank 1 62.2 %（384个）· rank 2 88.0 %（768个）· rank 4 91.8 %（1,536个）· rank 8 94.9 %（3,072个）· rank 16 96.2 %（6,144个）。

三个关键数字：**1,536个（W的4.7%）· 91.8 % · 97.1 %**

复现代码输出的原始数值（四舍五入前）：原始网络 0.97111 · 0.40889，全量微调 0.4533 · 0.9667（记录到小数点后第四位），LoRA rank 4 开启 0.47333 · 0.91778，rank 1 0.62222，rank 2 0.88000，rank 8 0.94889，rank 16 0.96222，W 变化比例 0.7354。

## 页面结构（10 个部分，39 句台词）

1. 开场 · 2. 冻结并追加 · 3. 全量微调 · 4. B·A 的形状（3D） · 5. 学习过程中 · 6. 学完之后：开关 · 7. Hu et al., 2021（3D） · 8. 代码：关键行 · 9. 结果：各 rank 的得分 · 10. 总结与代价

3D 场景（第 4、7 部分）使用 three.js r128 绘制。底面是冻结的 W，上方曲面是学成后的 A·B 在页面内相乘得到的 B·A（将 128×256 按 4×4 平均，得到 32×64 个点）。坐标轴颜色：x 为橙红，y 为绿，z 为蓝。若 3D 无法打开，则以平面图和一行文字显示相同内容。

## 文件夹

| 路径 | 内容 |
|---|---|
| `index.html` | 完成的页面（单文件，除 three.js 外无其他外部请求） |
| `data/lora_run.json` | 实验记录：得分曲线、各 rank 结果、A·B、W 及变化量的缩略图、4 张测试数字图 |
| `data/haru_lines.json` | 哈鲁的台词（用于显示） |
| `data/haru_sprites.json` | 哈鲁表情 7 张（WebP，216px） |
| `tools/experiment.py` | 实验复现（numpy + scikit-learn，种子 7） |
| `tools/haru_sprites.py` | 从角色包生成表情图 |
| `tools/page_template.html` | 页面模板 |
| `tools/build_page.py` | `page_template.html` + 数据 → `index.html` |

重新生成（在仓库最上层文件夹中）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出处

- 实验构思：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” 视频。未使用原视频的画面、声音或图片，而是按同一实验重新编写并运行，场景为重新绘制。所有数字都是本仓库的复现代码得出的结果。
- LoRA 论文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- 数据：使用scikit-learn自带的手写数字1,797张（UCI Optical Recognition of Handwritten Digits，8×8），放大为16×16使用（scikit-learn 1.x `load_digits`，2026-11-26使用）。训练1,347张 · 测试450张。
- 哈鲁插图：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) 角色包。使用的表情为 E07 讲解、E01 开心、E08 指引、E04 惊讶、E09 思考、E12 加油、E10 确认。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ja"></a>

# ハルの実験室：凍結して足していく LoRA

**AHNBOAT LAB · ハルの3次元実験室 · EP.02** — ラボタウン2階の実験室の実験台 (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

実験助手のハルが LoRA の実験をもう一度回し、数字・図・3D 座標で説明します。

- ページ: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html
- 研究室のホーム: https://www.ahnboat.xyz/

## 言語

このシリーズは韓国語の原本と、外国語版 6 つで見られる。

- 選び方：画面上部のメニューにある 🌐 言語選択ボックス、または右下の 🌐 バナーから選ぶ。選んだ言語はブラウザに記憶される。
- 自動切り替え：韓国語のページに初めて入ると、ブラウザの言語が対応言語のときその言語版に移る。翻訳版のアドレスで入ったときは、そのまま開く。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開く。
- 言語版のファイルは `名前.言語コード.html` の形式。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 今すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [今すぐ見る](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## 何をするのか

数字を読むネットワーク（256 → 128 → 10、ReLU）を正しい数字で学習させたあと、逆さ（180 度）に裏返した数字を新しく教えます。二つの方法を比べました。

- **全体ファインチューニング**：重み34,186個をすべて学習し直します。
- **LoRA**：最初の層W（128×256 = 32,768個）は凍結しておき、薄い行列B（128×r）とA（r×256）だけを学習します。ネットワークにはW + B·Aが入り、B·Aを引く（アダプタをオフにする）と元のネットワークに戻ります。

どちらの方法もAdam（lr 0.009）で、ひっくり返した学習用の数字を32枚ずつ1,200ステップ学習しました。シードは7です。

| | 最初のネットワーク | 全体の微調整 | LoRA rank 4（オン） | LoRA rank 4（オフ） |
|---|---:|---:|---:|---:|
| 学習する重み | – | 34,186 | 1,536（W の 4.7%） | – |
| 反転した数字（テスト 450 枚） | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| 正しい数字（テスト 450 枚） | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- 全体の微調整のあと W の 73.5 % が変わりました。LoRA は W を一つも変えません。
- rankごとの、ひっくり返した数字のスコア（LoRAオン）：rank 1 62.2 %（384個） · rank 2 88.0 %（768個） · rank 4 91.8 %（1,536個） · rank 8 94.9 %（3,072個） · rank 16 96.2 %（6,144個）。

核心の数字3つ：**1,536個（Wの4.7%） · 91.8 % · 97.1 %**

再現コードが出力する元の値（丸める前）：最初のネットワーク 0.97111 · 0.40889、全体の微調整 0.4533 · 0.9667（小数第 4 位で記録）、LoRA rank 4 オン 0.47333 · 0.91778、rank 1 0.62222、rank 2 0.88000、rank 8 0.94889、rank 16 0.96222、W の変化率 0.7354。

## ページの構成（10 パート、セリフ 39 個）

1. 導入 · 2. 凍結して足す · 3. 全体の微調整 · 4. B·A の形（3D） · 5. 学習の途中 · 6. 学習のあと：スイッチ · 7. Hu et al., 2021（3D） · 8. コード：要点の行 · 9. 結果：rank ごとの点数 · 10. まとめと代償

3D の場面（4・7 番のパート）は three.js r128 で描いています。床は凍結した W、上の曲面は学習が終わった A·B をページ内で掛けた B·A です（128×256 を 4×4 ずつ平均した 32×64 点）。軸の色は x がオレンジ赤、y が緑、z が青です。3D が開けない場合は、同じ内容を平面の図と一行の説明で示します。

## フォルダ

| パス | 内容 |
|---|---|
| `index.html` | 完成したページ（一つのファイル、three.js 以外の外部リクエストなし） |
| `data/lora_run.json` | 実験記録：点数の曲線、rank ごとの結果、A·B、W と変化量の縮小版、テスト数字 4 枚 |
| `data/haru_lines.json` | ハルのセリフ（画面用） |
| `data/haru_sprites.json` | ハルの表情 7 枚（WebP、216px） |
| `tools/experiment.py` | 実験の再現（numpy + scikit-learn、シード 7） |
| `tools/haru_sprites.py` | キャラクターパックから表情の絵を作る |
| `tools/page_template.html` | ページの枠 |
| `tools/build_page.py` | `page_template.html` + データ → `index.html` |

作り直す（リポジトリの一番上のフォルダで）：

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## 出典

- 実験のアイデア：“AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” の動画。原作の映像・音声・絵は使わず、同じ実験を一から書き直して回した結果で場面を新しく描きました。数字はすべてこのリポジトリの再現コードが出した値です。
- LoRA 論文：Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021)。
- データ：scikit-learnに入っている手書き数字1,797枚（UCI Optical Recognition of Handwritten Digits、8×8）を16×16に拡大して使いました（scikit-learn 1.x `load_digits`、2026-11-26に使用）。学習1,347枚 · テスト450枚。
- ハルの絵：[fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) キャラクターパック。使った表情は E07 説明、E01 喜び、E08 案内、E04 驚き、E09 思案、E12 応援、E10 確認です。

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="uz"></a>

# Haru laboratoriyasi: muzlatib, qoʻshib boriladigan LoRA

**AHNBOAT LAB · Yordamchi Haruning 3D laboratoriyasi · EP.02** — Lab shahri 2-qavat tajriba xonasidagi stol (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Yordamchi Haru LoRA tajribasini qayta ishga tushirib, raqamlar, rasmlar va 3D koordinatalar bilan tushuntiradi.

- Sahifa: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html
- Laboratoriya uyi: https://www.ahnboat.xyz/

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada koʻrish mumkin.

- Tanlash: yuqori menyudagi 🌐 til tanlovi yoki pastki oʻng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik oʻtish: koreys sahifasiga birinchi marta kirganda, brauzer tili qoʻllab-quvvatlanadigan boʻlsa, oʻsha tildagi sahifaga oʻtiladi. Tarjima manzili bilan kirilsa, u oʻz holicha ochiladi.
- Manzil oxiriga `?lang=en` kabi qoʻshilsa, oʻsha tilda bevosita ochiladi.
- Tildagi fayl nomi `nom.tilkodi.html` koʻrinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Nima qilinadi

Raqam oʻqiydigan tarmoq (256 → 128 → 10, ReLU) toʻgʻri raqamlarda oʻrgatiladi, soʻng teskari (180°) aylantirilgan raqamlar yangidan oʻrgatiladi. Ikki usul solishtirildi.

- **Toʻliq nozik sozlash**: 34,186 ta vaznning hammasini qayta oʻrgatamiz.
- **LoRA**: birinchi qatlam W (128×256 = 32,768 ta) muzlatilgan holda qoladi, faqat ingichka B (128×r) va A (r×256) matritsalar oʻrgatiladi. Tarmoqqa W + B·A kiradi; B·A ni olib tashlasak (adapter oʻchirilsa) asl tarmoqqa qaytamiz.

Ikkala usul ham Adam (lr 0.009) bilan aylantirilgan oʻrgatish raqamlarida 32 tadan 1,200 qadam oʻrgatildi. Seed — 7.

| | Dastlabki tarmoq | Toʻliq moslashtirish | LoRA rank 4 (yoqilgan) | LoRA rank 4 (oʻchiq) |
|---|---:|---:|---:|---:|
| Oʻrganiladigan vaznlar | – | 34,186 | 1,536 (W ning 4.7%) | – |
| Teskari raqamlar (sinov 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Toʻgʻri raqamlar (sinov 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Toʻliq moslashtirishdan keyin W ning 73.5 % i oʻzgardi. LoRA W ning hech bir qiymatini oʻzgartirmaydi.
- rank boʻyicha aylantirilgan raqamlar ballari (LoRA yoqilgan): rank 1 — 62.2 % (384 ta) · rank 2 — 88.0 % (768 ta) · rank 4 — 91.8 % (1,536 ta) · rank 8 — 94.9 % (3,072 ta) · rank 16 — 96.2 % (6,144 ta).

Asosiy 3 ta raqam: **1,536 ta (W ning 4.7%) · 91.8 % · 97.1 %**

Qayta ishga tushirish kodi chiqargan asl qiymatlar (yaxlitlashsiz): dastlabki tarmoq 0.97111 · 0.40889, toʻliq moslashtirish 0.4533 · 0.9667 (oʻnlik kasrning toʻrtinchi raqamigacha yozilgan), LoRA rank 4 yoqilgan 0.47333 · 0.91778, rank 1 0.62222, rank 2 0.88000, rank 8 0.94889, rank 16 0.96222, W oʻzgarish ulushi 0.7354.

## Sahifa tuzilishi (10 qism, 39 replika)

1. Kirish · 2. Muzlatib qoʻshish · 3. Toʻliq moslashtirish · 4. B·A shakli (3D) · 5. Oʻrganish davomida · 6. Oʻrgangandan keyin: kalit · 7. Hu et al., 2021 (3D) · 8. Kod: asosiy qatorlar · 9. Natija: rank boʻyicha ball · 10. Xulosa va narx

3D sahnalar (4 va 7-qismlar) three.js r128 bilan chiziladi. Pastki yuza — muzlatilgan W, ustki yuza — oʻrganilgan A·B ni sahifada koʻpaytirish natijasi B·A (128×256 ni 4×4 boʻyicha oʻrtachalab 32×64 nuqta). Oʻqlar ranglari: x qizil-sariq, y yashil, z koʻk. 3D ochilmasa, xuddi shu mazmun tekis rasm va bir qatorli matn bilan koʻrsatiladi.

## Papka

| Yoʻl | Mazmun |
|---|---|
| `index.html` | Tayyor sahifa (bitta fayl, three.js dan boshqa tashqi soʻrov yoʻq) |
| `data/lora_run.json` | Tajriba yozuvlari: ball egri chiziqlari, rank natijalari, A·B, W va oʻzgarish kichraytirilgan koʻrinishi, sinov raqamlari 4 ta |
| `data/haru_lines.json` | Haruning replikalari (ekran uchun) |
| `data/haru_sprites.json` | Haru ifodalari 7 ta rasm (WebP, 216px) |
| `tools/experiment.py` | Tajribani qayta ishga tushirish (numpy + scikit-learn, urugʻ 7) |
| `tools/haru_sprites.py` | Belgilar toʻplamidan ifoda rasmlarini yaratish |
| `tools/page_template.html` | Sahifa shabloni |
| `tools/build_page.py` | `page_template.html` + maʼlumot → `index.html` |

Qayta yaratish (repozitoriy ildiz papkasidan):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Manba

- Tajriba gʻoyasi: “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA” roligi. Asl video, ovoz va rasmlar ishlatilmagan; xuddi shu tajriba qayta yozib ishga tushirilgan natija asosida sahnalar yangidan chizilgan. Barcha raqamlar bu repozitoriydagi qayta ishga tushirish kodi chiqargan qiymatlar.
- LoRA maqolasi: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Maʼlumot: scikit-learn tarkibidagi 1,797 ta qoʻlyozma raqam (UCI Optical Recognition of Handwritten Digits, 8×8) 16×16 ga kattalashtirilib ishlatildi (scikit-learn 1.x `load_digits`, 2026-11-26 da olingan). Oʻrgatish 1,347 ta · sinov 450 ta.
- Haru rasmi: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar toʻplami. Ishlatilgan ifodalar: E07 tushuntirish, E01 quvonch, E08 yoʻl-yoʻriq, E04 hayrat, E09 oʻylash, E12 qoʻllab-quvvatlash, E10 tasdiq.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="ru"></a>

# Лаборатория Харu: LoRA — заморозить и добавить

**AHNBOAT LAB · 3D-лаборатория ассистентки Харu · EP.02** — стол экспериментов на 2-м этаже городка (16, 0, 4): https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Ассистентка Харu заново проводит эксперимент с LoRA и объясняет его через цифры, картинки и 3D-координаты.

- Страница: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html
- Домашняя страница лаборатории: https://www.ahnboat.xyz/

## Язык

Этот цикл доступен на корейском оригинале и на шести переводах.

- Как выбрать: в верхнем меню откройте список 🌐 Язык или нажмите 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, вас перенаправит на перевод. Если вы открыли адрес перевода, он откроется как есть.
- Чтобы открыть нужный язык сразу, добавьте к адресу `?lang=en` (и т. п.).
- Файлы переводов называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Что делаем

Нейросеть для распознавания цифр (256 → 128 → 10, ReLU) сначала обучается на обычных цифрах, затем учится на тех же цифрах, перевёрнутых на 180°. Сравниваются два способа.

- **Полная донастройка**: все 34 186 весов переобучаются заново.
- **LoRA**: первый слой W (128×256 = 32 768 шт.) остаётся замороженным, обучаются только тонкие матрицы B (128×r) и A (r×256). В сеть подаётся W + B·A; если убрать B·A (выключить адаптер), получается исходная сеть.

Оба метода обучались на перевёрнутых обучающих цифрах с Adam (lr 0.009) по 32 примера за шаг, 1 200 шагов. Seed — 7.

| | Исходная сеть | Полная дообучка | LoRA rank 4 (вкл.) | LoRA rank 4 (выкл.) |
|---|---:|---:|---:|---:|
| Обучаемые веса | – | 34,186 | 1 536 (4,7 % от W) | – |
| Перевёрнутые цифры (тест 450) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Обычные цифры (тест 450) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- После полной дообучки изменилось 73,5 % W. LoRA не меняет W ни на один вес.
- Точность на перевёрнутых цифрах по rank (LoRA включён): rank 1 62,2 % (384 шт.) · rank 2 88,0 % (768 шт.) · rank 4 91,8 % (1 536 шт.) · rank 8 94,9 % (3 072 шт.) · rank 16 96,2 % (6 144 шт.).

Три ключевые цифры: **1 536 весов (4,7 % от W) · 91,8 % · 97,1 %**

Исходные значения, которые печатает код воспроизведения (до округления): исходная сеть 0,97111 · 0,40889, полная дообучка 0,4533 · 0,9667 (записаны с четырьмя знаками), LoRA rank 4 вкл. 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, доля изменённых W 0,7354.

## Структура страницы (10 частей, 39 реплик)

1. Вступление · 2. Заморозить и добавить · 3. Полная дообучка · 4. Форма B·A (3D) · 5. Во время обучения · 6. После обучения: переключатель · 7. Hu et al., 2021 (3D) · 8. Код: ключевые строки · 9. Результат: точность по рангам · 10. Итоги и цена

3D-сцены (части 4 и 7) рисуются через three.js r128. Пол — замороженный W, поверхность сверху — B·A, перемноженные на странице из обученных A и B (128×256, усреднённых блоками 4×4: 32×64 точки). Цвета осей: x — оранжево-красная, y — зелёная, z — синяя. Если 3D не открывается, то же содержание показано плоскими рисунками и подписями.

## Папка

| Путь | Содержание |
|---|---|
| `index.html` | Готовая страница (один файл, без внешних запросов кроме three.js) |
| `data/lora_run.json` | Запись эксперимента: кривые точности, результаты по рангам, A и B, уменьшенные W и изменения, четыре тестовые цифры |
| `data/haru_lines.json` | Реплики Харu (для экрана) |
| `data/haru_sprites.json` | Семь выражений Харu (WebP, 216 px) |
| `tools/experiment.py` | Воспроизведение эксперимента (numpy + scikit-learn, seed 7) |
| `tools/haru_sprites.py` | Сделать картинки выражений из набора персонажа |
| `tools/page_template.html` | Шаблон страницы |
| `tools/build_page.py` | `page_template.html` + данные → `index.html` |

Пересборка (из корневой папки репозитория):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Источник

- Идея эксперимента: ролик «AI Foundations from Scratch, Part 35: Fine-tuning and LoRA». Исходное видео, звук и картинки не использовались; эксперимент написан заново, сцены нарисованы заново. Все цифры получены кодом воспроизведения из этого репозитория.
- Статья о LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Данные: 1 797 рукописных цифр из scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), увеличенных до 16×16 (scikit-learn 1.x `load_digits`, использовано 2026-11-26). Обучение 1 347 · тест 450.
- Картинки Харu: набор персонажа [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Использованы выражения E07 объяснение, E01 радость, E08 пояснение, E04 удивление, E09 размышление, E12 поддержка, E10 подтверждение.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0

---

<a id="vi"></a>

# Phòng thí nghiệm của Haru: LoRA đóng băng rồi thêm vào

**AHNBOAT LAB · Phòng thí nghiệm 3 chiều của trợ lý Haru · EP.02** — Bàn thí nghiệm (16, 0, 4) trong phòng thí nghiệm tầng 2 của Lab Town: https://adminmrobo.github.io/ahn_boat_lab_town/haru3d.html

Trợ lý thí nghiệm Haru chạy lại thí nghiệm LoRA và giải thích bằng số liệu, hình ảnh và tọa độ 3D.

- Trang: https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html
- Trang chủ phòng nghiên cứu: https://www.ahnboat.xyz/

## Ngôn ngữ

Loạt bài này có bản tiếng Hàn gốc và 6 bản ngoại ngữ.

- Cách chọn: dùng hộp 🌐 Ngôn ngữ trên thanh menu đầu trang, hoặc biểu ngữ 🌐 ở góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: lần đầu vào trang tiếng Hàn, nếu ngôn ngữ trình duyệt được hỗ trợ thì chuyển sang bản ngôn ngữ đó. Nếu mở bằng địa chỉ bản dịch thì giữ nguyên.
- Thêm vào cuối địa chỉ như `?lang=en` để mở thẳng bằng ngôn ngữ đó.
- Tên tệp của bản ngoại ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/LoRA-fine-tuning-tutorial/index.vi.html) |
<!-- /i18n:langtable -->

## Làm gì

Sau khi học mạng đọc số (256 → 128 → 10, ReLU) bằng số đúng, dạy lại mạng số bị lật ngược (xoay 180 độ). So sánh hai phương pháp.

- **Tinh chỉnh toàn bộ**: học lại cả 34.186 trọng số.
- **LoRA**: đóng băng lớp đầu W (128×256 = 32.768 cái), chỉ học ma trận mỏng B (128×r) và A (r×256). Mạng dùng W + B·A, và khi bỏ B·A (bộ điều hợp tắt) thì quay lại mạng gốc.

Cả hai phương pháp đều được huấn luyện bằng Adam (lr 0.009) trên tập chữ số viết tay lật ngược, 32 ảnh mỗi batch, trong 1.200 bước. Seed là 7.

| | Mạng gốc | Tinh chỉnh toàn bộ | LoRA rank 4 (bật) | LoRA rank 4 (tắt) |
|---|---:|---:|---:|---:|
| Trọng số đang học | – | 34,186 | 1,536 (4.7% của W) | – |
| Số bị lật ngược (450 ảnh thử) | 40.9 % | 96.7 % | 91.8 % | 40.9 % |
| Số đúng (450 ảnh thử) | 97.1 % | 45.3 % | 47.3 % | 97.1 % |

- Sau tinh chỉnh toàn bộ, 73,5% W đã thay đổi. LoRA không thay đổi W chút nào.
- Điểm số bị lật ngược theo rank (LoRA bật): rank 1 62,2 % (384 cái) · rank 2 88,0 % (768 cái) · rank 4 91,8 % (1.536 cái) · rank 8 94,9 % (3.072 cái) · rank 16 96,2 % (6.144 cái).

3 số cốt lõi: **1.536 cái (4,7% W) · 91,8 % · 97,1 %**

Giá trị gốc mà code tái lập in ra (trước khi làm tròn): mạng gốc 0,97111 · 0,40889, tinh chỉnh toàn bộ 0,4533 · 0,9667 (ghi ở 4 chữ số thập phân), LoRA rank 4 bật 0,47333 · 0,91778, rank 1 0,62222, rank 2 0,88000, rank 8 0,94889, rank 16 0,96222, tỉ lệ W thay đổi 0,7354.

## Cấu trúc trang (10 phần, 39 lời thoại)

1. Mở đầu · 2. Đóng băng và thêm vào · 3. Tinh chỉnh toàn bộ · 4. Hình dạng B·A (3D) · 5. Trong lúc học · 6. Sau khi học: công tắc · 7. Hu et al., 2021 (3D) · 8. Code: dòng cốt lõi · 9. Kết quả: điểm theo rank · 10. Tổng kết và cái giá

Cảnh 3D (phần 4 và 7) vẽ bằng three.js r128. Đáy là W đã đóng băng, mặt cong phía trên là B·A được nhân ngay trên trang từ A·B đã học xong (lấy trung bình 128×256 theo 4×4 thành 32×64 điểm). Màu trục: x đỏ cam, y xanh lá, z xanh dương. Nếu không mở được 3D, cùng nội dung được hiển thị bằng hình phẳng và một dòng chữ.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `index.html` | Trang hoàn chỉnh (một tệp, không có yêu cầu bên ngoài ngoài three.js) |
| `data/lora_run.json` | Ghi chép thí nghiệm: đường cong điểm, kết quả theo rank, A·B, bản thu nhỏ W và mức thay đổi, 4 ảnh số thử |
| `data/haru_lines.json` | Lời thoại của Haru (cho màn hình) |
| `data/haru_sprites.json` | 7 biểu cảm của Haru (WebP, 216px) |
| `tools/experiment.py` | Tái lập thí nghiệm (numpy + scikit-learn, hạt giống 7) |
| `tools/haru_sprites.py` | Tạo hình biểu cảm từ bộ nhân vật |
| `tools/page_template.html` | Khung trang |
| `tools/build_page.py` | `page_template.html` + dữ liệu → `index.html` |

Để tạo lại (từ thư mục gốc của kho):

```bash
pip install numpy scikit-learn
python3 tools/experiment.py     # 두 번 돌려도 같은 data/lora_run.json
python3 tools/haru_sprites.py   # ../fruitfly-lab-expressions 가 있을 때만
python3 tools/build_page.py
```

## Nguồn

- Ý tưởng thí nghiệm: video “AI Foundations from Scratch, Part 35: Fine-tuning and LoRA”. Không dùng video, âm thanh hay hình gốc; cảnh được vẽ lại từ kết quả của việc chạy lại đúng thí nghiệm đó bằng code viết lại. Mọi số là giá trị do code tái lập của kho này cho ra.
- Bài báo LoRA: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021).
- Dữ liệu: 1.797 ảnh chữ số viết tay có sẵn trong scikit-learn (UCI Optical Recognition of Handwritten Digits, 8×8), được phóng lên 16×16 (scikit-learn 1.x `load_digits`, dùng ngày 2026-11-26). Học 1.347 ảnh · thử 450 ảnh.
- Hình Haru: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/). Các biểu cảm dùng là E07 giải thích, E01 vui, E08 hướng dẫn, E04 ngạc nhiên, E09 suy nghĩ, E12 cổ vũ, E10 xác nhận.

Reon Ahn's Page © 2022 Reon Ahn · CC BY-NC 4.0
