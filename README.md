
# 🍔 FoodCLIP

> CLIP Fine-tuning for Food Image Retrieval

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![CLIP](https://img.shields.io/badge/Model-CLIP-412991?style=for-the-badge)

## 📌 Project Overview

**FoodCLIP**은 OpenAI의 CLIP(Contrastive Language-Image Pre-training)
모델을 음식 데이터셋에 맞게 Fine-tuning하여,
사용자가 입력한 자연어와 가장 유사한 음식 이미지를 검색하는
멀티모달 딥러닝 프로젝트입니다.

기존의 이미지 분류 모델은 사전에 정의된 클래스에 의존하지만,
FoodCLIP은 이미지와 텍스트를 동일한 임베딩 공간에 매핑하여
텍스트 기반 이미지 검색(Text-to-Image Retrieval)을 수행합니다.

음식 이미지와 텍스트 사이의 의미적 연관성을 학습하고,
음식 도메인에 특화된 이미지 검색 모델을 구축하는 것을 목표로 합니다.

## 🎯 Project Objectives

- 사전 학습된 CLIP 모델의 음식 도메인 특화 Fine-tuning
- 이미지와 텍스트 간의 의미적 연관성 학습
- 다양한 음식 데이터셋을 활용한 학습 데이터 구성
- Cosine Similarity 기반 음식 이미지 검색
- 자연어 검색 인터페이스 및 검색 결과 시각화

## 🛠️ Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Pre-trained Model | CLIP (ViT-B/32) |
| NLP & Vision | Hugging Face Transformers |
| Dataset | Hugging Face Datasets |
| Data Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Training Environment | CUDA, GPU |
| Progress Monitoring | tqdm |

## 🧠 Model Architecture

FoodCLIP은 CLIP의 Dual Encoder 구조를 기반으로 합니다.

Image Encoder와 Text Encoder를 통해 각각의 특징을 추출하고,
동일한 임베딩 공간에서 이미지와 텍스트 사이의 유사도를 계산합니다.

```mermaid
flowchart TD
    A[Food Image] --> B[Image Encoder - ViT]
    C[Food Description] --> D[Text Encoder - Transformer]

    B --> E[Image Embedding]
    D --> F[Text Embedding]

    E --> G[Shared Embedding Space]
    F --> G

    G --> H[Contrastive Learning]
    H --> I[Fine-tuned FoodCLIP]

    I --> J[Cosine Similarity]
    J --> K[Food Image Retrieval]
```

### Base Model

- Model: `openai/clip-vit-base-patch32`
- Image Encoder: Vision Transformer (ViT-B/32)
- Text Encoder: Transformer
- Learning Method: Contrastive Learning
- Similarity Metric: Cosine Similarity

### Contrastive Learning

서로 대응하는 이미지와 텍스트의 임베딩은 가깝게,
대응하지 않는 이미지와 텍스트의 임베딩은 멀어지도록 학습합니다.

이를 통해 음식 이미지의 시각적 특징과
텍스트의 의미적 특징 사이의 관계를 학습합니다.

## 📂 Dataset

Hugging Face에서 제공하는 음식 데이터셋을 활용합니다.

| Dataset | Purpose |
| --- | --- |
| [hectoritr/FoodDataset](https://huggingface.co/datasets/hectoritr/FoodDataset) | 모델 학습 |
| [ksuyash/food-dataset](https://huggingface.co/datasets/ksuyash/food-dataset) | 음식 클래스 기반 추가 학습 |
| [eBoreal/food-500-enriched](https://huggingface.co/datasets/eBoreal/food-500-enriched) | 이미지 검색 대상 |

### Data Preprocessing

1. Hugging Face를 통해 음식 데이터셋 로드
2. 이미지와 텍스트 데이터 추출
3. 음식 클래스 레이블을 자연어 문장으로 변환
4. 클래스별 30% 샘플링을 통한 데이터 구성
5. 학습 및 검증 데이터 분할 (80:20)
6. 데이터셋 병합
7. CLIPProcessor를 활용한 이미지 및 텍스트 전처리
8. PyTorch DataLoader를 활용한 배치 구성

### Text Prompt

음식 클래스 레이블을 자연어 형태로 변환하여
이미지-텍스트 학습 쌍을 생성합니다.

| Food Label | Text Prompt |
| --- | --- |
| burger | A Photo of burger |
| pizza | A Photo of pizza |
| fried_rice | A Photo of fried_rice |
| samosa | A Photo of samosa |
| masala_dosa | A Photo of masala_dosa |

## 🚀 Model Training

사전 학습된 CLIP 모델을 불러온 후,
음식 이미지와 텍스트 데이터를 활용하여 Fine-tuning을 수행합니다.

### Hyperparameters

| Parameter | Value |
| --- | --- |
| Base Model | CLIP ViT-B/32 |
| Batch Size | 16 |
| Epochs | 15 |
| Learning Rate | 3e-5 |
| Optimizer | AdamW |
| Max Text Length | 77 |
| Sampling Ratio | 30% |
| Train / Validation Split | 80 / 20 |
| Loss Function | CLIP Contrastive Loss |

### Training Pipeline

```mermaid
flowchart TD
    A[Load Food Datasets] --> B[Data Preprocessing]
    B --> C[Train / Validation Split]
    C --> D[Merge Datasets]
    D --> E[DataLoader]
    E --> F[Pre-trained CLIP Model]
    F --> G[Fine-tuning]
    G --> H[Loss Calculation]
    H --> I[Model Checkpoint]
    I --> J[best_model.pt]
```

학습 과정에서 Training Loss와 Validation Loss를 계산하며,
검증 손실이 감소할 때 모델 가중치를 저장하도록 구성했습니다.

저장된 모델 가중치는 이미지 검색 단계에서 사용됩니다.

## 🔍 Food Image Retrieval

학습된 FoodCLIP 모델을 활용하여
사용자가 입력한 텍스트와 가장 유사한 음식 이미지를 검색합니다.

### Retrieval Pipeline

```mermaid
flowchart TD
    A[User Text Query] --> B[Text Encoder]
    C[Food Image Dataset] --> D[Image Encoder]

    B --> E[Normalized Text Embedding]
    D --> F[Normalized Image Embeddings]

    E --> G[Cosine Similarity]
    F --> G

    G --> H[Select Top-1 Image]
    H --> I[Display Image and Similarity Score]
```

### Cosine Similarity

텍스트 임베딩과 이미지 임베딩 간의 코사인 유사도를 계산합니다.

$$
\text{Similarity}(T,I) =
\frac{T \cdot I}{\|T\|\|I\|}
$$

- T: Text Embedding
- I: Image Embedding

유사도가 가장 높은 이미지를 검색 결과로 반환합니다.

### Example Queries

다음과 같은 자연어를 입력하여 음식 이미지를 검색할 수 있습니다.

| Input Query | Target Image |
| --- | --- |
| A delicious cheeseburger | 치즈버거 이미지 |
| A slice of pepperoni pizza | 페퍼로니 피자 이미지 |
| A bowl of fried rice | 볶음밥 이미지 |
| A crispy samosa | 사모사 이미지 |

위 예시는 검색 입력의 활용 예시이며,
실제 모델의 검색 성능을 측정한 결과는 아닙니다.

### Output

- 검색된 이미지의 데이터셋 인덱스
- Cosine Similarity Score
- Matplotlib을 통한 음식 이미지 시각화

## 📁 Project Structure

```text
FoodCLIP/
├── FoodCLIP.py           # 데이터 전처리 및 CLIP Fine-tuning
├── Image Retrieval.py    # 텍스트 기반 음식 이미지 검색
└── README.md             # 프로젝트 문서
```

모델 학습 후 다음 파일이 생성됩니다.

```text
best_model.pt             # 학습된 모델 가중치
```

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/roa5108/FoodCLIP.git
cd FoodCLIP
```

### 2. Install Dependencies

```bash
pip install torch torchvision transformers datasets numpy pillow matplotlib tqdm
```

CUDA를 사용하는 경우 GPU 환경에 맞는 PyTorch 버전을 설치합니다.

### 3. Configure Environment

현재 소스 코드는 특정 서버의 GPU 설정 모듈인
`gpu.py`와 `get_device()` 함수에 의존합니다.

별도의 환경에서 실행하려면 해당 모듈의 의존성을 제거하고,
사용 가능한 디바이스를 직접 설정해야 합니다.

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

학습 코드의 `CFG.device`에도 동일한 설정을 적용합니다.

## 💻 Usage

### 1. Train FoodCLIP

```bash
python FoodCLIP.py
```

학습이 완료되면 모델 가중치가 저장됩니다.

```text
best_model.pt
```

### 2. Run Image Retrieval

```bash
python "Image Retrieval.py"
```

검색할 음식에 대한 텍스트를 입력합니다.

```text
어떤 음식의 이미지를 찾으시나요? A delicious pizza
```

입력된 텍스트와 이미지 데이터셋 사이의 유사도를 계산하고,
가장 유사한 이미지와 유사도 점수를 출력합니다.

## 📊 Evaluation

현재 프로젝트는 학습 손실과 검증 손실을 기반으로
모델 학습 상태를 확인하고,
Cosine Similarity를 활용하여 검색 결과를 반환합니다.

향후 다음 지표를 활용한 정량적 평가를 진행할 수 있습니다.

- Recall@K (R@1, R@5, R@10)
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (mAP)
- Pre-trained CLIP과 Fine-tuned CLIP 간 검색 성능 비교

## 📈 Future Improvements

- [ ] 학습 및 검증 데이터 분리 로직 개선
- [ ] GPU 설정 및 실행 환경 의존성 제거
- [ ] 다양한 음식 데이터셋 추가
- [ ] Fine-tuning 전후 모델 성능 비교
- [ ] Recall@K 기반 검색 성능 평가
- [ ] Top-K 이미지 검색 기능 구현
- [ ] 이미지 임베딩 사전 계산 및 캐싱
- [ ] FAISS 기반 벡터 검색 최적화
- [ ] 한국어 음식 검색 지원
- [ ] Gradio 또는 Streamlit 기반 웹 인터페이스 구축

## 📚 References

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Hugging Face CLIP Model](https://huggingface.co/openai/clip-vit-base-patch32)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://pytorch.org/)

## 👨‍💻 Author

**roa5108**

- GitHub: [@roa5108](https://github.com/roa5108)

---

**FoodCLIP — Connecting Food Images and Natural Language.**
