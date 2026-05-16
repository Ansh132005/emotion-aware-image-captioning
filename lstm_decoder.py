import random
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image
import nltk
import argparse
nltk.download('punkt')
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu
from resnet_encoder import (
    ResNet50Encoder,       # encoder model
    Archive4Dataset,       # base dataset class
    test_transform,        # image preprocessing
    train_transform,       # image preprocessing with augmentation
    device,                # mps / cuda / cpu
    DATASET_ROOT,          # path to archive-4 folder
    NUM_CLASSES,           # 7
    idx_to_name,           # {0: "surprise", 1: "fear", ...}
    label_map,             # {1: "surprise", 2: "fear", ...}
    BATCH_SIZE,            # 48
)


# ============================================================
# CAPTION TEMPLATES
# ============================================================
caption_templates = {
    "happy": [
        "a person who is smiling and looking happy",
        "the person appears to be very joyful",
        "a happy person with a bright smile on their face",
        "the person looks cheerful and content",
        "a person expressing happiness and joy",
    ],
    "sad": [
        "a person who looks very sad and unhappy",
        "the person appears to be feeling down and gloomy",
        "a sad person with a sorrowful expression on their face",
        "the person looks upset and deeply troubled",
        "a person expressing sadness and grief",
    ],
    "angry": [
        "a person who looks very angry and frustrated",
        "the person appears to be feeling rage and anger",
        "an angry person with an intense expression on their face",
        "the person looks furious and deeply agitated",
        "a person expressing anger and strong displeasure",
    ],
    "surprise": [
        "a person who looks very surprised and shocked",
        "the person appears to be feeling sudden amazement",
        "a surprised person with wide eyes on their face",
        "the person looks astonished and completely caught off guard",
        "a person expressing surprise and sudden disbelief",
    ],
    "fear": [
        "a person who looks very scared and fearful",
        "the person appears to be feeling terror and fright",
        "a fearful person with a frightened expression on their face",
        "the person looks terrified and deeply afraid",
        "a person expressing fear and extreme nervousness",
    ],
    "disgust": [
        "a person who looks very disgusted and repulsed",
        "the person appears to be feeling strong disgust",
        "a disgusted person with a revolted expression on their face",
        "the person looks nauseated and deeply uncomfortable",
        "a person expressing disgust and strong disapproval",
    ],
    "neutral": [
        "a person who has a calm and neutral expression",
        "the person appears to be feeling neither happy nor sad",
        "a person with a plain and expressionless face",
        "the person looks composed and completely relaxed",
        "a person expressing a neutral and indifferent emotion",
    ],
}

# ============================================================
# VOCABULARY
# ============================================================

def build_vocabulary(templates: dict) -> tuple[dict, dict]:
    """
    Builds word2idx and idx2word from caption templates.
    
    Input  → caption_templates dictionary
    Output → word2idx {word: int}, idx2word {int: word}
    """
    # step 1 — collect every unique word from all captions
    unique_words = set()
    for captions in templates.values():      # loop each emotion
        for caption in captions:             # loop each caption
            for word in caption.split():     # split by space → individual words
                unique_words.add(word.lower())  # lowercase everything

    # step 2 — sort alphabetically for consistency
    # same dataset always produces same vocabulary
    sorted_words = sorted(unique_words)

    # step 3 — special tokens always at front with fixed indices
    special_tokens = ["<PAD>", "<START>", "<END>", "<UNK>"]

    # step 4 — combine special tokens + regular words
    all_words = special_tokens + sorted_words

    # step 5 — build lookup tables
    word2idx = {word: idx for idx, word in enumerate(all_words)}
    idx2word = {idx: word for word, idx in word2idx.items()}

    return word2idx, idx2word


# build vocabulary from your caption templates
word2idx, idx2word = build_vocabulary(caption_templates)
VOCAB_SIZE = len(word2idx)

# these indices are used constantly — define them as constants
PAD_IDX   = word2idx["<PAD>"]    # 0
START_IDX = word2idx["<START>"]  # 1
END_IDX   = word2idx["<END>"]    # 2
UNK_IDX   = word2idx["<UNK>"]   # 3


# ============================================================
# TOKENIZER
# ============================================================

def tokenize(caption: str) -> list[int]:
    """
    Converts a caption string into a list of token indices.
    
    Input  → "a person looking happy"
    Output → [1, 4, 5, 23, 7, 2]
              ↑                 ↑
            START              END
    """
    tokens = [START_IDX]                          # always start with <START>
    
    for word in caption.lower().split():          # lowercase + split by space
        tokens.append(                            # add each word's index
            word2idx.get(word, UNK_IDX)          # unknown word → UNK index
        )
    
    tokens.append(END_IDX)                        # always end with <END>
    return tokens


def detokenize(indices: list[int]) -> str:
    """
    Converts a list of token indices back into a caption string.
    Skips special tokens.
    
    Input  → [1, 4, 5, 23, 7, 2]
    Output → "a person looking happy"
    """
    words = []
    for idx in indices:
        if idx == END_IDX:
            break                                 # stop at <END>
        if idx not in (START_IDX, PAD_IDX, UNK_IDX):
            words.append(idx2word[idx])           # convert index → word
    return " ".join(words)


# ============================================================
# SEQUENCE LENGTH
# ============================================================

# tokenize every caption and find the longest one
all_lengths = []
for captions in caption_templates.values():
    for caption in captions:
        tokens = tokenize(caption)
        all_lengths.append(len(tokens))

MAX_SEQ_LEN = max(all_lengths)
print(f"Max sequence length: {MAX_SEQ_LEN}")


# ============================================================
# PADDING FUNCTION
# ============================================================

def pad_tokens(tokens: list[int], max_len: int) -> list[int]:
    """
    Pads or truncates token list to fixed length.
    
    Input  → [1, 4, 5, 7, 2]  length 5
    Output → [1, 4, 5, 7, 2, 0, 0, 0, 0, 0, 0, 0]  length 12
                               ↑ PAD tokens fill the rest
    """
    if len(tokens) < max_len:
        # pad with PAD_IDX until max_len
        tokens = tokens + [PAD_IDX] * (max_len - len(tokens))
    else:
        # truncate if somehow longer than max_len
        tokens = tokens[:max_len]
    return tokens


# ============================================================
# CAPTION DATASET
# ============================================================

class CaptionDataset(Dataset):
    """
    Wraps RAF-DB images with randomly selected caption tokens.
    
    Each __getitem__ call:
    1. loads image tensor from disk
    2. converts label index → emotion name
    3. randomly picks one caption for that emotion
    4. tokenizes + pads the caption
    5. returns (image_tensor, caption_tokens)
    
    Input  → image file path + label index (0-6)
    Output → image tensor [3, 224, 224]
             caption tensor [MAX_SEQ_LEN]
    """

    def __init__(self, root: Path, split: str, transform):
        # reuse existing dataset to get image paths and labels
        self.base = Archive4Dataset(root, split, transform)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        # get image tensor and label from base dataset
        image, label = self.base[idx]

        # convert label index (0-6) → emotion name
        # label is a tensor, so convert to int first
        emotion = idx_to_name[int(label.item())]

        # randomly pick one caption for this emotion
        # random selection gives LSTM variety during training
        caption = random.choice(caption_templates[emotion])

        # tokenize → [START, w1, w2, ..., END]
        tokens = tokenize(caption)

        # pad to fixed length → [START, w1, w2, ..., END, PAD, PAD...]
        tokens = pad_tokens(tokens, MAX_SEQ_LEN)

        # convert to tensor
        caption_tensor = torch.tensor(tokens, dtype=torch.long)

        return image, caption_tensor



# ============================================================
# LSTM DECODER
# ============================================================

EMBED_DIM   = 256
HIDDEN_SIZE = 256
NUM_LAYERS  = 1

class LSTMDecoder(nn.Module):
    """
    Generates captions from ResNet-50 image embeddings.
    
    Input  → image embedding [batch, 2048]
             caption tokens  [batch, seq_len]
    Output → word scores     [batch, seq_len, VOCAB_SIZE]
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int,
    ):
        super().__init__()

        # PART 1 — projects image embedding to LSTM hidden size
        # [batch, 2048] → [batch, hidden_size]
        self.image_projection = nn.Linear(2048, hidden_size)

        # PART 2 — word embedding layer
        # converts word index → dense vector
        # [batch, seq_len] → [batch, seq_len, embed_dim]
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=PAD_IDX,   # PAD tokens don't contribute to learning
        )

        # PART 3 — LSTM
        # input_size  = embed_dim   (word vector size)
        # hidden_size = hidden_size (memory size)
        # batch_first = True        (batch dimension first)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # PART 4 — output projection
        # converts LSTM output → vocabulary scores
        # [batch, seq_len, hidden_size] → [batch, seq_len, vocab_size]
        self.output_projection = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        image_embedding: torch.Tensor,  # [batch, 2048]
        captions: torch.Tensor,         # [batch, seq_len]
    ) -> torch.Tensor:
        """
        Teacher forcing forward pass.
        During training we feed the correct previous word
        at each step — not the predicted one.
        """

        # step 1 — project image embedding → hidden state
        # [batch, 2048] → [batch, hidden_size]
        h0 = self.image_projection(image_embedding)

        # LSTM expects hidden state shape [num_layers, batch, hidden_size]
        h0 = h0.unsqueeze(0)            # [1, batch, hidden_size]
        c0 = torch.zeros_like(h0)       # cell state starts as zeros

        # step 2 — embed caption tokens
        # [batch, seq_len] → [batch, seq_len, embed_dim]
        embeddings = self.embedding(captions)

        # step 3 — run LSTM
        # output shape → [batch, seq_len, hidden_size]
        lstm_out, _ = self.lstm(embeddings, (h0, c0))

        # step 4 — project to vocabulary scores
        # [batch, seq_len, hidden_size] → [batch, seq_len, vocab_size]
        scores = self.output_projection(lstm_out)

        return scores


if __name__ == "__main__":
    # ... existing verification code ...

    # ── dataloader ───────────────────────────────────────────
    caption_dataset = CaptionDataset(DATASET_ROOT, "train", test_transform)
    caption_loader = DataLoader(        # ← define this first
        caption_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )



# ============================================================
# CAPTION TRAINING LOOP
# ============================================================

def train_caption(
    encoder: nn.Module,
    decoder: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_epochs: int,
) -> None:

    encoder.eval()   # ResNet frozen
    decoder.train()  # LSTM trains

    for epoch in range(num_epochs):
        total_loss = 0.0
        n_batches = 0

        for images, captions in loader:
            images   = images.to(device)
            captions = captions.to(device)

            optimizer.zero_grad(set_to_none=True)

            # step 1 — get image embeddings from ResNet
            with torch.no_grad():
                image_embeddings = encoder(images)  # [48, 2048]

            # step 2 — teacher forcing forward pass
            # feed real caption tokens as input
            # captions[:, :-1] → input  (START to second last token)
            # captions[:, 1:]  → target (second token to END)
            inputs  = captions[:, :-1]   # [48, 11]
            targets = captions[:, 1:]    # [48, 11]

            # step 3 — forward pass through LSTM
            scores = decoder(image_embeddings, inputs)  # [48, 11, 93]

            # step 4 — reshape for CrossEntropyLoss
            scores  = scores.view(-1, VOCAB_SIZE)   # [48*11, 93]
            targets = targets.contiguous().view(-1) # [48*11]

            # step 5 — calculate loss
            # ignore PAD tokens in loss calculation
            loss = criterion(scores, targets)

            # step 6 — backprop + update
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(
            f"Epoch {epoch+1}/{num_epochs} "
            f"- Caption Loss: {avg_loss:.4f}",
            flush=True,
        )


# ============================================================
# SAVE CAPTION CHECKPOINT
# ============================================================

def save_caption_checkpoint(
    decoder: nn.Module,
    path: Path,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "decoder_state_dict": decoder.state_dict(),
        "vocab_size":         VOCAB_SIZE,
        "embed_dim":          EMBED_DIM,
        "hidden_size":        HIDDEN_SIZE,
        "num_layers":         NUM_LAYERS,
        "max_seq_len":        MAX_SEQ_LEN,
        "word2idx":           word2idx,
        "idx2word":           idx2word,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    print(f"Saved caption model to {path} ✅")


# ============================================================
# INFERENCE — generate caption for one image
# ============================================================

@torch.no_grad()
def generate_caption(
    image_path: Path,
    encoder: nn.Module,
    decoder: nn.Module,
    max_len: int = MAX_SEQ_LEN,
) -> str:
    """
    Generates a caption for a single face image.
    
    Input  → path to face image
    Output → caption string e.g. "a person looking happy"
    """
    # step 1 — load and preprocess image
    image = Image.open(image_path).convert("RGB")
    x = test_transform(image).unsqueeze(0).to(device)  # [1, 3, 224, 224]

    # step 2 — get image embedding from ResNet
    encoder.eval()
    decoder.eval()
    image_embedding = encoder(x)   # [1, 2048]

    # step 3 — generate caption word by word
    # start with START token
    tokens = [START_IDX]

    for _ in range(max_len):
        # convert current tokens to tensor
        input_tensor = torch.tensor(
            tokens, dtype=torch.long
        ).unsqueeze(0).to(device)    # [1, current_len]

        # forward pass through decoder
        scores = decoder(image_embedding, input_tensor)  # [1, current_len, vocab_size]

        # take last step scores → next word prediction
        next_word_scores = scores[0, -1, :]              # [vocab_size]
        next_word_idx = next_word_scores.argmax().item() # highest score

        # stop if END token predicted
        if next_word_idx == END_IDX:
            break

        # add predicted word to sequence
        tokens.append(next_word_idx)

    # step 4 — convert tokens to string
    # skip START token at index 0
    caption = detokenize(tokens[1:])
    return caption


# ============================================================
# LOAD CAPTION CHECKPOINT
# ============================================================

def load_caption_checkpoint(
    decoder: nn.Module,
    path: Path,
    map_location: torch.device,
) -> dict:
    """
    Loads saved decoder weights back into model.
    
    Input  → empty decoder model + checkpoint path
    Output → decoder with trained weights loaded
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"No caption checkpoint at {path}\n"
            "Run lstm_decoder.py with training first."
        )
    payload = torch.load(path, map_location=map_location, weights_only=False)
    decoder.load_state_dict(payload["decoder_state_dict"])
    print(f"Loaded caption decoder from {path} ✅")
    return payload


# ============================================================
# EXTRACT EMOTION FROM CAPTION
# ============================================================

# emotion keywords to look for in generated caption
EMOTION_KEYWORDS = {
    "happy":    ["happy", "joyful", "cheerful", "smiling", "joy", "happiness", "content"],
    "sad":      ["sad", "unhappy", "sorrowful", "gloomy", "upset", "grief", "sadness"],
    "angry":    ["angry", "anger", "frustrated", "furious", "agitated", "rage", "displeasure"],
    "surprise": ["surprised", "surprise", "shocked", "amazement", "astonished", "disbelief"],
    "fear":     ["fearful", "scared", "fear", "terror", "terrified", "afraid", "nervousness"],
    "disgust":  ["disgusted", "disgust", "repulsed", "revolted", "nauseated", "disapproval"],
    "neutral":  ["neutral", "calm", "expressionless", "composed", "relaxed", "indifferent"],
}

def extract_emotion_from_caption(caption: str) -> str:
    """
    Extracts predicted emotion from generated caption
    by looking for emotion keywords.
    
    Input  → "a person looking happy and smiling"
    Output → "happy"
    """
    caption_lower = caption.lower()
    for emotion, keywords in EMOTION_KEYWORDS.items():
        for keyword in keywords:
            if keyword in caption_lower:
                return emotion
    return "neutral"  # default if no keyword found


# ============================================================
# FULL EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_caption_model(
    encoder: nn.Module,
    decoder: nn.Module,
    test_dataset: Archive4Dataset,
) -> None:
    """
    Evaluates caption model on full test set.
    Computes BLEU score, accuracy, confusion matrix.
    """
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    smoother = SmoothingFunction().method1

    encoder.eval()
    decoder.eval()

    # tracking variables
    bleu_scores   = []
    correct       = 0
    total         = 0
    class_names   = [idx_to_name[i] for i in range(NUM_CLASSES)]
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    print(f"\nEvaluating on {len(test_dataset)} test images...")
    print("This may take a few minutes...\n")

    for idx in range(len(test_dataset)):
        # get image and true label
        image, label = test_dataset[idx]
        true_emotion  = idx_to_name[int(label.item())]
        true_idx      = int(label.item())

        # get image path for caption generation
        img_path, _ = test_dataset.samples[idx]

        # generate caption
        generated_caption = generate_caption(
            Path(img_path), encoder, decoder
        )

        # extract predicted emotion from caption
        predicted_emotion = extract_emotion_from_caption(generated_caption)
        predicted_idx     = list(idx_to_name.values()).index(predicted_emotion)

        # BLEU score
        # reference → all 5 captions for true emotion
        references  = [
            cap.lower().split()
            for cap in caption_templates[true_emotion]
        ]
        hypothesis  = generated_caption.lower().split()
        bleu        = sentence_bleu(references, hypothesis, smoothing_function=smoother)
        bleu_scores.append(bleu)

        # accuracy tracking
        if predicted_emotion == true_emotion:
            correct += 1
        total += 1

        # confusion matrix
        cm[true_idx, predicted_idx] += 1

        # print progress every 500 images
        if (idx + 1) % 500 == 0:
            print(f"  Processed {idx + 1}/{len(test_dataset)} images...")

    # ── results ──────────────────────────────────────────────
    avg_bleu = sum(bleu_scores) / len(bleu_scores)
    accuracy = 100.0 * correct / total

    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Total test images:  {total}")
    print(f"Average BLEU score: {avg_bleu:.4f}")
    print(f"Caption accuracy:   {accuracy:.2f}%")
    print(f"\nConfusion Matrix (rows=true, cols=predicted):")
    print(f"{'':12}", end="")
    for name in class_names:
        print(f"{name[:7]:>9}", end="")
    print()
    print("-" * (12 + 9 * NUM_CLASSES))
    for i in range(NUM_CLASSES):
        print(f"{class_names[i]:12}", end="")
        for j in range(NUM_CLASSES):
            print(f"{int(cm[i,j]):>9}", end="")
        print()



# if __name__ == "__main__":

#     # ── 1. dataset and loader ────────────────────────────────
#     caption_dataset = CaptionDataset(DATASET_ROOT, "train", test_transform)
#     caption_loader = DataLoader(
#         caption_dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=True,
#         num_workers=0,
#     )
#     print(f"Caption dataset loaded: {len(caption_dataset)} samples")

#     # ── 2. create models ─────────────────────────────────────
#     encoder = ResNet50Encoder().to(device)
#     decoder = LSTMDecoder(
#         vocab_size=VOCAB_SIZE,
#         embed_dim=EMBED_DIM,
#         hidden_size=HIDDEN_SIZE,
#         num_layers=NUM_LAYERS,
#     ).to(device)

#     # ── 3. load trained ResNet weights ───────────────────────
#     CLASSIFIER_CHECKPOINT = (
#         Path(__file__).resolve().parent
#         / "checkpoints"
#         / "emotion_classifier.pt"
#     )
#     if not CLASSIFIER_CHECKPOINT.is_file():
#         raise FileNotFoundError(
#             f"No checkpoint found at {CLASSIFIER_CHECKPOINT}\n"
#             "Run resnet_encoder.py --train first."
#         )
#     checkpoint = torch.load(
#         CLASSIFIER_CHECKPOINT,
#         map_location=device,
#         weights_only=False,
#     )
#     encoder.load_state_dict(checkpoint["encoder_state_dict"])
#     encoder.eval()
#     print(f"Loaded trained ResNet weights ✅")

#     # ── 4. training ──────────────────────────────────────────
#     CAPTION_EPOCHS = 10
#     criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
#     optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

#     train_caption(
#         encoder,
#         decoder,
#         caption_loader,
#         optimizer,
#         criterion,
#         CAPTION_EPOCHS,
#     )

#     # ── 5. save checkpoint ───────────────────────────────────
#     CAPTION_CHECKPOINT = (
#         Path(__file__).resolve().parent
#         / "checkpoints"
#         / "caption_decoder.pt"
#     )
#     save_caption_checkpoint(
#         decoder,
#         CAPTION_CHECKPOINT,
#         extra={"epochs_trained": CAPTION_EPOCHS},
#     )

#     # ── 6. test inference on one image ───────────────────────
#     test_image = DATASET_ROOT / "DATASET" / "test" / "4" / "test_0001_aligned.jpg"
#     if test_image.is_file():
#         caption = generate_caption(test_image, encoder, decoder)
#         print(f"\nTest image:      {test_image.name}")
#         print(f"Generated caption: '{caption}'")
#     else:
#         print("Test image not found — provide a face image path to test inference")


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    type=str,
    help="Path to image for caption generation"
)

args = parser.parse_args()


if __name__ == "__main__":

    # ── paths ────────────────────────────────────────────────
    CLASSIFIER_CHECKPOINT = (
        Path(__file__).resolve().parent
        / "checkpoints"
        / "emotion_classifier.pt"
    )
    CAPTION_CHECKPOINT = (
        Path(__file__).resolve().parent
        / "checkpoints"
        / "caption_decoder.pt"
    )

    # ── create models ────────────────────────────────────────
    encoder = ResNet50Encoder().to(device)
    decoder = LSTMDecoder(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ).to(device)

    # ── load checkpoints ─────────────────────────────────────
    checkpoint = torch.load(
        CLASSIFIER_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    encoder.eval()
    print(f"Loaded ResNet weights ✅")

    load_caption_checkpoint(decoder, CAPTION_CHECKPOINT, device)

    # ── test dataset ─────────────────────────────────────────
    test_dataset = Archive4Dataset(
        DATASET_ROOT, "test", test_transform
    )
    print(f"Test dataset: {len(test_dataset)} images")

    # ── evaluate ─────────────────────────────────────────────
    # evaluate_caption_model(encoder, decoder, test_dataset)
        # ── evaluation OR single image inference ─────────────

    if args.image:

        image_path = Path(args.image)

        if not image_path.is_file():
            print(f"\nImage not found: {image_path}")

        else:
            print("\n" + "="*50)
            print("SINGLE IMAGE PREDICTION")
            print("="*50)

            caption = generate_caption(
                image_path,
                encoder,
                decoder,
            )

            emotion = extract_emotion_from_caption(caption)

            print(f"\nImage: {image_path.name}")
            print(f"Generated Caption: {caption}")
            print(f"Predicted Emotion: {emotion}")

    else:
        evaluate_caption_model(
            encoder,
            decoder,
            test_dataset
        )
