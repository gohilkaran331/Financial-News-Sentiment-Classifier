# Financial News Sentiment Analyzer

Deep learning final project by Karan Hemen Gohil and Varun Chowdary Mandadapu, Master of Data Analytics, University of Illinois Springfield.

The project classifies sentences from financial news as **negative**, **neutral** or **positive** from an investor's point of view. It compares a TF-IDF baseline, four neural networks trained from scratch in Keras, a fine-tuned pretrained BERT, and a zero-shot large language model (Qwen2.5-1.5B-Instruct). The best model, fine-tuned BERT, runs in a Gradio app that shows the predicted sentiment and the probability of each class.

Everything is in one Google Colab notebook: `Financial_News_Sentiment_DeepLearning_Final_Project.ipynb`.

## Dataset

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014): sentences from English financial news about companies listed on the Helsinki Stock Exchange, labeled by 16 annotators with finance backgrounds.

- We use the 50% agreement file: 4,846 sentences, 4,838 after removing 8 duplicates.
- The classes are imbalanced: about 59% neutral, 28% positive and 12% negative.
- Stratified 70/15/15 split with seed 42: 3,386 train, 726 validation and 726 test sentences.
- The notebook downloads the zip file directly, so no manual download is needed.

Because of the class imbalance, models are compared on **macro F1** as well as accuracy. All models were tuned on the validation set, and each architecture's best configuration was evaluated once on the test set.

## Models

| Model | Description |
|---|---|
| TF-IDF + logistic regression | Baseline. Unigrams and bigrams, sublinear TF, balanced class weights, C tuned on validation |
| MLP | Embedding, global average pooling, dense layer and dropout. Used for the optimizer comparison (SGD, momentum, RMSprop, Adam), regularization comparison (dropout + L2, early stopping) and a grid search over embedding size and learning rate |
| 1D CNN | Kim-style CNN with kernel sizes 3, 4 and 5 (100 filters each), compared with a single-kernel version |
| BiLSTM | One bidirectional LSTM layer compared with two stacked layers (64 and 32 units) |
| Transformer encoder | Written from scratch: token and position embeddings, multi-head self-attention with a padding mask, feed-forward block. 1 block compared with 2 blocks |
| BERT (fine-tuned) | Pretrained `bert_base_en_uncased` from KerasHub with a new 3-class head, fine-tuned with Adam at 2e-5 |
| Qwen2.5-1.5B-Instruct (zero-shot) | No training. A prompt describes the task and the model answers with one word |

## Results

Test set (726 sentences):

| Model | Val macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|
| **BERT (fine-tuned)** | 0.8511 | **0.8526** | **0.8357** |
| TF-IDF + logistic regression | 0.7110 | 0.7920 | 0.7562 |
| 1D CNN (3 kernels) | 0.7204 | 0.7700 | 0.7367 |
| Qwen2.5-1.5B (zero-shot) | n/a | 0.7672 | 0.7047 |
| Best MLP | 0.6686 | 0.7452 | 0.7040 |
| Stacked BiLSTM | 0.7073 | 0.7548 | 0.7000 |
| Transformer (1 block) | 0.6711 | 0.7190 | 0.6619 |

Main findings:

- Fine-tuned BERT is the best model, 0.099 macro F1 above the best from-scratch model (1D CNN) and 0.080 above the TF-IDF baseline.
- The TF-IDF baseline beats every model trained from scratch on the test set. With about 3,400 training sentences, networks with over a million parameters do not learn more than a linear model on unigram and bigram features.
- Among the from-scratch models, the 1D CNN does best because its filters detect short phrases such as "rose to" and "down from". The Transformer encoder does worst: self-attention has no built-in bias toward nearby words, and it needs much more data to learn sentence structure.
- Zero-shot Qwen reaches about the same macro F1 as our best MLP without any labeled data, but it stays 0.131 below fine-tuned BERT. It labeled 78% of the sentences neutral (59% are), and 153 of its 169 errors are positive or negative sentences that it called neutral. It never confused positive with negative.

## App

The last section of the notebook starts a Gradio app inside Colab with `demo.launch(share=True)`. A user types any financial news sentence, and the app shows BERT's predicted sentiment and the probability of each class. The public `gradio.live` link only works while the Colab session is running.

## How to run

1. Open the notebook in Google Colab.
2. Choose **Runtime → Change runtime type → TPU** (we used TPU v5e-1). The TPU itself is not used; the runtime has a fast CPU and enough memory for BERT and Qwen.
3. Choose **Runtime → Run all**. A full run takes about 40 minutes: about 25 minutes for BERT fine-tuning and about 6 minutes for Qwen.
4. Open the `gradio.live` link printed by the last cell to try the app.

Nothing is written to Google Drive. The only files saved are the fine-tuned BERT model (`finsent_bert.keras`, 418 MB) and its tokenizer, in the Colab session's `/content` folder, for the app.

### Notes on the environment

- Versions used: TensorFlow 2.21.0, Keras 3.15.1, KerasHub 0.26.0, Transformers 5.24.0.
- `tensorflow-text` is uninstalled at the start, and the BERT cell blocks its import. On recent Colab images its version conflicts with TensorFlow and crashes the kernel when KerasHub loads. BERT inputs are made with the Hugging Face `BertTokenizerFast` instead, using the same `bert-base-uncased` vocabulary.
- Qwen runs in a separate Python process started from the notebook. On the Colab TPU runtime, importing PyTorch into the same process as TensorFlow crashes the kernel, because each library loads its own copy of the XLA compiler.
- Qwen was meant to run in FP16 on a T4 GPU. No GPU was available, so it runs in FP32 on the CPU. The prompt, greedy decoding and test set are the same.
- Results can differ slightly between CPU, GPU and TPU runtimes. The numbers above come from a full run on the TPU v5e-1 runtime, which gave the same results on repeated runs.

## Repository contents

```
Financial_News_Sentiment_DeepLearning_Final_Project.ipynb   notebook with code, outputs and discussion
README.md
```

## Reference

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., and Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782–796.

The Financial PhraseBank dataset is licensed under CC BY-NC-SA 3.0.
